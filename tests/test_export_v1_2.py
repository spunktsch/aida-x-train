#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real CPU PyTorch train -> evaluate -> export tests for the `.aidax` v1.2 format
and `core.config` ordered `param_names` validation.

Copyright (c) 2026 spunktsch / Aida DSP contributors
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from core import evaluate, export, train  # noqa: E402
from core.config import (  # noqa: E402
    ConfigError,
    DatasetEntry,
    ExperimentConfig,
    ParamsConfig,
    TrainingConfig,
    load as load_config,
)
from core.experiment import Experiment  # noqa: E402


def _strict_loads(text: str) -> Any:
    """Parse JSON strictly per RFC 8259 (rejects NaN / Infinity / -Infinity)."""
    def _reject_constant(val: str):
        raise ValueError(f"Non-RFC-8259 JSON constant encountered: {val}")

    return json.loads(text, parse_constant=_reject_constant)


def _make_real_experiment(
    tmp_path: Path,
    model_cfg: Dict[str, Any],
    *,
    samplerate: int = 8000,
    param_names: Optional[List[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    n_train: int = 900,
    n_val: int = 500,
    n_test: int = 500,
    epochs: int = 1,
    segment_length: int = 300,
    warmup_length: int = 20,
    context_windows: bool = False,
) -> Experiment:
    """Create a synthetic dataset + Experiment ready for real CPU train -> evaluate -> export."""
    rng = np.random.default_rng(123)
    pnames = list(param_names) if param_names is not None else []
    n_params = len(pnames)
    input_channels = 1 + n_params

    mc = copy.deepcopy(model_cfg)
    mc["samplerate"] = samplerate
    mc.setdefault("loss_functions", {"esr": 1.0})
    mc.setdefault("pre_filt", "none")

    ds_params = {name: 0.25 * (i + 1) for i, name in enumerate(pnames)}
    params_cfg = ParamsConfig(
        n=n_params,
        datasets=[DatasetEntry(input="in.wav", target="tg.wav", params=ds_params)],
        explicit_param_names=list(pnames) if param_names is not None else None,
    )
    training_cfg = TrainingConfig(
        epochs=epochs,
        batch_size=2,
        segment_length=segment_length,
        warmup_length=warmup_length,
        context_windows=context_windows,
        tbptt_interval=segment_length,
        seed=42,
        validation_metric="esr" if mc.get("architecture") == "wavenet" else "loss",
    )
    config = ExperimentConfig(
        model=mc,
        params=params_cfg,
        training=training_cfg,
        metadata=copy.deepcopy(metadata) if metadata is not None else {},
    )
    config.validate()

    cfg_file = tmp_path / "input_config.json"
    config.save(cfg_file)
    exp = Experiment.create(tmp_path / "exp", cfg_file)

    def _make_split(n_samples: int):
        audio = (0.3 * np.sin(2 * np.pi * 220.0 * np.arange(n_samples) / samplerate)).astype(
            np.float32
        )
        audio += rng.normal(0.0, 0.05, size=n_samples).astype(np.float32)
        cols = [audio]
        for idx in range(n_params):
            cols.append(np.full(n_samples, 0.25 * (idx + 1), dtype=np.float32))
        x = np.stack(cols, axis=-1)
        y = np.tanh(1.5 * audio)[:, None].astype(np.float32)
        return x, y

    splits_spec = {"train": n_train, "val": n_val, "test": n_test}
    for split, length in splits_spec.items():
        x, y = _make_split(length)
        np.save(exp.dataset_dir / f"x_{split}.npy", x)
        np.save(exp.dataset_dir / f"y_{split}.npy", y)

    manifest = {
        "samplerate": samplerate,
        "linear_gain": 1.0,
        "input_channels": input_channels,
        "param_names": list(pnames),
        "aligned": True,
        "normalized": False,
        "split_source": "fraction",
        "splits": dict(splits_spec),
        "pieces": {k: [v] for k, v in splits_spec.items()},
    }
    (exp.dataset_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return exp


# ---------------------------------------------------------------------------
# F9: core/config.py ordered param_names & validation
# ---------------------------------------------------------------------------


class TestConfigParamNames:
    def test_explicit_param_names_round_trip_preserves_non_alphabetical_order(self, tmp_path: Path):
        cfg_file = tmp_path / "cfg.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "version": 1,
                    "model_config": {"model": "SimpleRNN", "unit_type": "LSTM", "hidden_size": 8},
                    "params": {
                        "n": 2,
                        "param_names": ["Tone", "Gain"],
                        "datasets": [
                            {"input": "a.wav", "target": "b.wav", "params": {"Gain": 0.5, "Tone": 0.2}},
                        ],
                    },
                }
            )
        )
        loaded = load_config(cfg_file)
        assert loaded.params.param_names == ["Tone", "Gain"]

        serialized = loaded.to_dict()
        assert serialized["params"]["param_names"] == ["Tone", "Gain"]

        # Persist via Experiment.create() -> Experiment.open()
        exp = Experiment.create(tmp_path / "exp", cfg_file)
        reopened = Experiment.open(exp.dir)
        assert reopened.config.params.param_names == ["Tone", "Gain"]

    def test_omitted_param_names_falls_back_to_sorted_and_omits_in_to_dict(self, tmp_path: Path):
        cfg_file = tmp_path / "legacy.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "version": 1,
                    "model_config": {"model": "SimpleRNN", "unit_type": "LSTM", "hidden_size": 8},
                    "params": {
                        "n": 2,
                        "datasets": [
                            {"input": "a.wav", "target": "b.wav", "params": {"Tone": 0.2, "Gain": 0.5}},
                        ],
                    },
                }
            )
        )
        loaded = load_config(cfg_file)
        assert loaded.params.param_names == ["Gain", "Tone"]
        assert "param_names" not in loaded.to_dict()["params"]

    @pytest.mark.parametrize(
        "raw_params",
        [
            # > 2 param_names
            {
                "n": 3,
                "param_names": ["A", "B", "C"],
                "datasets": [{"input": "a.wav", "target": "b.wav", "params": {"A": 0.1, "B": 0.2, "C": 0.3}}],
            },
            # length mismatch vs n
            {
                "n": 1,
                "param_names": ["Tone", "Gain"],
                "datasets": [{"input": "a.wav", "target": "b.wav", "params": {"Tone": 0.1}}],
            },
            # duplicate names
            {
                "n": 2,
                "param_names": ["Gain", "Gain"],
                "datasets": [{"input": "a.wav", "target": "b.wav", "params": {"Gain": 0.1, "Tone": 0.2}}],
            },
            # key-set mismatch
            {
                "n": 2,
                "param_names": ["Tone", "Drive"],
                "datasets": [{"input": "a.wav", "target": "b.wav", "params": {"Tone": 0.1, "Gain": 0.2}}],
            },
            # empty name
            {
                "n": 1,
                "param_names": ["   "],
                "datasets": [{"input": "a.wav", "target": "b.wav", "params": {"   ": 0.1}}],
            },
            # bool param value
            {
                "n": 1,
                "param_names": ["Gain"],
                "datasets": [{"input": "a.wav", "target": "b.wav", "params": {"Gain": True}}],
            },
            # non-finite param value
            {
                "n": 1,
                "param_names": ["Gain"],
                "datasets": [{"input": "a.wav", "target": "b.wav", "params": {"Gain": float("nan")}}],
            },
        ],
    )
    def test_invalid_param_names_and_values_rejected(self, tmp_path: Path, raw_params: Dict[str, Any]):
        cfg_file = tmp_path / "bad.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "version": 1,
                    "model_config": {"model": "SimpleRNN", "unit_type": "LSTM", "hidden_size": 8},
                    "params": raw_params,
                }
            )
        )
        with pytest.raises(ConfigError):
            load_config(cfg_file)


# ---------------------------------------------------------------------------
# F7 + F11 + F12: Real CPU PyTorch train -> evaluate -> export (.aidax v1.2)
# ---------------------------------------------------------------------------


class TestExportV12Matrix:
    def test_gru_12x1_v1_2_export(self, tmp_path: Path):
        exp = _make_real_experiment(
            tmp_path,
            {"model": "SimpleRNN", "unit_type": "GRU", "hidden_size": 12, "num_layers": 1},
            samplerate=44100,
            metadata={
                "name": "Boutique Crunch",
                "author": "AIDA Tester",
                "gear_make": "Custom 50W",
                "input_level_dbu": 12.0,
                "output_level_dbu": 12.5,
                "in_gain": -1.5,
                "out_gain": 2.0,
                "samplerate": "48000",  # stale stringified value must be overwritten with int 44100
            },
        )
        train.run(exp)
        eval_res = evaluate.run(exp, split="test")
        exp.mark_complete("evaluate", **eval_res)

        res = export.run(exp, settle_samples=100)
        raw_text = Path(res["artifact"]).read_text(encoding="utf-8")
        exported = _strict_loads(raw_text)

        assert type(exported["samplerate"]) is int and exported["samplerate"] == 44100
        assert type(exported["metadata"]["samplerate"]) is int and exported["metadata"]["samplerate"] == 44100
        assert exported["in_shape"] == [None, None, 1]
        assert exported["layers"][0]["type"] == "gru"
        assert len(exported["layers"][0]["weights"]) == 4  # [W, U, b, h0] settled state
        assert exported["layers"][1]["type"] == "dense"
        assert exported["in_gain"] == pytest.approx(-1.5)
        assert exported["out_gain"] == pytest.approx(2.0)

        meta = exported["metadata"]
        assert meta["name"] == "Boutique Crunch"
        assert meta["author"] == "AIDA Tester"
        assert meta["gear_make"] == "Custom 50W"
        assert meta["license"] == "CC BY-NC 4.0"
        assert meta["param_names"] == []
        assert meta["input_level_dbu"] == pytest.approx(12.0)
        assert meta["output_level_dbu"] == pytest.approx(12.5)
        assert isinstance(meta["esr"], float) and math.isfinite(meta["esr"])
        assert isinstance(meta["snr_db"], float) and math.isfinite(meta["snr_db"])

    def test_lstm_16x1_v1_2_export(self, tmp_path: Path):
        exp = _make_real_experiment(
            tmp_path,
            {"model": "SimpleRNN", "unit_type": "LSTM", "hidden_size": 16, "num_layers": 1},
            samplerate=48000,
            metadata={"name": "Clean Twin", "license": "CC BY 4.0"},
        )
        train.run(exp)
        eval_res = evaluate.run(exp, split="test")
        exp.mark_complete("evaluate", **eval_res)

        res = export.run(exp, settle_samples=64)
        exported = _strict_loads(Path(res["artifact"]).read_text(encoding="utf-8"))

        assert exported["samplerate"] == 48000
        assert exported["metadata"]["samplerate"] == 48000
        assert exported["metadata"]["license"] == "CC BY 4.0"
        assert exported["layers"][0]["type"] == "lstm"
        assert len(exported["layers"][0]["weights"]) == 5  # [W, U, b, h0, c0]

    def test_stacked_lstm_12x2_with_settled_states(self, tmp_path: Path):
        exp = _make_real_experiment(
            tmp_path,
            {"model": "SimpleRNN", "unit_type": "LSTM", "hidden_size": 12, "num_layers": 2},
            samplerate=48000,
            metadata={"license": ""},  # empty string must fall back to CC BY-NC 4.0
        )
        train.run(exp)
        eval_res = evaluate.run(exp, split="test")
        exp.mark_complete("evaluate", **eval_res)

        res = export.run(exp, settle_samples=200)
        exported = _strict_loads(Path(res["artifact"]).read_text(encoding="utf-8"))

        assert exported["in_shape"] == [None, None, 1]
        assert len(exported["layers"]) == 3
        assert exported["layers"][0]["type"] == "lstm"
        assert exported["layers"][1]["type"] == "lstm"
        assert exported["layers"][2]["type"] == "dense"
        # Settled [h0, c0] appended to BOTH recurrent layers
        assert len(exported["layers"][0]["weights"]) == 5
        assert len(exported["layers"][1]["weights"]) == 5
        assert exported["metadata"]["license"] == "CC BY-NC 4.0"

    def test_wavenet_a2_nano_real_architecture_export(self, tmp_path: Path):
        preset = json.loads((REPO_ROOT / "configs" / "snapshot_wavenet_a2_nano.json").read_text())
        mc = preset["model_config"]
        exp = _make_real_experiment(
            tmp_path,
            mc,
            samplerate=48000,
            metadata={"name": "A2 Nano Test", "input_level_dbu": 14.0},
            n_train=900,
            n_val=500,
            n_test=500,
            segment_length=400,
            warmup_length=20,
            context_windows=False,
        )
        train.run(exp)
        eval_res = evaluate.run(exp, split="test")
        exp.mark_complete("evaluate", **eval_res)

        res = export.run(exp)
        exported = _strict_loads(Path(res["artifact"]).read_text(encoding="utf-8"))

        assert exported["architecture"] == "wavenet"
        assert exported["in_shape"] == [None, None, 1]
        assert exported["samplerate"] == 48000
        assert exported["metadata"]["samplerate"] == 48000
        assert exported["metadata"]["license"] == "CC BY-NC 4.0"
        assert exported["metadata"]["input_level_dbu"] == pytest.approx(14.0)
        assert isinstance(exported["weights"], list) and len(exported["weights"]) > 100
        assert exported["weights"][-1] == pytest.approx(exported["head_scale"])
        assert math.isfinite(exported["metadata"]["esr"])
        assert math.isfinite(exported["metadata"]["snr_db"])

    def test_1_knob_parametric_export(self, tmp_path: Path):
        exp = _make_real_experiment(
            tmp_path,
            {"model": "SimpleRNN", "unit_type": "LSTM", "hidden_size": 12, "num_layers": 1},
            samplerate=48000,
            param_names=["Gain"],
        )
        train.run(exp)
        eval_res = evaluate.run(exp, split="test")
        exp.mark_complete("evaluate", **eval_res)

        res = export.run(exp, settle_samples=64)
        exported = _strict_loads(Path(res["artifact"]).read_text(encoding="utf-8"))

        assert exported["in_shape"] == [None, None, 2]
        assert exported["metadata"]["param_names"] == ["Gain"]
        # First LSTM layer W matrix has shape [input_size=2, 4*H=48]
        assert len(exported["layers"][0]["weights"][0]) == 2

    def test_2_knob_parametric_preserves_non_alphabetical_param_names(self, tmp_path: Path):
        exp = _make_real_experiment(
            tmp_path,
            {"model": "SimpleRNN", "unit_type": "LSTM", "hidden_size": 12, "num_layers": 2},
            samplerate=48000,
            param_names=["Tone", "Gain"],  # Intentionally non-alphabetical!
        )
        train.run(exp)
        eval_res = evaluate.run(exp, split="test")
        exp.mark_complete("evaluate", **eval_res)

        res = export.run(exp, settle_samples=64)
        exported = _strict_loads(Path(res["artifact"]).read_text(encoding="utf-8"))

        assert exported["in_shape"] == [None, None, 3]
        assert exported["metadata"]["param_names"] == ["Tone", "Gain"]
        assert len(exported["layers"][0]["weights"][0]) == 3

    def test_non_finite_metrics_and_invalid_calibration_omitted_strict_json(self, tmp_path: Path):
        exp = _make_real_experiment(
            tmp_path,
            {"model": "SimpleRNN", "unit_type": "GRU", "hidden_size": 12, "num_layers": 1},
            samplerate=48000,
            metadata={
                "license": None,
                "input_level_dbu": float("nan"),
                "output_level_dbu": True,  # bool must be rejected
                "in_gain": float("inf"),
                "out_gain": None,
            },
        )
        train.run(exp)
        # Simulate evaluate producing non-finite metrics (e.g. silent target -> esr=inf, snr_db=-inf)
        exp.mark_complete("evaluate", esr=float("inf"), snr_db=float("-inf"))

        res = export.run(exp, settle_samples=32)
        exported = _strict_loads(Path(res["artifact"]).read_text(encoding="utf-8"))

        meta = exported["metadata"]
        assert meta["license"] == "CC BY-NC 4.0"
        assert "esr" not in meta
        assert "snr_db" not in meta
        assert "input_level_dbu" not in meta
        assert "output_level_dbu" not in meta
        assert "in_gain" not in exported
        assert "out_gain" not in exported
