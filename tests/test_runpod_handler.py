#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for the RunPod Serverless training handler (handler.py) and v1 contract schema.

Copyright (c) 2026 spunktsch / Aida DSP contributors
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock, patch

import jsonschema
import pytest

import handler as rp_handler

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "runpod-job-v1.json"


def _load_schema() -> Dict[str, Any]:
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _validate_contract(schema: Dict[str, Any], def_name: str, instance: Dict[str, Any]) -> None:
    sub = {
        "$schema": schema["$schema"],
        "$defs": schema["$defs"],
        "$ref": f"#/$defs/{def_name}",
    }
    jsonschema.Draft202012Validator(sub).validate(instance)
    jsonschema.Draft202012Validator(schema).validate(instance)


class TestPresetResolution:
    def test_default_config_preset_exists(self):
        path = rp_handler.resolve_config_preset(None)
        assert path.name == "snapshot_lstm16_1.json"
        assert path.is_file()

    def test_rejects_config_path_traversal(self):
        for bad in ("../README", "sub/config", "..\\secret", "nonexistent_preset"):
            with pytest.raises(rp_handler.UserInputError):
                rp_handler.resolve_config_preset(bad)

    def test_csv_presets_resolve(self):
        for key in ("aidax", "nam_v1", "nam_v2", "nam_v3"):
            path = rp_handler.resolve_csv_preset(key)
            assert path.is_file()

    def test_rejects_unknown_csv_preset(self):
        with pytest.raises(rp_handler.UserInputError):
            rp_handler.resolve_csv_preset("invalid_format")


class TestInputPresetResolution:
    def test_resolves_cached_preset_with_sha256_manifest(self, tmp_path: Path):
        exc_dir = tmp_path / "excitations"
        exc_dir.mkdir()
        wav = exc_dir / "nam_v3_0_0.wav"
        payload = b"RIFFnam_v3_data"
        wav.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        (exc_dir / "sha256sums.json").write_text(json.dumps({"nam_v3": digest}))

        with patch.object(rp_handler, "EXCITATION_DIR", exc_dir):
            resolved, csv_preset = rp_handler.resolve_input_preset("nam_v3", tmp_path / "work")

        assert resolved == wav.resolve()
        assert csv_preset == "nam_v3"

    def test_cached_preset_sha256_mismatch_raises_infra_error(self, tmp_path: Path):
        exc_dir = tmp_path / "excitations"
        exc_dir.mkdir()
        (exc_dir / "aidax_reference.wav").write_bytes(b"corrupt")
        (exc_dir / "sha256sums.json").write_text(json.dumps({"aidax": "0" * 64}))

        with patch.object(rp_handler, "EXCITATION_DIR", exc_dir):
            with pytest.raises(rp_handler.InfraError, match="SHA-256 mismatch"):
                rp_handler.resolve_input_preset("aidax", tmp_path / "work")

    def test_mirror_url_download_and_sha256_verification(self, tmp_path: Path, monkeypatch):
        exc_dir = tmp_path / "empty_excitations"
        exc_dir.mkdir()
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        payload = b"RIFFmirror_nam_v2"
        good_digest = hashlib.sha256(payload).hexdigest()

        monkeypatch.setenv(
            "AIDAX_EXCITATION_URLS_JSON",
            json.dumps({"nam_v2": "https://mirror.example.com/nam_v2_0_0.wav"}),
        )
        monkeypatch.setenv("AIDAX_EXCITATION_SHA256_NAM_V2", good_digest)

        def fake_dl(url: str, dest: Path, timeout: int = 300) -> int:
            assert url == "https://mirror.example.com/nam_v2_0_0.wav"
            dest.write_bytes(payload)
            return len(payload)

        with (
            patch.object(rp_handler, "EXCITATION_DIR", exc_dir),
            patch.object(rp_handler, "_download_file", side_effect=fake_dl),
        ):
            resolved, csv_preset = rp_handler.resolve_input_preset("nam_v2", work_dir)
        assert resolved.is_file()
        assert csv_preset == "nam_v2"

        # Now corrupt digest -> InfraError and temp file cleaned up.
        monkeypatch.setenv("AIDAX_EXCITATION_SHA256_NAM_V2", "f" * 64)
        work_dir_2 = tmp_path / "work2"
        work_dir_2.mkdir()
        with (
            patch.object(rp_handler, "EXCITATION_DIR", exc_dir),
            patch.object(rp_handler, "_download_file", side_effect=fake_dl),
        ):
            with pytest.raises(rp_handler.InfraError, match="SHA-256 mismatch"):
                rp_handler.resolve_input_preset("nam_v2", work_dir_2)
        assert not (work_dir_2 / "preset_nam_v2.wav").exists()

    def test_missing_cache_and_mirror_raises_infra_error(self, tmp_path: Path, monkeypatch):
        exc_dir = tmp_path / "missing_exc"
        exc_dir.mkdir()
        monkeypatch.delenv("AIDAX_EXCITATION_URLS_JSON", raising=False)
        monkeypatch.delenv("AIDAX_EXCITATION_URL_NAM_V3", raising=False)

        with patch.object(rp_handler, "EXCITATION_DIR", exc_dir):
            with pytest.raises(rp_handler.InfraError, match="no mirror URL"):
                rp_handler.resolve_input_preset("nam_v3", tmp_path)

    def test_unknown_input_preset_raises_user_error(self, tmp_path: Path):
        with pytest.raises(rp_handler.UserInputError, match="Unknown input_preset"):
            rp_handler.resolve_input_preset("nam_v99", tmp_path)


class TestBuildConfig:
    def test_applies_overrides_and_preserves_default_license(self, tmp_path: Path):
        in_wav = tmp_path / "input.wav"
        tg_wav = tmp_path / "target.wav"
        csv_file = tmp_path / "regions.csv"

        cfg = rp_handler.build_config(
            {
                "config_preset": "snapshot_lstm16_1",
                "model_config": {"hidden_size": 12},
                "training": {"epochs": 10},
                "metadata": {"name": "test-amp"},
            },
            in_wav,
            tg_wav,
            csv_file,
        )

        assert cfg["version"] == 1
        assert cfg["model_config"]["hidden_size"] == 12
        assert cfg["training"]["epochs"] == 10
        assert cfg["metadata"]["name"] == "test-amp"
        assert cfg["metadata"]["license"] == "CC BY-NC 4.0"
        assert cfg["params"]["datasets"] == [{"input": str(in_wav), "target": str(tg_wav)}]
        assert cfg["params"]["csv"] == str(csv_file)

    def test_inline_config_allows_license_override(self, tmp_path: Path):
        cfg = rp_handler.build_config(
            {
                "config": {
                    "model_config": {"model": "SimpleRNN"},
                    "metadata": {"license": "CC BY 4.0"},
                }
            },
            tmp_path / "in.wav",
            tmp_path / "out.wav",
            tmp_path / "r.csv",
        )
        assert cfg["version"] == 1
        assert cfg["metadata"]["license"] == "CC BY 4.0"

    def test_empty_license_falls_back_to_cc_by_nc(self, tmp_path: Path):
        cfg = rp_handler.build_config(
            {
                "config": {
                    "model_config": {"model": "SimpleRNN"},
                    "metadata": {"license": ""},
                }
            },
            tmp_path / "in.wav",
            tmp_path / "out.wav",
            tmp_path / "r.csv",
        )
        assert cfg["metadata"]["license"] == "CC BY-NC 4.0"

    def test_rejects_non_dict_overrides(self, tmp_path: Path):
        with pytest.raises(rp_handler.UserInputError):
            rp_handler.build_config(
                {"training": "not-a-dict"},
                tmp_path / "in.wav",
                tmp_path / "out.wav",
                tmp_path / "r.csv",
            )

    def test_parametric_preserves_non_alphabetical_param_names_and_syncs_wavenet_input_size(
        self, tmp_path: Path
    ):
        datasets = [
            {
                "input": str(tmp_path / "in0.wav"),
                "target": str(tmp_path / "tg0.wav"),
                "params": {"Tone": 0.2, "Gain": 0.8},
            },
            {
                "input": str(tmp_path / "in1.wav"),
                "target": str(tmp_path / "tg1.wav"),
                "params": {"Tone": 0.9, "Gain": 0.4},
            },
        ]
        cfg = rp_handler.build_config(
            {"config_preset": "snapshot_wavenet_a2_nano"},
            csv_path=tmp_path / "r.csv",
            resolved_datasets=datasets,
            param_names=["Tone", "Gain"],
        )
        assert cfg["version"] == 1
        assert cfg["params"]["n"] == 2
        assert cfg["params"]["param_names"] == ["Tone", "Gain"]
        assert cfg["model_config"]["layers"][0]["input_size"] == 3

    def test_explicit_wavenet_input_size_mismatch_rejected(self, tmp_path: Path):
        datasets = [
            {
                "input": str(tmp_path / "in0.wav"),
                "target": str(tmp_path / "tg0.wav"),
                "params": {"Gain": 0.5},
            }
        ]
        with pytest.raises(rp_handler.UserInputError, match="input_size"):
            rp_handler.build_config(
                {
                    "config_preset": "snapshot_wavenet_a2_nano",
                    "model_config": {"layers": [{"input_size": 1, "channels": 3}]},
                },
                csv_path=tmp_path / "r.csv",
                resolved_datasets=datasets,
                param_names=["Gain"],
            )


class TestStreamingProgress:
    def test_streams_epoch_progress_throttled_and_valid_against_schema(self):
        schema = _load_schema()
        emitted: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

        fake_runpod = types.ModuleType("runpod")
        fake_serverless = types.SimpleNamespace(
            progress_update=lambda job, payload: emitted.append((job, payload))
        )
        fake_runpod.serverless = fake_serverless

        fake_stdout = io.StringIO(
            "Loading dataset...\n"
            "epoch    1/5  train 0.500000  val 0.400000  lr 5.00e-03  *\n"
            "epoch    2/5  train 0.300000  val 0.250000  lr 5.00e-03  *\n"
            "epoch    3/5  train 0.200000  val inf  lr 5.00e-03\n"
            "epoch    4/5  train 0.150000  val 0.120000  lr 2.50e-03  *\n"
            "epoch    5/5  train 0.100000  val nan  lr 2.50e-03\n"
        )

        mock_proc = MagicMock()
        mock_proc.stdout = fake_stdout
        mock_proc.returncode = 0
        mock_proc.wait.return_value = 0

        # Simulated monotonic clock:
        # phase start = 100.0; train_start = 100.0;
        # epoch 1 = 100.5 (suppressed < 2.0s)
        # epoch 2 = 102.2 (emitted >= 2.0s)
        # epoch 3 = 103.0 (suppressed < 2.0s, val=inf)
        # epoch 4 = 104.5 (emitted >= 2.0s, val=0.12 -> new best_esr)
        # epoch 5 = 104.6 (emitted immediately as final epoch, val=nan -> null)
        clock = iter([100.0, 100.0, 100.5, 102.2, 103.0, 104.5, 104.6])

        with (
            patch.dict(sys.modules, {"runpod": fake_runpod}),
            patch.object(rp_handler.subprocess, "Popen", return_value=mock_proc) as popen_mock,
            patch.object(rp_handler.time, "monotonic", side_effect=lambda: next(clock)),
        ):
            out = rp_handler._run_phase(
                ["train", "--experiment", "/tmp/exp"],
                job={"id": "job-stream"},
                phase_index=3,
                phase_total=5,
                job_start=90.0,
                validation_metric="esr",
                min_interval_sec=2.0,
            )

        assert "epoch    5/5" in out
        # Uses sys.executable and line-buffered text mode
        popen_cmd = popen_mock.call_args[0][0]
        assert popen_cmd[0] == sys.executable
        assert popen_mock.call_args[1]["bufsize"] == 1

        # Expect 4 emissions: phase start, epoch 2, epoch 4, epoch 5 (final)
        assert len(emitted) == 4
        payloads = [p for _, p in emitted]

        for p in payloads:
            json.dumps(p, allow_nan=False)
            _validate_contract(schema, "progress", p)
            assert p["schema_version"] == 1
            assert p["phase"] == "train"
            assert p["phase_index"] == 3
            assert p["phase_total"] == 5

        assert payloads[0]["epoch"] is None
        assert payloads[0]["elapsed_sec"] == pytest.approx(10.0)

        assert payloads[1]["epoch"] == 2
        assert payloads[1]["total_epochs"] == 5
        assert payloads[1]["val_metric"] == pytest.approx(0.25)
        assert payloads[1]["val_esr"] == pytest.approx(0.25)
        assert payloads[1]["best_esr"] == pytest.approx(0.25)
        assert payloads[1]["eta_sec"] > 0.0

        assert payloads[2]["epoch"] == 4
        assert payloads[2]["val_esr"] == pytest.approx(0.12)
        assert payloads[2]["best_esr"] == pytest.approx(0.12)

        assert payloads[3]["epoch"] == 5
        assert payloads[3]["val_metric"] is None
        assert payloads[3]["val_esr"] is None
        assert payloads[3]["best_esr"] == pytest.approx(0.12)
        assert payloads[3]["eta_sec"] == pytest.approx(0.0)

    def test_loss_validation_metric_leaves_val_esr_null(self):
        emitted: List[Dict[str, Any]] = []
        fake_runpod = types.ModuleType("runpod")
        fake_runpod.serverless = types.SimpleNamespace(
            progress_update=lambda _job, payload: emitted.append(payload)
        )
        mock_proc = MagicMock()
        mock_proc.stdout = io.StringIO("epoch    1/1  train 0.250000  val 0.200000  lr 5.00e-03  *\n")
        mock_proc.returncode = 0
        mock_proc.wait.return_value = 0

        with (
            patch.dict(sys.modules, {"runpod": fake_runpod}),
            patch.object(rp_handler.subprocess, "Popen", return_value=mock_proc),
        ):
            rp_handler._run_phase(
                ["train", "--experiment", "/tmp/exp"],
                job={"id": "job-loss"},
                validation_metric="loss",
                min_interval_sec=0.0,
            )

        epoch_payload = emitted[-1]
        assert epoch_payload["val_metric"] == pytest.approx(0.2)
        assert epoch_payload["val_esr"] is None
        assert epoch_payload["best_esr"] is None

    def test_graceful_noop_when_runpod_absent(self):
        mock_proc = MagicMock()
        mock_proc.stdout = io.StringIO("epoch    1/1  train 0.1  val 0.1  lr 1e-3\n")
        mock_proc.returncode = 0
        mock_proc.wait.return_value = 0

        with (
            patch.dict(sys.modules, {"runpod": None}),
            patch.object(rp_handler.subprocess, "Popen", return_value=mock_proc),
        ):
            out = rp_handler._run_phase(["train", "--experiment", "/tmp/exp"], job={"id": "j"})
        assert "epoch" in out


class TestHandlerExecution:
    def test_missing_required_urls_returns_user_error(self):
        schema = _load_schema()
        resp = rp_handler.handler({"id": "rp-1", "input": {"input_url": "https://x.test/a.wav"}})
        assert resp["status"] == "failed"
        assert resp["error_type"] == "user_error"
        assert resp["job_id"] == "rp-1"
        _validate_contract(schema, "error", resp)

    def test_rejects_non_http_url(self):
        resp = rp_handler.handler(
            {
                "input": {
                    "job_id": "job-bad-url",
                    "input_url": "file:///etc/passwd",
                    "target_url": "https://x.test/target.wav",
                }
            }
        )
        assert resp["status"] == "failed"
        assert resp["error_type"] == "user_error"
        assert resp["job_id"] == "job-bad-url"

    def test_inline_model_return_flow(self):
        schema = _load_schema()
        executed_phases: List[str] = []
        fake_model = {
            "in_shape": [None, None, 1],
            "samplerate": 48000,
            "metadata": {"license": "CC BY-NC 4.0"},
        }
        fake_metrics = {"esr": 0.0042, "snr_db": 23.77}

        def fake_download(url: str, dest: Path, timeout: int = 300) -> int:
            dest.write_bytes(b"RIFFfake")
            return 8

        def fake_run_phase(args: List[str]) -> str:
            executed_phases.append(args[0])
            exp_dir = Path(args[args.index("--experiment") + 1])
            if args[0] == "export":
                (exp_dir / "artifacts").mkdir(parents=True, exist_ok=True)
                (exp_dir / "artifacts" / "model.aidax").write_text(json.dumps(fake_model))
                (exp_dir / "state.json").write_text(json.dumps({"phases": {"evaluate": fake_metrics}}))
            return "ok"

        with (
            patch.object(rp_handler, "_download_file", side_effect=fake_download),
            patch.object(rp_handler, "_run_phase", side_effect=fake_run_phase),
        ):
            resp = rp_handler.handler(
                {
                    "input": {
                        "job_id": "job-123",
                        "input_url": "https://example.com/input.wav",
                        "target_url": "https://example.com/target.wav",
                        "training": {"epochs": 10},
                    }
                }
            )

        assert resp["status"] == "completed"
        assert resp["job_id"] == "job-123"
        assert resp["uploaded"] is False
        assert resp["metrics_uploaded"] is False
        assert resp["model_aidax"] == fake_model
        assert resp["metrics"] == fake_metrics
        assert executed_phases == ["prepare", "validate", "train", "evaluate", "export"]
        assert set(resp["timings_sec"]) == {"download", "prepare", "validate", "train", "evaluate", "export"}
        _validate_contract(schema, "completion", resp)

    def test_presigned_upload_flow(self):
        schema = _load_schema()
        uploads: List[tuple[str, bytes, str]] = []
        fake_model = {"in_shape": [None, None, 1], "samplerate": 48000}

        def fake_download(url: str, dest: Path, timeout: int = 300) -> int:
            dest.write_bytes(b"RIFFfake")
            return 8

        def fake_upload(url: str, payload: bytes, content_type: str = "application/json", timeout: int = 120) -> None:
            uploads.append((url, payload, content_type))

        def fake_run_phase(args: List[str]) -> str:
            exp_dir = Path(args[args.index("--experiment") + 1])
            if args[0] == "export":
                (exp_dir / "artifacts").mkdir(parents=True, exist_ok=True)
                (exp_dir / "artifacts" / "model.aidax").write_text(json.dumps(fake_model))
                (exp_dir / "state.json").write_text(json.dumps({"phases": {"evaluate": {"esr": 0.01}}}))
            return "ok"

        with (
            patch.object(rp_handler, "_download_file", side_effect=fake_download),
            patch.object(rp_handler, "_upload_bytes", side_effect=fake_upload),
            patch.object(rp_handler, "_run_phase", side_effect=fake_run_phase),
        ):
            resp = rp_handler.handler(
                {
                    "input": {
                        "job_id": "job-456",
                        "input_url": "https://example.com/input.wav",
                        "target_url": "https://example.com/target.wav",
                        "upload_url": "https://storage.example.com/model.aidax?sig=abc",
                        "metrics_upload_url": "https://storage.example.com/metrics.json?sig=def",
                    }
                }
            )

        assert resp["status"] == "completed"
        assert resp["uploaded"] is True
        assert resp["metrics_uploaded"] is True
        assert "model_aidax" not in resp
        assert len(uploads) == 2
        assert uploads[0][0].startswith("https://storage.example.com/model.aidax")
        assert json.loads(uploads[0][1].decode("utf-8")) == fake_model
        assert uploads[1][0].startswith("https://storage.example.com/metrics.json")
        assert json.loads(uploads[1][1].decode("utf-8"))["metrics"] == {"esr": 0.01}
        _validate_contract(schema, "completion", resp)

    def test_metrics_upload_without_model_upload_returns_inline_model_and_sanitizes_nan(self):
        """Regression test for F11: metrics_upload_url without upload_url must still return model_aidax inline,
        and non-finite floats (NaN/Infinity from evaluate.py) must become null in RFC-8259 JSON."""
        schema = _load_schema()
        uploads: List[tuple[str, bytes, str]] = []
        fake_model = {"in_shape": [None, None, 1], "samplerate": 48000, "metadata": {"license": "CC BY-NC 4.0"}}
        dirty_metrics = {
            "esr": 0.005,
            "snr_db": float("inf"),
            "esr_pre_emphasised": float("nan"),
            "dc": float("-inf"),
            "chunks": [{"name": "solo", "esr": float("nan"), "snr_db": float("inf")}],
        }

        def fake_download(url: str, dest: Path, timeout: int = 300) -> int:
            dest.write_bytes(b"RIFFfake")
            return 8

        def fake_upload(url: str, payload: bytes, content_type: str = "application/json", timeout: int = 120) -> None:
            uploads.append((url, payload, content_type))

        def fake_run_phase(args: List[str], **_kw) -> str:
            exp_dir = Path(args[args.index("--experiment") + 1])
            if args[0] == "export":
                (exp_dir / "artifacts").mkdir(parents=True, exist_ok=True)
                (exp_dir / "artifacts" / "model.aidax").write_text(json.dumps(fake_model))
                # Write Python's default non-RFC-8259 NaN/Infinity just like core/evaluate.py does!
                (exp_dir / "state.json").write_text(json.dumps({"phases": {"evaluate": dirty_metrics}}))
            return "ok"

        with (
            patch.object(rp_handler, "_download_file", side_effect=fake_download),
            patch.object(rp_handler, "_upload_bytes", side_effect=fake_upload),
            patch.object(rp_handler, "_run_phase", side_effect=fake_run_phase),
        ):
            resp = rp_handler.handler(
                {
                    "input": {
                        "job_id": "job-metrics-only",
                        "input_url": "https://example.com/input.wav",
                        "target_url": "https://example.com/target.wav",
                        "metrics_upload_url": "https://storage.example.com/metrics.json?sig=def",
                    }
                }
            )

        assert resp["status"] == "completed"
        assert resp["uploaded"] is False
        assert resp["metrics_uploaded"] is True
        assert resp["model_aidax"] == fake_model
        assert "upload" in resp["timings_sec"]

        # Must serialize cleanly as strict RFC-8259 JSON (no NaN/Infinity).
        json.dumps(resp, allow_nan=False)
        assert resp["metrics"]["esr"] == pytest.approx(0.005)
        assert resp["metrics"]["snr_db"] is None
        assert resp["metrics"]["esr_pre_emphasised"] is None
        assert resp["metrics"]["dc"] is None
        assert resp["metrics"]["chunks"][0]["esr"] is None
        assert resp["metrics"]["chunks"][0]["snr_db"] is None
        _validate_contract(schema, "completion", resp)

        assert len(uploads) == 1
        uploaded_metrics_doc = json.loads(
            uploads[0][1].decode("utf-8"),
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-RFC-8259 constant: {c}")),
        )
        assert uploaded_metrics_doc["metrics"]["esr_pre_emphasised"] is None

    def test_v1_1_parametric_datasets_with_input_preset_and_auto_csv_alignment(self, tmp_path: Path):
        exc_dir = tmp_path / "excitations"
        exc_dir.mkdir()
        nam_v3_wav = exc_dir / "nam_v3_0_0.wav"
        nam_v3_bytes = b"RIFFnam_v3_excitation"
        nam_v3_wav.write_bytes(nam_v3_bytes)
        (exc_dir / "sha256sums.json").write_text(
            json.dumps({"nam_v3": hashlib.sha256(nam_v3_bytes).hexdigest()})
        )

        captured_cfg: Dict[str, Any] = {}
        download_urls: List[str] = []

        def fake_download(url: str, dest: Path, timeout: int = 300) -> int:
            download_urls.append(url)
            dest.write_bytes(b"RIFFtarget")
            return 10

        def fake_run_phase(args: List[str], **_kw) -> str:
            if args[0] == "prepare":
                cfg_path = Path(args[args.index("--config") + 1])
                captured_cfg.update(json.loads(cfg_path.read_text()))
            if args[0] == "export":
                exp_dir = Path(args[args.index("--experiment") + 1])
                (exp_dir / "artifacts").mkdir(parents=True, exist_ok=True)
                (exp_dir / "artifacts" / "model.aidax").write_text(
                    json.dumps({"in_shape": [None, None, 3], "samplerate": 48000})
                )
            return "ok"

        with (
            patch.object(rp_handler, "EXCITATION_DIR", exc_dir),
            patch.object(rp_handler, "_download_file", side_effect=fake_download),
            patch.object(rp_handler, "_run_phase", side_effect=fake_run_phase),
        ):
            resp = rp_handler.handler(
                {
                    "input": {
                        "schema_version": 1,
                        "job_id": "job-param-nam3",
                        "config_preset": "snapshot_wavenet_a2_nano",
                        "input_preset": "nam_v3",
                        "param_names": ["Tone", "Gain"],
                        "datasets": [
                            {
                                "target_url": "https://example.com/t0.wav",
                                "params": {"Tone": 0.0, "Gain": 0.25},
                            },
                            {
                                "target_url": "https://example.com/t1.wav",
                                "params": {"Tone": 1.0, "Gain": 0.75},
                            },
                        ],
                    }
                }
            )

        assert resp["status"] == "completed"
        # Only target WAVs downloaded (excitation came from container cache)
        assert download_urls == ["https://example.com/t0.wav", "https://example.com/t1.wav"]
        assert captured_cfg["version"] == 1
        assert captured_cfg["params"]["n"] == 2
        assert captured_cfg["params"]["param_names"] == ["Tone", "Gain"]
        assert Path(captured_cfg["params"]["csv"]).name == "nam_v3_0_0.csv"
        assert captured_cfg["model_config"]["layers"][0]["input_size"] == 3
        assert len(captured_cfg["params"]["datasets"]) == 2
        assert captured_cfg["params"]["datasets"][0]["input"] == str(nam_v3_wav.resolve())

    @pytest.mark.parametrize(
        "bad_input",
        [
            # > 2 param_names
            {
                "input_preset": "aidax",
                "param_names": ["A", "B", "C"],
                "datasets": [{"target_url": "https://x.test/t.wav", "params": {"A": 0.1, "B": 0.2, "C": 0.3}}],
            },
            # bool param value
            {
                "input_preset": "aidax",
                "param_names": ["Gain"],
                "datasets": [{"target_url": "https://x.test/t.wav", "params": {"Gain": True}}],
            },
            # NaN param value
            {
                "input_preset": "aidax",
                "param_names": ["Gain"],
                "datasets": [{"target_url": "https://x.test/t.wav", "params": {"Gain": float("nan")}}],
            },
            # out-of-range param value
            {
                "input_preset": "aidax",
                "param_names": ["Gain"],
                "datasets": [{"target_url": "https://x.test/t.wav", "params": {"Gain": 1.5}}],
            },
            # negative param value
            {
                "input_preset": "aidax",
                "param_names": ["Gain"],
                "datasets": [{"target_url": "https://x.test/t.wav", "params": {"Gain": -0.1}}],
            },
            # mismatched param keys
            {
                "input_preset": "aidax",
                "param_names": ["Tone", "Gain"],
                "datasets": [{"target_url": "https://x.test/t.wav", "params": {"Gain": 0.5}}],
            },
            # mixing datasets and top-level target_url
            {
                "input_preset": "aidax",
                "target_url": "https://x.test/t.wav",
                "datasets": [{"target_url": "https://x.test/t2.wav"}],
            },
            # both input_url and input_preset
            {
                "input_url": "https://x.test/in.wav",
                "input_preset": "aidax",
                "target_url": "https://x.test/t.wav",
            },
            # unknown input_preset
            {
                "input_preset": "bogus",
                "target_url": "https://x.test/t.wav",
            },
            # duplicate param_names
            {
                "input_preset": "aidax",
                "param_names": ["Gain", "Gain"],
                "datasets": [{"target_url": "https://x.test/t.wav", "params": {"Gain": 0.5}}],
            },
        ],
    )
    def test_v1_1_invalid_requests_return_user_error(self, bad_input: Dict[str, Any]):
        resp = rp_handler.handler({"id": "bad-1", "input": bad_input})
        assert resp["status"] == "failed"
        assert resp["error_type"] == "user_error"

    def test_prepare_failure_classified_as_user_error(self):
        with (
            patch.object(rp_handler, "_download_file", return_value=8),
            patch.object(rp_handler, "_run_phase", side_effect=rp_handler.UserInputError("bad wav")),
        ):
            resp = rp_handler.handler(
                {
                    "input": {
                        "input_url": "https://example.com/input.wav",
                        "target_url": "https://example.com/target.wav",
                    }
                }
            )

        assert resp["status"] == "failed"
        assert resp["error_type"] == "user_error"
        assert "bad wav" in resp["error"]


class TestRunPodJobSchemaV1:
    def test_schema_valid_metaschema(self):
        schema = _load_schema()
        jsonschema.Draft202012Validator.check_schema(schema)

    @pytest.mark.parametrize(
        "def_name,payload",
        [
            # v1.0 snapshot with input_url
            (
                "request",
                {
                    "input_url": "https://s3.example.com/in.wav",
                    "target_url": "https://s3.example.com/tg.wav",
                },
            ),
            # v1.0 snapshot with input_preset and Rust serde null optional fields
            (
                "request",
                {
                    "schema_version": 1,
                    "input_url": None,
                    "input_preset": "nam_v3",
                    "target_url": "https://s3.example.com/tg.wav",
                    "datasets": None,
                    "param_names": None,
                    "upload_url": None,
                },
            ),
            # v1.1 parametric 2-knob with inherited input_preset
            (
                "request",
                {
                    "schema_version": 1,
                    "job_id": "job-p2",
                    "input_preset": "aidax",
                    "param_names": ["Tone", "Gain"],
                    "datasets": [
                        {"target_url": "https://s3.example.com/t1.wav", "params": {"Tone": 0.0, "Gain": 1.0}},
                        {"target_url": "https://s3.example.com/t2.wav", "params": {"Tone": 1.0, "Gain": 0.5}},
                    ],
                },
            ),
            # v1.1 envelope
            (
                "runpod_envelope",
                {
                    "input": {
                        "input_preset": "nam_v1",
                        "target_url": "https://s3.example.com/t.wav",
                    },
                    "webhook": None,
                },
            ),
            # Progress non-train phase
            (
                "progress",
                {
                    "schema_version": 1,
                    "phase": "prepare",
                    "phase_index": 1,
                    "phase_total": 5,
                    "epoch": None,
                    "total_epochs": None,
                    "train_loss": None,
                    "val_metric": None,
                    "val_esr": None,
                    "best_esr": None,
                    "elapsed_sec": 0.5,
                    "eta_sec": None,
                },
            ),
            # Completion inline
            (
                "completion",
                {
                    "status": "completed",
                    "job_id": "j1",
                    "size_bytes": 1024,
                    "uploaded": False,
                    "metrics_uploaded": True,
                    "metrics": {"esr": 0.005, "snr_db": 23.0, "esr_pre_emphasised": None},
                    "timings_sec": {"prepare": 1.2, "train": 50.0},
                    "model_aidax": {"in_shape": [None, None, 1], "samplerate": 48000},
                },
            ),
            # Completion uploaded
            (
                "completion",
                {
                    "status": "completed",
                    "job_id": "j2",
                    "size_bytes": 2048,
                    "uploaded": True,
                    "metrics_uploaded": True,
                    "metrics": {"esr": 0.004},
                    "timings_sec": {"upload": 0.4},
                },
            ),
            # Error user_error / infra_error
            (
                "error",
                {
                    "status": "failed",
                    "job_id": "j3",
                    "error_type": "infra_error",
                    "error": "CUDA OOM",
                },
            ),
        ],
    )
    def test_schema_accepts_valid_payloads(self, def_name: str, payload: Dict[str, Any]):
        _validate_contract(_load_schema(), def_name, payload)

    @pytest.mark.parametrize(
        "def_name,payload",
        [
            # Both input_url and input_preset non-null
            (
                "request",
                {
                    "input_url": "https://s3.example.com/in.wav",
                    "input_preset": "aidax",
                    "target_url": "https://s3.example.com/tg.wav",
                },
            ),
            # param_names length 3
            (
                "request",
                {
                    "input_preset": "aidax",
                    "param_names": ["A", "B", "C"],
                    "datasets": [{"target_url": "https://s3.example.com/t.wav"}],
                },
            ),
            # param value > 1.0
            (
                "request",
                {
                    "input_preset": "aidax",
                    "param_names": ["Gain"],
                    "datasets": [{"target_url": "https://s3.example.com/t.wav", "params": {"Gain": 1.2}}],
                },
            ),
            # file:// URL
            (
                "request",
                {
                    "input_url": "file:///etc/passwd",
                    "target_url": "https://s3.example.com/tg.wav",
                },
            ),
            # path traversal config_preset
            (
                "request",
                {
                    "input_preset": "aidax",
                    "target_url": "https://s3.example.com/tg.wav",
                    "config_preset": "../secret",
                },
            ),
            # uploaded=false missing model_aidax
            (
                "completion",
                {
                    "status": "completed",
                    "job_id": "j1",
                    "size_bytes": 100,
                    "uploaded": False,
                    "metrics_uploaded": False,
                    "metrics": {},
                    "timings_sec": {},
                },
            ),
            # uploaded=true with model_aidax forbidden
            (
                "completion",
                {
                    "status": "completed",
                    "job_id": "j1",
                    "size_bytes": 100,
                    "uploaded": True,
                    "metrics_uploaded": False,
                    "metrics": {},
                    "timings_sec": {},
                    "model_aidax": {"samplerate": 48000},
                },
            ),
            # unknown error_type
            (
                "error",
                {
                    "status": "failed",
                    "job_id": "j1",
                    "error_type": "transient_error",
                    "error": "oops",
                },
            ),
        ],
    )
    def test_schema_rejects_invalid_payloads(self, def_name: str, payload: Dict[str, Any]):
        schema = _load_schema()
        sub = {
            "$schema": schema["$schema"],
            "$defs": schema["$defs"],
            "$ref": f"#/$defs/{def_name}",
        }
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.Draft202012Validator(sub).validate(payload)
