#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Edge Impulse dataset packaging built on `core.dataset.prepare`.

Runs the same audio loading, resampling, alignment, normalization and CSV split
as local training, then cuts each contiguous piece into fixed `segment_length`
CBOR windows (never crossing a region join) for upload to Edge Impulse.

Copyright (c) 2026 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import json
import logging
import os
import socket
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

LOGGER = logging.getLogger("core")

MAX_EI_PARAMS = 2
EI_AXES = ["input_audio"] + [f"param_{i}" for i in range(MAX_EI_PARAMS)] + ["target_audio"]


def _resolve_segment_length(experiment, samplerate: int) -> int:
    raw_cfg = json.loads(experiment.config_path.read_text()) if experiment.config_path.is_file() else {}
    raw_tr = raw_cfg.get("training", {})
    if "segment_length" in raw_tr:
        return int(experiment.config.training.segment_length)
    if experiment.config.training.segment_ms is not None:
        return int(round(float(experiment.config.training.segment_ms) * samplerate / 1000.0))
    return int(experiment.config.training.segment_length)


def run(
    experiment,
    out_dir: Optional[Path] = None,
    device_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Exports an already-prepared `Experiment` to Edge Impulse CBOR windows.

    `train` and `val` windows are both written under `<out_dir>/training/`
    (named `<piece>_train_<chunk>.cbor` and `<piece>_val_<chunk>.cbor`) so that
    `ei.cli upload` sends them to EI's `training` category with distinct labels
    (`0` for train, `1` for val). `test` windows are written under
    `<out_dir>/testing/`.
    """
    import cbor2

    manifest_path = experiment.dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Prepared manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())

    param_names: List[str] = list(manifest.get("param_names") or experiment.config.params.param_names)
    if len(param_names) > MAX_EI_PARAMS:
        raise ValueError(
            f"Config has {len(param_names)} knobs ({', '.join(param_names)}) but the Edge Impulse axes "
            f"carry at most {MAX_EI_PARAMS}. Train locally for more."
        )

    samplerate = int(manifest.get("samplerate") or experiment.config.samplerate)
    segment_length = _resolve_segment_length(experiment, samplerate)
    if segment_length <= 0:
        raise ValueError(f"segment_length must be positive, got {segment_length}")

    meta = experiment.config.metadata or {}
    resolved_device_name = device_name or os.environ.get("EI_DEVICE_NAME") or socket.gethostname() or "AIDA-X_TRAINER"

    knob_to_axis = dict(zip(param_names, [f"param_{i}" for i in range(MAX_EI_PARAMS)]))
    if knob_to_axis:
        LOGGER.info("Knob -> EI axis: %s", ", ".join(f"{k} -> {v}" for k, v in knob_to_axis.items()))

    sensors = [{"name": axis, "units": "wav" if "audio" in axis else "scalar"} for axis in EI_AXES]

    if out_dir is None:
        out_dir = experiment.dir / "ei_dataset"
    out_dir = Path(out_dir)
    train_dir = out_dir / "training"
    test_dir = out_dir / "testing"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale CBORs from an earlier run in the same directory so upload never mixes runs.
    for d in (train_dir, test_dir):
        for old in d.glob("*.cbor"):
            old.unlink()

    summary: Dict[str, Any] = {
        "out_dir": str(out_dir),
        "samplerate": samplerate,
        "segment_length": segment_length,
        "splits": {},
    }

    LOGGER.info("EI packaging summary (window=%d samples @ %d Hz):", segment_length, samplerate)
    for split in ("train", "val", "test"):
        x_path = experiment.dataset_dir / f"x_{split}.npy"
        y_path = experiment.dataset_dir / f"y_{split}.npy"
        if not x_path.is_file() or not y_path.is_file():
            summary["splits"][split] = {"pieces": 0, "windows": 0, "dropped_samples": 0, "seconds": 0.0}
            LOGGER.info("  %-5s  0 pieces,    0 windows (  0.0 s)", split)
            continue

        x = np.load(x_path, mmap_mode="r")
        y = np.load(y_path, mmap_mode="r")
        pieces = manifest.get("pieces", {}).get(split) or [int(x.shape[0])]
        dest_dir = test_dir if split == "test" else train_dir

        windows_written = 0
        dropped_samples = 0
        offset = 0
        for piece_idx, size in enumerate(pieces):
            count = size // segment_length
            dropped_samples += size - count * segment_length
            for chunk_idx in range(count):
                s = offset + chunk_idx * segment_length
                e = s + segment_length
                xp = x[s:e]
                yp = y[s:e]

                cols = [xp[:, 0].astype(np.float32).tolist()]
                for k in range(MAX_EI_PARAMS):
                    if 1 + k < xp.shape[1]:
                        cols.append(xp[:, 1 + k].astype(np.float32).tolist())
                    else:
                        cols.append([0.0] * segment_length)
                cols.append(yp[:, 0].astype(np.float32).tolist())

                payload = {
                    # iat is set by `ei.cli upload`; 0 here keeps the file identical when the data is,
                    # so upload can tell the project already holds it.
                    "protected": {"ver": "v1", "alg": "none", "iat": 0},
                    "signature": "00",
                    "payload": {
                        "device_name": resolved_device_name,
                        "device_type": "AIDA-X_TRAINER",
                        "interval_ms": 1000.0 / samplerate,
                        "sensors": sensors,
                        "values": list(zip(*cols)),
                    },
                }
                fname = f"{piece_idx}_{split}_{chunk_idx}.cbor"
                (dest_dir / fname).write_bytes(cbor2.dumps(payload))
                windows_written += 1
            offset += size

        seconds = windows_written * segment_length / samplerate
        summary["splits"][split] = {
            "pieces": len(pieces),
            "windows": windows_written,
            "dropped_samples": dropped_samples,
            "seconds": round(seconds, 2),
        }
        LOGGER.info(
            "  %-5s %2d piece(s), %4d windows (%6.1f s), %d remainder samples dropped -> %s/",
            split,
            len(pieces),
            windows_written,
            seconds,
            dropped_samples,
            dest_dir.name,
        )

    return summary


def generate_edge_impulse_dataset(
    config_path: str,
    out_dir: Optional[str] = None,
    device_name: Optional[str] = None,
) -> str:
    """Runs `core.dataset.prepare` on *config_path* and exports EI CBOR windows."""
    from core.config import load as load_config
    from core.dataset import prepare
    from core.experiment import Experiment

    cfg_path = Path(config_path)
    cfg = load_config(cfg_path)
    if len(cfg.params.param_names) > MAX_EI_PARAMS:
        names = cfg.params.param_names
        raise ValueError(
            f"Config has {len(names)} knobs ({', '.join(names)}) but the Edge Impulse axes "
            f"carry at most {MAX_EI_PARAMS}. Train locally for more."
        )

    out_path = Path(out_dir) if out_dir is not None else cfg_path.parent.parent / "dataset" / "edgeimpulse"
    with tempfile.TemporaryDirectory(prefix="ei_prep_") as tmp_dir:
        exp = Experiment.create(Path(tmp_dir), cfg_path)
        prepare.run(exp, force=True)
        run(exp, out_dir=out_path, device_name=device_name)

    return str(out_path)
