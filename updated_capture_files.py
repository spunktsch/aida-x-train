#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automatic capture discovery, v1 config generation, batch training, and watch-folder pipeline
for aida-x-train.

Drop capture folders into recordings/ (configurable via --recordings-dir):

    recordings/
      evh_5150_blue/
        input.wav
        target.wav                 -> auto-detected as snapshot
        metadata.json              -> optional (v1.2 or legacy format)
        input.csv                  -> optional Reaper region markers
      egnater_tweaker40_brit/
        input.wav
        tw40-brit-hot-2.wav        -> or *_GAIN_2.wav / g2.wav (auto-detected as parametric)
        tw40-brit-hot-4.wav
        tw40-brit-hot-10.wav
        metadata.json              -> optional

Modes:
  1. Config generation only (default):
       python updated_capture_files.py
  2. One-shot batch (discover -> generate v1 configs -> prepare -> validate ->
     train -> evaluate -> export -> sort into ready/):
       python updated_capture_files.py --run
  3. Continuous drop-folder watcher (auto-trains new captures as soon as files
     finish copying):
       python updated_capture_files.py --watch

All generated configs follow aida-x-train schema v1 ("version": 1), default exported
models to "CC BY-NC 4.0", enforce RTNeural deployability before training, and copy
finished models into ready/ via rename_and_copy_aidax.py (with ESR protection).
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import rename_and_copy_aidax as aidax_sorter


DEFAULT_RECORDINGS_DIR = Path("recordings")
DEFAULT_CONFIGS_DIR = Path("configs/auto")
DEFAULT_RUNS_DIR = Path("runs")
DEFAULT_READY_DIR = aidax_sorter.DEFAULT_READY_DIR
DEFAULT_SAMPLERATES = [48000]
DEFAULT_MODELS = ["lstm20", "lstm48", "wavenet_a1"]
DEFAULT_LICENSE = "CC BY-NC 4.0"
DEFAULT_AUTHOR = "AIDADSP"

# Aliases so legacy names from the old pipeline (e.g. LSTM-16-1, GRU-12-1) keep working.
MODEL_ALIASES: Dict[str, str] = {
    "gru-12-1": "gru12",
    "gru12-1": "gru12",
    "lstm-8-3": "lstm8x3",
    "lstm8-3": "lstm8x3",
    "lstm-12-1": "lstm12",
    "lstm12-1": "lstm12",
    "lstm-12-2": "lstm12x2",
    "lstm12-2": "lstm12x2",
    "lstm-16-1": "lstm16",
    "lstm16-1": "lstm16",
    "lstm-20-1": "lstm20",
    "lstm20-1": "lstm20",
    "lstm-40-1": "lstm40",
    "lstm40-1": "lstm40",
    "lstm-48-1": "lstm48",
    "lstm48-1": "lstm48",
    "lstm-80-1": "lstm80",
    "lstm80-1": "lstm80",
    "wavenet-a1": "wavenet_a1",
    "wavenet-a2": "wavenet_a2",
    "wavenet-a2-nano": "wavenet_a2_nano",
    "wavenet-nano": "wavenet_a2_nano",
}


def _rnn_preset(
    unit_type: str,
    hidden_size: int,
    num_layers: int = 1,
    *,
    epochs: int = 250,
    batch_size: int = 64,
    learning_rate: float = 0.002,
    early_stopping_patience: int = 60,
) -> Dict[str, Any]:
    return {
        "model_config": {
            "model": "SimpleRNN",
            "unit_type": unit_type,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "loss_functions": {"esr": 0.90, "dc": 0.10},
            "pre_filt": "none",
            "normalization": False,
            "input_silence_threshold": 1e-7,
        },
        "training": {
            "epochs": epochs,
            "batch_size": batch_size,
            "warmup_length": 1000,
            "context_windows": True,
            "tbptt_interval": 2048,
            "validation_metric": "esr",
            "learning_rate": learning_rate,
            "scheduler": "plateau",
            "scheduler_patience": 15,
            "scheduler_factor": 0.5,
            "min_learning_rate": 1e-6,
            "grad_clip": 1.0,
            "precision": "off",
            "allow_tf32": True,
            "early_stopping_patience": early_stopping_patience,
            "seed": 42,
        },
    }


def _wavenet_a1_preset() -> Dict[str, Any]:
    dilations = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    return {
        "model_config": {
            "architecture": "wavenet",
            "head_scale": 0.02,
            "layers": [
                {
                    "input_size": 1,  # adjusted dynamically to 1 + params.n
                    "channels": 16,
                    "head_size": 8,
                    "kernel_size": 3,
                    "dilations": list(dilations),
                    "head_kernel_size": 1,
                    "head_bias": False,
                    "activation": "tanh",
                },
                {
                    "input_size": 16,
                    "channels": 8,
                    "head_size": 1,
                    "kernel_size": 3,
                    "dilations": list(dilations),
                    "head_kernel_size": 1,
                    "head_bias": True,
                    "activation": "tanh",
                },
            ],
            "loss_functions": {"mse": 1.0, "mrstft": 0.0005},
            "pre_filt": "none",
            "normalization": False,
            "input_silence_threshold": 1e-7,
        },
        "training": {
            "epochs": 300,
            "batch_size": 32,
            "warmup_length": 1000,
            "context_windows": True,
            "validation_metric": "esr",
            "learning_rate": 0.004,
            "scheduler": "plateau",
            "scheduler_patience": 15,
            "scheduler_factor": 0.5,
            "min_learning_rate": 1e-6,
            "grad_clip": 1.0,
            "precision": "off",
            "allow_tf32": True,
            "early_stopping_patience": 90,
            "seed": 42,
        },
    }


def _wavenet_a2_preset(channels: int) -> Dict[str, Any]:
    kernel_sizes = [6] * 14 + [15, 15] + [6] * 7
    dilations = [
        1, 3, 7, 17, 41, 101, 239,
        1, 3, 7, 17, 41, 101, 239,
        1, 13,
        1, 3, 7, 17, 41, 101, 239,
    ]
    return {
        "model_config": {
            "architecture": "wavenet",
            "head_scale": 0.01,
            "layers": [
                {
                    "input_size": 1,  # adjusted dynamically to 1 + params.n
                    "channels": channels,
                    "head_size": 1,
                    "kernel_sizes": kernel_sizes,
                    "dilations": dilations,
                    "activation": "leaky_relu",
                    "head_kernel_size": 16,
                    "head_bias": True,
                }
            ],
            "loss_functions": {"esr": 0.75, "dc": 0.25},
            "pre_filt": "awlp",
            "normalization": False,
            "input_silence_threshold": 1e-7,
        },
        "training": {
            "epochs": 250,
            "batch_size": 32,
            "warmup_length": 1000,
            "context_windows": True,
            "validation_metric": "esr",
            "learning_rate": 0.004,
            "scheduler": "plateau",
            "scheduler_patience": 15,
            "scheduler_factor": 0.5,
            "min_learning_rate": 1e-6,
            "grad_clip": 1.0,
            "precision": "off",
            "allow_tf32": True,
            "early_stopping_patience": 70,
            "seed": 42,
        },
    }


MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "gru12": _rnn_preset("GRU", 12, 1, epochs=200, learning_rate=0.003, early_stopping_patience=50),
    "lstm8x3": _rnn_preset("LSTM", 8, 3, epochs=250, learning_rate=0.002, early_stopping_patience=60),
    "lstm12": _rnn_preset("LSTM", 12, 1, epochs=200, learning_rate=0.003, early_stopping_patience=50),
    "lstm12x2": _rnn_preset("LSTM", 12, 2, epochs=250, learning_rate=0.002, early_stopping_patience=60),
    "lstm16": _rnn_preset("LSTM", 16, 1, epochs=250, learning_rate=0.002, early_stopping_patience=60),
    "lstm20": _rnn_preset("LSTM", 20, 1, epochs=250, learning_rate=0.002, early_stopping_patience=60),
    "lstm40": _rnn_preset("LSTM", 40, 1, epochs=350, learning_rate=0.001, early_stopping_patience=90),
    "lstm48": _rnn_preset("LSTM", 48, 1, epochs=400, learning_rate=0.001, early_stopping_patience=90),
    "lstm80": _rnn_preset("LSTM", 80, 1, epochs=400, learning_rate=0.001, early_stopping_patience=90),
    "wavenet_a2_nano": _wavenet_a2_preset(channels=3),
    "wavenet_a2": _wavenet_a2_preset(channels=8),
    "wavenet_a1": _wavenet_a1_preset(),
}


def resolve_model_preset(name: str) -> str:
    key = name.strip().lower().replace(" ", "")
    key = MODEL_ALIASES.get(key, key)
    if key not in MODEL_PRESETS:
        raise ValueError(
            f"Unknown model preset {name!r}. Available: {', '.join(sorted(MODEL_PRESETS))}"
        )
    return key


def _parse_numeric_token(raw: str) -> Optional[Tuple[str, float]]:
    """Parse a numeric token supporting '.', ',', 'p', or '_' decimal separators."""
    s = raw.strip()
    if not s:
        return None
    normalized = s.replace(",", ".").replace("p", ".").replace("P", ".")
    if "_" in normalized and "." not in normalized:
        parts = normalized.split("_")
        if len(parts) == 2 and parts[0].lstrip("+-").isdigit() and parts[1].isdigit():
            normalized = f"{parts[0]}.{parts[1]}"
    try:
        return normalized, float(normalized)
    except ValueError:
        return None


def extract_gain_param(filename: str) -> Optional[float]:
    """Extract an explicit parameter value (GAIN/DRIVE/OD/g...) from filename conventions."""
    parsed = _extract_explicit_param_token(filename)
    return parsed[1] if parsed is not None else None


def _extract_explicit_param_token(filename: str) -> Optional[Tuple[str, float]]:
    """Return (normalized_token_str, float_value) for explicit parameter naming conventions."""
    stem = Path(filename).stem
    num_pat = r"([-+]?[0-9]+(?:[.,pP_][0-9]+)?)"

    # Format 1: _GAIN_4.5_, -DRIVE-4,5, _OD_4p5, _KNOB_4_5, _LEVEL_5, _TONE_3
    m = re.search(
        rf"(?:^|[-_\s])(?:GAIN|DRIVE|OD|DIST|LEVEL|TONE|KNOB|PARAM)[-_\s]?{num_pat}(?:[-_\s.]|$)",
        stem,
        flags=re.IGNORECASE,
    )
    if m:
        return _parse_numeric_token(m.group(1))

    # Format 2: g2.wav, g4.5.wav, g4,5.wav, g4p5.wav, g10.wav
    m2 = re.match(rf"^[gp]{num_pat}$", stem, flags=re.IGNORECASE)
    if m2:
        return _parse_numeric_token(m2.group(1))

    # Format 3: *_g4.5.wav, *-g45.wav, *_g4_5_cab.wav
    m3 = re.search(rf"(?:^|[-_\s])g{num_pat}(?:[-_\s]|$)", stem, flags=re.IGNORECASE)
    if m3:
        return _parse_numeric_token(m3.group(1))

    return None


def _spacing_cv(values: Sequence[float]) -> float:
    """Coefficient of variation of consecutive gaps in a sorted sequence."""
    ordered = sorted(values)
    diffs = [ordered[i + 1] - ordered[i] for i in range(len(ordered) - 1)]
    if not diffs:
        return 0.0
    mean = sum(diffs) / len(diffs)
    if mean <= 0.0:
        return float("inf")
    var = sum((d - mean) ** 2 for d in diffs) / len(diffs)
    return (var ** 0.5) / mean


def _resolve_implicit_decimals(
    entries: Sequence[Tuple[Path, str, float]]
) -> List[Tuple[Path, float]]:
    """Resolve omitted decimal points in integer knob series such as:
      - 12, 135, 15, 165, 18  -> 12.0, 13.5, 15.0, 16.5, 18.0
      - 3, 45, 6, 75, 9       -> 3.0, 4.5, 6.0, 7.5, 9.0
      - 0, 25, 5, 75, 10      -> 0.0, 2.5, 5.0, 7.5, 10.0

    Leaves normal integer progressions (e.g. 2, 4, 6, 8, 10 or 0, 25, 50, 75, 100)
    untouched.
    """
    raw_result = [(p, v) for p, _, v in entries]
    if len(entries) < 3:
        return raw_result

    raw_vals = [v for _, _, v in entries]
    raw_cv = _spacing_cv(raw_vals)
    if raw_cv <= 0.15:
        return raw_result

    # Minimum integer-part digit length among non-zero tokens.
    int_lens = []
    for _, tok, val in entries:
        int_part = tok.split(".", 1)[0].lstrip("+-0") or "0"
        if abs(val) > 0:
            int_lens.append(len(int_part))
    if not int_lens:
        return raw_result
    min_len = min(int_lens)

    best_vals = raw_vals
    best_cv = raw_cv

    for divisor in (10.0, 100.0):
        extra_digits = 1 if divisor == 10.0 else 2
        candidate: List[float] = []
        changed = False
        for _, tok, val in entries:
            if tok.isdigit():
                stripped = tok.lstrip("0") or "0"
                if (
                    len(stripped) == min_len + extra_digits
                    and not stripped.endswith("0")
                ):
                    candidate.append(val / divisor)
                    changed = True
                    continue
            candidate.append(val)

        if not changed or len(set(candidate)) != len(candidate):
            continue

        cand_cv = _spacing_cv(candidate)
        if cand_cv < best_cv * 0.5:
            best_vals = candidate
            best_cv = cand_cv

    return [(p, v) for (p, _, _), v in zip(entries, best_vals)]


def _extract_shared_suffix_numbers(target_files: Sequence[Path]) -> Optional[List[Tuple[Path, float]]]:
    """
    Detect numeric suffix series when multiple target WAVs share a prefix, e.g.:
      tw40-brit-hot-2.wav, tw40-brit-hot-4.wav, tw40-brit-hot-10.wav
      JCM900-SLX-cabmdi-12.wav, JCM900-SLX-cabmdi-135.wav, JCM900-SLX-cabmdi-15.wav
    """
    if len(target_files) < 2:
        return None

    parsed: List[Tuple[str, Path, str, float]] = []
    for path in target_files:
        m = re.match(r"^(.*[-_\s])([-+]?[0-9]+(?:[.,pP][0-9]+)?)$", path.stem)
        if not m:
            return None
        tok_val = _parse_numeric_token(m.group(2))
        if tok_val is None:
            return None
        parsed.append((m.group(1).lower(), path, tok_val[0], tok_val[1]))

    prefixes = {prefix for prefix, _, _, _ in parsed}
    if len(prefixes) != 1:
        return None

    resolved = _resolve_implicit_decimals([(p, tok, val) for _, p, tok, val in parsed])
    if len({val for _, val in resolved}) < 2:
        return None
    return resolved


_NON_PARAM_NUMBERS = {"44100", "48000", "88200", "96000", "192000"}


def _extract_varying_number_series(target_files: Sequence[Path]) -> Optional[List[Tuple[Path, float]]]:
    """Fallback for inconsistent naming across targets in the same folder.

    Extracts numeric tokens from each filename, discards numbers that stay
    constant across all files (e.g. amp model numbers like '900' in JCM900 or
    '40' in tw40) as well as sample-rate / bit-depth tokens, and uses the
    remaining varying numeric value per file.
    """
    if len(target_files) < 2:
        return None

    per_file_tokens: List[List[Tuple[str, float]]] = []
    for path in target_files:
        # Remove common bit-depth / samplerate suffixes like 24bit, _48k, 48khz
        cleaned = re.sub(
            r"(?:^|[^A-Za-z0-9])\d+\s*(?:bit|khz|hz|k)(?=$|[^A-Za-z0-9])",
            " ",
            path.stem,
            flags=re.IGNORECASE,
        )
        matches = re.findall(r"(?<![A-Za-z0-9])([0-9]+(?:[.,pP][0-9]+)?)(?![A-Za-z0-9])", cleaned)
        if not matches:
            # Also allow numbers attached to letters/delimiters (e.g. gain12, cab135)
            matches = re.findall(r"([0-9]+(?:[.,pP][0-9]+)?)", cleaned)
        toks: List[Tuple[str, float]] = []
        for raw in matches:
            parsed = _parse_numeric_token(raw)
            if parsed is not None and parsed[0] not in _NON_PARAM_NUMBERS:
                toks.append(parsed)
        if not toks:
            return None
        per_file_tokens.append(toks)

    # Identify numeric values that appear identically in every single file (amp model numbers etc.)
    shared_vals = set.intersection(*({v for _, v in toks} for toks in per_file_tokens))

    chosen: List[Tuple[Path, str, float]] = []
    for path, toks in zip(target_files, per_file_tokens):
        varying = [(tok, v) for tok, v in toks if v not in shared_vals]
        if not varying:
            return None
        # Prefer the last varying numeric token (most commonly the knob setting)
        tok, v = varying[-1]
        chosen.append((path, tok, v))

    resolved = _resolve_implicit_decimals(chosen)
    if len({val for _, val in resolved}) < 2:
        return None
    return resolved


def extract_parametric_targets(target_files: Sequence[Path]) -> Optional[List[Tuple[Path, float]]]:
    """Extract and sort (target_path, raw_param_value) pairs for parametric folders.

    Tries in order:
      1. Explicit parameter keywords (GAIN, DRIVE, OD, g4.5, g45, ...)
      2. Shared prefix + numeric suffix (JCM900-SLX-cabmdi-12/135/15/165/18)
      3. Varying numeric tokens with inconsistent prefixes/suffixes
    """
    if len(target_files) < 2:
        return None

    # 1. Explicit gain/drive/knob tokens
    explicit_entries: List[Tuple[Path, str, float]] = []
    for path in target_files:
        tok_val = _extract_explicit_param_token(path.name)
        if tok_val is not None:
            explicit_entries.append((path, tok_val[0], tok_val[1]))
    if len(explicit_entries) == len(target_files):
        resolved = _resolve_implicit_decimals(explicit_entries)
        if len({v for _, v in resolved}) >= 2:
            return sorted(resolved, key=lambda x: (x[1], x[0].name.lower()))

    # 2. Shared prefix + numeric suffix
    suffix_pairs = _extract_shared_suffix_numbers(target_files)
    if suffix_pairs is not None:
        return sorted(suffix_pairs, key=lambda x: (x[1], x[0].name.lower()))

    # 3. Varying numeric tokens across differently named files
    varying_pairs = _extract_varying_number_series(target_files)
    if varying_pairs is not None:
        return sorted(varying_pairs, key=lambda x: (x[1], x[0].name.lower()))

    return None


def normalize_parameters(raw_values: Sequence[float]) -> List[float]:
    """Normalize parameter values into [0.0, 1.0]."""
    if not raw_values:
        return []
    if len(raw_values) == 1:
        val = raw_values[0]
        return [round(val, 4)] if 0.0 <= val <= 1.0 else [0.0]

    min_v = min(raw_values)
    max_v = max(raw_values)
    if min_v >= 0.0 and max_v <= 1.0 and min_v != max_v:
        return [round(float(v), 4) for v in raw_values]
    if min_v == max_v:
        return [0.0 for _ in raw_values]

    span = max_v - min_v
    return [round((float(v) - min_v) / span, 4) for v in raw_values]


def _is_input_wav(path: Path) -> bool:
    stem = path.stem.lower()
    return (
        stem == "input"
        or stem.endswith("_input")
        or stem.endswith("-input")
        or stem.startswith("input_")
        or stem.startswith("input-")
    )


def _find_input_wav(session_dir: Path) -> Optional[Path]:
    exact = session_dir / "input.wav"
    if exact.is_file():
        return exact
    candidates = sorted(p for p in session_dir.glob("*.wav") if _is_input_wav(p))
    return candidates[0] if candidates else None


def _load_session_metadata(session_dir: Path) -> Dict[str, Any]:
    meta_path = session_dir / "metadata.json"
    if not meta_path.is_file():
        return {}
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}
        # Support both flat metadata.json and legacy {"metadata": {...}}
        if isinstance(raw.get("metadata"), dict):
            merged = dict(raw)
            nested = merged.pop("metadata")
            merged.update(nested)
            return merged
        return raw
    except Exception as exc:
        print(f"  WARNING: could not parse {meta_path}: {exc}")
        return {}


def _rel_posix(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


@dataclass
class SessionPlan:
    session_id: str
    session_dir: Path
    input_wav: Path
    model_type: str  # "snapshot" or "parametric"
    datasets: List[Dict[str, Any]]
    param_name: str
    csv_path: Optional[str]
    metadata: Dict[str, Any]
    samplerates: List[int]
    models: List[str]
    align: bool


def parse_session(
    session_dir: Path,
    *,
    workspace_root: Path,
    default_samplerates: Sequence[int],
    default_models: Sequence[str],
    default_csv: Optional[Path],
    default_author: str,
    default_align: bool,
    recordings_dir: Optional[Path] = None,
) -> Optional[SessionPlan]:
    input_wav = _find_input_wav(session_dir)
    if input_wav is None:
        return None

    target_wavs = sorted(
        p for p in session_dir.glob("*.wav")
        if p.resolve() != input_wav.resolve() and not _is_input_wav(p)
    )
    if not target_wavs:
        print(f"  SKIP {session_dir}: found {input_wav.name} but no target .wav files.")
        return None

    raw_meta = _load_session_metadata(session_dir)
    param_name = str(raw_meta.get("param_name") or "gain").strip().lower() or "gain"

    # Extract parameter values for multi-target sessions
    datasets: List[Dict[str, Any]] = []
    if len(target_wavs) == 1:
        model_type = "snapshot"
        datasets.append({
            "input": _rel_posix(input_wav, workspace_root),
            "target": _rel_posix(target_wavs[0], workspace_root),
        })
    else:
        sorted_pairs = extract_parametric_targets(target_wavs)
        if sorted_pairs is not None:
            model_type = "parametric"
            norm_vals = normalize_parameters([v for _, v in sorted_pairs])
            for (target_path, _), norm in zip(sorted_pairs, norm_vals):
                datasets.append({
                    "input": _rel_posix(input_wav, workspace_root),
                    "target": _rel_posix(target_path, workspace_root),
                    "params": {param_name: norm},
                })
        else:
            # Prefer target.wav if present when multiple non-parametric WAVs exist
            preferred = next((p for p in target_wavs if p.stem.lower() == "target"), target_wavs[0])
            print(
                f"  WARNING {session_dir}: multiple WAVs without recognizable gain values; "
                f"treating {preferred.name} as single snapshot."
            )
            model_type = "snapshot"
            datasets.append({
                "input": _rel_posix(input_wav, workspace_root),
                "target": _rel_posix(preferred, workspace_root),
            })

    # Resolve CSV markers: metadata.json -> local *.csv -> CLI default_csv -> None (80/10/10 split)
    csv_path_str: Optional[str] = None
    if isinstance(raw_meta.get("csv"), str) and raw_meta["csv"].strip():
        csv_candidate = Path(raw_meta["csv"].strip())
        if not csv_candidate.is_absolute() and (session_dir / csv_candidate).is_file():
            csv_path_str = _rel_posix(session_dir / csv_candidate, workspace_root)
        else:
            csv_path_str = raw_meta["csv"].strip().replace("\\", "/")
    else:
        local_csvs = sorted(session_dir.glob("*.csv"))
        if local_csvs:
            csv_path_str = _rel_posix(local_csvs[0], workspace_root)
        elif default_csv is not None and default_csv.is_file():
            csv_path_str = _rel_posix(default_csv, workspace_root)

    # Derive clean session_id and metadata fields
    raw_session_id = session_dir.name
    if recordings_dir is not None:
        try:
            rel_parts = session_dir.resolve().relative_to(recordings_dir.resolve()).parts
            if rel_parts:
                raw_session_id = "_".join(rel_parts)
        except ValueError:
            pass
    else:
        try:
            rel_parts = session_dir.resolve().relative_to(workspace_root.resolve()).parts
            # Strip leading recordings/ folder when building ID
            id_parts = rel_parts[1:] if len(rel_parts) > 1 else rel_parts
            if id_parts:
                raw_session_id = "_".join(id_parts)
        except ValueError:
            pass
    session_id = aidax_sorter.safe_slug(raw_session_id, space_replacement="_")

    name_parts = [p for p in session_dir.name.split("_") if p]
    company = (
        raw_meta.get("gear_make")
        or raw_meta.get("amppedalcompany")
        or raw_meta.get("brand")
        or (name_parts[0] if len(name_parts) >= 1 else "unknown")
    )
    model = (
        raw_meta.get("gear_model")
        or raw_meta.get("modelname")
        or (name_parts[1] if len(name_parts) >= 2 else session_dir.name)
    )
    channel = (
        raw_meta.get("channel")
        or (name_parts[2] if len(name_parts) >= 3 else "default")
    )
    geartype = (
        raw_meta.get("geartype")
        or raw_meta.get("gear_type")
        or ("Full Rig" if any(t in session_dir.name.lower() for t in ("cab", "rig", "combo")) else "Amp Head")
    )
    author = str(raw_meta.get("author") or raw_meta.get("creator") or default_author).strip() or default_author
    license_str = str(raw_meta.get("license") or DEFAULT_LICENSE).strip() or DEFAULT_LICENSE

    meta: Dict[str, Any] = {
        "gear_make": str(company),
        "gear_model": str(model),
        "channel": str(channel),
        "geartype": str(geartype),
        "author": author,
        "license": license_str,
    }
    for optional_key in ("tone_type", "source", "style", "tags", "input_level_dbu", "output_level_dbu", "in_gain", "out_gain"):
        if optional_key in raw_meta and raw_meta[optional_key] is not None:
            meta[optional_key] = raw_meta[optional_key]
    if isinstance(raw_meta.get("name"), str) and raw_meta["name"].strip():
        meta["_base_name"] = raw_meta["name"].strip()

    # Optional per-session overrides for samplerates, models, and align
    raw_srs = raw_meta.get("samplerates")
    if isinstance(raw_srs, list) and raw_srs:
        samplerates = [int(sr) for sr in raw_srs]
    else:
        samplerates = [int(sr) for sr in default_samplerates]

    raw_models = raw_meta.get("models") or raw_meta.get("types_list")
    if isinstance(raw_models, list) and raw_models:
        models = [resolve_model_preset(str(m)) for m in raw_models]
    else:
        models = [resolve_model_preset(str(m)) for m in default_models]

    align = bool(raw_meta["align"]) if "align" in raw_meta else default_align

    return SessionPlan(
        session_id=session_id,
        session_dir=session_dir,
        input_wav=input_wav,
        model_type=model_type,
        datasets=datasets,
        param_name=param_name,
        csv_path=csv_path_str,
        metadata=meta,
        samplerates=samplerates,
        models=models,
        align=align,
    )


def discover_session_dirs(recordings_dir: Path) -> List[Path]:
    """Find all capture folders under recordings_dir containing an input WAV."""
    if not recordings_dir.exists():
        return []
    found: List[Path] = []
    # Check both direct children and nested directories
    base_resolved = recordings_dir.resolve()
    candidates = [recordings_dir] + sorted(p for p in recordings_dir.rglob("*") if p.is_dir())
    for directory in candidates:
        try:
            rel_parts = directory.resolve().relative_to(base_resolved).parts
        except ValueError:
            rel_parts = directory.parts
        if any(part.startswith(".") or part.startswith("_") for part in rel_parts):
            continue
        if _find_input_wav(directory) is not None:
            found.append(directory)
    return found


def build_v1_config(plan: SessionPlan, samplerate: int, preset_name: str) -> Tuple[str, Dict[str, Any]]:
    """Build a valid aida-x-train schema v1 experiment config dict."""
    preset = copy.deepcopy(MODEL_PRESETS[preset_name])
    model_cfg = preset["model_config"]
    training_cfg = preset["training"]

    n_params = 1 if plan.model_type == "parametric" else 0
    model_cfg["samplerate"] = int(samplerate)
    model_cfg["align"] = bool(plan.align)

    # WaveNet first layer input_size must match 1 + n_params
    if model_cfg.get("architecture") == "wavenet" and isinstance(model_cfg.get("layers"), list):
        model_cfg["layers"][0]["input_size"] = 1 + n_params

    # 500 ms segment length scaled to samplerate (24000 @ 48 kHz, 22050 @ 44.1 kHz)
    training_cfg["segment_length"] = int(round(samplerate * 0.5))

    # Single-target snapshots have ~5x fewer segments than multi-gain parametric
    # datasets; using batch_size=16 gives 4x more optimizer steps per epoch so
    # snapshots (especially short 2-3 min captures) converge cleanly.
    if n_params == 0 and str(model_cfg.get("model", "")).lower() == "simplernn":
        training_cfg["batch_size"] = min(int(training_cfg.get("batch_size", 16)), 16)
        training_cfg["learning_rate"] = max(float(training_cfg.get("learning_rate", 0.0025)), 0.0025)

    params_cfg: Dict[str, Any] = {
        "n": n_params,
        "datasets": copy.deepcopy(plan.datasets),
    }
    if plan.csv_path:
        params_cfg["csv"] = plan.csv_path

    meta = copy.deepcopy(plan.metadata)
    base_name = meta.pop("_base_name", None) or (
        f"{meta['gear_make']} {meta['gear_model']} - {meta['channel']}"
    )
    meta["name"] = f"{base_name} ({preset_name.upper()})"

    exp_name = f"{plan.session_id}_sr{samplerate}_{plan.model_type}_{preset_name}"
    config_doc: Dict[str, Any] = {
        "version": 1,
        "model_config": model_cfg,
        "params": params_cfg,
        "training": training_cfg,
        "metadata": meta,
    }
    return exp_name, config_doc


def _is_phase_complete(exp_dir: Path, phase: str) -> bool:
    state_path = exp_dir / "state.json"
    if not state_path.is_file():
        return False
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        phases = state.get("phases", {})
        return isinstance(phases, dict) and phase in phases
    except Exception:
        return False


def _read_eval_metrics(exp_dir: Path) -> Tuple[Optional[float], Optional[float]]:
    state_path = exp_dir / "state.json"
    if not state_path.is_file():
        return None, None
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        ev = state.get("phases", {}).get("evaluate", {})
        esr = ev.get("esr") if isinstance(ev, dict) else None
        snr = ev.get("snr_db") if isinstance(ev, dict) else None
        return (float(esr) if isinstance(esr, (int, float)) else None,
                float(snr) if isinstance(snr, (int, float)) else None)
    except Exception:
        return None, None


def _run_core_phase(phase: str, exp_dir: Path, config_path: Optional[Path] = None, extra_args: Sequence[str] = ()) -> None:
    cmd = [sys.executable, "-m", "core", phase, "--experiment", str(exp_dir)]
    if config_path is not None:
        cmd.extend(["--config", str(config_path)])
    cmd.extend(extra_args)
    print(f"  -> Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Phase '{phase}' failed with exit code {result.returncode}")


def _update_batch_status(runs_dir: Path, exp_name: str, record: Dict[str, Any]) -> None:
    status_path = runs_dir / "_batch_status.json"
    runs_dir.mkdir(parents=True, exist_ok=True)
    data: Dict[str, Any] = {}
    if status_path.is_file():
        try:
            loaded = json.loads(status_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}
    data[exp_name] = record
    payload = json.dumps(data, indent=2)
    tmp_path = status_path.with_suffix(".json.tmp")
    try:
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(status_path)
    except OSError:
        # Drive FUSE can reject atomic replace; fall back to direct write.
        status_path.write_text(payload, encoding="utf-8")
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass


def run_experiment_pipeline(
    exp_name: str,
    config_path: Path,
    *,
    runs_dir: Path,
    ready_dir: Path,
    default_author: str,
    param_label: str,
    force: bool = False,
    epochs_override: Optional[int] = None,
) -> str:
    """
    Execute prepare -> validate -> train -> evaluate -> export -> ready/ copy for one experiment.
    Returns one of: 'completed', 'skipped', 'failed'.
    """
    exp_dir = runs_dir / exp_name
    artifact_path = exp_dir / "artifacts" / "model.aidax"

    if not force and artifact_path.is_file() and _is_phase_complete(exp_dir, "export"):
        # Still ensure it is synced into ready/
        status, msg = aidax_sorter.process_file(
            artifact_path,
            ready_dir,
            default_author=default_author,
            param_label=param_label,
        )
        print(f"  ALREADY EXPORTED {exp_name} -> {msg}")
        return "skipped"

    started_at = datetime.now(timezone.utc).isoformat()
    try:
        if force or not _is_phase_complete(exp_dir, "prepare"):
            prep_extra = ["--force"] if force else []
            _run_core_phase("prepare", exp_dir, config_path=config_path, extra_args=prep_extra)

        # Always verify RTNeural deployability before spending GPU time
        _run_core_phase("validate", exp_dir, extra_args=["--require-deployable"])

        if force or not _is_phase_complete(exp_dir, "train"):
            train_extra: List[str] = []
            if force:
                train_extra.append("--restart")
            if epochs_override is not None:
                train_extra.extend(["--epochs", str(epochs_override)])
            _run_core_phase("train", exp_dir, extra_args=train_extra)

        if force or not _is_phase_complete(exp_dir, "evaluate"):
            _run_core_phase("evaluate", exp_dir)

        if force or not _is_phase_complete(exp_dir, "export") or not artifact_path.is_file():
            _run_core_phase("export", exp_dir)

        sort_status, sort_msg = aidax_sorter.process_file(
            artifact_path,
            ready_dir,
            default_author=default_author,
            param_label=param_label,
            force=force,
        )
        print(f"  SORT: {sort_msg}")
        esr, snr_db = _read_eval_metrics(exp_dir)
        _update_batch_status(runs_dir, exp_name, {
            "status": "completed",
            "started_at": started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "config": str(config_path),
            "artifact": str(artifact_path),
            "ready_status": sort_status,
            "esr": esr,
            "snr_db": snr_db,
        })
        return "completed"
    except Exception as exc:
        print(f"  ERROR in {exp_name}: {exc}")
        _update_batch_status(runs_dir, exp_name, {
            "status": "failed",
            "started_at": started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "config": str(config_path),
            "error": str(exc),
        })
        return "failed"


def _session_signature(session_dir: Path) -> Tuple[Tuple[str, int, int], ...]:
    """Snapshot file sizes and mtimes so --watch waits until file copies finish."""
    entries: List[Tuple[str, int, int]] = []
    for p in sorted(session_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in (".wav", ".json", ".csv"):
            try:
                st = p.stat()
                entries.append((p.name, st.st_size, st.st_mtime_ns))
            except OSError:
                pass
    return tuple(entries)


def sync_once(
    args: argparse.Namespace,
    *,
    stability_tracker: Optional[Dict[Path, Tuple[Tuple[Tuple[str, int, int], ...], float]]] = None,
) -> Dict[str, int]:
    workspace_root = Path.cwd()
    recordings_dir: Path = args.recordings_dir
    configs_dir: Path = args.configs_dir
    runs_dir: Path = args.runs_dir
    ready_dir: Path = args.ready_dir

    counts = {
        "sessions": 0,
        "configs_written": 0,
        "configs_unchanged": 0,
        "completed": 0,
        "skipped": 0,
        "failed": 0,
        "waiting_copy": 0,
    }

    session_dirs = discover_session_dirs(recordings_dir)
    if not session_dirs:
        return counts

    now = time.monotonic()
    for session_dir in session_dirs:
        # In watch mode, ensure files stopped growing/changing for --settle-seconds
        if stability_tracker is not None and args.settle_seconds > 0:
            sig = _session_signature(session_dir)
            prev = stability_tracker.get(session_dir)
            if prev is None or prev[0] != sig:
                stability_tracker[session_dir] = (sig, now)
                counts["waiting_copy"] += 1
                print(f"Waiting for files to settle in {session_dir} ({args.settle_seconds}s)...")
                continue
            if now - prev[1] < args.settle_seconds:
                counts["waiting_copy"] += 1
                continue

        plan = parse_session(
            session_dir,
            workspace_root=workspace_root,
            default_samplerates=args.samplerates,
            default_models=args.models,
            default_csv=args.default_csv,
            default_author=args.author,
            default_align=not args.no_align,
            recordings_dir=recordings_dir,
        )
        if plan is None:
            continue

        counts["sessions"] += 1
        print(
            f"\nSession: {plan.session_id} ({plan.model_type}, "
            f"{len(plan.datasets)} target(s), csv={plan.csv_path or 'auto 80/10/10'})"
        )

        configs_dir.mkdir(parents=True, exist_ok=True)
        for sr in plan.samplerates:
            for preset_name in plan.models:
                exp_name, config_doc = build_v1_config(plan, sr, preset_name)
                config_path = configs_dir / f"{exp_name}.json"
                serialized = json.dumps(config_doc, indent=2) + "\n"

                if config_path.is_file() and config_path.read_text(encoding="utf-8") == serialized:
                    counts["configs_unchanged"] += 1
                else:
                    if not args.dry_run:
                        config_path.write_text(serialized, encoding="utf-8")
                    counts["configs_written"] += 1
                    prefix = "[DRY-RUN] " if args.dry_run else ""
                    print(f"  {prefix}CONFIG: {config_path}")

                if args.run or args.watch:
                    if args.dry_run:
                        exp_dir = runs_dir / exp_name
                        done = (exp_dir / "artifacts" / "model.aidax").is_file() and _is_phase_complete(exp_dir, "export")
                        state_label = "SKIP (already exported)" if (done and not args.force) else "WOULD TRAIN & EXPORT"
                        print(f"  [DRY-RUN] {state_label}: {exp_name}")
                        counts["skipped" if (done and not args.force) else "completed"] += 1
                    else:
                        result = run_experiment_pipeline(
                            exp_name,
                            config_path,
                            runs_dir=runs_dir,
                            ready_dir=ready_dir,
                            default_author=args.author,
                            param_label=args.param_label,
                            force=args.force,
                            epochs_override=args.epochs,
                        )
                        counts[result] += 1

    return counts


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Auto-discover capture folders, generate aida-x-train v1 configs, and optionally train/export/sort them."
    )
    parser.add_argument(
        "--recordings-dir",
        type=Path,
        default=DEFAULT_RECORDINGS_DIR,
        help=f"Drop folder containing capture session subfolders (default: {DEFAULT_RECORDINGS_DIR}).",
    )
    parser.add_argument(
        "--configs-dir",
        type=Path,
        default=DEFAULT_CONFIGS_DIR,
        help=f"Output directory for generated schema v1 JSON configs (default: {DEFAULT_CONFIGS_DIR}).",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=DEFAULT_RUNS_DIR,
        help=f"Experiment runs directory (default: {DEFAULT_RUNS_DIR}).",
    )
    parser.add_argument(
        "--ready-dir",
        type=Path,
        default=DEFAULT_READY_DIR,
        help=f"Sorted ready/ output directory (default: {DEFAULT_READY_DIR}).",
    )
    parser.add_argument(
        "--samplerates",
        type=int,
        nargs="+",
        default=DEFAULT_SAMPLERATES,
        help="Target sample rates in Hz (default: 48000; e.g. --samplerates 44100 48000).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help=(
            "Model presets to generate/train (default: lstm20 lstm48 wavenet_a1). "
            f"Available: {', '.join(sorted(MODEL_PRESETS))} (plus legacy aliases like LSTM-16-1, GRU-12-1)."
        ),
    )
    parser.add_argument(
        "--default-csv",
        type=Path,
        default=None,
        help="Optional fallback Reaper region CSV when a session folder has no local .csv.",
    )
    parser.add_argument(
        "--author",
        default=DEFAULT_AUTHOR,
        help=f"Default author tag when metadata.json omits author (default: {DEFAULT_AUTHOR}).",
    )
    parser.add_argument(
        "--param-label",
        default="parametric",
        choices=("parametric", "conditional"),
        help="Modeltype label used when sorting parametric models into ready/ (default: parametric).",
    )
    parser.add_argument(
        "--no-align",
        action="store_true",
        help="Set model_config.align=false by default (can still be overridden in session metadata.json).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional epoch override passed to `core train` (useful for quick smoke tests).",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Run full batch pipeline (prepare -> validate -> train -> evaluate -> export -> ready/) for all pending configs.",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Continuously watch --recordings-dir and automatically process new capture folders as they arrive.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=10.0,
        help="Polling interval in seconds for --watch mode (default: 10).",
    )
    parser.add_argument(
        "--settle-seconds",
        type=float,
        default=5.0,
        help="Seconds files must stay unchanged before --watch starts processing (default: 5).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even already exported experiments and overwrite ready/ outputs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview discovered sessions, configs, and planned runs without writing or training.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Validate model preset names upfront
    try:
        args.models = [resolve_model_preset(m) for m in args.models]
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1

    if not args.recordings_dir.exists():
        if args.watch and not args.dry_run:
            args.recordings_dir.mkdir(parents=True, exist_ok=True)
            print(f"Created drop folder: {args.recordings_dir}")
        else:
            print(f"Recordings folder not found: {args.recordings_dir}")
            print("Create it and drop capture folders (each with input.wav + target WAVs) inside, or pass --recordings-dir.")
            return 1

    if args.watch:
        print(
            f"Watching {args.recordings_dir.resolve()} every {args.poll_interval:.0f}s "
            f"(settle={args.settle_seconds:.0f}s, models={args.models}, sr={args.samplerates}). "
            "Press Ctrl+C to stop."
        )
        stability_tracker: Dict[Path, Tuple[Tuple[Tuple[str, int, int], ...], float]] = {}
        try:
            while True:
                sync_once(args, stability_tracker=stability_tracker)
                time.sleep(max(1.0, args.poll_interval))
        except KeyboardInterrupt:
            print("\nWatcher stopped by user.")
            return 0

    counts = sync_once(args)
    print(
        "\nSummary: "
        f"sessions={counts['sessions']}, "
        f"configs_written={counts['configs_written']}, "
        f"configs_unchanged={counts['configs_unchanged']}, "
        f"completed={counts['completed']}, "
        f"skipped={counts['skipped']}, "
        f"failed={counts['failed']}"
    )
    return 1 if counts["failed"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
