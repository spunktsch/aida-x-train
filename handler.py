#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RunPod Serverless handler (v1.1) for AidaDSP/aida-x-train.

Wraps the existing `core/` CLI pipeline (prepare -> validate -> train ->
evaluate -> export) so a single serverless GPU job produces a verified
RTNeural-compatible `.aidax` v1.2 model file plus evaluation metrics.

v1.1 capabilities (100% backward-compatible with v1.0 requests):
  - Line-buffered streaming execution via `subprocess.Popen` (`sys.executable`)
    emitting throttled RFC-8259 JSON progress payloads via
    `runpod.serverless.progress_update`.
  - Multi-dataset parametric training (`datasets[]` + ordered `param_names`,
    0..=2 parameters in `[0.0, 1.0]`).
  - Standard excitation `input_preset` (`aidax`, `nam_v1`, `nam_v2`, `nam_v3`)
    resolved from SHA-256 verified container cache or configurable mirror URLs,
    with automatic `csv_preset` alignment when omitted.
  - Decoupled `upload_url` and `metrics_upload_url` handling and recursive
    RFC-8259 non-finite float (`NaN`/`Infinity` -> `null`) sanitization.

Copyright (c) 2026 spunktsch / Aida DSP contributors
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

APP_ROOT = Path(os.environ.get("AIDAX_APP_ROOT", Path(__file__).resolve().parent))
CONFIGS_DIR = APP_ROOT / "configs"
CSV_DIR = APP_ROOT / "dataset" / "csv"
EXCITATION_DIR = Path(
    os.environ.get("AIDAX_EXCITATION_DIR", str(APP_ROOT / "dataset" / "excitations"))
)

SCHEMA_VERSION = 1
PHASE_ORDER = ("prepare", "validate", "train", "evaluate", "export")
MAX_PARAM_COUNT = 2

DEFAULT_CONFIG_PRESET = "snapshot_lstm16_1"
DEFAULT_CSV_PRESET = "aidax"

CSV_PRESETS: Dict[str, str] = {
    "aidax": "aidax_reference.csv",
    "nam_v1": "nam_v1_1_1.csv",
    "nam_v2": "nam_v2_0_0.csv",
    "nam_v3": "nam_v3_0_0.csv",
}

EXCITATION_PRESETS: Dict[str, Dict[str, str]] = {
    "aidax": {"filename": "aidax_reference.wav", "csv_preset": "aidax"},
    "nam_v1": {"filename": "nam_v1_1_1.wav", "csv_preset": "nam_v1"},
    "nam_v2": {"filename": "nam_v2_0_0.wav", "csv_preset": "nam_v2"},
    "nam_v3": {"filename": "nam_v3_0_0.wav", "csv_preset": "nam_v3"},
}

DOWNLOAD_TIMEOUT_SEC = int(os.environ.get("AIDAX_DOWNLOAD_TIMEOUT_SEC", "300"))
UPLOAD_TIMEOUT_SEC = int(os.environ.get("AIDAX_UPLOAD_TIMEOUT_SEC", "120"))
MAX_DOWNLOAD_BYTES = int(os.environ.get("AIDAX_MAX_DOWNLOAD_BYTES", str(200 * 1024 * 1024)))
PROGRESS_MIN_INTERVAL_SEC = float(os.environ.get("AIDAX_PROGRESS_INTERVAL_SEC", "2.0"))
DEFAULT_MODEL_LICENSE = "CC BY-NC 4.0"

EPOCH_RE = re.compile(
    r"epoch\s+(?P<epoch>\d+)/(?P<total>\d+)\s+"
    r"train\s+(?P<train>\S+)\s+"
    r"val\s+(?P<val>\S+)\s+"
    r"lr\s+(?P<lr>\S+)"
)


class UserInputError(ValueError):
    """Error caused by invalid request input, config, or audio data (do not retry)."""


class InfraError(RuntimeError):
    """Transient or runtime failure during compute/network operations (safe to retry)."""


def _safe_float(raw: Any) -> Optional[float]:
    """Parse a finite float; return None for bools, non-numbers, NaN, or +/-Inf."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for RFC-8259 JSON."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _emit_progress(job: Optional[Dict[str, Any]], payload: Dict[str, Any]) -> None:
    """Send a sanitized progress payload via runpod.serverless.progress_update.

    Silently no-ops when `job` is empty, `runpod` is not installed, or telemetry
    reporting raises so training is never disrupted.
    """
    if not job:
        return
    sanitized = _sanitize_json(payload)
    try:
        import runpod  # type: ignore

        serverless = getattr(runpod, "serverless", None)
        update_fn = getattr(serverless, "progress_update", None)
        if callable(update_fn):
            update_fn(job, sanitized)
    except Exception:
        pass


def _validate_http_url(url: Any, field_name: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise UserInputError(f"'{field_name}' must be a non-empty URL string.")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise UserInputError(f"'{field_name}' must be a valid http(s) URL.")
    return url


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _expected_excitation_sha256(key: str, filename: str, excitation_dir: Path) -> Optional[str]:
    env_val = os.environ.get(f"AIDAX_EXCITATION_SHA256_{key.upper()}")
    if env_val and env_val.strip():
        return env_val.strip().lower()

    manifest_path = excitation_dir / "sha256sums.json"
    if manifest_path.is_file():
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                sums = json.load(f)
        except Exception as exc:
            raise InfraError(f"Failed to read excitation SHA-256 manifest {manifest_path}: {exc}") from exc
        if isinstance(sums, dict):
            raw = sums.get(key) or sums.get(filename)
            if isinstance(raw, str) and raw.strip():
                return raw.strip().lower()
    return None


def _excitation_mirror_url(key: str) -> Optional[str]:
    env_url = os.environ.get(f"AIDAX_EXCITATION_URL_{key.upper()}")
    if env_url and env_url.strip():
        return env_url.strip()

    raw_map = os.environ.get("AIDAX_EXCITATION_URLS_JSON")
    if raw_map and raw_map.strip():
        try:
            parsed = json.loads(raw_map)
        except json.JSONDecodeError as exc:
            raise InfraError(f"Invalid AIDAX_EXCITATION_URLS_JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise InfraError("AIDAX_EXCITATION_URLS_JSON must be a JSON object.")
        val = parsed.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def resolve_input_preset(preset: Any, work_dir: Path) -> Tuple[Path, str]:
    """Resolve a standard excitation `input_preset` from container cache or mirror URL.

    Verifies SHA-256 whenever a digest is configured via `sha256sums.json` or
    `AIDAX_EXCITATION_SHA256_<PRESET>`. Unknown presets raise `UserInputError`;
    missing cache/mirror or checksum mismatches raise `InfraError`.
    """
    if not isinstance(preset, str) or not preset.strip():
        raise UserInputError(
            f"Invalid input_preset {preset!r}. Available: {', '.join(sorted(EXCITATION_PRESETS))}"
        )
    key = preset.strip().lower()
    info = EXCITATION_PRESETS.get(key)
    if info is None:
        raise UserInputError(
            f"Unknown input_preset {preset!r}. Available: {', '.join(sorted(EXCITATION_PRESETS))}"
        )

    filename = info["filename"]
    csv_preset = info["csv_preset"]
    excitation_dir = Path(EXCITATION_DIR)
    expected_sha256 = _expected_excitation_sha256(key, filename, excitation_dir)

    cached_path = (excitation_dir / filename).resolve()
    if cached_path.parent == excitation_dir.resolve() and cached_path.is_file():
        if expected_sha256 is not None:
            actual = _sha256_file(cached_path)
            if actual != expected_sha256:
                raise InfraError(
                    f"SHA-256 mismatch for cached input_preset '{key}': "
                    f"expected {expected_sha256}, got {actual}"
                )
        return cached_path, csv_preset

    mirror_url = _excitation_mirror_url(key)
    if not mirror_url:
        raise InfraError(
            f"Excitation preset '{key}' ({filename}) not found in {excitation_dir} "
            "and no mirror URL configured."
        )
    parsed = urlparse(mirror_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise InfraError(f"Configured mirror URL for input_preset '{key}' is invalid: {mirror_url!r}")

    dest = work_dir / f"preset_{key}.wav"
    _download_file(mirror_url, dest)
    if expected_sha256 is not None:
        actual = _sha256_file(dest)
        if actual != expected_sha256:
            dest.unlink(missing_ok=True)
            raise InfraError(
                f"SHA-256 mismatch for downloaded input_preset '{key}': "
                f"expected {expected_sha256}, got {actual}"
            )
    return dest, csv_preset


def resolve_config_preset(preset: Optional[str]) -> Path:
    """Resolve a config preset strictly inside `configs/` to prevent path traversal."""
    name = preset or DEFAULT_CONFIG_PRESET
    if not isinstance(name, str) or "/" in name or "\\" in name or ".." in name:
        raise UserInputError(f"Invalid config_preset: {name!r}")
    candidate = (CONFIGS_DIR / f"{name}.json").resolve()
    if candidate.parent != CONFIGS_DIR.resolve() or not candidate.is_file():
        available = sorted(p.stem for p in CONFIGS_DIR.glob("*.json"))
        raise UserInputError(
            f"Unknown config_preset {name!r}. Available: {', '.join(available)}"
        )
    return candidate


def resolve_csv_preset(preset: Optional[str]) -> Path:
    """Resolve a CSV preset strictly inside `dataset/csv/`."""
    if preset is not None and not isinstance(preset, str):
        raise UserInputError(f"Invalid csv_preset: {preset!r}")
    key = (preset or DEFAULT_CSV_PRESET).strip().lower()
    filename = CSV_PRESETS.get(key)
    if not filename:
        raise UserInputError(
            f"Unknown csv_preset {key!r}. Available: {', '.join(sorted(CSV_PRESETS))}"
        )
    candidate = (CSV_DIR / filename).resolve()
    if candidate.parent != CSV_DIR.resolve() or not candidate.is_file():
        raise InfraError(f"CSV preset file missing in container: {candidate}")
    return candidate


def _download_file(url: str, dest: Path, timeout: int = DOWNLOAD_TIMEOUT_SEC) -> int:
    """Stream an HTTP(S) download to `dest` with a hard byte limit."""
    import requests

    total = 0
    try:
        with requests.get(url, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            content_length = resp.headers.get("Content-Length")
            if content_length and content_length.isdigit():
                if int(content_length) > MAX_DOWNLOAD_BYTES:
                    raise UserInputError(
                        f"File exceeds maximum allowed size ({MAX_DOWNLOAD_BYTES} bytes)."
                    )
            with open(dest, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_BYTES:
                        raise UserInputError(
                            f"File exceeds maximum allowed size ({MAX_DOWNLOAD_BYTES} bytes)."
                        )
                    f.write(chunk)
    except UserInputError:
        raise
    except requests.RequestException as exc:
        raise InfraError(f"Download failed for {dest.name}: {exc}") from exc
    return total


def _upload_bytes(
    url: str,
    payload: bytes,
    content_type: str = "application/json",
    timeout: int = UPLOAD_TIMEOUT_SEC,
) -> None:
    import requests

    try:
        resp = requests.put(
            url,
            data=payload,
            headers={"Content-Type": content_type},
            timeout=timeout,
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise InfraError(f"Upload failed: {exc}") from exc


def _validate_param_names(raw: Any) -> List[str]:
    if not isinstance(raw, list):
        raise UserInputError("'param_names' must be a list of 0 to 2 parameter name strings.")
    if len(raw) > MAX_PARAM_COUNT:
        raise UserInputError(
            f"'param_names' supports at most {MAX_PARAM_COUNT} parameters, got {len(raw)}."
        )
    names: List[str] = []
    for idx, name in enumerate(raw):
        if not isinstance(name, str) or not name.strip():
            raise UserInputError(
                f"'param_names[{idx}]' must be a non-empty string, got {name!r}."
            )
        names.append(name)
    if len(set(names)) != len(names):
        raise UserInputError("'param_names' must not contain duplicate names.")
    return names


def _parse_datasets_spec(
    job_input: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Parse v1.0 single-pair or v1.1 multi-dataset parametric job input specs."""
    schema_version = job_input.get("schema_version")
    if schema_version is not None:
        if isinstance(schema_version, bool) or schema_version != SCHEMA_VERSION:
            raise UserInputError(
                f"Unsupported 'schema_version': {schema_version!r} (expected {SCHEMA_VERSION})."
            )

    top_input_url = job_input.get("input_url")
    top_input_preset = job_input.get("input_preset")
    top_target_url = job_input.get("target_url")
    raw_datasets = job_input.get("datasets")
    raw_param_names = job_input.get("param_names")

    if top_input_url is not None and top_input_preset is not None:
        raise UserInputError("Specify either 'input_url' or 'input_preset', not both.")

    if raw_datasets is not None and top_target_url is not None:
        raise UserInputError("Specify either 'datasets' or top-level 'target_url', not both.")

    if top_input_url is not None:
        top_input_url = _validate_http_url(top_input_url, "input_url")
    if top_input_preset is not None:
        if (
            not isinstance(top_input_preset, str)
            or top_input_preset.strip().lower() not in EXCITATION_PRESETS
        ):
            raise UserInputError(
                f"Unknown input_preset {top_input_preset!r}. "
                f"Available: {', '.join(sorted(EXCITATION_PRESETS))}"
            )
        top_input_preset = top_input_preset.strip().lower()

    if raw_datasets is None:
        # v1.0 snapshot request
        if raw_param_names is not None:
            param_names = _validate_param_names(raw_param_names)
            if param_names:
                raise UserInputError(
                    "'param_names' requires v1.1 'datasets' entries for parametric training."
                )
        target_url = _validate_http_url(top_target_url, "target_url")
        if top_input_url is None and top_input_preset is None:
            raise UserInputError("Either 'input_url' or 'input_preset' is required.")
        return (
            [
                {
                    "input_url": top_input_url,
                    "input_preset": top_input_preset,
                    "target_url": target_url,
                    "params": {},
                }
            ],
            [],
        )

    # v1.1 multi-dataset / parametric request
    if not isinstance(raw_datasets, list) or not raw_datasets:
        raise UserInputError("'datasets' must be a non-empty list of dataset objects.")

    if raw_param_names is not None:
        param_names = _validate_param_names(raw_param_names)
    else:
        first = raw_datasets[0]
        if isinstance(first, dict) and isinstance(first.get("params"), dict) and first["params"]:
            param_names = _validate_param_names(list(first["params"].keys()))
        else:
            param_names = []

    expected_keys = set(param_names)
    specs: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_datasets):
        if not isinstance(item, dict):
            raise UserInputError(f"datasets[{idx}] must be a JSON object.")

        item_target_url = _validate_http_url(
            item.get("target_url"), f"datasets[{idx}].target_url"
        )
        item_input_url = item.get("input_url")
        item_input_preset = item.get("input_preset")

        if item_input_url is not None and item_input_preset is not None:
            raise UserInputError(
                f"datasets[{idx}] must specify either 'input_url' or 'input_preset', not both."
            )

        if item_input_url is None and item_input_preset is None:
            item_input_url = top_input_url
            item_input_preset = top_input_preset

        if item_input_url is not None:
            item_input_url = _validate_http_url(item_input_url, f"datasets[{idx}].input_url")
        elif item_input_preset is not None:
            if (
                not isinstance(item_input_preset, str)
                or item_input_preset.strip().lower() not in EXCITATION_PRESETS
            ):
                raise UserInputError(
                    f"Unknown input_preset {item_input_preset!r} in datasets[{idx}]. "
                    f"Available: {', '.join(sorted(EXCITATION_PRESETS))}"
                )
            item_input_preset = item_input_preset.strip().lower()
        else:
            raise UserInputError(
                f"datasets[{idx}] must provide 'input_url' or 'input_preset' "
                "(or inherit one from the top-level request)."
            )

        raw_item_params = item.get("params")
        if raw_item_params is None:
            raw_item_params = {}
        if not isinstance(raw_item_params, dict):
            raise UserInputError(f"datasets[{idx}].params must be a JSON object.")

        if set(raw_item_params.keys()) != expected_keys:
            raise UserInputError(
                f"datasets[{idx}].params keys {sorted(raw_item_params.keys())} "
                f"do not match declared param_names {param_names}."
            )

        parsed_params: Dict[str, float] = {}
        for pname in param_names:
            val = raw_item_params[pname]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise UserInputError(
                    f"datasets[{idx}].params[{pname!r}] must be a finite number in [0.0, 1.0], "
                    f"got {val!r}."
                )
            fval = float(val)
            if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
                raise UserInputError(
                    f"datasets[{idx}].params[{pname!r}] must be a finite number in [0.0, 1.0], "
                    f"got {val!r}."
                )
            parsed_params[pname] = fval

        specs.append(
            {
                "input_url": item_input_url,
                "input_preset": item_input_preset,
                "target_url": item_target_url,
                "params": parsed_params,
            }
        )

    return specs, param_names


def build_config(
    job_input: Dict[str, Any],
    input_wav: Optional[Path] = None,
    target_wav: Optional[Path] = None,
    csv_path: Optional[Path] = None,
    *,
    resolved_datasets: Optional[List[Dict[str, Any]]] = None,
    param_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Build a resolved schema-v1 experiment config dict from job input.

    Supports both legacy 4-positional-argument calls `(job_input, input_wav,
    target_wav, csv_path)` and v1.1 multi-dataset calls via `resolved_datasets`
    and `param_names`.
    """
    raw_cfg = job_input.get("config")
    if raw_cfg is not None:
        if not isinstance(raw_cfg, dict):
            raise UserInputError("'config' must be a JSON object.")
        cfg = copy.deepcopy(raw_cfg)
    else:
        cfg_file = resolve_config_preset(job_input.get("config_preset"))
        with open(cfg_file, "r", encoding="utf-8") as f:
            cfg = json.load(f)

    cfg.setdefault("version", 1)

    user_model_override = job_input.get("model_config")
    for section in ("model_config", "training", "metadata"):
        overrides = job_input.get(section)
        if overrides is None:
            continue
        if not isinstance(overrides, dict):
            raise UserInputError(f"'{section}' overrides must be a JSON object.")
        cfg.setdefault(section, {}).update(overrides)

    # Preserve default model license (CC BY-NC 4.0) unless explicitly overridden.
    meta = cfg.setdefault("metadata", {})
    raw_license = meta.get("license")
    if not isinstance(raw_license, str) or not raw_license.strip():
        meta["license"] = DEFAULT_MODEL_LICENSE

    params = cfg.setdefault("params", {"n": 0})
    if resolved_datasets is not None:
        ordered_names = _validate_param_names(param_names or [])
        n_params = len(ordered_names)
        params["n"] = n_params
        params["datasets"] = copy.deepcopy(resolved_datasets)
        if ordered_names:
            params["param_names"] = list(ordered_names)
        else:
            params.pop("param_names", None)
    else:
        if input_wav is None or target_wav is None:
            raise UserInputError("build_config requires either resolved_datasets or (input_wav, target_wav).")
        n_params = 0
        params["n"] = 0
        params.pop("param_names", None)
        params["datasets"] = [{"input": str(input_wav), "target": str(target_wav)}]

    if csv_path is not None:
        params["csv"] = str(csv_path)

    # Synchronize WaveNet first-array input_size with 1 + n_params so snapshot
    # WaveNet presets work cleanly with parametric datasets (and detect explicit mismatches).
    mc = cfg.get("model_config")
    if isinstance(mc, dict):
        arch = str(mc.get("architecture") or mc.get("model") or "").lower()
        layers = mc.get("layers")
        expected_input_size = 1 + n_params
        if arch == "wavenet" and isinstance(layers, list) and layers and isinstance(layers[0], dict):
            explicit_layers = (
                isinstance(user_model_override, dict)
                and isinstance(user_model_override.get("layers"), list)
                and bool(user_model_override["layers"])
                and isinstance(user_model_override["layers"][0], dict)
                and "input_size" in user_model_override["layers"][0]
            )
            current_in = layers[0].get("input_size")
            if explicit_layers and current_in != expected_input_size:
                raise UserInputError(
                    f"WaveNet layers[0].input_size ({current_in}) does not match "
                    f"1 + len(param_names) ({expected_input_size})."
                )
            layers[0]["input_size"] = expected_input_size

    return cfg


def _run_phase(
    args: List[str],
    *,
    job: Optional[Dict[str, Any]] = None,
    phase_index: int = 1,
    phase_total: int = len(PHASE_ORDER),
    job_start: Optional[float] = None,
    validation_metric: str = "loss",
    min_interval_sec: Optional[float] = None,
) -> str:
    """Run one `core` CLI phase with line-buffered streaming and throttled progress updates."""
    phase = args[0]
    cmd = [sys.executable, "-u", "-m", "core", *args]
    t_start = job_start if job_start is not None else time.monotonic()
    interval = (
        PROGRESS_MIN_INTERVAL_SEC if min_interval_sec is None else float(min_interval_sec)
    )

    now = time.monotonic()
    last_emit = now
    _emit_progress(
        job,
        {
            "schema_version": SCHEMA_VERSION,
            "phase": phase,
            "phase_index": phase_index,
            "phase_total": phase_total,
            "epoch": None,
            "total_epochs": None,
            "train_loss": None,
            "val_metric": None,
            "val_esr": None,
            "best_esr": None,
            "elapsed_sec": round(max(0.0, now - t_start), 3),
            "eta_sec": None,
        },
    )

    proc = subprocess.Popen(
        cmd,
        cwd=str(APP_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    output_lines: List[str] = []
    train_start = time.monotonic()
    best_esr: Optional[float] = None

    assert proc.stdout is not None
    for line in proc.stdout:
        output_lines.append(line)
        if phase == "train":
            match = EPOCH_RE.search(line)
            if match:
                epoch = int(match.group("epoch"))
                total_epochs = int(match.group("total"))
                train_loss = _safe_float(match.group("train"))
                val_metric = _safe_float(match.group("val"))
                val_esr = val_metric if validation_metric == "esr" else None
                if val_esr is not None and (best_esr is None or val_esr < best_esr):
                    best_esr = val_esr

                now = time.monotonic()
                is_final_epoch = total_epochs > 0 and epoch >= total_epochs
                if is_final_epoch or (now - last_emit) >= interval:
                    last_emit = now
                    elapsed_sec = round(max(0.0, now - t_start), 3)
                    train_elapsed = max(0.0, now - train_start)
                    eta_sec: Optional[float] = None
                    if epoch > 0 and total_epochs >= epoch:
                        eta_sec = round(
                            max(0.0, (train_elapsed / epoch) * (total_epochs - epoch)),
                            3,
                        )
                    _emit_progress(
                        job,
                        {
                            "schema_version": SCHEMA_VERSION,
                            "phase": phase,
                            "phase_index": phase_index,
                            "phase_total": phase_total,
                            "epoch": epoch,
                            "total_epochs": total_epochs,
                            "train_loss": train_loss,
                            "val_metric": val_metric,
                            "val_esr": val_esr,
                            "best_esr": best_esr,
                            "elapsed_sec": elapsed_sec,
                            "eta_sec": eta_sec,
                        },
                    )

    proc.wait()
    full_output = "".join(output_lines)
    if proc.returncode != 0:
        tail = full_output[-4000:]
        if phase in ("prepare", "validate"):
            raise UserInputError(f"Phase '{phase}' failed (exit {proc.returncode}):\n{tail}")
        raise InfraError(f"Phase '{phase}' failed (exit {proc.returncode}):\n{tail}")
    return full_output


def _invoke_run_phase(
    args: List[str],
    *,
    job: Dict[str, Any],
    phase_index: int,
    phase_total: int,
    job_start: float,
    validation_metric: str,
) -> str:
    """Invoke `_run_phase` with telemetry kwargs while remaining compatible with 1-arg test mocks."""
    target = getattr(_run_phase, "side_effect", None)
    inspect_fn = target if callable(target) else _run_phase
    try:
        sig = inspect.signature(inspect_fn)
        has_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD or p.name == "job"
            for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        has_kwargs = True

    if has_kwargs:
        return _run_phase(
            args,
            job=job,
            phase_index=phase_index,
            phase_total=phase_total,
            job_start=job_start,
            validation_metric=validation_metric,
        )
    return _run_phase(args)


def _error_response(error_type: str, message: str, job_id: Optional[str]) -> Dict[str, Any]:
    return _sanitize_json(
        {
            "status": "failed",
            "job_id": job_id,
            "error_type": error_type,
            "error": message,
        }
    )


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    """RunPod Serverless entrypoint for a single training/export job."""
    job_input = job.get("input") or {}
    if not isinstance(job_input, dict):
        return _error_response("user_error", "'input' must be a JSON object.", job.get("id"))
    raw_input_job_id = job_input.get("job_id")
    if raw_input_job_id is not None and not isinstance(raw_input_job_id, str):
        fallback_id = job.get("id") if isinstance(job.get("id"), str) else None
        return _error_response("user_error", "'job_id' must be a string or null.", fallback_id)
    fallback_id = job.get("id") if isinstance(job.get("id"), str) else None
    job_id = raw_input_job_id or fallback_id
    timings: Dict[str, float] = {}
    job_start = time.monotonic()

    try:
        dataset_specs, param_names = _parse_datasets_spec(job_input)

        csv_url = job_input.get("csv_url")
        if csv_url is not None:
            csv_url = _validate_http_url(csv_url, "csv_url")
        csv_preset_raw = job_input.get("csv_preset")

        upload_url = job_input.get("upload_url")
        if upload_url is not None:
            upload_url = _validate_http_url(upload_url, "upload_url")

        metrics_upload_url = job_input.get("metrics_upload_url")
        if metrics_upload_url is not None:
            metrics_upload_url = _validate_http_url(metrics_upload_url, "metrics_upload_url")

        with tempfile.TemporaryDirectory(prefix="aidax_job_") as tmp:
            work = Path(tmp)
            exp_dir = work / "exp"
            cfg_path = work / "config.json"

            # 1. Download / resolve inputs
            t0 = time.monotonic()
            preset_cache: Dict[str, Tuple[Path, str]] = {}
            input_url_cache: Dict[str, Path] = {}
            used_csv_presets: List[str] = []
            resolved_datasets: List[Dict[str, Any]] = []

            for idx, spec in enumerate(dataset_specs):
                if spec["input_preset"] is not None:
                    pkey = spec["input_preset"]
                    if pkey not in preset_cache:
                        preset_cache[pkey] = resolve_input_preset(pkey, work)
                    in_path, inferred_csv_preset = preset_cache[pkey]
                    used_csv_presets.append(inferred_csv_preset)
                else:
                    in_url = spec["input_url"]
                    if in_url not in input_url_cache:
                        in_dest = work / (
                            "input.wav" if len(dataset_specs) == 1 else f"input_{idx}.wav"
                        )
                        _download_file(in_url, in_dest)
                        input_url_cache[in_url] = in_dest
                    in_path = input_url_cache[in_url]

                tg_dest = work / (
                    "target.wav" if len(dataset_specs) == 1 else f"target_{idx}.wav"
                )
                _download_file(spec["target_url"], tg_dest)

                entry: Dict[str, Any] = {"input": str(in_path), "target": str(tg_dest)}
                if spec["params"]:
                    entry["params"] = dict(spec["params"])
                resolved_datasets.append(entry)

            if csv_url:
                csv_path = work / "regions.csv"
                _download_file(csv_url, csv_path)
            elif csv_preset_raw is not None:
                csv_path = resolve_csv_preset(csv_preset_raw)
            else:
                distinct_presets = sorted(set(used_csv_presets))
                if len(distinct_presets) > 1:
                    raise UserInputError(
                        "Multiple distinct 'input_preset' values used "
                        f"({', '.join(distinct_presets)}); specify an explicit 'csv_preset' or 'csv_url'."
                    )
                inferred = (
                    distinct_presets[0]
                    if len(distinct_presets) == 1 and len(used_csv_presets) == len(dataset_specs)
                    else None
                )
                csv_path = resolve_csv_preset(inferred)

            timings["download"] = round(time.monotonic() - t0, 3)

            # 2. Build & persist resolved config
            cfg = build_config(
                job_input,
                csv_path=csv_path,
                resolved_datasets=resolved_datasets,
                param_names=param_names,
            )
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2, allow_nan=False)

            validation_metric = str(
                (cfg.get("training") or {}).get("validation_metric", "loss")
            ).lower()

            # 3. Execute core CLI phases with live progress streaming
            phases: List[Tuple[str, List[str]]] = [
                ("prepare", ["prepare", "--config", str(cfg_path), "--experiment", str(exp_dir)]),
                ("validate", ["validate", "--experiment", str(exp_dir), "--require-deployable"]),
                ("train", ["train", "--experiment", str(exp_dir)]),
                ("evaluate", ["evaluate", "--experiment", str(exp_dir)]),
                ("export", ["export", "--experiment", str(exp_dir)]),
            ]
            phase_total = len(phases)
            for idx, (name, args) in enumerate(phases, start=1):
                t_phase = time.monotonic()
                _invoke_run_phase(
                    args,
                    job=job,
                    phase_index=idx,
                    phase_total=phase_total,
                    job_start=job_start,
                    validation_metric=validation_metric,
                )
                timings[name] = round(time.monotonic() - t_phase, 3)

            # 4. Collect artifact & evaluation metrics
            model_path = exp_dir / "artifacts" / "model.aidax"
            if not model_path.is_file():
                raise InfraError("Export completed, but artifacts/model.aidax was not produced.")
            model_bytes = model_path.read_bytes()

            metrics: Dict[str, Any] = {}
            state_path = exp_dir / "state.json"
            if state_path.is_file():
                with open(state_path, "r", encoding="utf-8") as f:
                    state = json.load(f)
                phases_state = state.get("phases") if isinstance(state, dict) else None
                if isinstance(phases_state, dict):
                    metrics = phases_state.get("evaluate", {}) or {}
                elif isinstance(state, dict):
                    metrics = state.get("evaluate", {}) or {}

            sanitized_metrics = _sanitize_json(metrics)
            result: Dict[str, Any] = {
                "status": "completed",
                "job_id": job_id,
                "size_bytes": len(model_bytes),
                "uploaded": False,
                "metrics_uploaded": False,
                "metrics": sanitized_metrics,
                "timings_sec": timings,
            }

            # 5. Upload artifacts (decoupled upload_url & metrics_upload_url) or return inline
            t_up: Optional[float] = None
            if upload_url:
                t_up = time.monotonic()
                _upload_bytes(upload_url, model_bytes, content_type="application/json")
                result["uploaded"] = True
            else:
                result["uploaded"] = False
                result["model_aidax"] = _sanitize_json(json.loads(model_bytes.decode("utf-8")))

            if metrics_upload_url:
                if t_up is None:
                    t_up = time.monotonic()
                metrics_payload = _sanitize_json(
                    {"job_id": job_id, "metrics": sanitized_metrics, "timings_sec": timings}
                )
                metrics_bytes = json.dumps(
                    metrics_payload, indent=2, allow_nan=False
                ).encode("utf-8")
                _upload_bytes(metrics_upload_url, metrics_bytes, content_type="application/json")
                result["metrics_uploaded"] = True

            if t_up is not None:
                timings["upload"] = round(time.monotonic() - t_up, 3)

            return _sanitize_json(result)

    except UserInputError as exc:
        return _error_response("user_error", str(exc), job_id)
    except InfraError as exc:
        return _error_response("infra_error", str(exc), job_id)
    except Exception as exc:  # pragma: no cover - safety net for worker stability
        return _error_response("infra_error", f"Unexpected error: {exc}", job_id)


if __name__ == "__main__":
    import runpod

    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    runpod.serverless.start({"handler": handler})
