#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RunPod Serverless handler for AidaDSP/aida-x-train.

Wraps the existing `core/` CLI pipeline (prepare -> validate -> train ->
evaluate -> export) so a single serverless GPU job produces a verified
RTNeural-compatible `.aidax` model file plus evaluation metrics.

Copyright (c) 2026 spunktsch / Aida DSP contributors
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

APP_ROOT = Path(os.environ.get("AIDAX_APP_ROOT", Path(__file__).resolve().parent))
CONFIGS_DIR = APP_ROOT / "configs"
CSV_DIR = APP_ROOT / "dataset" / "csv"

DEFAULT_CONFIG_PRESET = "snapshot_lstm16_1"
DEFAULT_CSV_PRESET = "aidax"

CSV_PRESETS: Dict[str, str] = {
    "aidax": "aidax_reference.csv",
    "nam_v1": "nam_v1_1_1.csv",
    "nam_v2": "nam_v2_0_0.csv",
    "nam_v3": "nam_v3_0_0.csv",
}

DOWNLOAD_TIMEOUT_SEC = int(os.environ.get("AIDAX_DOWNLOAD_TIMEOUT_SEC", "300"))
UPLOAD_TIMEOUT_SEC = int(os.environ.get("AIDAX_UPLOAD_TIMEOUT_SEC", "120"))
MAX_DOWNLOAD_BYTES = int(os.environ.get("AIDAX_MAX_DOWNLOAD_BYTES", str(200 * 1024 * 1024)))
DEFAULT_MODEL_LICENSE = "CC BY-NC 4.0"


class UserInputError(ValueError):
    """Error caused by invalid request input, config, or audio data (do not retry)."""


class InfraError(RuntimeError):
    """Transient or runtime failure during compute/network operations (safe to retry)."""


def _validate_http_url(url: Any, field_name: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise UserInputError(f"'{field_name}' must be a non-empty URL string.")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise UserInputError(f"'{field_name}' must be a valid http(s) URL.")
    return url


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


def build_config(
    job_input: Dict[str, Any],
    input_wav: Path,
    target_wav: Path,
    csv_path: Path,
) -> Dict[str, Any]:
    """Build a resolved schema-v1 experiment config dict from job input."""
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

    for section in ("model_config", "training", "metadata"):
        overrides = job_input.get(section)
        if overrides is None:
            continue
        if not isinstance(overrides, dict):
            raise UserInputError(f"'{section}' overrides must be a JSON object.")
        cfg.setdefault(section, {}).update(overrides)

    # Preserve default model license (CC BY-NC 4.0) unless explicitly overridden.
    meta = cfg.setdefault("metadata", {})
    meta.setdefault("license", DEFAULT_MODEL_LICENSE)

    params = cfg.setdefault("params", {"n": 0})
    params["datasets"] = [{"input": str(input_wav), "target": str(target_wav)}]
    params["csv"] = str(csv_path)
    return cfg


def _run_phase(args: List[str]) -> str:
    phase = args[0]
    cmd = ["python3", "-u", "-m", "core", *args]
    proc = subprocess.run(
        cmd,
        cwd=str(APP_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode != 0:
        tail = (proc.stdout or "")[-4000:]
        if phase in ("prepare", "validate"):
            raise UserInputError(f"Phase '{phase}' failed (exit {proc.returncode}):\n{tail}")
        raise InfraError(f"Phase '{phase}' failed (exit {proc.returncode}):\n{tail}")
    return proc.stdout or ""


def _error_response(error_type: str, message: str, job_id: Optional[str]) -> Dict[str, Any]:
    return {
        "status": "failed",
        "job_id": job_id,
        "error_type": error_type,
        "error": message,
    }


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    """RunPod Serverless entrypoint for a single training/export job."""
    job_input = job.get("input") or {}
    job_id = job_input.get("job_id") or job.get("id")
    timings: Dict[str, float] = {}

    try:
        input_url = _validate_http_url(job_input.get("input_url"), "input_url")
        target_url = _validate_http_url(job_input.get("target_url"), "target_url")

        csv_url = job_input.get("csv_url")
        if csv_url is not None:
            csv_url = _validate_http_url(csv_url, "csv_url")

        upload_url = job_input.get("upload_url")
        if upload_url is not None:
            upload_url = _validate_http_url(upload_url, "upload_url")

        metrics_upload_url = job_input.get("metrics_upload_url")
        if metrics_upload_url is not None:
            metrics_upload_url = _validate_http_url(metrics_upload_url, "metrics_upload_url")

        with tempfile.TemporaryDirectory(prefix="aidax_job_") as tmp:
            work = Path(tmp)
            input_wav = work / "input.wav"
            target_wav = work / "target.wav"
            exp_dir = work / "exp"
            cfg_path = work / "config.json"

            # 1. Download inputs
            t0 = time.monotonic()
            _download_file(input_url, input_wav)
            _download_file(target_url, target_wav)
            if csv_url:
                csv_path = work / "regions.csv"
                _download_file(csv_url, csv_path)
            else:
                csv_path = resolve_csv_preset(job_input.get("csv_preset"))
            timings["download"] = round(time.monotonic() - t0, 3)

            # 2. Build & persist resolved config
            cfg = build_config(job_input, input_wav, target_wav, csv_path)
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)

            # 3. Execute core CLI phases
            phases: List[tuple[str, List[str]]] = [
                ("prepare", ["prepare", "--config", str(cfg_path), "--experiment", str(exp_dir)]),
                ("validate", ["validate", "--experiment", str(exp_dir), "--require-deployable"]),
                ("train", ["train", "--experiment", str(exp_dir)]),
                ("evaluate", ["evaluate", "--experiment", str(exp_dir)]),
                ("export", ["export", "--experiment", str(exp_dir)]),
            ]
            for name, args in phases:
                t_phase = time.monotonic()
                _run_phase(args)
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
                    metrics = phases_state.get("evaluate", {})
                elif isinstance(state, dict):
                    metrics = state.get("evaluate", {})

            result: Dict[str, Any] = {
                "status": "completed",
                "job_id": job_id,
                "size_bytes": len(model_bytes),
                "metrics": metrics,
                "timings_sec": timings,
            }

            # 5. Upload artifacts or return inline
            if upload_url or metrics_upload_url:
                t_up = time.monotonic()
                if upload_url:
                    _upload_bytes(upload_url, model_bytes, content_type="application/json")
                    result["uploaded"] = True
                if metrics_upload_url:
                    metrics_bytes = json.dumps(
                        {"job_id": job_id, "metrics": metrics, "timings_sec": timings},
                        indent=2,
                    ).encode("utf-8")
                    _upload_bytes(metrics_upload_url, metrics_bytes, content_type="application/json")
                    result["metrics_uploaded"] = True
                timings["upload"] = round(time.monotonic() - t_up, 3)
            else:
                result["uploaded"] = False
                result["model_aidax"] = json.loads(model_bytes.decode("utf-8"))

            return result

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
