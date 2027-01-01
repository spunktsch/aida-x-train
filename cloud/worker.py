#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Serial FIFO Edge Impulse GPU training worker for AIDA-X Cloud Studio.

Executes one job at a time against the shared Edge Impulse project so test
users need no personal Edge Impulse account or API key. Reuses core/, ei/,
updated_capture_files.py, and rename_and_copy_aidax.py directly.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import rename_and_copy_aidax as aidax_sorter
import updated_capture_files as ucf

from .storage import StorageBackend
from .store import JobStore

TIER_TO_PRESET = {
    "light": "lstm12",
    "standard": "lstm16",
    "high": "lstm20",
    "desktop": "lstm40",
}

_EPOCH_RE = re.compile(
    r"epoch\s+(\d+)/(\d+)\s+train\s+([0-9.eE+-]+|nan)\s+val\s+([0-9.eE+-]+|nan)\s+lr\s+([0-9.eE+-]+)"
)
_UPLOAD_RE = re.compile(r"Uploaded\s+(\d+)/(\d+)")
_JOB_ID_RE = re.compile(r"Job started:\s*id=(\d+)")


def _fmt_dur(sec: float) -> str:
    s = max(0, int(round(sec)))
    if s < 60:
        return f"{s} s"
    return f"{s // 60}m {s % 60:02d}s"


def _split_gear_name(raw_name: str) -> tuple[str, str]:
    cleaned = " ".join(raw_name.strip().split())
    if not cleaned:
        return "Custom", "Amp"
    parts = cleaned.split(" ", 1)
    if len(parts) == 1:
        return parts[0], parts[0]
    return parts[0], parts[1]


class TrainingWorker:
    def __init__(self, store: JobStore, storage: StorageBackend, work_root: Path):
        self.store = store
        self.storage = storage
        self.work_root = work_root.resolve()
        self.work_root.mkdir(parents=True, exist_ok=True)
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._active_proc_lock = threading.Lock()
        self._active_proc: Optional[subprocess.Popen] = None
        self._active_job_id: Optional[str] = None
        self._thread = threading.Thread(target=self._loop, name="aida-x-ei-worker", daemon=True)

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def notify(self) -> None:
        self._wake.set()

    def cancel_job(self, job_id: str) -> bool:
        doc = self.store.get_job(job_id)
        if doc is None:
            return False

        def _mark(d: Dict[str, Any]) -> None:
            d["cancel_requested"] = True
            if d["status"] in ("draft", "queued"):
                d["status"] = "cancelled"
                d["phase"] = "cancelled"

        updated = self.store.update_job(job_id, _mark)
        ei_job_id = (updated or {}).get("progress", {}).get("ei_job_id")

        with self._active_proc_lock:
            if self._active_job_id == job_id and self._active_proc is not None:
                try:
                    self._active_proc.terminate()
                except OSError:
                    pass

        # Best-effort cancellation on Edge Impulse side if a cloud job ID exists
        if ei_job_id and os.environ.get("EI_STUDIO_API_KEY"):
            try:
                subprocess.run(
                    [sys.executable, "-m", "ei.cli", "cancel", "--job-id", str(ei_job_id), "-y"],
                    cwd=str(ROOT),
                    capture_output=True,
                    timeout=20,
                    check=False,
                )
            except Exception:
                pass
        return True

    def _is_cancelled(self, job_id: str) -> bool:
        doc = self.store.get_job(job_id)
        return bool(doc and (doc.get("cancel_requested") or doc.get("status") == "cancelled"))

    def _append_log(self, job_id: str, line: str) -> None:
        clean = line.rstrip()
        if not clean:
            return
        # Never accidentally log API keys
        key = os.environ.get("EI_STUDIO_API_KEY", "")
        if key and key in clean:
            clean = clean.replace(key, "ei_***REDACTED***")

        def _mut(d: Dict[str, Any]) -> None:
            logs: List[str] = d.setdefault("logs", [])
            logs.append(clean)
            if len(logs) > 80:
                del logs[:-80]

        self.store.update_job(job_id, _mut)

    def _run_step_cmd(
        self,
        job_id: str,
        cmd: Sequence[str],
        *,
        on_line=None,
    ) -> int:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(
            list(cmd),
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        with self._active_proc_lock:
            self._active_proc = proc
        try:
            assert proc.stdout is not None
            for raw in proc.stdout:
                if self._is_cancelled(job_id):
                    proc.terminate()
                    break
                line = raw.rstrip()
                self._append_log(job_id, line)
                if on_line is not None:
                    on_line(line)
            return proc.wait()
        finally:
            with self._active_proc_lock:
                self._active_proc = None

    def _build_experiment_config(self, job_id: str, upload_dir: Path, cfg_in: Dict[str, Any], exp_dir: Path) -> Path:
        tier = str(cfg_in.get("quality", "high")).lower()
        preset_name = TIER_TO_PRESET.get(tier, "lstm20")
        instrument = str(cfg_in.get("instrument", "guitar")).lower()
        gear_make, gear_model = _split_gear_name(str(cfg_in.get("gear_name", "Custom Amp")))
        channel = str(cfg_in.get("channel", "Main")).strip() or "Main"
        gear_type = str(cfg_in.get("gear_type", "Full Rig")).strip() or "Full Rig"
        license_str = str(cfg_in.get("license", "CC BY-NC 4.0")).strip() or "CC BY-NC 4.0"
        author = str(cfg_in.get("author", "AIDADSP")).strip() or "AIDADSP"
        align_mode = str(cfg_in.get("align", "auto")).lower()
        align_flag = align_mode != "off"

        # Write session metadata.json so updated_capture_files.parse_session builds exact v1 config
        session_meta = {
            "gear_make": gear_make,
            "gear_model": gear_model,
            "channel": channel,
            "geartype": gear_type,
            "author": author,
            "license": license_str,
            "align": align_flag,
            "samplerates": [48000],
            "models": [preset_name],
        }
        (upload_dir / "metadata.json").write_text(json.dumps(session_meta, indent=2), encoding="utf-8")

        plan = ucf.parse_session(
            upload_dir,
            workspace_root=ROOT,
            default_samplerates=[48000],
            default_models=[preset_name],
            default_csv=None,
            default_author=author,
            default_align=align_flag,
            recordings_dir=upload_dir.parent,
        )
        if plan is None:
            raise RuntimeError("Uploaded files must include input.wav and at least one target WAV.")

        _, config_doc = ucf.build_v1_config(plan, 48000, preset_name)
        config_doc["version"] = 1
        config_doc["model_config"]["pre_filt"] = "cwlp" if instrument == "bass" else "awlp"
        config_doc["model_config"]["loss_functions"] = {"esr": 0.75, "dc": 0.25}
        config_doc["model_config"]["align"] = align_flag
        config_doc["training"]["scheduler_patience"] = 20

        raw_epochs = cfg_in.get("epochs")
        if raw_epochs is not None:
            try:
                ep = int(raw_epochs)
                if 5 <= ep <= 500:
                    config_doc["training"]["epochs"] = ep
            except (TypeError, ValueError):
                pass

        exp_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = exp_dir / "config.json"
        cfg_path.write_text(json.dumps(config_doc, indent=2) + "\n", encoding="utf-8")
        return cfg_path

    def _finalize_artifacts(
        self,
        job_id: str,
        exp_dir: Path,
        cfg_path: Path,
        artifacts_dir: Path,
    ) -> Dict[str, Any]:
        aidax_path = artifacts_dir / "model.aidax"
        if not aidax_path.is_file():
            raise RuntimeError("Training completed but model.aidax was not produced.")

        # Validate strict JSON and 0 NaN/Inf weights
        data = aidax_sorter.load_and_validate_aidax(aidax_path)
        cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8"))

        # Load metrics.json if downloaded from Edge Impulse
        metrics_path = artifacts_dir / "metrics.json"
        metrics: Dict[str, Any] = {}
        if metrics_path.is_file():
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            except Exception:
                metrics = {}

        # Patch real user gear metadata & evaluation metrics into exported .aidax
        md = dict(data.get("metadata") or {})
        cfg_md = dict(cfg_doc.get("metadata") or {})
        md.update(cfg_md)
        md.setdefault("license", "CC BY-NC 4.0")
        md["samplerate"] = int(cfg_doc.get("model_config", {}).get("samplerate", 48000))
        if isinstance(metrics.get("esr"), (int, float)):
            md["esr"] = float(metrics["esr"])
        if isinstance(metrics.get("snr_db"), (int, float)):
            md["snr_db"] = float(metrics["snr_db"])
        data["metadata"] = md
        aidax_path.write_text(json.dumps(data), encoding="utf-8")

        # Re-validate after metadata patch and compute canonical filename
        validated = aidax_sorter.load_and_validate_aidax(aidax_path)
        info = aidax_sorter.extract_model_info(
            validated,
            aidax_path,
            default_author=str(md.get("author") or "AIDADSP"),
        )
        canonical_filename = info.filename()

        stored_refs: Dict[str, str] = {}
        stored_refs["model"] = self.storage.save_artifact(job_id, "model", aidax_path, canonical_filename)

        for kind, fname in (
            ("preview_target", "preview_target.wav"),
            ("preview_pred", "preview_pred.wav"),
            ("spectral_snr", "spectral_snr.png"),
            ("metrics", "metrics.json"),
        ):
            src = artifacts_dir / fname
            if src.is_file():
                stored_refs[kind] = self.storage.save_artifact(job_id, kind, src, fname)

        spectral = metrics.get("spectral_snr") if isinstance(metrics.get("spectral_snr"), dict) else {}
        bands = []
        for b in spectral.get("bands") or []:
            if isinstance(b, dict):
                bands.append(
                    {
                        "name": str(b.get("name", "")).split(" (", 1)[0],
                        "range": f"{b.get('fmin', 0)}–{b.get('fmax', 0)} Hz",
                        "targetPct": float(b.get("target_power_pct", 0.0)),
                        "errorPct": float(b.get("error_power_pct", 0.0)),
                        "snrDb": float(b.get("snr_db", 0.0)),
                    }
                )

        return {
            "esr": float(metrics.get("esr")) if isinstance(metrics.get("esr"), (int, float)) else None,
            "snr_db": float(metrics.get("snr_db")) if isinstance(metrics.get("snr_db"), (int, float)) else None,
            "passband_snr_db": float(spectral.get("passband_snr_db"))
            if isinstance(spectral.get("passband_snr_db"), (int, float))
            else None,
            "dc": float(metrics.get("dc")) if isinstance(metrics.get("dc"), (int, float)) else 0.0,
            "arch": info.arch_tag,
            "quality": info.quality,
            "modeltype": info.modeltype,
            "license": str(md.get("license", "CC BY-NC 4.0")),
            "canonical_filename": canonical_filename,
            "bands": bands,
            "artifacts": stored_refs,
        }

    def _run_dry_mode(self, job_id: str, exp_dir: Path, cfg_path: Path) -> None:
        """Fast local test mode (only when CLOUD_DRY_RUN=1) verifying the full job lifecycle."""
        demo_dir = ROOT / "runs" / "ei_vox_ac30_normal_lstm20" / "artifacts"
        art_dir = exp_dir / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("model.aidax", "preview_target.wav", "preview_pred.wav", "spectral_snr.png", "metrics.json"):
            src = demo_dir / fname
            if src.is_file():
                shutil.copy2(src, art_dir / fname)

        for phase, pct, dur in (("prepare", 15, "2 s"), ("upload", 30, "3 s"), ("features", 40, "2 s"), ("train", 88, "5 s")):
            if self._is_cancelled(job_id):
                return
            self.store.update_job(
                job_id,
                lambda d, p=phase, pc=pct, du=dur: (
                    d.__setitem__("phase", p),
                    d["progress"].__setitem__("percent", pc),
                    d["progress"]["phase_durations"].__setitem__(p, du),
                ),
            )
            time.sleep(0.25)

        result = self._finalize_artifacts(job_id, exp_dir, cfg_path, art_dir)
        self.store.update_job(
            job_id,
            lambda d: (
                d.__setitem__("status", "completed"),
                d.__setitem__("phase", "done"),
                d["progress"].__setitem__("percent", 100),
                d.__setitem__("result", result),
            ),
        )

    def _process_job(self, job_id: str) -> None:
        doc = self.store.get_job(job_id)
        if doc is None or doc.get("cancel_requested"):
            return

        with self._active_proc_lock:
            self._active_job_id = job_id

        exp_dir = self.work_root / job_id / "exp"
        upload_dir = self.work_root / job_id / "uploads"

        try:
            self.store.update_job(
                job_id,
                lambda d: (d.__setitem__("status", "running"), d.__setitem__("phase", "prepare"), d["progress"].__setitem__("percent", 3)),
            )

            self.storage.materialize_uploads(job_id, upload_dir)
            cfg_path = self._build_experiment_config(job_id, upload_dir, doc.get("config") or {}, exp_dir)
            cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8"))
            total_epochs = int(cfg_doc["training"]["epochs"])
            self.store.update_job(job_id, lambda d: d["progress"].__setitem__("total_epochs", total_epochs))

            if os.environ.get("CLOUD_DRY_RUN") == "1":
                self._run_dry_mode(job_id, exp_dir, cfg_path)
                return

            if not os.environ.get("EI_STUDIO_API_KEY"):
                raise RuntimeError("Server EI_STUDIO_API_KEY is not configured.")

            # 1. Configure impulse & ensure GPU
            t0 = time.monotonic()
            for sub in (
                [sys.executable, "-u", "-m", "ei.cli", "configure-impulse", "--config", str(cfg_path)],
                [sys.executable, "-u", "-m", "ei.cli", "set-processor", "gpu"],
                [sys.executable, "-u", "-m", "ei.cli", "prepare", "--config", str(cfg_path), "--experiment", str(exp_dir)],
            ):
                rc = self._run_step_cmd(job_id, sub)
                if self._is_cancelled(job_id):
                    return
                if rc != 0:
                    raise RuntimeError(f"Prepare phase failed (exit {rc}).")

            prep_dur = _fmt_dur(time.monotonic() - t0)
            self.store.update_job(
                job_id,
                lambda d: (
                    d.__setitem__("phase", "upload"),
                    d["progress"].__setitem__("percent", 12),
                    d["progress"]["phase_durations"].__setitem__("prepare", prep_dur),
                ),
            )

            # 2. Upload CBOR windows
            t0 = time.monotonic()

            def _on_upload_line(line: str) -> None:
                m = _UPLOAD_RE.search(line)
                if m:
                    done_n, tot_n = int(m.group(1)), max(1, int(m.group(2)))
                    upload_pct = min(100, int(round(100.0 * done_n / tot_n)))
                    pct = 12 + int(round(13.0 * done_n / tot_n))
                    self.store.update_job(
                        job_id,
                        lambda d: (
                            d["progress"].__setitem__("percent", min(25, pct)),
                            d["progress"].__setitem__("upload_percent", upload_pct),
                        ),
                    )

            rc = self._run_step_cmd(
                job_id,
                [sys.executable, "-u", "-m", "ei.cli", "upload", "--experiment", str(exp_dir)],
                on_line=_on_upload_line,
            )
            if self._is_cancelled(job_id):
                return
            if rc != 0:
                raise RuntimeError(f"Edge Impulse upload failed (exit {rc}).")

            up_dur = _fmt_dur(time.monotonic() - t0)
            self.store.update_job(
                job_id,
                lambda d: (
                    d.__setitem__("phase", "features"),
                    d["progress"].__setitem__("percent", 26),
                    d["progress"]["phase_durations"].__setitem__("upload", up_dur),
                ),
            )

            # 3. Generate DSP features
            t0 = time.monotonic()
            rc = self._run_step_cmd(job_id, [sys.executable, "-u", "-m", "ei.cli", "generate-features"])
            if self._is_cancelled(job_id):
                return
            if rc != 0:
                raise RuntimeError(f"Feature generation failed (exit {rc}).")

            feat_dur = _fmt_dur(time.monotonic() - t0)
            self.store.update_job(
                job_id,
                lambda d: (
                    d.__setitem__("phase", "train"),
                    d["progress"].__setitem__("percent", 32),
                    d["progress"]["phase_durations"].__setitem__("features", feat_dur),
                ),
            )

            # 4. Launch & poll GPU training
            t0 = time.monotonic()
            captured_ei_job: Dict[str, Optional[str]] = {"id": None}

            def _on_train_start_line(line: str) -> None:
                m = _JOB_ID_RE.search(line)
                if m:
                    captured_ei_job["id"] = m.group(1)
                    self.store.update_job(job_id, lambda d: d["progress"].__setitem__("ei_job_id", int(m.group(1))))

            rc = self._run_step_cmd(
                job_id,
                [sys.executable, "-u", "-m", "ei.cli", "train", "--config", str(cfg_path)],
                on_line=_on_train_start_line,
            )
            if self._is_cancelled(job_id):
                return
            if rc != 0 or not captured_ei_job["id"]:
                raise RuntimeError(f"Could not start Edge Impulse GPU training (exit {rc}).")

            def _on_poll_line(line: str) -> None:
                m = _EPOCH_RE.search(line)
                if not m:
                    return
                ep, tot = int(m.group(1)), max(1, int(m.group(2)))
                tr_v = float(m.group(3)) if m.group(3).lower() != "nan" else None
                vl_v = float(m.group(4)) if m.group(4).lower() != "nan" else None
                lr_v = float(m.group(5))
                pct = 32 + int(round(63.0 * ep / tot))

                def _upd(d: Dict[str, Any]) -> None:
                    prog = d["progress"]
                    prog["current_epoch"] = ep
                    prog["total_epochs"] = tot
                    prog["current_lr"] = lr_v
                    prog["percent"] = min(95, pct)
                    if vl_v is not None and math.isfinite(vl_v) and vl_v > 0:
                        prev_best = prog.get("best_val_esr")
                        if prev_best is None or vl_v < prev_best:
                            prog["best_val_esr"] = vl_v
                            prog["best_val_snr_db"] = round(-10.0 * math.log10(vl_v), 2)
                    hist = d.setdefault("history", [])
                    if not hist or hist[-1]["epoch"] != ep:
                        hist.append({"epoch": ep, "train": tr_v, "val": vl_v, "lr": lr_v})

                self.store.update_job(job_id, _upd)

            rc = self._run_step_cmd(
                job_id,
                [sys.executable, "-u", "-m", "ei.cli", "status", "--job-id", captured_ei_job["id"], "--poll"],
                on_line=_on_poll_line,
            )
            if self._is_cancelled(job_id):
                return
            if rc != 0:
                raise RuntimeError(f"Edge Impulse GPU training failed (exit {rc}).")

            train_dur = _fmt_dur(time.monotonic() - t0)
            self.store.update_job(
                job_id,
                lambda d: (
                    d.__setitem__("phase", "export"),
                    d["progress"].__setitem__("percent", 96),
                    d["progress"]["phase_durations"].__setitem__("train", train_dur),
                ),
            )

            # 5. Download & verify RTNeural .aidax
            t0 = time.monotonic()
            rc = self._run_step_cmd(
                job_id,
                [sys.executable, "-u", "-m", "ei.cli", "download", "--experiment", str(exp_dir)],
            )
            if self._is_cancelled(job_id):
                return
            if rc != 0:
                raise RuntimeError(f"Artifact download failed (exit {rc}).")

            result = self._finalize_artifacts(job_id, exp_dir, cfg_path, exp_dir / "artifacts")
            exp_dur = _fmt_dur(time.monotonic() - t0)

            self.store.update_job(
                job_id,
                lambda d: (
                    d.__setitem__("status", "completed"),
                    d.__setitem__("phase", "done"),
                    d["progress"].__setitem__("percent", 100),
                    d["progress"]["phase_durations"].__setitem__("export", exp_dur),
                    d.__setitem__("result", result),
                ),
            )
        except Exception as exc:
            if not self._is_cancelled(job_id):
                err_msg = str(exc)
                self._append_log(job_id, f"[ERROR] {err_msg}")
                self.store.update_job(
                    job_id,
                    lambda d: (d.__setitem__("status", "failed"), d.__setitem__("error", err_msg)),
                )
        finally:
            with self._active_proc_lock:
                self._active_job_id = None
            # In GCS mode (Cloud Run), /tmp is an in-memory tmpfs backed by RAM.
            # Delete materialized uploads and temp experiment files immediately
            # after each job finishes so completed jobs don't accumulate in RAM.
            if getattr(self.storage, "mode", "local") == "gcs":
                shutil.rmtree(self.work_root / job_id, ignore_errors=True)
            # Clean raw uploads older than 24h in background
            try:
                self.storage.cleanup_expired_uploads(max_age_hours=24.0)
            except Exception:
                pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            next_id = self.store.next_queued_job_id()
            if next_id is None:
                self._wake.wait(timeout=5.0)
                self._wake.clear()
                continue
            self._process_job(next_id)
