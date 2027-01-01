#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""End-to-end API & worker lifecycle tests for AIDA-X Cloud Studio (CLOUD_DRY_RUN=1)."""

from __future__ import annotations

import importlib
import io
import json
import os
import struct
import sys
import tempfile
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _make_wav_bytes(duration_sec: float = 0.25, sr: int = 48000) -> bytes:
    n_samples = int(sr * duration_sec)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = b"".join(struct.pack("<h", int(12000 * ((i % 48) / 48.0 - 0.5))) for i in range(n_samples))
        wf.writeframes(frames)
    return buf.getvalue()


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="aidax_cloud_test_") as tmp_dir:
        os.environ["CLOUD_DATA_DIR"] = tmp_dir
        os.environ["CLOUD_DRY_RUN"] = "1"
        os.environ.pop("CLOUD_GCS_BUCKET", None)

        import cloud.app as cloud_app

        importlib.reload(cloud_app)

        from fastapi.testclient import TestClient

        wav_bytes = _make_wav_bytes()

        with TestClient(cloud_app.app) as client:
            # 1. Health endpoint
            r = client.get("/api/health")
            assert r.status_code == 200, r.text
            health = r.json()
            assert health["status"] == "ok"
            assert health["gpu_ready"] is True
            assert health["dry_run"] is True
            assert health["storage_mode"] == "local"
            print("[PASS] GET /api/health")

            # 2. Reject invalid file extension
            bad = client.post(
                "/api/jobs",
                json={"files": [{"name": "malware.exe", "size_bytes": 128, "content_type": "application/octet-stream"}]},
            )
            assert bad.status_code == 400, f"Expected 400, got {bad.status_code}"
            print("[PASS] POST /api/jobs rejects invalid extension")

            # 3. Create job & upload input.wav + target.wav
            r = client.post(
                "/api/jobs",
                json={
                    "files": [
                        {"name": "input.wav", "size_bytes": len(wav_bytes), "content_type": "audio/wav"},
                        {"name": "target.wav", "size_bytes": len(wav_bytes), "content_type": "audio/wav"},
                    ]
                },
            )
            assert r.status_code == 200, r.text
            payload = r.json()
            job_id = payload["job"]["job_id"]
            uploads = payload["uploads"]
            assert len(uploads) == 2

            for target in uploads:
                put_r = client.put(
                    target["url"],
                    content=wav_bytes,
                    headers={"Content-Type": "audio/wav"},
                )
                assert put_r.status_code == 200, put_r.text
                assert put_r.json()["bytes"] == len(wav_bytes)
            print(f"[PASS] PUT streaming uploads for {job_id}")

            # 4. Start training job & poll until completed
            start_r = client.post(
                f"/api/jobs/{job_id}/start",
                json={
                    "quality": "high",
                    "instrument": "guitar",
                    "gear_name": "Vox AC30",
                    "channel": "Normal",
                    "gear_type": "Full Rig",
                    "license": "CC BY-NC 4.0",
                    "align": "auto",
                    "epochs": 250,
                    "author": "TESTUSER",
                },
            )
            assert start_r.status_code == 200, start_r.text
            assert start_r.json()["status"] in ("queued", "running")

            deadline = time.monotonic() + 20.0
            final_doc = None
            while time.monotonic() < deadline:
                g = client.get(f"/api/jobs/{job_id}")
                assert g.status_code == 200
                final_doc = g.json()
                if final_doc["status"] in ("completed", "failed", "cancelled"):
                    break
                time.sleep(0.2)

            assert final_doc is not None and final_doc["status"] == "completed", f"Unexpected final state: {final_doc}"
            result = final_doc["result"]
            assert result["license"] == "CC BY-NC 4.0"
            assert result["canonical_filename"].endswith(".aidax")
            assert "urls" in result and "model" in result["urls"]
            print(f"[PASS] Worker completed job -> {result['canonical_filename']} (ESR={result['esr']}, SNR={result['snr_db']} dB)")

            # 5. Download verified .aidax and audio previews
            model_r = client.get(result["urls"]["model"])
            assert model_r.status_code == 200, model_r.text
            model_json = json.loads(model_r.content.decode("utf-8"))
            assert model_json["metadata"]["license"] == "CC BY-NC 4.0"
            assert model_json["metadata"]["gear_make"] == "Vox"
            assert model_json["metadata"]["gear_model"] == "AC30"
            assert model_json["metadata"]["author"] == "TESTUSER"

            if "preview_target" in result["urls"]:
                pt = client.get(result["urls"]["preview_target"])
                assert pt.status_code == 200 and pt.content[:4] == b"RIFF"
            if "preview_pred" in result["urls"]:
                pp = client.get(result["urls"]["preview_pred"])
                assert pp.status_code == 200 and pp.content[:4] == b"RIFF"
            print("[PASS] Artifact downloads (.aidax metadata + WAV previews) verified")

            # 6. Cancel a draft job
            c_req = client.post(
                "/api/jobs",
                json={"files": [{"name": "input.wav", "size_bytes": len(wav_bytes), "content_type": "audio/wav"}]},
            )
            c_id = c_req.json()["job"]["job_id"]
            cancel_r = client.post(f"/api/jobs/{c_id}/cancel")
            assert cancel_r.status_code == 200
            assert cancel_r.json()["status"] == "cancelled"
            print("[PASS] POST /api/jobs/{id}/cancel verified")

            # 7. List jobs includes completed & cancelled jobs
            lst = client.get("/api/jobs").json()["jobs"]
            ids = {j["job_id"] for j in lst}
            assert job_id in ids and c_id in ids
            print("[PASS] GET /api/jobs verified")

            # 8. Password gate enforcement, cookie login, logout, and rate limiting
            from cloud.auth import reset_rate_limits_for_tests

            reset_rate_limits_for_tests()
            os.environ["STUDIO_ACCESS_PASSWORD"] = "UnitTest-Pass-42!"
            try:
                assert client.get("/api/jobs").status_code == 401
                assert client.post("/api/jobs", json={"files": [{"name": "input.wav", "size_bytes": 64}]}).status_code == 401
                h_locked = client.get("/api/health").json()
                assert h_locked["auth_required"] is True and h_locked["authenticated"] is False

                assert client.post("/api/auth/login", json={"password": "wrong"}).status_code == 401
                ok_login = client.post("/api/auth/login", json={"password": "UnitTest-Pass-42!"})
                assert ok_login.status_code == 200
                assert "aidax_session" in ok_login.cookies
                assert client.get("/api/jobs").status_code == 200
                h_unlocked = client.get("/api/health").json()
                assert h_unlocked["authenticated"] is True and h_unlocked["gpu_ready"] is True

                assert client.post("/api/auth/logout").status_code == 200
                assert client.get("/api/jobs").status_code == 401
                print("[PASS] Password gate (401 -> login cookie -> 200 -> logout -> 401) verified")
            finally:
                os.environ.pop("STUDIO_ACCESS_PASSWORD", None)
                reset_rate_limits_for_tests()

            # 9. Restart retry limit breaks OOM/crash loops
            from cloud.store import JobStore

            retry_store = JobStore(Path(tmp) / "retry_test.db")
            retry_store.create_job("oom-job", {})
            for expected_attempt in (1, 2):
                retry_store.update_job(
                    "oom-job",
                    lambda d: (d.__setitem__("status", "running"), d.__setitem__("phase", "prepare")),
                )
                assert retry_store.requeue_interrupted_jobs(max_restarts=2) == 1
                doc = retry_store.get_job("oom-job")
                assert doc is not None
                assert doc["status"] == "queued"
                assert doc["restart_count"] == expected_attempt

            # 3rd crash must fail instead of looping forever
            retry_store.update_job(
                "oom-job",
                lambda d: (d.__setitem__("status", "running"), d.__setitem__("phase", "prepare")),
            )
            assert retry_store.requeue_interrupted_jobs(max_restarts=2) == 0
            doc = retry_store.get_job("oom-job")
            assert doc is not None
            assert doc["status"] == "failed"
            assert doc["restart_count"] == 3
            assert "server restarts" in (doc.get("error") or "")
            print("[PASS] Restart retry limit (2 retries -> fail on 3rd crash) verified")

    print("\nALL CLOUD STUDIO API & WORKER TESTS PASSED.")


if __name__ == "__main__":
    main()
