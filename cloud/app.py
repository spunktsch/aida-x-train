#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FastAPI backend for AIDA-X Cloud Studio (local dev + Google Cloud Run).

Runs a serial FIFO job queue backed by the operator's shared EI_STUDIO_API_KEY
so test users can upload WAV captures, monitor live cloud training, audition
Real-vs-Model A/B previews, and download verified .aidax models with zero setup.
"""

from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .auth import (
    clear_session_cookie,
    is_auth_required,
    is_request_authenticated,
    require_auth,
    set_session_cookie,
    verify_password_with_rate_limit,
)
from .storage import MAX_UPLOAD_BYTES, build_storage, sanitize_filename
from .store import build_store
from .worker import TrainingWorker

ROOT = Path(__file__).resolve().parent.parent
CLOUD_DATA_ROOT = Path(os.environ.get("CLOUD_DATA_DIR", str(ROOT / "runs" / "_cloud_jobs"))).resolve()
STATIC_DIR = Path(os.environ.get("STATIC_DIR", str(ROOT / "web" / "out"))).resolve()

storage, STORAGE_MODE = build_storage(CLOUD_DATA_ROOT)
store, STORE_MODE = build_store(CLOUD_DATA_ROOT / "jobs.db")
worker = TrainingWorker(store, storage, CLOUD_DATA_ROOT)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    store.requeue_interrupted_jobs()
    worker.start()
    try:
        yield
    finally:
        worker.stop()


app = FastAPI(title="AIDA-X Cloud Studio API", version="1.0.0", lifespan=lifespan)

cors_origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", "http://localhost:3100,http://127.0.0.1:3100").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class LoginRequest(BaseModel):
    password: str = Field(min_length=1, max_length=256)


class FileDescriptor(BaseModel):
    name: str
    size_bytes: int = Field(ge=1, le=MAX_UPLOAD_BYTES)
    content_type: str = "audio/wav"


class CreateJobRequest(BaseModel):
    files: List[FileDescriptor] = Field(min_length=1, max_length=8)


class StartJobRequest(BaseModel):
    quality: str = "high"
    instrument: str = "guitar"
    gear_name: str = Field(min_length=1, max_length=120)
    channel: str = Field(default="Normal", max_length=60)
    gear_type: str = "Full Rig"
    license: str = "CC BY-NC 4.0"
    align: str = "auto"
    epochs: int = Field(default=250, ge=5, le=500)
    author: str = Field(default="AIDADSP", max_length=40)


def _decorate_job(doc: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(doc)
    out["queue_position"] = store.queue_position(doc["job_id"])
    result = doc.get("result")
    if isinstance(result, dict) and isinstance(result.get("artifacts"), dict):
        res_copy = dict(result)
        urls: Dict[str, str] = {}
        canonical = result.get("canonical_filename")
        for kind, ref in result["artifacts"].items():
            dl_name = canonical if kind == "model" else None
            urls[kind] = storage.resolve_artifact_url(doc["job_id"], kind, ref, download_name=dl_name)
        res_copy["urls"] = urls
        out["result"] = res_copy
    return out


@app.get("/api/health")
def health(request: Request) -> Dict[str, Any]:
    auth_req = is_auth_required()
    authed = is_request_authenticated(request)
    gpu_ready = bool(os.environ.get("EI_STUDIO_API_KEY")) or os.environ.get("CLOUD_DRY_RUN") == "1"
    return {
        "status": "ok",
        "auth_required": auth_req,
        "authenticated": authed,
        "gpu_ready": gpu_ready if authed else False,
        "shared_gpu_mode": True,
        "dry_run": os.environ.get("CLOUD_DRY_RUN") == "1",
        "storage_mode": STORAGE_MODE,
        "store_mode": STORE_MODE,
        "queue": store.active_counts() if authed else {"running": 0, "queued": 0},
    }


@app.get("/api/auth/status")
def auth_status(request: Request) -> Dict[str, bool]:
    return {
        "auth_required": is_auth_required(),
        "authenticated": is_request_authenticated(request),
    }


@app.post("/api/auth/login")
def auth_login(req: LoginRequest, request: Request, response: Response) -> Dict[str, bool]:
    verify_password_with_rate_limit(request, req.password)
    if is_auth_required():
        set_session_cookie(response, request)
    return {"authenticated": True}


@app.post("/api/auth/logout")
def auth_logout(request: Request, response: Response) -> Dict[str, bool]:
    clear_session_cookie(response, request)
    return {"authenticated": False}


@app.post("/api/jobs", dependencies=[Depends(require_auth)])
def create_job(req: CreateJobRequest) -> Dict[str, Any]:
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    upload_targets: List[Dict[str, str]] = []
    safe_names: List[str] = []
    for f in req.files:
        try:
            target = storage.upload_target(job_id, f.name, f.content_type)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        upload_targets.append(target)
        safe_names.append(target["filename"])

    doc = store.create_job(job_id, {"files": safe_names})
    return {"job": _decorate_job(doc), "uploads": upload_targets}


@app.put("/api/jobs/{job_id}/files/{filename}", dependencies=[Depends(require_auth)])
async def upload_local_file(job_id: str, filename: str, request: Request) -> Dict[str, Any]:
    doc = store.get_job(job_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if doc["status"] != "draft":
        raise HTTPException(status_code=409, detail="Job already started; uploads are locked")

    try:
        safe = sanitize_filename(filename)
        dest = storage.local_upload_path(job_id, safe)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    written = 0
    with dest.open("wb") as handle:
        async for chunk in request.stream():
            written += len(chunk)
            if written > MAX_UPLOAD_BYTES:
                handle.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="File exceeds 500 MB upload limit")
            handle.write(chunk)

    store.update_job(
        job_id,
        lambda d: d["files"].append(safe) if safe not in d["files"] else None,
    )
    return {"job_id": job_id, "filename": safe, "bytes": written}


@app.post("/api/jobs/{job_id}/start", dependencies=[Depends(require_auth)])
def start_job(job_id: str, req: StartJobRequest) -> Dict[str, Any]:
    doc = store.get_job(job_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if doc["status"] not in ("draft", "failed", "cancelled"):
        raise HTTPException(status_code=409, detail=f"Job is already {doc['status']}")

    cfg = req.model_dump()
    title = f"{req.gear_name.strip()}{f' · {req.channel.strip()}' if req.channel.strip() else ''}"

    updated = store.update_job(
        job_id,
        lambda d: (
            d.__setitem__("title", title),
            d.__setitem__("config", cfg),
            d.__setitem__("status", "queued"),
            d.__setitem__("phase", "queued"),
            d.__setitem__("cancel_requested", False),
            d.__setitem__("error", None),
        ),
    )
    worker.notify()
    assert updated is not None
    return _decorate_job(updated)


@app.get("/api/jobs", dependencies=[Depends(require_auth)])
def list_jobs(limit: int = Query(default=20, ge=1, le=50)) -> Dict[str, Any]:
    docs = store.list_jobs(limit=limit)
    return {"jobs": [_decorate_job(d) for d in docs]}


@app.get("/api/jobs/{job_id}", dependencies=[Depends(require_auth)])
def get_job(job_id: str) -> Dict[str, Any]:
    doc = store.get_job(job_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return _decorate_job(doc)


@app.post("/api/jobs/{job_id}/cancel", dependencies=[Depends(require_auth)])
def cancel_job(job_id: str) -> Dict[str, Any]:
    if not worker.cancel_job(job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    doc = store.get_job(job_id)
    assert doc is not None
    return _decorate_job(doc)


@app.get("/api/jobs/{job_id}/artifacts/{kind}", dependencies=[Depends(require_auth)])
def download_artifact(job_id: str, kind: str, download: Optional[str] = None):
    doc = store.get_job(job_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Job not found")
    result = doc.get("result") or {}
    artifacts = result.get("artifacts") or {}
    ref = artifacts.get(kind)
    if not ref:
        raise HTTPException(status_code=404, detail=f"Artifact '{kind}' not available")

    if STORAGE_MODE == "gcs":
        signed = storage.resolve_artifact_url(job_id, kind, ref, download_name=download)
        return RedirectResponse(signed)

    path = storage.get_local_artifact_path(ref)
    if path is None:
        raise HTTPException(status_code=404, detail="Artifact file missing on disk")

    media = "application/octet-stream"
    if kind in ("preview_target", "preview_pred"):
        media = "audio/wav"
    elif kind == "spectral_snr":
        media = "image/png"
    elif kind in ("model", "metrics"):
        media = "application/json"

    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{download}"'
    return FileResponse(path, media_type=media, headers=headers)


# Serve bundled Next.js static export when running as a unified Cloud Run / Docker container.
if STATIC_DIR.is_dir() and (STATIC_DIR / "index.html").is_file():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="studio-ui")
