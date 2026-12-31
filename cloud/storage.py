#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dual-mode storage backend: local filesystem (dev/VPS) or Google Cloud Storage (Cloud Run)."""

from __future__ import annotations

import os
import re
import shutil
import time
from datetime import timedelta
from pathlib import Path
from typing import Dict, Optional, Tuple


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
MAX_UPLOAD_BYTES = 500 * 1024 * 1024  # 500 MB per file


def sanitize_filename(name: str) -> str:
    base = Path(name).name.strip()
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    if not cleaned:
        raise ValueError("Invalid filename")
    if not cleaned.lower().endswith((".wav", ".csv")):
        raise ValueError("Only .wav and .csv files are allowed")
    return cleaned


class StorageBackend:
    mode: str = "local"

    def upload_target(self, job_id: str, filename: str, content_type: str) -> Dict[str, str]:
        raise NotImplementedError

    def local_upload_path(self, job_id: str, filename: str) -> Path:
        raise NotImplementedError

    def materialize_uploads(self, job_id: str, dest_dir: Path) -> Path:
        raise NotImplementedError

    def save_artifact(self, job_id: str, kind: str, src_path: Path, filename: str) -> str:
        raise NotImplementedError

    def resolve_artifact_url(self, job_id: str, kind: str, stored_ref: str, download_name: Optional[str] = None) -> str:
        raise NotImplementedError

    def get_local_artifact_path(self, stored_ref: str) -> Optional[Path]:
        return None

    def cleanup_expired_uploads(self, max_age_hours: float = 24.0) -> int:
        return 0


class LocalStorage(StorageBackend):
    mode = "local"

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _job_dir(self, job_id: str) -> Path:
        d = (self.root / job_id).resolve()
        if not str(d).startswith(str(self.root)):
            raise ValueError("Invalid job_id")
        return d

    def upload_target(self, job_id: str, filename: str, content_type: str) -> Dict[str, str]:
        safe = sanitize_filename(filename)
        return {
            "method": "PUT",
            "url": f"/api/jobs/{job_id}/files/{safe}",
            "filename": safe,
            "content_type": content_type or "application/octet-stream",
        }

    def local_upload_path(self, job_id: str, filename: str) -> Path:
        safe = sanitize_filename(filename)
        up_dir = self._job_dir(job_id) / "uploads"
        up_dir.mkdir(parents=True, exist_ok=True)
        return up_dir / safe

    def materialize_uploads(self, job_id: str, dest_dir: Path) -> Path:
        src_dir = self._job_dir(job_id) / "uploads"
        if not src_dir.is_dir():
            raise FileNotFoundError(f"No uploaded files found for job {job_id}")
        if src_dir.resolve() == dest_dir.resolve():
            return src_dir
        dest_dir.mkdir(parents=True, exist_ok=True)
        for f in src_dir.iterdir():
            if f.is_file():
                shutil.copy2(f, dest_dir / f.name)
        return dest_dir

    def save_artifact(self, job_id: str, kind: str, src_path: Path, filename: str) -> str:
        art_dir = self._job_dir(job_id) / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        dst = art_dir / Path(filename).name
        if src_path.resolve() != dst.resolve():
            shutil.copy2(src_path, dst)
        return str(dst.relative_to(self.root).as_posix())

    def resolve_artifact_url(self, job_id: str, kind: str, stored_ref: str, download_name: Optional[str] = None) -> str:
        base = f"/api/jobs/{job_id}/artifacts/{kind}"
        if download_name:
            return f"{base}?download={download_name}"
        return base

    def get_local_artifact_path(self, stored_ref: str) -> Optional[Path]:
        candidate = (self.root / stored_ref).resolve()
        if not str(candidate).startswith(str(self.root)) or not candidate.is_file():
            return None
        return candidate

    def cleanup_expired_uploads(self, max_age_hours: float = 24.0) -> int:
        cutoff = time.time() - max_age_hours * 3600.0
        removed = 0
        for job_dir in self.root.iterdir():
            if not job_dir.is_dir():
                continue
            up_dir = job_dir / "uploads"
            if not up_dir.is_dir():
                continue
            try:
                mtime = max((p.stat().st_mtime for p in up_dir.iterdir()), default=up_dir.stat().st_mtime)
                if mtime < cutoff:
                    shutil.rmtree(up_dir, ignore_errors=True)
                    removed += 1
            except OSError:
                continue
        return removed


class GcsStorage(StorageBackend):
    """Google Cloud Storage backend using V4 Signed URLs (bypasses Cloud Run 32 MB limit).

    Supports both local service-account JSON credentials and keyless IAM Credentials API
    signing on Google Cloud Run (requires roles/iam.serviceAccountTokenCreator).
    """

    mode = "gcs"

    def __init__(self, bucket_name: str, local_scratch: Path):
        import google.auth
        from google.cloud import storage as gcs

        self.credentials, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        self.client = gcs.Client(credentials=self.credentials)
        self.bucket = self.client.bucket(bucket_name)
        self.bucket_name = bucket_name
        self.local_scratch = local_scratch.resolve()
        self.local_scratch.mkdir(parents=True, exist_ok=True)
        self._sa_email = os.environ.get("GCS_SIGNING_SA_EMAIL", "").strip() or getattr(
            self.credentials, "service_account_email", ""
        )

    def _signing_kwargs(self) -> Dict[str, object]:
        # When running on Cloud Run with metadata credentials (no local private key),
        # pass service_account_email + fresh access_token so google-cloud-storage signs via IAM signBlob.
        if hasattr(self.credentials, "sign_bytes"):
            return {}
        from google.auth.transport.requests import Request as AuthRequest

        self.credentials.refresh(AuthRequest())
        sa_email = self._sa_email or getattr(self.credentials, "service_account_email", "")
        if not sa_email or sa_email == "default":
            raise RuntimeError(
                "Cloud Run V4 Signed URLs require a named service account "
                "(set --service-account on Cloud Run or GCS_SIGNING_SA_EMAIL)."
            )
        return {
            "service_account_email": sa_email,
            "access_token": self.credentials.token,
        }

    def upload_target(self, job_id: str, filename: str, content_type: str) -> Dict[str, str]:
        safe = sanitize_filename(filename)
        ct = content_type or ("text/csv" if safe.lower().endswith(".csv") else "audio/wav")
        blob = self.bucket.blob(f"uploads/{job_id}/{safe}")
        url = blob.generate_signed_url(
            version="v4",
            expiration=timedelta(minutes=30),
            method="PUT",
            content_type=ct,
            **self._signing_kwargs(),
        )
        return {"method": "PUT", "url": url, "filename": safe, "content_type": ct}

    def local_upload_path(self, job_id: str, filename: str) -> Path:
        safe = sanitize_filename(filename)
        up_dir = self.local_scratch / job_id / "uploads"
        up_dir.mkdir(parents=True, exist_ok=True)
        return up_dir / safe

    def materialize_uploads(self, job_id: str, dest_dir: Path) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"uploads/{job_id}/"
        blobs = list(self.client.list_blobs(self.bucket_name, prefix=prefix))
        if not blobs:
            raise FileNotFoundError(f"No uploaded GCS files under gs://{self.bucket_name}/{prefix}")
        for blob in blobs:
            name = Path(blob.name).name
            if name:
                blob.download_to_filename(str(dest_dir / name))
        return dest_dir

    def save_artifact(self, job_id: str, kind: str, src_path: Path, filename: str) -> str:
        obj_name = f"artifacts/{job_id}/{Path(filename).name}"
        blob = self.bucket.blob(obj_name)
        blob.upload_from_filename(str(src_path))
        return obj_name

    def resolve_artifact_url(self, job_id: str, kind: str, stored_ref: str, download_name: Optional[str] = None) -> str:
        blob = self.bucket.blob(stored_ref)
        disp = f'attachment; filename="{download_name}"' if download_name else None
        return blob.generate_signed_url(
            version="v4",
            expiration=timedelta(minutes=15),
            method="GET",
            response_disposition=disp,
            **self._signing_kwargs(),
        )


def build_storage(default_root: Path) -> Tuple[StorageBackend, str]:
    bucket = os.environ.get("GCS_BUCKET", "").strip()
    if bucket:
        return GcsStorage(bucket, default_root), "gcs"
    return LocalStorage(default_root), "local"
