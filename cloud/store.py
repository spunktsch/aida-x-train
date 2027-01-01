#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Thread-safe SQLite job queue & state store for AIDA-X Cloud Studio."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _max_restart_retries() -> int:
    try:
        return max(0, int(os.environ.get("CLOUD_MAX_RESTART_RETRIES", "2")))
    except ValueError:
        return 2


def _recover_interrupted_doc(doc: Dict[str, Any], now: str, max_restarts: int) -> bool:
    """Apply crash-recovery transition to a job left in 'running' state.

    Returns True if the job was re-queued, or False if it exceeded the restart
    limit and was transitioned to 'failed' to break OOM/crash loops.
    """
    restarts = int(doc.get("restart_count", 0)) + 1
    doc["restart_count"] = restarts
    doc["updated_at"] = now
    logs = doc.setdefault("logs", [])
    if restarts > max_restarts:
        err = (
            f"Job interrupted by {restarts} server restarts (likely out of memory). "
            "Increase Cloud Run memory or reduce dataset size and retry."
        )
        doc["status"] = "failed"
        doc["phase"] = "failed"
        doc["error"] = err
        logs.append(f"[ERROR] {err}")
        return False

    doc["status"] = "queued"
    doc["phase"] = "queued"
    logs.append(
        f"[INFO] Server restarted — resuming job automatically (retry {restarts}/{max_restarts})."
    )
    return True


def _new_job_doc(job_id: str, initial_payload: Dict[str, Any]) -> Dict[str, Any]:
    now = _now_iso()
    return {
        "job_id": job_id,
        "status": "draft",
        "phase": "upload",
        "created_at": now,
        "updated_at": now,
        "cancel_requested": False,
        "restart_count": 0,
        "files": [],
        "config": {},
        "progress": {
            "percent": 0,
            "upload_percent": None,
            "current_epoch": 0,
            "total_epochs": 250,
            "best_val_esr": None,
            "best_val_snr_db": None,
            "current_lr": None,
            "ei_job_id": None,
            "phase_durations": {},
        },
        "history": [],
        "logs": [],
        "result": None,
        "error": None,
        **initial_payload,
    }


class JobStore:
    mode: str = "sqlite"

    def __init__(self, db_path: Path):
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at DESC)")

    def create_job(self, job_id: str, initial_payload: Dict[str, Any]) -> Dict[str, Any]:
        doc = _new_job_doc(job_id, initial_payload)
        now = doc["created_at"]
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO jobs (job_id, status, phase, created_at, updated_at, payload_json) VALUES (?, ?, ?, ?, ?, ?)",
                (job_id, doc["status"], doc["phase"], now, now, json.dumps(doc)),
            )
        return doc

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            return json.loads(row["payload_json"])

    def list_jobs(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [json.loads(r["payload_json"]) for r in rows]

    def update_job(self, job_id: str, mutator) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            doc = json.loads(row["payload_json"])
            mutator(doc)
            now = _now_iso()
            doc["updated_at"] = now
            conn.execute(
                "UPDATE jobs SET status = ?, phase = ?, updated_at = ?, payload_json = ? WHERE job_id = ?",
                (doc["status"], doc["phase"], now, json.dumps(doc), job_id),
            )
            return doc

    def next_queued_job_id(self) -> Optional[str]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT job_id FROM jobs WHERE status = 'queued' ORDER BY created_at ASC LIMIT 1"
            ).fetchone()
            return str(row["job_id"]) if row else None

    def queue_position(self, job_id: str) -> Optional[int]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT job_id FROM jobs WHERE status IN ('running', 'queued') ORDER BY CASE status WHEN 'running' THEN 0 ELSE 1 END, created_at ASC"
            ).fetchall()
            ids = [str(r["job_id"]) for r in rows]
            if job_id not in ids:
                return None
            return ids.index(job_id)

    def active_counts(self) -> Dict[str, int]:
        with self._lock, self._connect() as conn:
            running = conn.execute("SELECT COUNT(*) FROM jobs WHERE status = 'running'").fetchone()[0]
            queued = conn.execute("SELECT COUNT(*) FROM jobs WHERE status = 'queued'").fetchone()[0]
            return {"running": int(running), "queued": int(queued)}

    def requeue_interrupted_jobs(self, max_restarts: Optional[int] = None) -> int:
        """Reset jobs left in 'running' state after a restart back to 'queued',
        or mark them 'failed' once max_restarts is exceeded."""
        limit = _max_restart_retries() if max_restarts is None else max(0, int(max_restarts))
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT job_id, payload_json FROM jobs WHERE status = 'running'").fetchall()
            now = _now_iso()
            requeued = 0
            for row in rows:
                doc = json.loads(row["payload_json"])
                if _recover_interrupted_doc(doc, now, limit):
                    requeued += 1
                conn.execute(
                    "UPDATE jobs SET status = ?, phase = ?, updated_at = ?, payload_json = ? WHERE job_id = ?",
                    (doc["status"], doc["phase"], now, json.dumps(doc), row["job_id"]),
                )
            return requeued


class FirestoreJobStore:
    """Google Cloud Firestore (Native Mode) store for persistent Cloud Run state."""

    mode: str = "firestore"

    def __init__(self, collection_name: str = "aidax_jobs"):
        from google.cloud import firestore

        self._client = firestore.Client()
        self._col = self._client.collection(collection_name)
        self._lock = threading.Lock()

    def create_job(self, job_id: str, initial_payload: Dict[str, Any]) -> Dict[str, Any]:
        doc = _new_job_doc(job_id, initial_payload)
        self._col.document(job_id).set(doc)
        return doc

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        snap = self._col.document(job_id).get()
        if not snap.exists:
            return None
        return snap.to_dict()

    def list_jobs(self, limit: int = 30) -> List[Dict[str, Any]]:
        from google.cloud import firestore

        query = self._col.order_by("created_at", direction=firestore.Query.DESCENDING).limit(limit)
        return [snap.to_dict() for snap in query.stream() if snap.exists]

    def update_job(self, job_id: str, mutator) -> Optional[Dict[str, Any]]:
        with self._lock:
            ref = self._col.document(job_id)
            snap = ref.get()
            if not snap.exists:
                return None
            doc = snap.to_dict() or {}
            mutator(doc)
            doc["updated_at"] = _now_iso()
            ref.set(doc)
            return doc

    def next_queued_job_id(self) -> Optional[str]:
        docs = [s.to_dict() for s in self._col.where("status", "==", "queued").stream() if s.exists]
        if not docs:
            return None
        docs.sort(key=lambda d: str(d.get("created_at", "")))
        return str(docs[0]["job_id"])

    def queue_position(self, job_id: str) -> Optional[int]:
        active = [
            s.to_dict()
            for s in self._col.where("status", "in", ["running", "queued"]).stream()
            if s.exists
        ]
        active.sort(key=lambda d: (0 if d.get("status") == "running" else 1, str(d.get("created_at", ""))))
        ids = [str(d["job_id"]) for d in active]
        if job_id not in ids:
            return None
        return ids.index(job_id)

    def active_counts(self) -> Dict[str, int]:
        running = sum(1 for _ in self._col.where("status", "==", "running").stream())
        queued = sum(1 for _ in self._col.where("status", "==", "queued").stream())
        return {"running": running, "queued": queued}

    def requeue_interrupted_jobs(self, max_restarts: Optional[int] = None) -> int:
        limit = _max_restart_retries() if max_restarts is None else max(0, int(max_restarts))
        snaps = list(self._col.where("status", "==", "running").stream())
        now = _now_iso()
        requeued = 0
        for snap in snaps:
            doc = snap.to_dict() or {}
            if _recover_interrupted_doc(doc, now, limit):
                requeued += 1
            snap.reference.set(doc)
        return requeued


def build_store(default_db_path: Path) -> Tuple[Any, str]:
    col = os.environ.get("FIRESTORE_COLLECTION", "").strip()
    use_fs = os.environ.get("USE_FIRESTORE", "").strip().lower() in ("1", "true", "yes")
    if col or use_fs:
        return FirestoreJobStore(col or "aidax_jobs"), "firestore"
    return JobStore(default_db_path), "sqlite"
