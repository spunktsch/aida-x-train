#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Simple, secure password gate with HMAC-SHA256 HttpOnly session cookies and rate limiting."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import threading
import time
from typing import Dict, List

from fastapi import HTTPException, Request, Response

COOKIE_NAME = "aidax_session"
SESSION_TTL_SECONDS = 7 * 24 * 3600  # 7 days
RATE_LIMIT_WINDOW_SECONDS = 15 * 60  # 15 minutes
RATE_LIMIT_MAX_FAILURES = 8

_rate_lock = threading.Lock()
_failed_attempts: Dict[str, List[float]] = {}


def configured_password() -> str:
    return os.environ.get("STUDIO_ACCESS_PASSWORD", "").strip()


def is_auth_required() -> bool:
    return bool(configured_password())


def _signing_key() -> bytes:
    # Incorporating STUDIO_ACCESS_PASSWORD ensures rotating the password immediately invalidates old cookies.
    secret = os.environ.get("STUDIO_SESSION_SECRET", "").strip()
    pw = configured_password()
    material = f"aidax-studio-session-v1:{secret}:{pw}".encode("utf-8")
    return hashlib.sha256(material).digest()


def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for", "").strip()
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _is_https(request: Request) -> bool:
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    if proto:
        return proto == "https"
    return request.url.scheme == "https"


def create_session_token() -> str:
    exp = int(time.time()) + SESSION_TTL_SECONDS
    nonce = secrets.token_hex(12)
    payload = f"{exp}.{nonce}"
    sig = hmac.new(_signing_key(), payload.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def verify_session_token(token: str | None) -> bool:
    if not token:
        return False
    parts = token.split(".")
    if len(parts) != 3:
        return False
    exp_str, nonce, sig = parts
    try:
        exp = int(exp_str)
    except ValueError:
        return False
    if exp <= int(time.time()) or not nonce:
        return False
    payload = f"{exp_str}.{nonce}"
    expected_sig = hmac.new(_signing_key(), payload.encode("ascii"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected_sig)


def is_request_authenticated(request: Request) -> bool:
    if not is_auth_required():
        return True
    return verify_session_token(request.cookies.get(COOKIE_NAME))


def require_auth(request: Request) -> None:
    if not is_request_authenticated(request):
        raise HTTPException(status_code=401, detail="Access password required.")


def verify_password_with_rate_limit(request: Request, submitted_password: str) -> None:
    if not is_auth_required():
        return

    ip = _client_ip(request)
    now = time.time()
    cutoff = now - RATE_LIMIT_WINDOW_SECONDS

    with _rate_lock:
        recent = [ts for ts in _failed_attempts.get(ip, []) if ts > cutoff]
        if len(recent) >= RATE_LIMIT_MAX_FAILURES:
            retry_sec = max(1, int(recent[0] + RATE_LIMIT_WINDOW_SECONDS - now))
            retry_min = max(1, (retry_sec + 59) // 60)
            raise HTTPException(
                status_code=429,
                detail=f"Too many failed attempts. Try again in {retry_min} min.",
                headers={"Retry-After": str(retry_sec)},
            )
        _failed_attempts[ip] = recent

    expected = configured_password()
    ok = hmac.compare_digest(submitted_password.encode("utf-8"), expected.encode("utf-8"))
    if ok:
        with _rate_lock:
            _failed_attempts.pop(ip, None)
        return

    time.sleep(0.15)
    with _rate_lock:
        arr = [ts for ts in _failed_attempts.get(ip, []) if ts > cutoff]
        arr.append(time.time())
        _failed_attempts[ip] = arr
    raise HTTPException(status_code=401, detail="Incorrect access password.")


def set_session_cookie(response: Response, request: Request) -> None:
    response.set_cookie(
        key=COOKIE_NAME,
        value=create_session_token(),
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=_is_https(request),
        path="/",
    )


def clear_session_cookie(response: Response, request: Request) -> None:
    response.delete_cookie(
        key=COOKIE_NAME,
        httponly=True,
        samesite="lax",
        secure=_is_https(request),
        path="/",
    )


def reset_rate_limits_for_tests() -> None:
    with _rate_lock:
        _failed_attempts.clear()
