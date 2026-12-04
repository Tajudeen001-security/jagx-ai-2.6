"""Loopback-only HTTP bridge for explicit approval-gated local workstation tools."""
from __future__ import annotations

import ipaddress
import secrets
import threading
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from . import tool_registry

router = APIRouter(prefix="/v1/local-tools", tags=["local-tools"])
_PENDING: dict[str, tuple[float, str, dict[str, Any]]] = {}
_LOCK = threading.Lock()
_TOKEN_TTL_SECONDS = 120
_MAX_PENDING = 64


class ProposalRequest(BaseModel):
    action: str = Field(min_length=1, max_length=80)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ExecuteRequest(BaseModel):
    approval_token: str = Field(min_length=32, max_length=128)


def _require_local(request: Request) -> None:
    """Require explicit local-mode opt-in and a direct loopback client."""
    import os
    if os.environ.get("JAGX_ENABLE_LOCAL_TOOLS") != "1":
        raise HTTPException(404, "Local workstation tools are disabled.")
    host = request.client.host if request.client else ""
    try:
        if not ipaddress.ip_address(host).is_loopback:
            raise HTTPException(403, "Workstation tools are available only from this computer.")
        # Also validate Host and browser Origin to reduce DNS-rebinding and
        # cross-site requests to a loopback service.
        host_header = request.headers.get("host", "")
        host_name = urlsplit("//" + host_header).hostname or ""
        if host_name not in {"localhost", "127.0.0.1", "::1"}:
            raise HTTPException(403, "Invalid local host header.")
        origin = request.headers.get("origin")
        if origin:
            origin_name = urlsplit(origin).hostname or ""
            if origin_name not in {"localhost", "127.0.0.1", "::1"}:
                raise HTTPException(403, "Cross-origin workstation requests are blocked.")
    except ValueError:
        raise HTTPException(403, "Could not verify a local client connection.")


@router.get("/catalog")
def catalog(request: Request) -> dict:
    _require_local(request)
    return {"actions": sorted(tool_registry.ACTIONS), "approval_ttl_seconds": _TOKEN_TTL_SECONDS}


@router.post("/proposals")
def create_proposal(req: ProposalRequest, request: Request) -> dict:
    _require_local(request)
    try:
        card = tool_registry.propose(req.action, req.arguments)
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(422, str(exc)) from exc
    now = time.monotonic()
    token = secrets.token_urlsafe(32)
    with _LOCK:
        expired = [key for key, value in _PENDING.items() if value[0] <= now]
        for key in expired:
            _PENDING.pop(key, None)
        if len(_PENDING) >= _MAX_PENDING:
            raise HTTPException(429, "Too many pending local tool approvals. Try again shortly.")
        _PENDING[token] = (now + _TOKEN_TTL_SECONDS, req.action, dict(req.arguments))
    return {**card, "approval_token": token, "expires_in_seconds": _TOKEN_TTL_SECONDS}


@router.post("/execute")
def execute_proposal(req: ExecuteRequest, request: Request) -> dict:
    _require_local(request)
    now = time.monotonic()
    with _LOCK:
        pending = _PENDING.pop(req.approval_token, None)
    if pending is None or pending[0] <= now:
        raise HTTPException(410, "Approval expired or was already used. Create a new proposal.")
    _, action, arguments = pending
    try:
        # Revalidate the immutable server-stored arguments; the browser cannot
        # substitute a different action or payload when confirming.
        result = tool_registry.execute(action, arguments, approved=True)
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return result
