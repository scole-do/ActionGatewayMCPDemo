"""Demo UI backend: a thin, authenticated proxy to the Harness Runtime session API.

The browser never sees the DigitalOcean token. This process holds it (env DO_TOKEN) and exposes four things:
  GET  /               the single-page UI
  GET  /api/session    session name, id and status (resumes a paused session)
  POST /api/run        send a prompt to the session (POST /v2/agents/sessions/{id}/input)
  GET  /api/stream     Server-Sent Events proxy of GET /v2/agents/sessions/{id}/events
  POST /api/approve    resolve a pending approval (POST /v2/agents/sessions/{id}/hitl/{request_id})
  POST /api/gateway-approve  resolve an Action Gateway hold (POST {gateway}/approvals/session/{id}/{approval_id})
All routes require HTTP Basic auth (user "demo", password UI_PASSWORD).
"""
import os
import re
import secrets
import time
import uuid
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

API = os.environ.get("DO_API", "https://api.digitalocean.com")
TOKEN = os.environ["DO_TOKEN"]
SESSION_NAME = os.environ.get("SESSION_NAME", "ticket-reviewer")
# Action Gateway data plane: where a held (policy "ask") tool call is approved or rejected.
GATEWAY_URL = os.environ.get("GATEWAY_URL", "https://actions.do-ai.run")
PASSWORD = os.environ["UI_PASSWORD"]
MAX_PROMPT = 2000
MIN_RUN_GAP_S = 3.0

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
basic = HTTPBasic()
_last_run = 0.0
_session_id = ""


def auth(creds: HTTPBasicCredentials = Depends(basic)) -> None:
    ok = secrets.compare_digest(creds.username, "demo") and secrets.compare_digest(creds.password, PASSWORD)
    if not ok:
        raise HTTPException(status_code=401, headers={"WWW-Authenticate": "Basic"})


def hdrs(extra=None):
    h = {"Authorization": f"Bearer {TOKEN}"}
    h.update(extra or {})
    return h


async def find_session(client: httpx.AsyncClient, refresh=False) -> dict:
    global _session_id
    r = await client.get(f"{API}/v2/agents/sessions", params={"name": SESSION_NAME}, headers=hdrs())
    r.raise_for_status()
    sessions = r.json().get("sessions") or []
    if not sessions:
        raise HTTPException(404, f"no live session named {SESSION_NAME}; create it with doctl harness-runtime create")
    _session_id = sessions[0]["session_id"]
    return sessions[0]


async def session_snapshot(client: httpx.AsyncClient) -> dict:
    """Full GetSession snapshot (the list endpoint omits idle_timeout, keep_warm and pause_reason)."""
    s = await find_session(client)
    r = await client.get(f"{API}/v2/agents/sessions/{s['session_id']}", headers=hdrs())
    r.raise_for_status()
    snap = r.json().get("session") or s
    snap["session_id"] = s["session_id"]
    return snap


async def wake(client: httpx.AsyncClient, snap: dict) -> int:
    """Resume a paused session. The API call returns once the sandbox is ready; returns elapsed ms."""
    t0 = time.monotonic()
    r = await client.post(f"{API}/v2/agents/sessions/{snap['session_id']}/resume", headers=hdrs(), timeout=120)
    if r.status_code >= 300:
        raise HTTPException(r.status_code, r.text[:300])
    return int((time.monotonic() - t0) * 1000)


@app.get("/")
def index(_: None = Depends(auth)):
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/api/session")
async def session(_: None = Depends(auth)):
    async with httpx.AsyncClient(timeout=30) as c:
        s = await session_snapshot(c)
    return {"name": s.get("name"), "id": s.get("session_id"), "status": s.get("status"),
            "pause_reason": s.get("pause_reason"), "idle_timeout_seconds": s.get("idle_timeout_seconds"),
            "keep_warm": s.get("keep_warm"), "last_event_at": s.get("last_event_at"),
            "server_now": time.time(), "agent": s.get("agent_kind")}


@app.post("/api/wake")
async def wake_now(_: None = Depends(auth)):
    async with httpx.AsyncClient(timeout=120) as c:
        s = await session_snapshot(c)
        if s.get("status") != "SESSION_STATUS_PAUSED":
            return {"woke": False, "wake_ms": 0}
        return {"woke": True, "wake_ms": await wake(c, s)}


@app.post("/api/sleep")
async def sleep_now(_: None = Depends(auth)):
    async with httpx.AsyncClient(timeout=60) as c:
        s = await session_snapshot(c)
        if s.get("status") != "SESSION_STATUS_READY":
            return {"paused": False}
        r = await c.post(f"{API}/v2/agents/sessions/{s['session_id']}/pause", headers=hdrs())
    if r.status_code >= 300:
        raise HTTPException(r.status_code, r.text[:300])
    return {"paused": True}


@app.post("/api/run")
async def run(request: Request, _: None = Depends(auth)):
    global _last_run
    body = await request.json()
    text = (body.get("prompt") or "").strip()
    if not text:
        raise HTTPException(400, "prompt is empty")
    if len(text) > MAX_PROMPT:
        raise HTTPException(400, f"prompt longer than {MAX_PROMPT} characters")
    if time.time() - _last_run < MIN_RUN_GAP_S:
        raise HTTPException(429, "wait a moment before sending another prompt")
    _last_run = time.time()
    async with httpx.AsyncClient(timeout=120) as c:
        s = await session_snapshot(c)
        woke_ms = await wake(c, s) if s.get("status") == "SESSION_STATUS_PAUSED" else 0
        r = await c.post(f"{API}/v2/agents/sessions/{s['session_id']}/input", headers=hdrs(), json={"text": text})
    if r.status_code >= 300:
        raise HTTPException(r.status_code, r.text[:300])
    out = r.json() if r.content else {}
    out.update({"woke": woke_ms > 0, "wake_ms": woke_ms})
    return JSONResponse(out)


@app.post("/api/approve")
async def approve(request: Request, _: None = Depends(auth)):
    body = await request.json()
    hitl_id = (body.get("hitl_id") or "").strip()
    outcome = {"approve": "HITL_OUTCOME_APPROVE", "reject": "HITL_OUTCOME_REJECT"}.get(body.get("decision"))
    if not hitl_id or not outcome:
        raise HTTPException(400, "need hitl_id and decision approve|reject")
    async with httpx.AsyncClient(timeout=30) as c:
        s = await find_session(c)
        r = await c.post(f"{API}/v2/agents/sessions/{s['session_id']}/hitl/{hitl_id}", headers=hdrs(),
                         json={"outcome": outcome, "source": "RESOLUTION_SOURCE_OUT_OF_BAND",
                               "reason": "decided in demo UI"})
    if r.status_code >= 300:
        raise HTTPException(r.status_code, r.text[:300])
    return {"ok": True}


@app.get("/api/stream")
async def stream(request: Request, cursor: str = "", _: None = Depends(auth)):
    async def gen():
        async with httpx.AsyncClient(timeout=None) as c:
            s = await find_session(c)
            params = {"device_id": "demo-ui-" + uuid.uuid4().hex[:8]}
            if cursor:
                params["cursor"] = cursor
            async with c.stream("GET", f"{API}/v2/agents/sessions/{s['session_id']}/events", params=params,
                                headers=hdrs({"Accept": "text/event-stream"})) as r:
                async for line in r.aiter_lines():
                    if await request.is_disconnected():
                        break
                    yield line + "\n"
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/gateway-approve")
async def gateway_approve(request: Request, _: None = Depends(auth)):
    """Resolve an Action Gateway approval.

    A write with an `ask` policy is held by the gateway under its own approval id. The session does not raise
    a human-input request for it, so the page cannot show a prompt from the event stream; it reads the approval id
    from the failed tool result instead and posts the owner's decision here. The token never leaves this process.
    """
    body = await request.json()
    approval_id = (body.get("approval_id") or "").strip()
    decision = body.get("decision")
    if not re.fullmatch(r"[0-9a-fA-F-]{8,64}", approval_id) or decision not in ("approve", "reject"):
        raise HTTPException(400, "need approval_id and decision approve|reject")
    async with httpx.AsyncClient(timeout=30) as c:
        s = await find_session(c)
        r = await c.post(f"{GATEWAY_URL}/approvals/session/{s['session_id']}/{approval_id}",
                         headers=hdrs({"Content-Type": "application/json"}),
                         # The gateway accepts "approve" or "deny" ("reject" is refused with HTTP 400).
                         json={"decision": "approve" if decision == "approve" else "deny"})
    if r.status_code >= 300:
        raise HTTPException(r.status_code, r.text[:300])
    return {"ok": True, "status": (r.json() or {}).get("status") if r.content else None}

