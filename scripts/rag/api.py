"""FastAPI cho he thong RAG 3GPP Rel-19 (JSON + SSE streaming)."""
from __future__ import annotations

import json
import queue
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.callbacks import BaseCallbackHandler
from pydantic import BaseModel, Field

from config import CFG
from rag import db
from rag.graph import graph
from rag.mcp_client import client as mcp_client
from rag.stream import token_sink
from rel19.common import log

WEB_DIR = Path(__file__).resolve().parent / "web"

MAX_QUESTION_CHARS = int(CFG["RAG_MAX_QUESTION_CHARS"])
RATE_PER_MIN = int(CFG["RAG_RATE_PER_MIN"])
DAILY_LIMIT = int(CFG["RAG_DAILY_LIMIT"])


def _csv_env(key: str) -> list[str]:
    return [x.strip() for x in str(CFG.get(key) or "").split(",") if x.strip()]


# MCP server is mounted under the same FastAPI app so it shares the Render
# port and the NWDAF volume.  Import lazily enough to keep the RAG app usable
# if the optional MCP package is missing.
_MCP_SERVER = None
_MCP_APP = None
if CFG["NWDAF_MCP_ENABLED"]:
    try:
        from mcp.server.transport_security import TransportSecuritySettings
        from nwdaf.mcp_server import mcp as _MCP_SERVER

        _MCP_APP = _MCP_SERVER.streamable_http_app(
            streamable_http_path="/",
            transport_security=TransportSecuritySettings(
                enable_dns_rebinding_protection=bool(CFG["NWDAF_MCP_DNS_REBINDING"]),
                allowed_hosts=_csv_env("NWDAF_MCP_ALLOWED_HOSTS"),
                allowed_origins=_csv_env("NWDAF_MCP_ALLOWED_ORIGINS"),
            ),
        )
    except Exception as _mcp_exc:  # noqa: BLE001
        log.warning("MCP server disabled: %s", _mcp_exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Also supports `uvicorn rag.api:app` (not only rag_serve.py): the volume
    # is populated before the first request, not on the first MCP call.
    if CFG["NWDAF_MCP_ENABLED"]:
        try:
            from nwdaf.bootstrap import bootstrap
            bootstrap()
        except Exception as exc:  # noqa: BLE001
            log.warning("NWDAF bootstrap skipped: %s", exc)

    # A mounted Starlette app's lifespan does not run; the host app must start
    # the MCP session manager itself.
    if _MCP_SERVER is None:
        yield
        return
    async with _MCP_SERVER.session_manager.run():
        yield


class MCPAuthMiddleware:
    """Optional bearer-token gate for the remote MCP endpoint."""

    def __init__(self, app, token: str):
        self.app = app
        self.token = token

    async def __call__(self, scope, receive, send):
        if (
            self.token
            and scope.get("type") == "http"
            and (scope.get("path") == "/mcp" or scope.get("path", "").startswith("/mcp/"))
            and scope.get("method") != "OPTIONS"
        ):
            headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                       for k, v in scope.get("headers", [])}
            if headers.get("authorization") != f"Bearer {self.token}":
                response = JSONResponse(
                    {"detail": "MCP bearer token required"}, status_code=401,
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


app = FastAPI(title="3GPP Rel-19 RAG", version="1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Mcp-Session-Id"],
)
app.add_middleware(MCPAuthMiddleware, token=str(CFG["NWDAF_MCP_TOKEN"] or ""))

db.init_db()


class ChatIn(BaseModel):
    session_id: str | None = None
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


# ---- gioi han cho web cong khai (in-memory, du cho 1 instance demo) ----
_lock = threading.Lock()
_hits: dict[str, deque[float]] = defaultdict(deque)
_day = {"date": date.today(), "count": 0}


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def guard(request: Request) -> None:
    """Chan bot/spam: toi da RATE_PER_MIN cau/phut moi IP, DAILY_LIMIT cau/ngay."""
    now = time.time()
    ip = _client_ip(request)
    with _lock:
        today = date.today()
        if _day["date"] != today:
            _day["date"], _day["count"] = today, 0
        if _day["count"] >= DAILY_LIMIT:
            raise HTTPException(
                status_code=429,
                detail="Đã đạt giới hạn câu hỏi trong ngày. Vui lòng quay lại ngày mai.",
            )
        hits = _hits[ip]
        while hits and now - hits[0] > 60:
            hits.popleft()
        if len(hits) >= RATE_PER_MIN:
            raise HTTPException(
                status_code=429,
                detail="Bạn hỏi quá nhanh. Vui lòng thử lại sau ít phút.",
            )
        hits.append(now)
        _day["count"] += 1


def _quota() -> dict:
    with _lock:
        return {
            "used": _day["count"],
            "limit": DAILY_LIMIT,
            "rate_per_min": RATE_PER_MIN,
            "max_chars": MAX_QUESTION_CHARS,
        }


def _session(sid: str | None) -> str:
    if sid:
        return sid
    return db.create_session()


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


NODE_LABELS = {
    "history": "Nạp lịch sử hội thoại",
    "supervisor": "Phân tích câu hỏi",
    "retrieve": "Tìm tài liệu (dense + BM25)",
    "web": "Tìm trang 3GPP",
    "mcp": "Gọi NWDAF MCP",
    "merge": "Gộp kết quả",
    "grader": "Chấm độ liên quan",
    "synthesizer": "Viết câu trả lời",
    "verifier": "Kiểm tra trích dẫn",
    "persist": "Lưu phiên",
}


def _clip(text: object, limit: int = 160) -> str:
    """Mot dong, cat ngan de payload SSE nhe."""
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def _hit_ref(hit: dict) -> dict:
    p = hit.get("payload") or {}
    source_type = hit.get("source_type") or p.get("source_type") or "local"
    ref = {
        "spec": p.get("spec", ""),
        "section": p.get("section", ""),
        "title": p.get("title", ""),
        "score": round(float(hit.get("score") or 0), 3),
        "source": hit.get("source", ""),
        "source_type": source_type,
        "snippet": _clip(p.get("text")),
    }
    if p.get("version"):
        ref["version"] = p["version"]
    if p.get("url"):
        ref["url"] = p["url"]
    if p.get("retrieved_at"):
        ref["retrieved_at"] = p["retrieved_at"]
    if source_type == "nwdaf":
        ref.update({
            "tool": p.get("tool", ""),
            "scenario": p.get("scenario", ""),
            "task": p.get("task", ""),
            "summary": p.get("summary") or {},
            "filters": p.get("filters") or {},
            "row_count": p.get("row_count"),
        })
    return ref


def _cite_ref(cite: dict) -> dict:
    ref = {
        "rank": cite.get("rank"),
        "spec": cite.get("spec", ""),
        "section": cite.get("section", ""),
        "title": cite.get("title", ""),
        "score": cite.get("score"),
        "source": cite.get("source", ""),
        "source_type": cite.get("source_type", "local"),
        "snippet": _clip(cite.get("snippet")),
    }
    if cite.get("url"):
        ref["url"] = cite["url"]
    if cite.get("retrieved_at"):
        ref["retrieved_at"] = cite["retrieved_at"]
    if cite.get("source_type") == "nwdaf":
        ref.update({
            "tool": cite.get("tool", ""),
            "scenario": cite.get("scenario", ""),
            "task": cite.get("task", ""),
            "summary": cite.get("summary") or {},
            "filters": cite.get("filters") or {},
            "row_count": cite.get("row_count"),
        })
    return ref


def _usage_meta(out: dict) -> dict:
    usages = out.get("usage") or []
    if not usages:
        return {}
    usage = usages[-1] or {}
    fields = ("agent", "model", "input_tokens", "output_tokens", "latency_ms")
    return {"usage": {k: usage[k] for k in fields if usage.get(k) is not None}}


class StepHandler(BaseCallbackHandler):
    """Ban su kien 'step' cho UI theo tung node cua LangGraph.

    Chi doc metadata cua callback, khong goi them LLM nen khong tang chi phi.
    """

    def __init__(self, events: queue.Queue) -> None:
        super().__init__()
        self.events = events
        self.runs: dict[str, dict] = {}
        self.round = 0

    def _send(self, payload: dict) -> None:
        self.events.put(("step", payload))

    def on_chain_start(self, serialized, inputs, **kwargs):  # noqa: ANN001
        name = kwargs.get("name")
        node = (kwargs.get("metadata") or {}).get("langgraph_node")
        if not name or name != node or node not in NODE_LABELS:
            return
        rid = str(kwargs.get("run_id"))
        total = None
        if isinstance(inputs, dict) and isinstance(inputs.get("evidence"), list):
            total = len(inputs["evidence"])
        info = {"node": node, "started": time.time(), "total": total}
        if isinstance(inputs, dict):
            info["specs"] = inputs.get("specs") or []
            info["section"] = inputs.get("section") or ""
            if node == "merge":
                info["candidates"] = len(inputs.get("candidates") or [])
        self.runs[rid] = info
        self._send({"node": node, "phase": "start", "round": self.round, "run_id": rid})

    def on_chain_error(self, error, **kwargs):  # noqa: ANN001
        rid = str(kwargs.get("run_id"))
        info = self.runs.pop(rid, None)
        if not info:
            return
        self._send({
            "node": info["node"], "phase": "end", "round": self.round, "run_id": rid,
            "ms": int((time.time() - info["started"]) * 1000),
            "meta": {"error": str(error)[:300]},
        })

    def on_chain_end(self, outputs, **kwargs):  # noqa: ANN001
        rid = str(kwargs.get("run_id"))
        info = self.runs.pop(rid, None)
        if not info:
            return
        node = info["node"]
        out = outputs if isinstance(outputs, dict) else {}
        meta: dict = {}
        if node == "history":
            meta = {"turns": len(out.get("history") or [])}
        elif node == "supervisor":
            meta = {
                "specs": out.get("specs") or [],
                "sub_queries": out.get("sub_queries") or [],
                "intent": out.get("intent", ""),
                "language": out.get("language", ""),
                "section": out.get("section", ""),
                "iterations": int(out.get("iterations") or 0),
                "nwdaf_calls": out.get("nwdaf_calls") or [],
            }
            meta.update(_usage_meta(out))
            self.round = int(out.get("iterations") or self.round)
        elif node == "retrieve":
            tr = (out.get("trace") or [{}])[-1]
            hits = out.get("candidates") or []
            meta = {
                "hits": len(hits),
                "sub_query": tr.get("query") or "",
                "round": int(tr.get("round") or 0),
                "specs": info.get("specs") or [],
                "section": info.get("section") or "",
                "top": [_hit_ref(h) for h in hits[:5]],
            }
            self.round = int(tr.get("round") or self.round)
        elif node == "web":
            tr = (out.get("trace") or [{}])[-1]
            hits = out.get("candidates") or []
            meta = {
                "queries": tr.get("queries") or [],
                "results": tr.get("results", 0),
                "fetched": tr.get("fetched", 0),
                "cached": tr.get("cached", 0),
                "ms": tr.get("ms", 0),
                "errors": tr.get("errors") or [],
                "top": [_hit_ref(h) for h in hits[:3]],
            }
        elif node == "mcp":
            tr = (out.get("trace") or [{}])[-1]
            hits = out.get("candidates") or []
            meta = {
                "calls": tr.get("calls", 0),
                "evidence": tr.get("evidence", 0),
                "errors": tr.get("errors", 0),
                "error": out.get("mcp_error") or "",
                "results": [
                    {
                        "tool": r.get("tool", ""),
                        "ok": bool(r.get("ok")),
                        "error": r.get("error", ""),
                        "summary": r.get("summary") or {},
                    }
                    for r in (out.get("mcp_results") or [])
                ],
                "top": [_hit_ref(h) for h in hits[:5]],
            }
        elif node == "merge":
            tr = (out.get("trace") or [{}])[-1]
            evidence = out.get("evidence") or []
            meta = {
                "candidates": info.get("candidates"),
                "evidence": len(evidence),
                "local": tr.get("local", 0),
                "web": tr.get("web", 0),
                "nwdaf": tr.get("nwdaf", 0),
                "round": int(tr.get("round") or 0),
                "top": [_hit_ref(h) for h in evidence[:8]],
            }
            self.round = int(tr.get("round") or self.round)
        elif node == "grader":
            tr = (out.get("trace") or [{}])[-1]
            sufficient = bool(out.get("sufficient"))
            meta = {
                "kept": tr.get("kept", 0),
                "total": info.get("total"),
                "sufficient": sufficient,
                "missing": "" if sufficient else (out.get("refine_hint") or ""),
                "kept_refs": [_hit_ref(h) for h in (out.get("evidence") or [])[:8]],
            }
            meta.update(_usage_meta(out))
        elif node == "synthesizer":
            citations = out.get("citations") or []
            meta = {
                "chars": len(out.get("answer") or ""),
                "citations": len(citations),
                "citation_refs": [_cite_ref(c) for c in citations[:10]],
            }
            meta.update(_usage_meta(out))
        elif node == "verifier":
            verdict = out.get("verdict") or {}
            ok = bool(verdict.get("ok"))
            attempts = int(out.get("verify_attempts") or 0)
            meta = {
                "ok": ok,
                "issues": verdict.get("issues") or [],
                "unsupported": verdict.get("unsupported") or [],
                "retry": (not ok and attempts == 1),
                "attempts": attempts,
            }
            meta.update(_usage_meta(out))
        elif node == "persist":
            tr = (out.get("trace") or [{}])[-1]
            meta = {
                "turn_id": out.get("turn_id"),
                "latency_ms": tr.get("latency_ms"),
                "tokens_in": tr.get("tokens_in"),
                "tokens_out": tr.get("tokens_out"),
            }
        self._send({
            "node": node, "phase": "end", "round": self.round, "run_id": rid,
            "ms": int((time.time() - info["started"]) * 1000), "meta": meta,
        })


def _result(state: dict, sid: str) -> dict:
    return {
        "session_id": sid,
        "turn_id": state.get("turn_id"),
        "answer": state.get("answer", ""),
        "citations": state.get("citations") or [],
        "iterations": state.get("iterations", 0),
        "verdict": state.get("verdict") or {},
        "trace": state.get("trace") or [],
        "usage": state.get("usage") or [],
    }


@app.get("/api/health")
def health() -> dict:
    enabled = bool(CFG["NWDAF_MCP_ENABLED"])
    nwdaf = {"enabled": enabled, "ready": False, "error": "disabled"}
    if enabled:
        try:
            from nwdaf.inference import engine
            nwdaf = {"enabled": True, **engine().health()}
        except Exception as exc:  # noqa: BLE001
            nwdaf = {"enabled": True, "ready": False, "error": str(exc)[:300]}
    return {
        "ok": True,
        "collection": CFG["QDRANT_COLLECTION"],
        "sparse_collection": CFG["SPARSE_COLLECTION"],
        "profile": CFG["RAG_PROFILE"],
        "synth_model": CFG["SYNTH_MODEL"],
        "web_enabled": CFG["RAG_WEB_ENABLED"],
        "db": str(CFG["RAG_DB"]),
        "quota": _quota(),
        "nwdaf": nwdaf,
        "mcp": mcp_client().status(),
    }


@app.get("/api/mcp/health")
def mcp_health() -> dict:
    """Actively probe the MCP endpoint (may take a few seconds)."""
    return mcp_client().health(force=True)


@app.get("/api/diag")
def diag() -> dict:
    """Chan doan nhanh cau hinh tren server (khong lo gia tri secret)."""
    out: dict = {
        "env": {
            k: bool(CFG.get(k))
            for k in ("QDRANT_URL", "QDRANT_API_KEY", "OPENROUTER_API_KEY")
        },
        "profile": CFG["RAG_PROFILE"],
    }
    try:
        from rag.paths import BM25_STATS
        info = {"path": str(BM25_STATS), "exists": BM25_STATS.exists()}
        if BM25_STATS.exists():
            info["mb"] = round(BM25_STATS.stat().st_size / 1e6, 1)
            from rag import retrieval
            info["N"] = retrieval.stats().n_docs
        out["bm25"] = info
    except Exception as exc:  # noqa: BLE001
        out["bm25"] = {"error": str(exc)}
    try:
        from rag import retrieval
        cli = retrieval.client()
        cols = [c.name for c in cli.get_collections().collections]
        out["qdrant"] = {
            "collections": cols,
            "dense_count": cli.count(CFG["QDRANT_COLLECTION"], exact=False).count,
        }
    except Exception as exc:  # noqa: BLE001
        out["qdrant"] = {"error": str(exc)}
    return out


@app.get("/api/diag/search", dependencies=[Depends(guard)])
def diag_search(q: str) -> dict:
    """Chay thu retrieval cho mot cau hoi (ton 1 lan embedding)."""
    from rag import retrieval
    try:
        hits = retrieval.search(q)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "hits": len(hits),
        "top": [
            {
                "spec": (h.get("payload") or {}).get("spec"),
                "section": (h.get("payload") or {}).get("section"),
                "score": round(h.get("score", 0), 3),
                "source": h.get("source"),
            }
            for h in hits[:5]
        ],
    }


@app.post("/api/sessions")
def create_session() -> dict:
    return {"id": db.create_session()}


@app.get("/api/sessions")
def list_sessions() -> list[dict]:
    return db.list_sessions(50)


@app.get("/api/sessions/{sid}")
def get_session(sid: str) -> dict:
    turns = db.session_turns(sid)
    return {"id": sid, "turns": turns, "calls": db.session_llm_calls(sid)}


@app.delete("/api/sessions/{sid}")
def delete_session(sid: str) -> dict:
    return {"ok": db.delete_session(sid)}


@app.post("/api/chat", dependencies=[Depends(guard)])
def chat(body: ChatIn) -> dict:
    sid = _session(body.session_id)
    try:
        state = graph().invoke(
            {"session_id": sid, "question": body.question},
            config={"recursion_limit": 40},
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return _result(state, sid)


@app.post("/api/chat/stream", dependencies=[Depends(guard)])
def chat_stream(body: ChatIn) -> StreamingResponse:
    sid = _session(body.session_id)
    events: queue.Queue = queue.Queue()

    def run() -> None:
        token_sink.set(lambda text: events.put(("token", text)))
        try:
            state = graph().invoke(
                {"session_id": sid, "question": body.question},
                config={"recursion_limit": 40, "callbacks": [StepHandler(events)]},
            )
            events.put(("done", state))
        except Exception as exc:  # noqa: BLE001
            events.put(("error", str(exc)))

    threading.Thread(target=run, daemon=True).start()

    def gen():
        yield _sse({"type": "session", "session_id": sid})
        while True:
            kind, data = events.get()
            if kind == "token":
                yield _sse({"type": "token", "text": data})
            elif kind == "step":
                yield _sse({"type": "step", **data})
            elif kind == "error":
                yield _sse({"type": "error", "message": data})
                return
            else:
                yield _sse({"type": "done", **_result(data, sid)})
                return

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if _MCP_APP is not None:
    app.mount("/mcp", _MCP_APP)

if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
