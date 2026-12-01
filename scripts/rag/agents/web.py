"""Agent web: tim trang 3GPP va dua vao cung danh sach candidates."""
from __future__ import annotations

from rag import gpp_web
from rag.agents.common import trace
from rag.state import RAGState
from rel19.common import log


def web_retrieve(state: RAGState) -> dict:
    queries = state.get("web_queries") or state.get("sub_queries") or []
    question = state.get("question", "")
    rnd = int(state.get("iterations", 0))
    try:
        hits, meta = gpp_web.retrieve(queries, question=question)
    except Exception as exc:  # noqa: BLE001
        log.warning("web retrieve lỗi: %s", exc)
        hits, meta = [], {"queries": queries, "results": 0, "fetched": 0,
                          "cached": 0, "errors": [str(exc)[:180]], "ms": 0}

    for hit in hits:
        hit["round"] = rnd
        hit["sub_query"] = (queries[0] if queries else question)
    log.info("web retrieve: %d hit, %dms", len(hits), meta.get("ms", 0))
    return {
        "candidates": hits,
        "trace": [trace("web", round=rnd, **meta)],
    }
