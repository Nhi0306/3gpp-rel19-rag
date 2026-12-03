"""Agent 2: Retriever - dense || sparse cho tung sub-query, va buoc merge."""
from __future__ import annotations

from config import CFG
from rag import retrieval
from rag.agents.common import trace
from rag.state import RAGState
from rel19.common import log


def retrieve(state: RAGState) -> dict:
    query = state.get("sub_query") or state.get("question", "")
    specs = state.get("specs") or []
    section = state.get("section") or ""
    rnd = int(state.get("iterations", 0))
    try:
        hits = retrieval.search(query, specs=specs, section=section)
    except Exception as exc:  # noqa: BLE001
        log.warning("retrieve lỗi (%s): %s", query, exc)
        hits = []
    for h in hits:
        h["round"] = rnd
        h["sub_query"] = query
        h["source_type"] = "local"
    log.info("retrieve: %d hit cho %r", len(hits), query)
    return {
        "candidates": hits,
        "trace": [trace("retriever", query=query, hits=len(hits), round=rnd)],
    }


def merge(state: RAGState) -> dict:
    """Gop ket qua local + web + NWDAF cua vong hien tai, dedupe, giu quota."""
    cands = state.get("candidates") or []
    if not cands:
        return {"evidence": [], "trace": [trace("merge", evidence=0)]}
    latest = max(int(c.get("round", 0)) for c in cands)
    cands = [c for c in cands if int(c.get("round", 0)) == latest]

    local: dict[str, dict] = {}
    web: dict[str, dict] = {}
    nwdaf: dict[str, dict] = {}
    for c in cands:
        source_type = c.get("source_type")
        if source_type == "web":
            bucket = web
        elif source_type == "nwdaf":
            bucket = nwdaf
        else:
            bucket = local
        cid = c["id"]
        if cid not in bucket or c["score"] > bucket[cid]["score"]:
            bucket[cid] = c

    local_ranked = sorted(local.values(), key=lambda x: x["score"], reverse=True)[:24]
    web_ranked = sorted(web.values(), key=lambda x: x["score"], reverse=True)[:CFG["RAG_WEB_EVIDENCE"]]
    nwdaf_ranked = sorted(nwdaf.values(), key=lambda x: x["score"], reverse=True)[:6]
    # NWDAF first: the synthesizer only reads the first 10 evidence blocks, and
    # operational questions need the model output more than generic spec chunks.
    ranked = nwdaf_ranked + local_ranked + web_ranked
    return {
        "evidence": ranked,
        "trace": [trace(
            "merge", evidence=len(ranked), local=len(local_ranked),
            web=len(web_ranked), nwdaf=len(nwdaf_ranked), round=latest,
        )],
    }
