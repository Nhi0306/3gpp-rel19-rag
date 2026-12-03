"""Ham dung chung cho cac agent."""
from __future__ import annotations

import json
from dataclasses import asdict

from rag.llm import Usage


def usage_dict(usage: Usage) -> dict:
    d = asdict(usage)
    d["status"] = "ok"
    return d


def schema_hint(schema) -> str:
    return json.dumps(schema.model_json_schema(), ensure_ascii=False)


def format_evidence(hits: list[dict], max_chars: int = 2200) -> str:
    blocks: list[str] = []
    for i, h in enumerate(hits, 1):
        p = h.get("payload") or {}
        text = " ".join(str(p.get("text", "")).split())
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + " ..."
        source_type = h.get("source_type") or p.get("source_type") or "local"
        if source_type == "web":
            head = f"[{i}] 3GPP Web — {p.get('title', '')}\nURL: {p.get('url', '')}"
        elif source_type == "nwdaf":
            head = (
                f"[{i}] NWDAF MCP — {p.get('title', '')} "
                f"(scenario: {p.get('scenario', '')}, synthetic prediction)"
            )
        else:
            head = (
                f"[{i}] {p.get('spec', '')} v{p.get('version', '')} "
                f"§{p.get('section', '')} — {p.get('title', '')}"
            )
        blocks.append(f"{head}\n{text}")
    return "\n\n".join(blocks)


def trace(agent: str, **data) -> dict:
    return {"agent": agent, **data}
