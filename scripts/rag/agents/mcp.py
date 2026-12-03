"""MCP node: goi NWDAF tools va bien ket qua thanh evidence co trich dan."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from rag.agents.common import trace
from rag.mcp_client import client as mcp_client
from rag.state import RAGState
from rel19.common import log

TOOL_LABEL = {
    "nwdaf_anomaly_alerts": "NWDAF anomaly alerts",
    "nwdaf_sla_risks": "NWDAF SLA risks",
    "nwdaf_forecast_prb": "NWDAF PRB forecast",
    "nwdaf_root_cause": "NWDAF root cause",
    "nwdaf_model_info": "NWDAF model info",
    "nwdaf_list_scenarios": "NWDAF scenarios",
    "nwdaf_health": "NWDAF health",
}

ROW_KEYS = (
    "bucket", "cell_id", "slice_id", "label_type", "anomaly_type",
    "incident_ids", "y_true", "y_pred", "y_prob", "y_prob_max",
    "prb_next", "abs_error",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _compact(value, max_chars: int = 900) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + " ..."


def _text_for(tool: str, data: dict) -> tuple[str, dict]:
    summary = data.get("summary") or {}
    rows = data.get("rows") or []
    scenario = str(data.get("scenario") or summary.get("scenario") or "")
    task = str(data.get("task") or summary.get("task") or "")
    lines = [
        f"NWDAF tool={tool} task={task} scenario={scenario}",
        f"Summary: {_compact(summary if summary else data)}",
    ]
    filters = data.get("filters") or {}
    if filters.get("cell_id") or filters.get("slice_id"):
        lines.append(f"Filters: {_compact(filters, 240)}")
    lines.append(f"Rows returned: {len(rows)} of {data.get('row_count', '?')}")
    for row in rows[:8]:
        keep = {k: row.get(k) for k in ROW_KEYS if row.get(k) not in (None, "")}
        lines.append(f"- {_compact(keep, 420)}")
    text = "\n".join(lines)
    meta = {
        "task": task,
        "scenario": scenario,
        "summary": summary,
        "filters": filters,
        "row_count": data.get("row_count"),
        "rows": rows[:8],
    }
    return text, meta


def mcp_retrieve(state: RAGState) -> dict:
    calls = state.get("nwdaf_calls") or []
    rnd = int(state.get("iterations", 0))
    if not calls:
        return {
            "mcp_results": [],
            "mcp_error": "",
            "trace": [trace("mcp", calls=0, evidence=0, round=rnd)],
        }

    results = mcp_client().call_many(calls)
    candidates: list[dict] = []
    errors: list[str] = []
    for i, result in enumerate(results, 1):
        tool = str(result.get("tool") or "")
        if not result.get("ok"):
            errors.append(f"{tool}: {str(result.get('error') or 'unknown error')[:240]}")
            continue
        data = result.get("data")
        if not isinstance(data, dict):
            data = {"summary": {"value": data}}
        text, meta = _text_for(tool, data)
        scenario = meta.get("scenario") or "unknown"
        cid = f"nwdaf:{tool}:{scenario}:{i}"
        label = TOOL_LABEL.get(tool, tool)
        payload = {
            "id": cid,
            "spec": "NWDAF",
            "version": "synthetic",
            "section": scenario,
            "section_path": f"nwdaf/{tool}/{scenario}",
            "title": f"{label} — {scenario}",
            "text": text,
            "source_type": "nwdaf",
            "tool": tool,
            "scenario": scenario,
            "task": meta.get("task", ""),
            "summary": meta.get("summary") or {},
            "filters": meta.get("filters") or {},
            "row_count": meta.get("row_count"),
            "rows": meta.get("rows") or [],
            "retrieved_at": _utc_now(),
        }
        candidates.append({
            "id": cid,
            "score": 0.97 - 0.01 * (i - 1),
            "payload": payload,
            "source": "mcp",
            "source_type": "nwdaf",
            "round": rnd,
            "sub_query": tool,
        })

    error = "; ".join(errors)
    log.info("mcp: %d call, %d evidence, %d error", len(calls), len(candidates), len(errors))
    return {
        "candidates": candidates,
        "mcp_results": [
            {
                "tool": r.get("tool"),
                "arguments": r.get("arguments") or {},
                "ok": bool(r.get("ok")),
                "error": str(r.get("error") or "")[:300],
                "summary": ((r.get("data") or {}).get("summary")
                            if isinstance(r.get("data"), dict) else None),
            }
            for r in results
        ],
        "mcp_error": error,
        "trace": [trace(
            "mcp", calls=len(calls), evidence=len(candidates),
            errors=len(errors), round=rnd,
        )],
    }
