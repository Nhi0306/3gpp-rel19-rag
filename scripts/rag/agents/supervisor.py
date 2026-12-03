"""Agent 1: Supervisor - phan tich cau hoi, tach filter, viet lai truy van."""
from __future__ import annotations

from config import CFG
from rag.agents.common import schema_hint, trace, usage_dict
from rag.llm import Usage, call_json, model_name
from rag.mcp_client import client as mcp_client
from rag.schemas import Plan
from rag.state import RAGState
from rel19.common import log

SYSTEM = """Bạn là Supervisor của hệ thống tra cứu tài liệu 3GPP Release 19.

Nhiệm vụ: phân tích câu hỏi và trả về DUY NHẤT một JSON theo schema:
{schema}

Quy tắc:
- specs: số hiệu spec nếu người dùng nhắc tới. LUÔN chuẩn hoá về dạng số, ví dụ
  "TS 23.501" -> "23.501", "spec 38.304" -> "38.304". Để rỗng chỉ khi câu hỏi không nêu spec nào.
- section: số điều khoản nếu được nhắc (vd "5.7.1", "7.4"). Để rỗng nếu không có.
- sub_queries: 1-3 truy vấn tiếng Anh độc lập, giàu thuật ngữ 3GPP, dùng để tìm kiếm.
  TUYỆT ĐỐI không sao chép nguyên văn câu hỏi tiếng Việt; luôn dịch/viết lại sang tiếng Anh.
  Nếu câu hỏi so sánh nhiều khía cạnh, tách thành nhiều truy vấn.
  Ví dụ: "TS 23.501 quy định gì về PDU Session?" ->
  specs=["23.501"], sub_queries=["PDU Session establishment and management 5GS"].
- Nếu câu hỏi nối tiếp ngữ cảnh hội thoại trước (đại từ "nó", "còn ... thì sao"),
  hãy viết lại thành câu đầy đủ dựa trên lịch sử.
- language: "vi" nếu người dùng hỏi tiếng Việt, ngược lại "en".
- intent: lookup | compare | procedure | definition | other.
- nwdaf_calls: CHỈ dùng khi câu hỏi cần dữ liệu vận hành/dự đoán của NWDAF
  (anomaly, SLA, PRB, root cause, cell/slice/scenario, KPI synthetic).
  Với câu hỏi quy định 3GPP thuần tuý thì để [].
  Chọn tool từ danh sách dưới đây, tối đa 3 call. Không bịa tên tool.
  Nếu người dùng không nêu scenario, bỏ trống để tool dùng mặc định.
  Nếu không chắc, để [] — RAG vẫn trả lời bằng tài liệu.

NWDAF tools hiện có:
{tools}
"""


def _catalog_text(tools: list[dict]) -> str:
    if not tools:
        return "(không có tool NWDAF; đừng tạo nwdaf_calls)"
    lines = []
    for tool in tools:
        schema = tool.get("input_schema") or {}
        props = schema.get("properties") or {}
        required = set(schema.get("required") or [])
        args = []
        for name, spec in props.items():
            typ = spec.get("type") or "any"
            default = spec.get("default")
            suffix = ""
            if name in required:
                suffix = " (bắt buộc)"
            elif default is not None:
                suffix = f" (mặc định {default!r})"
            args.append(f"{name}: {typ}{suffix}")
        desc = " ".join(str(tool.get("description") or "").split())[:220]
        lines.append(f"- {tool.get('name')}({', '.join(args)}): {desc}")
    return "\n".join(lines)


def supervisor(state: RAGState) -> dict:
    question = state.get("question", "").strip()
    history = state.get("history_text") or "(không có)"
    refine = state.get("refine_hint") or ""
    iterations = int(state.get("iterations", 0))
    if refine:
        iterations += 1

    tools = mcp_client().tool_catalog()
    user = f"Lịch sử hội thoại gần đây:\n{history}\n\nCâu hỏi hiện tại: {question}"
    if refine:
        user += f"\n\nLần tìm trước thiếu thông tin: {refine}\nHãy viết lại truy vấn để bù phần thiếu."

    try:
        plan, usage = call_json(
            "supervisor",
            SYSTEM.format(schema=schema_hint(Plan), tools=_catalog_text(tools)),
            user,
            Plan,
            temperature=0.1,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("supervisor fallback: %s", exc)
        plan = Plan(sub_queries=[question])
        usage = Usage(agent="supervisor", model=model_name("supervisor"))

    subs = [q.strip() for q in plan.sub_queries if q.strip()][: CFG["RAG_MAX_SUBQUERIES"]]
    if not subs:
        subs = [question]
    specs = [s.strip() for s in plan.specs if s.strip()][:3]
    calls = _validated_calls(plan, tools)

    log.info("supervisor: intent=%s specs=%s subs=%s nwdaf_calls=%d",
             plan.intent, specs, subs, len(calls))
    return {
        "language": plan.language or "vi",
        "intent": plan.intent or "lookup",
        "specs": specs,
        "section": plan.section or "",
        "sub_queries": subs,
        "nwdaf_calls": calls,
        "refine_hint": "",
        "iterations": iterations,
        "trace": [trace("supervisor", intent=plan.intent, specs=specs,
                        section=plan.section, sub_queries=subs,
                        nwdaf_calls=len(calls))],
        "usage": [usage_dict(usage)],
    }


def _validated_calls(plan: Plan, tools: list[dict]) -> list[dict]:
    """Keep only real tool names and clamp arguments to our safety budget."""
    if not tools or not plan.nwdaf_calls:
        return []
    known = {t["name"]: t for t in tools if t.get("name")}
    max_calls = max(1, int(CFG["NWDAF_MCP_MAX_CALLS"]))
    max_rows = max(1, int(CFG["NWDAF_MCP_MAX_ROWS"]))
    calls: list[dict] = []
    for item in plan.nwdaf_calls[:max_calls]:
        name = str(item.tool or "").strip()
        if name not in known:
            log.info("supervisor: dropping unknown NWDAF tool %r", name)
            continue
        args = (
            item.arguments.model_dump(exclude_none=True)
            if hasattr(item.arguments, "model_dump")
            else dict(item.arguments or {})
        )
        allowed = set(((known[name].get("input_schema") or {}).get("properties") or {}).keys())
        if allowed:
            args = {k: v for k, v in args.items() if k in allowed}
        else:
            args = {}
        if "limit" in args:
            try:
                args["limit"] = max(1, min(int(args["limit"]), max_rows))
            except (TypeError, ValueError):
                args.pop("limit", None)
        calls.append({"tool": name, "arguments": args})
    return calls
