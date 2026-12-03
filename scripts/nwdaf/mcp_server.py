"""NWDAF MCP server (Streamable HTTP / stdio).

Tools are intentionally small and summary-oriented: an LLM should receive the
key numbers and a handful of rows, not hundreds of thousands of raw records.
The full Parquet data stays on the mounted volume.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Allow `python scripts/nwdaf/mcp_server.py` in addition to `-m nwdaf.mcp_server`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import anyio
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from nwdaf.inference import NWDAFError, engine

INSTRUCTIONS = """NWDAF Rel-19 synthetic analytics.

Use these tools when the user asks about network KPI anomalies, SLA risk,
PRB forecasting, or root-cause classification in the synthetic NWDAF dataset.
Always name the scenario and state that results are model predictions on
synthetic data, not live network measurements or 3GPP normative text.

Scenarios: normal_week, busy_hour, flash_crowd, urllc_sla, nf_overload,
handover_storm, mixed_anomaly.
"""

mcp = MCPServer(
    "NWDAF Rel-19 Analytics",
    version="0.1.0",
    instructions=INSTRUCTIONS,
    log_level="INFO",
)


async def _call(fn, *args, **kwargs):
    """Run pandas/sklearn work off the MCP event loop."""
    return await anyio.to_thread.run_sync(lambda: fn(*args, **kwargs))


@mcp.tool()
async def nwdaf_health() -> dict[str, Any]:
    """Return model/cache readiness for the NWDAF deployment."""
    try:
        return await _call(engine().health)
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"NWDAF health check failed: {exc}") from exc


@mcp.tool()
async def nwdaf_list_scenarios() -> list[dict[str, Any]]:
    """List available synthetic NWDAF scenarios and row counts."""
    try:
        return await _call(engine().scenarios)
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"Cannot list scenarios: {exc}") from exc


@mcp.tool()
async def nwdaf_model_info(task: str | None = None) -> dict[str, Any]:
    """Return trained model metadata and test metrics.

    Args:
        task: anomaly | sla | forecast | rootcause. Omit for all tasks.
    """
    try:
        return await _call(engine().model_info, task)
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"Cannot read model info: {exc}") from exc


@mcp.tool()
async def nwdaf_anomaly_alerts(
    scenario: str = "mixed_anomaly",
    threshold: float | None = None,
    limit: int = 20,
    cell_id: str = "",
    slice_id: str = "",
) -> dict[str, Any]:
    """Detect KPI anomalies and return a summary plus the highest-risk rows.

    Args:
        scenario: synthetic scenario name.
        threshold: optional probability threshold; defaults to the trained model.
        limit: maximum rows to return (1-100).
        cell_id: optional cell filter.
        slice_id: optional slice filter.
    """
    try:
        return await _call(
            engine().predict, "anomaly", scenario=scenario, threshold=threshold,
            limit=limit, cell_id=cell_id or None, slice_id=slice_id or None,
        )
    except NWDAFError as exc:
        raise ToolError(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"Anomaly inference failed: {exc}") from exc


@mcp.tool()
async def nwdaf_sla_risks(
    scenario: str = "urllc_sla",
    threshold: float | None = None,
    limit: int = 20,
    cell_id: str = "",
    slice_id: str = "",
) -> dict[str, Any]:
    """Predict next-bucket SLA violations and return the highest-risk rows.

    Args:
        scenario: synthetic scenario name.
        threshold: optional probability threshold; defaults to the trained model.
        limit: maximum rows to return (1-100).
        cell_id: optional cell filter.
        slice_id: optional slice filter.
    """
    try:
        return await _call(
            engine().predict, "sla", scenario=scenario, threshold=threshold,
            limit=limit, cell_id=cell_id or None, slice_id=slice_id or None,
        )
    except NWDAFError as exc:
        raise ToolError(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"SLA inference failed: {exc}") from exc


@mcp.tool()
async def nwdaf_forecast_prb(
    scenario: str = "normal_week",
    limit: int = 20,
    cell_id: str = "",
    slice_id: str = "",
) -> dict[str, Any]:
    """Forecast next-bucket PRB utilization and return summary/error rows.

    Args:
        scenario: synthetic scenario name.
        limit: maximum rows to return (1-100).
        cell_id: optional cell filter.
        slice_id: optional slice filter.
    """
    try:
        return await _call(
            engine().predict, "forecast", scenario=scenario, limit=limit,
            cell_id=cell_id or None, slice_id=slice_id or None,
        )
    except NWDAFError as exc:
        raise ToolError(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"Forecast failed: {exc}") from exc


@mcp.tool()
async def nwdaf_root_cause(
    scenario: str = "mixed_anomaly",
    limit: int = 20,
    cell_id: str = "",
    slice_id: str = "",
    only_anomaly: bool = True,
) -> dict[str, Any]:
    """Classify root causes on anomalous rows and return class distribution.

    Args:
        scenario: synthetic scenario name.
        limit: maximum rows to return (1-100).
        cell_id: optional cell filter.
        slice_id: optional slice filter.
        only_anomaly: keep only rows labelled as anomaly (recommended).
    """
    try:
        return await _call(
            engine().predict, "rootcause", scenario=scenario, limit=limit,
            cell_id=cell_id or None, slice_id=slice_id or None,
            only_anomaly=only_anomaly,
        )
    except NWDAFError as exc:
        raise ToolError(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"Root-cause inference failed: {exc}") from exc


@mcp.resource("nwdaf://scenarios")
async def scenarios_resource() -> str:
    """Available NWDAF scenarios as JSON."""
    return json.dumps(await _call(engine().scenarios), ensure_ascii=False, indent=2)


@mcp.resource("nwdaf://models/{task}")
async def model_resource(task: str) -> str:
    """Trained model metadata/metrics for one task as JSON."""
    try:
        info = await _call(engine().model_info, task)
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"Cannot read model {task!r}: {exc}") from exc
    return json.dumps(info, ensure_ascii=False, indent=2)


@mcp.prompt("nwdaf_incident_triage")
def incident_triage(scenario: str = "mixed_anomaly") -> str:
    """Prompt template for triaging a synthetic NWDAF incident."""
    return (
        f"Phân tích sự cố NWDAF trong scenario {scenario}. "
        "Gọi nwdaf_anomaly_alerts, nwdaf_sla_risks và nwdaf_root_cause, "
        "sau đó tóm tắt cell/slice rủi ro nhất, loại sự cố và khuyến nghị kiểm tra. "
        "Nêu rõ đây là dự đoán trên dữ liệu synthetic, không phải số liệu live."
    )


def run() -> None:
    """Run standalone over stdio (default) or Streamable HTTP."""
    import os

    from nwdaf.bootstrap import bootstrap

    bootstrap()
    transport = os.getenv("NWDAF_MCP_TRANSPORT", "stdio")
    if transport == "streamable-http":
        mcp.run(
            transport="streamable-http",
            host=os.getenv("NWDAF_MCP_HOST", "127.0.0.1"),
            port=int(os.getenv("NWDAF_MCP_PORT", "8001")),
        )
    else:
        mcp.run()


if __name__ == "__main__":
    run()
