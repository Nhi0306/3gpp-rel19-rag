from __future__ import annotations

import tarfile
from pathlib import Path

import anyio
import pytest
from mcp import Client

from config import CFG
from nwdaf.bootstrap import bootstrap
from nwdaf.mcp_server import mcp
from rag.agents.retriever import merge
from rag.agents.supervisor import _validated_calls
from rag.retrieval import citation_of
from rag.schemas import NwdafArguments, NwdafCall, Plan


def test_validated_calls_filters_and_clamps():
    tools = [{
        "name": "nwdaf_anomaly_alerts",
        "input_schema": {
            "properties": {
                "scenario": {"type": "string"},
                "threshold": {"type": "number"},
                "limit": {"type": "integer"},
                "cell_id": {"type": "string"},
                "slice_id": {"type": "string"},
            },
        },
    }]
    plan = Plan(nwdaf_calls=[
        NwdafCall(
            tool="nwdaf_anomaly_alerts",
            arguments=NwdafArguments(
                scenario="mixed_anomaly", task="anomaly", limit=999,
                cell_id="C018", only_anomaly=True,
            ),
        ),
        NwdafCall(tool="does_not_exist", arguments=NwdafArguments()),
    ])
    calls = _validated_calls(plan, tools)
    assert calls == [{
        "tool": "nwdaf_anomaly_alerts",
        "arguments": {"scenario": "mixed_anomaly", "limit": 20, "cell_id": "C018"},
    }]


def test_merge_puts_nwdaf_evidence_first():
    local = {
        "id": "local-1", "score": 0.9, "source_type": "local",
        "payload": {"spec": "23.501", "section": "5.7", "title": "PDU", "text": "x"},
    }
    nwdaf = {
        "id": "nwdaf-1", "score": 0.97, "source_type": "nwdaf", "source": "mcp",
        "payload": {
            "id": "nwdaf-1", "spec": "NWDAF", "section": "flash_crowd",
            "title": "NWDAF anomaly alerts", "text": "summary", "source_type": "nwdaf",
            "tool": "nwdaf_anomaly_alerts", "scenario": "flash_crowd",
        },
    }
    out = merge({"candidates": [local, nwdaf]})
    assert [h["id"] for h in out["evidence"]] == ["nwdaf-1", "local-1"]
    assert out["trace"][-1]["nwdaf"] == 1
    cite = citation_of(out["evidence"][0], 1)
    assert cite["source_type"] == "nwdaf"
    assert cite["scenario"] == "flash_crowd"


@pytest.mark.skipif(
    not (Path(CFG["NWDAF_SIM_DIR"]) / "cache" / "meta.json").exists(),
    reason="NWDAF feature cache is local-only",
)
def test_mcp_tools_in_memory():
    async def run():
        async with Client(mcp) as client:
            listed = await client.list_tools()
            names = {tool.name for tool in listed.tools}
            assert "nwdaf_anomaly_alerts" in names
            result = await client.call_tool("nwdaf_list_scenarios", {})
            assert not result.is_error
            data = result.structured_content
            if isinstance(data, dict) and isinstance(data.get("result"), list):
                data = data["result"]
            assert isinstance(data, list)
            assert any(item["scenario"] == "mixed_anomaly" for item in data)

    anyio.run(run)


def test_bootstrap_roundtrip(tmp_path, monkeypatch):
    src = tmp_path / "src"
    (src / "cache").mkdir(parents=True)
    (src / "cache" / "meta.json").write_text('{"runs": []}', encoding="utf-8")
    for task in ("anomaly", "sla", "forecast", "rootcause"):
        d = src / "models" / task
        d.mkdir(parents=True)
        (d / "model.joblib").write_bytes(b"x")

    archive = tmp_path / "seed.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(src / "cache", arcname="cache")
        tf.add(src / "models", arcname="models")

    target = tmp_path / "target"
    monkeypatch.setitem(CFG, "NWDAF_SIM_DIR", str(target))
    monkeypatch.setitem(CFG, "NWDAF_SEED_PATH", str(archive))
    monkeypatch.setitem(CFG, "NWDAF_SEED_URL", "")
    monkeypatch.setitem(CFG, "NWDAF_BOOTSTRAP_FORCE", True)
    monkeypatch.setitem(CFG, "NWDAF_BOOTSTRAP_REQUIRED", True)

    assert bootstrap() is True
    assert (target / "cache" / "meta.json").exists()
    for task in ("anomaly", "sla", "forecast", "rootcause"):
        assert (target / "models" / task / "model.joblib").exists()
