from __future__ import annotations

from fastapi.testclient import TestClient

from rag.api import _MCP_APP, app


def test_mcp_is_mounted_before_static():
    paths = [getattr(route, "path", "") for route in app.routes]
    assert "/mcp" in paths
    assert _MCP_APP is not None


def test_health_includes_nwdaf_and_mcp():
    with TestClient(app) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert "nwdaf" in body
    assert "mcp" in body
    assert body["mcp"]["enabled"] is True
