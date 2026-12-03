"""Thread-safe MCP client used by the synchronous LangGraph pipeline.

The MCP Python SDK is async-only.  LangGraph nodes are synchronous, so this
module owns one background asyncio loop and submits MCP coroutines to it.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any

from config import CFG
from rel19.common import log


class MCPClient:
    def __init__(self) -> None:
        self.enabled = bool(CFG["NWDAF_MCP_ENABLED"])
        self.url = str(CFG["NWDAF_MCP_URL"])
        self.token = str(CFG["NWDAF_MCP_TOKEN"] or "")
        self.timeout = float(CFG["NWDAF_MCP_TIMEOUT"])
        self.max_calls = max(1, int(CFG["NWDAF_MCP_MAX_CALLS"]))
        self.max_rows = max(1, int(CFG["NWDAF_MCP_MAX_ROWS"]))
        self.tool_ttl = max(5, int(CFG["NWDAF_MCP_TOOL_TTL"]))
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._loop_lock = threading.Lock()
        self._tools: list[dict] | None = None
        self._tools_at = 0.0
        self._last_error = ""
        self._last_ok_at = 0.0

    # ---- asyncio bridge ------------------------------------------------
    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._loop_lock:
            if self._loop is None or self._loop.is_closed():
                self._loop = asyncio.new_event_loop()
                self._thread = threading.Thread(
                    target=self._loop.run_forever,
                    name="nwdaf-mcp-client",
                    daemon=True,
                )
                self._thread.start()
            return self._loop

    def _run(self, coro, timeout: float | None = None):
        loop = self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        try:
            return future.result(timeout=timeout or self.timeout)
        except Exception:
            future.cancel()
            raise

    # ---- MCP connection ------------------------------------------------
    async def _with_client(self, fn):
        from mcp import Client
        from mcp.client.streamable_http import (
            create_mcp_http_client,
            streamable_http_client,
        )

        headers = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        async with create_mcp_http_client(headers=headers or None) as http_client:
            transport = streamable_http_client(self.url, http_client=http_client)
            async with Client(transport) as client:
                return await fn(client)

    async def _list_tools(self) -> list[dict]:
        async def inner(client):
            result = await client.list_tools()
            out = []
            for tool in result.tools:
                out.append({
                    "name": tool.name,
                    "description": tool.description or "",
                    "input_schema": tool.input_schema or {},
                })
            return out

        return await self._with_client(inner)

    async def _call_many(self, calls: list[dict]) -> list[dict]:
        async def inner(client):
            results = []
            for call in calls:
                name = str(call.get("tool") or call.get("name") or "")
                args = call.get("arguments") or {}
                if not isinstance(args, dict):
                    args = {}
                try:
                    result = await client.call_tool(name, args)
                    if result.is_error:
                        text = _content_text(result)
                        results.append({
                            "tool": name, "arguments": args, "ok": False,
                            "error": text or "tool returned is_error=True",
                        })
                        continue
                    data = result.structured_content
                    if data is None:
                        text = _content_text(result)
                        try:
                            data = json.loads(text) if text else None
                        except json.JSONDecodeError:
                            data = {"text": text}
                    results.append({
                        "tool": name, "arguments": args, "ok": True,
                        "data": data,
                    })
                except Exception as exc:  # noqa: BLE001
                    results.append({
                        "tool": name, "arguments": args, "ok": False,
                        "error": str(exc),
                    })
            return results

        return await self._with_client(inner)

    # ---- public sync API ----------------------------------------------
    def tool_catalog(self, force: bool = False) -> list[dict]:
        if not self.enabled:
            return []
        now = time.time()
        if not force and self._tools is not None and now - self._tools_at < self.tool_ttl:
            return self._tools
        try:
            tools = self._run(self._list_tools(), timeout=min(self.timeout, 8.0))
            self._tools = tools
            self._tools_at = now
            self._last_ok_at = now
            self._last_error = ""
            log.info("mcp: discovered %d tools", len(tools))
            return tools
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)[:300]
            log.warning("mcp: tool discovery failed: %s", exc)
            if self._tools is not None:
                return self._tools
            return []

    def call_many(self, calls: list[dict]) -> list[dict]:
        if not self.enabled or not calls:
            return []
        calls = calls[: self.max_calls]
        try:
            results = self._run(self._call_many(calls))
            self._last_ok_at = time.time()
            self._last_error = ""
            return results
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)[:300]
            log.warning("mcp: call failed: %s", exc)
            return [{
                "tool": str(c.get("tool") or c.get("name") or ""),
                "arguments": c.get("arguments") or {},
                "ok": False,
                "error": str(exc),
            } for c in calls]

    def status(self) -> dict:
        """Cached status only: safe for a high-frequency health endpoint."""
        return {
            "enabled": self.enabled,
            "ok": bool(self._tools),
            "url": self.url,
            "tools": len(self._tools or []),
            "tool_names": [t["name"] for t in (self._tools or [])],
            "last_ok_at": self._last_ok_at or None,
            "error": self._last_error,
        }

    def health(self, force: bool = False) -> dict:
        if not self.enabled:
            return {"enabled": False, "ok": False, "url": self.url,
                    "tools": 0, "error": "disabled"}
        tools = self.tool_catalog(force=force)
        return {
            "enabled": True,
            "ok": bool(tools),
            "url": self.url,
            "tools": len(tools),
            "tool_names": [t["name"] for t in tools],
            "last_ok_at": self._last_ok_at or None,
            "error": self._last_error,
        }

    def close(self) -> None:
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(loop.stop)
        finally:
            self._loop = None


def _content_text(result: Any) -> str:
    parts = []
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if text:
            parts.append(str(text))
    return "\n".join(parts).strip()


_CLIENT: MCPClient | None = None
_CLIENT_LOCK = threading.Lock()


def client() -> MCPClient:
    global _CLIENT
    if _CLIENT is None:
        with _CLIENT_LOCK:
            if _CLIENT is None:
                _CLIENT = MCPClient()
    return _CLIENT
