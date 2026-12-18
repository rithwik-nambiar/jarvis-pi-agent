"""
core/mcp_client.py -- minimal Model Context Protocol client.

Supports remote MCP servers so the Pi can use GitHub/Notion/Drive/etc. without
installing their SDKs locally (which would blow the 512 MB RAM budget).

Transports
----------
* "http" -- Streamable HTTP (MCP 2024-11-05): JSON-RPC POSTs to one endpoint,
  responses may be `application/json` or `text/event-stream`; the server's
  `Mcp-Session-Id` response header is echoed on later requests.
* "sse"  -- legacy HTTP+SSE: GET the endpoint once to discover the message URL
  from an `event: endpoint` frame, then POST JSON-RPC to it while a background
  task reads responses off the stream.

We implement only what a tool-using agent needs: initialize, tools/list,
tools/call, ping.  No prompts/resources/sampling, no official SDK.

Config (.env):
    MCP_SERVERS=[{"name":"github","url":"https://mcp.example.com/mcp",
                  "transport":"http","headers":{"Authorization":"Bearer ..."}}]
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

import config
from core.utils import truncate

PROTOCOL_VERSION = "2024-11-05"
CLIENT_INFO = {"name": "pi-agent", "version": "1.0.0"}


class MCPError(RuntimeError):
    pass


@dataclass
class MCPTool:
    server: str
    name: str
    description: str
    input_schema: dict[str, Any]
    registered_name: str = ""


class MCPClient:
    def __init__(self, server: config.MCPServerConfig, logger: logging.Logger | None = None) -> None:
        self.server = server
        self.log = logger or logging.getLogger(f"mcp.{server.name}")
        self._client: httpx.AsyncClient | None = None
        self._session_id: str | None = None
        self._ids = itertools.count(1)
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._reader: asyncio.Task[None] | None = None
        self._endpoint: str | None = None
        self.initialized = False
        self.server_info: dict[str, Any] = {}

    # ------------------------------------------------------------------ #
    async def start(self) -> None:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self.server.headers,
        }
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.server.timeout, connect=10.0),
            headers=headers,
            follow_redirects=True,
        )
        if self.server.transport == "sse":
            await self._open_sse_stream()
        await self._initialize()

    async def close(self) -> None:
        if self._reader:
            self._reader.cancel()
            try:
                await self._reader
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._reader = None
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        self.initialized = False

    # ------------------------------------------------------------------ #
    async def _initialize(self) -> None:
        result = await self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"roots": {"listChanged": False}},
                "clientInfo": CLIENT_INFO,
            },
        )
        self.server_info = result or {}
        await self._notify("notifications/initialized", {})
        self.initialized = True
        self.log.info(
            "connected to %s (%s %s)", self.server.name,
            (self.server_info.get("serverInfo") or {}).get("name", "?"),
            (self.server_info.get("serverInfo") or {}).get("version", ""),
        )

    async def list_tools(self) -> list[MCPTool]:
        result = await self._request("tools/list", {})
        tools: list[MCPTool] = []
        for item in (result or {}).get("tools") or []:
            name = str(item.get("name") or "")
            if not name:
                continue
            tools.append(
                MCPTool(
                    server=self.server.name,
                    name=name,
                    description=str(item.get("description") or ""),
                    input_schema=item.get("inputSchema") or {"type": "object", "properties": {}},
                )
            )
        return tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        result = await self._request("tools/call", {"name": name, "arguments": arguments or {}})
        if result is None:
            return "MCP server returned no result"
        is_error = bool(result.get("isError"))
        parts: list[str] = []
        for block in result.get("content") or []:
            btype = block.get("type")
            if btype == "text":
                parts.append(str(block.get("text") or ""))
            elif btype == "resource":
                resource = block.get("resource") or {}
                parts.append(str(resource.get("text") or resource.get("uri") or "[resource]"))
            else:
                parts.append(f"[{btype} content omitted]")
        text = "\n".join(p for p in parts if p) or json.dumps(result, default=str)[:4000]
        return ("ERROR: " if is_error else "") + text

    # ------------------------------------------------------------------ #
    # JSON-RPC plumbing
    # ------------------------------------------------------------------ #
    async def _request(self, method: str, params: dict[str, Any], timeout: float | None = None) -> dict[str, Any] | None:
        if self._client is None:
            await self.start()
        assert self._client is not None
        req_id = next(self._ids)
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        url = self._endpoint or self.server.url
        headers = {"Mcp-Session-Id": self._session_id} if self._session_id else {}

        try:
            resp = await self._client.post(url, json=payload, headers=headers, timeout=timeout or self.server.timeout)
        except httpx.HTTPError as exc:
            raise MCPError(f"{self.server.name}: {method} failed: {exc}") from exc

        if resp.status_code >= 400:
            raise MCPError(f"{self.server.name}: {method} HTTP {resp.status_code}: {truncate(resp.text, 300)}")

        session = resp.headers.get("mcp-session-id")
        if session:
            self._session_id = session

        data = self._decode(resp)
        if data is not None:
            return self._unwrap(data)
        # Legacy SSE servers reply 202 and answer on the stream: wait for our id.
        if self.server.transport == "sse":
            future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
            self._pending[req_id] = future
            try:
                data = await asyncio.wait_for(future, timeout=self.server.timeout)
            except asyncio.TimeoutError as exc:
                raise MCPError(f"{self.server.name}: timed out waiting for {method}") from exc
            finally:
                self._pending.pop(req_id, None)
            return self._unwrap(data)
        raise MCPError(f"{self.server.name}: empty response for {method}")

    async def _notify(self, method: str, params: dict[str, Any]) -> None:
        if self._client is None:
            return
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        url = self._endpoint or self.server.url
        headers = {"Mcp-Session-Id": self._session_id} if self._session_id else {}
        try:
            await self._client.post(url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            self.log.debug("notification %s failed: %s", method, exc)

    @staticmethod
    def _unwrap(data: dict[str, Any]) -> Any:
        if "error" in data:
            err = data["error"] or {}
            raise MCPError(f"MCP error {err.get('code')}: {err.get('message')}")
        return data.get("result")

    @staticmethod
    def _decode(resp: httpx.Response) -> dict[str, Any] | None:
        ctype = resp.headers.get("content-type", "")
        if "text/event-stream" in ctype:
            for line in resp.text.splitlines():
                line = line.strip()
                if line.startswith("data:"):
                    chunk = line[5:].strip()
                    try:
                        return json.loads(chunk)
                    except json.JSONDecodeError:
                        continue
            return None
        try:
            return resp.json()
        except (json.JSONDecodeError, ValueError):
            return None

    async def _open_sse_stream(self) -> None:
        """Legacy SSE: connect, read the endpoint event, keep reading responses."""
        if self._client is None:
            return
        ready = asyncio.get_running_loop().create_future()

        async def _reader() -> None:
            try:
                async with self._client.stream("GET", self.server.url) as resp:  # type: ignore[union-attr]
                    if resp.status_code >= 400:
                        raise MCPError(f"SSE connect failed: HTTP {resp.status_code}")
                    event = "message"
                    async for raw in resp.aiter_lines():
                        line = raw.strip()
                        if line.startswith("event:"):
                            event = line[6:].strip()
                        elif line.startswith("data:"):
                            chunk = line[5:].strip()
                            if event == "endpoint":
                                self._endpoint = _absolute(self.server.url, chunk)
                                if not ready.done():
                                    ready.set_result(True)
                                continue
                            try:
                                message = json.loads(chunk)
                            except json.JSONDecodeError:
                                continue
                            msg_id = message.get("id")
                            if msg_id is not None and msg_id in self._pending:
                                fut = self._pending[msg_id]
                                if not fut.done():
                                    fut.set_result(message)
                        elif line == "":
                            event = "message"
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self.log.warning("SSE stream for %s ended: %s", self.server.name, exc)
                if not ready.done():
                    ready.set_exception(MCPError(f"SSE stream failed: {exc}"))

        self._reader = asyncio.create_task(_reader(), name=f"mcp-sse-{self.server.name}")
        try:
            await asyncio.wait_for(ready, timeout=15)
        except asyncio.TimeoutError:
            # Some servers expect the first POST to establish the stream; fall
            # back to posting directly at the configured URL.
            self.log.warning("%s: no SSE endpoint event, using POST-only mode", self.server.name)


def _absolute(base: str, maybe_relative: str) -> str:
    if maybe_relative.startswith("http://") or maybe_relative.startswith("https://"):
        return maybe_relative
    from urllib.parse import urljoin

    return urljoin(base, maybe_relative)


def safe_tool_name(server: str, tool: str) -> str:
    """OpenAI function names: ^[a-zA-Z0-9_-]{1,64}$."""
    raw = f"mcp_{server}_{tool}"
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", raw)
    return cleaned[:64]


class MCPManager:
    """Owns all configured MCP connections and exposes their tools to the LLM."""

    def __init__(self, cfg: config.Settings, logger: logging.Logger | None = None) -> None:
        self.cfg = cfg
        self.log = logger or logging.getLogger("mcp")
        self.clients: dict[str, MCPClient] = {}
        self.tools: dict[str, MCPTool] = {}

    async def start(self, registry: Any) -> dict[str, int]:
        """Connect every enabled server and register its tools. Returns tool counts."""
        counts: dict[str, int] = {}
        for server in self.cfg.mcp_servers:
            if not server.enabled:
                continue
            client = MCPClient(server, logging.getLogger(f"mcp.{server.name}"))
            try:
                await client.start()
                tools = await client.list_tools()
                self.clients[server.name] = client
                source = f"mcp:{server.name}"
                registry.remove_source(source)
                for tool in tools:
                    tool.registered_name = safe_tool_name(server.name, tool.name)
                    # Avoid collisions with built-ins: prefer the server name.
                    if registry.get(tool.registered_name):
                        tool.registered_name = f"{tool.registered_name}_{len(self.tools)}"
                    self.tools[tool.registered_name] = tool
                    self._register(registry, client, tool, source)
                counts[server.name] = len(tools)
                self.log.info("MCP %s: %d tools", server.name, len(tools))
            except Exception as exc:  # noqa: BLE001
                self.log.warning("MCP server %s unavailable: %s", server.name, exc)
                await client.close()
                counts[server.name] = 0
        return counts

    def _register(self, registry: Any, client: MCPClient, tool: MCPTool, source: str) -> None:
        from tools.registry import Tool, ToolResult

        async def handler(args: dict[str, Any], ctx: Any) -> ToolResult:
            try:
                text = await client.call_tool(tool.name, args)
            except MCPError as exc:
                return ToolResult(ok=False, text=str(exc))
            return ToolResult(text=text, data={"mcp": tool.name, "server": tool.server})

        registry.register(
            Tool(
                name=tool.registered_name,
                description=f"[MCP {tool.server}] {tool.description or tool.name}",
                parameters=tool.input_schema or {"type": "object", "properties": {}},
                handler=handler,
                source=source,
                tags=("mcp",),
            )
        )

    async def close(self) -> None:
        for client in list(self.clients.values()):
            try:
                await client.close()
            except Exception:  # noqa: BLE001
                pass
        self.clients.clear()
        self.tools.clear()

    def stats(self) -> dict[str, Any]:
        return {
            "servers": [
                {
                    "name": name,
                    "tools": sum(1 for t in self.tools.values() if t.server == name),
                    "connected": client.initialized,
                }
                for name, client in self.clients.items()
            ],
            "tool_count": len(self.tools),
        }