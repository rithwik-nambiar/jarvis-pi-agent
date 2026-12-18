"""
core/context.py -- the two dependency-injection "contexts" used everywhere.

    ToolContext    passed to every built-in/MCP tool handler.
    PluginContext  a *safe, plain dict* handed to AI-written plugins.  Plugins
                   are untrusted code, so they never receive the raw Database
                   connection, the bot token, or the approval manager -- only
                   narrow callables (send_telegram, storage_path, memory, ...).

The PluginContext is a dict subclass with attribute access so plugin code can
use either `ctx["send_telegram"]` or `ctx.send_telegram`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable

import config
from core.utils import local_now, safe_path

if TYPE_CHECKING:  # avoid import cycles at runtime
    import httpx

    from approvals import ApprovalManager
    from core.db import Database
    from core.llm import LLMClient
    from core.mcp_client import MCPManager
    from core.telegram_client import TelegramClient
    from plugin_manager import PluginManager
    from tools.registry import ToolRegistry


# --------------------------------------------------------------------------- #
# Memory facade exposed to plugins/tools
# --------------------------------------------------------------------------- #
class MemoryFacade:
    """Narrow view over long-term memory, safe to hand to plugin code."""

    def __init__(self, db: "Database", profile_path: Path = config.PROFILE_PATH) -> None:
        self._db = db
        self._profile_path = profile_path

    async def remember(self, content: str, kind: str = "fact", tags: str = "") -> int:
        return await self._db.remember(content=content, kind=kind, tags=tags, source="plugin")

    async def recall(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        return await self._db.search_memory(query, limit=limit)

    async def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        return await self._db.list_memory(limit=limit)

    async def forget(self, mem_id: int) -> bool:
        return await self._db.forget(mem_id)

    def profile(self) -> str:
        try:
            return self._profile_path.read_text(encoding="utf-8")
        except OSError:
            return ""


# --------------------------------------------------------------------------- #
# Tool context
# --------------------------------------------------------------------------- #
@dataclass
class ToolContext:
    chat_id: int
    cfg: config.Settings
    db: "Database"
    tg: "TelegramClient"
    llm: "LLMClient"
    logger: logging.Logger
    approvals: "ApprovalManager | None" = None
    plugins: "PluginManager | None" = None
    mcp: "MCPManager | None" = None
    registry: "ToolRegistry | None" = None
    http: "httpx.AsyncClient | None" = None
    memory: MemoryFacade | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    async def send(self, text: str, *, buttons: dict[str, Any] | None = None, silent: bool = False) -> Any:
        return await self.tg.send_message(self.chat_id, text, buttons=buttons, silent=silent)

    async def send_file(self, path: Path, caption: str = "") -> Any:
        return await self.tg.send_document(self.chat_id, Path(path), caption=caption)

    async def status(self, text: str) -> None:
        """Short progress note while a long tool runs."""
        try:
            await self.tg.send_message(self.chat_id, text)
        except Exception:  # noqa: BLE001
            pass


# --------------------------------------------------------------------------- #
# Plugin context
# --------------------------------------------------------------------------- #
class PluginContext(dict):
    """dict with attribute access; handed to plugin hooks."""

    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def build_plugin_context(
    tool_ctx: ToolContext,
    *,
    plugin_name: str,
    plugin_logger: logging.Logger,
) -> PluginContext:
    """
    Build the sandboxed context dict for a plugin hook.

    Available keys (documented in prompts.SYSTEM_PROMPT for the model):
        send_telegram(text, buttons=None)      -> awaitable
        send_document(path, caption="")        -> awaitable
        run_agent(prompt, task="chat")         -> awaitable[str]
        storage_path(*parts, root="files")     -> pathlib.Path (sandboxed)
        memory                                 -> MemoryFacade
        logger                                 -> per-plugin Logger
        config                                 -> Settings (read-only by convention)
        find_files(query, limit=5)             -> awaitable[list[dict]]
        save_report(name, markdown)            -> awaitable[Path]
        kv_get(key, default=None) / kv_set(key, value)
        http                                   -> shared httpx.AsyncClient
        now()                                  -> timezone-aware datetime
        plugin_name                            -> str
    """

    async def send_telegram(text: str, buttons: dict[str, Any] | None = None) -> Any:
        return await tool_ctx.tg.send_message(tool_ctx.chat_id, str(text), buttons=buttons)

    async def send_document(path: str | Path, caption: str = "") -> Any:
        target = Path(path)
        if not target.is_absolute():
            target = storage_path(str(path))
        return await tool_ctx.tg.send_document(tool_ctx.chat_id, target, caption=caption)

    async def run_agent(prompt: str, task: str = "chat") -> str:
        runner = tool_ctx.extra.get("run_agent")
        if runner is None:
            # Plugin hooks can run before/outside the orchestrator (e.g. worker
            # boot hooks): fall back to a plain completion.
            return await tool_ctx.llm.text(str(prompt), task=task)
        return await runner(str(prompt), task=task)

    def storage_path(*parts: str | Path, root: str = "files") -> Path:
        base = getattr(config, f"{root.upper()}_DIR", None)
        if base is None:
            raise ValueError(f"unknown storage root: {root!r} (use files/inbox/reports/memory/jobs/logs/state)")
        rel = "/".join(str(p) for p in parts if str(p) != "")
        return safe_path(rel, root=base)

    async def find_files(query: str, limit: int = 5) -> list[dict[str, Any]]:
        return await tool_ctx.db.search_files(str(query), limit=limit)

    async def save_report(name: str, markdown: str) -> Path:
        from core.utils import slugify, write_text

        filename = name if name.endswith(".md") else f"{slugify(name)}.md"
        target = safe_path(filename, root=config.REPORTS_DIR)
        write_text(target, markdown)
        return target

    async def kv_get(key: str, default: Any = None) -> Any:
        return await tool_ctx.db.kv_get(f"plugin:{plugin_name}:{key}", default)

    async def kv_set(key: str, value: Any) -> None:
        await tool_ctx.db.kv_set(f"plugin:{plugin_name}:{key}", value)

    ctx = PluginContext(
        plugin_name=plugin_name,
        send_telegram=send_telegram,
        send_document=send_document,
        run_agent=run_agent,
        storage_path=storage_path,
        memory=tool_ctx.memory or MemoryFacade(tool_ctx.db),
        logger=plugin_logger,
        config=tool_ctx.cfg,
        find_files=find_files,
        save_report=save_report,
        kv_get=kv_get,
        kv_set=kv_set,
        http=tool_ctx.http,
        now=local_now,
        chat_id=tool_ctx.chat_id,
    )
    return ctx