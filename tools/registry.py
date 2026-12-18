"""
tools/registry.py -- tool definitions, JSON schemas and safe dispatch.

Every capability the model can call (built-in Python tools and remote MCP
tools) is described here in OpenAI/NIM function-calling format.

A tool handler is:

    async def handler(args: dict, ctx: ToolContext) -> ToolResult | str | dict

Handlers never see raw Telegram objects; they get a ToolContext (config, db,
telegram client, llm, approvals, plugins...).  Exceptions are caught centrally
and converted into a tool error message, so a failing tool never kills a turn.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Sequence

from core.context import ToolContext
from core.utils import truncate

MAX_TOOL_OUTPUT_CHARS = 12000  # keep tool results from blowing up the context window

Handler = Callable[[dict[str, Any], ToolContext], Awaitable[Any]]


@dataclass
class ToolResult:
    ok: bool = True
    text: str = ""
    data: Any = None
    artifacts: list[Path] = field(default_factory=list)
    reveal_to_user: bool = False  # send `text` to Telegram immediately (e.g. a report)

    def to_tool_content(self, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
        body = self.text or ("ok" if self.ok else "error")
        if not self.ok:
            body = f"ERROR: {body}"
        return truncate(body, limit)


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Handler
    requires_approval: bool = False
    source: str = "builtin"  # builtin | mcp:<server>
    tags: tuple[str, ...] = ()

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": truncate(self.description, 900),
                "parameters": self.parameters
                or {"type": "object", "properties": {}, "required": []},
            },
        }


def schema(properties: dict[str, Any] | None = None, required: Sequence[str] = ()) -> dict[str, Any]:
    """Tiny helper so tool modules read cleanly."""
    props = properties or {}
    return {
        "type": "object",
        "properties": props,
        "required": list(required),
        "additionalProperties": False,
    }


def P(type_: str, description: str, **extra: Any) -> dict[str, Any]:
    """Property shorthand: P("string", "the query")."""
    d: dict[str, Any] = {"type": type_, "description": description}
    d.update(extra)
    return d


class ToolRegistry:
    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.log = logger or logging.getLogger("tools")
        self._tools: dict[str, Tool] = {}

    # ------------------------------------------------------------------ #
    def register(self, tool: Tool) -> Tool:
        if tool.name in self._tools and self._tools[tool.name].source != tool.source:
            self.log.debug("tool %s replaced (source %s -> %s)", tool.name, self._tools[tool.name].source, tool.source)
        self._tools[tool.name] = tool
        return tool

    def tool(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any] | None = None,
        *,
        requires_approval: bool = False,
        source: str = "builtin",
        tags: Sequence[str] = (),
    ) -> Callable[[Handler], Handler]:
        def decorator(fn: Handler) -> Handler:
            self.register(
                Tool(
                    name=name,
                    description=description,
                    parameters=parameters or schema(),
                    handler=fn,
                    requires_approval=requires_approval,
                    source=source,
                    tags=tuple(tags),
                )
            )
            return fn

        return decorator

    def remove_source(self, source: str) -> int:
        names = [n for n, t in self._tools.items() if t.source == source]
        for n in names:
            del self._tools[n]
        return len(names)

    # ------------------------------------------------------------------ #
    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def all(self) -> list[Tool]:
        return sorted(self._tools.values(), key=lambda t: t.name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self, exclude: Iterable[str] = ()) -> list[dict[str, Any]]:
        skip = set(exclude)
        return [t.schema() for t in self._tools.values() if t.name not in skip]

    # ------------------------------------------------------------------ #
    async def call(self, name: str, args: dict[str, Any] | None, ctx: ToolContext) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(ok=False, text=f"unknown tool: {name}. Available: {', '.join(self.names())}")
        args = args or {}
        if not isinstance(args, dict):
            args = {"value": args}
        try:
            result = tool.handler(args, ctx)
            if inspect.isawaitable(result):
                result = await result
            return self._coerce(result)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - tool failures are data, not crashes
            self.log.exception("tool %s failed", name)
            return ToolResult(ok=False, text=f"{type(exc).__name__}: {exc}")

    @staticmethod
    def _coerce(result: Any) -> ToolResult:
        if isinstance(result, ToolResult):
            return result
        if isinstance(result, str):
            return ToolResult(text=result)
        if isinstance(result, dict):
            # A dict with a "text" key is treated as a result payload; otherwise
            # serialise it for the model.
            if "text" in result:
                return ToolResult(
                    text=str(result.get("text", "")),
                    data=result.get("data"),
                    ok=bool(result.get("ok", True)),
                )
            import json

            return ToolResult(text=json.dumps(result, ensure_ascii=False, default=str), data=result)
        if result is None:
            return ToolResult(text="done")
        return ToolResult(text=str(result))