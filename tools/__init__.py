"""
tools package -- builds the ToolRegistry from every tool module.

Modules are imported defensively: on a partially deployed Pi (e.g. an optional
tool file missing) the agent still boots with whatever is available, and the
boot message lists what failed to load.
"""

from __future__ import annotations

import importlib
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from tools.registry import ToolRegistry

TOOL_MODULES = (
    "system_tool",
    "files_tool",
    "memory_tool",
    "research_tool",
    "email_tool",
    "calendar_tool",
    "plugin_tool",
)


def build_registry(logger: logging.Logger | None = None) -> tuple["ToolRegistry", dict[str, str]]:
    """Return (registry, failures{module: error})."""
    from tools.registry import ToolRegistry

    log = logger or logging.getLogger("tools")
    registry = ToolRegistry(log)
    failures: dict[str, str] = {}

    for name in TOOL_MODULES:
        try:
            module = importlib.import_module(f"tools.{name}")
            register = getattr(module, "register", None)
            if not callable(register):
                raise AttributeError("module has no register(registry) function")
            register(registry)
            log.debug("registered tools from %s", name)
        except Exception as exc:  # noqa: BLE001 - optional module, keep booting
            failures[name] = f"{type(exc).__name__}: {exc}"
            log.warning("tool module %s unavailable: %s", name, exc)

    log.info("tool registry ready: %d tools (%s)", len(registry.names()), ", ".join(registry.names()))
    return registry, failures