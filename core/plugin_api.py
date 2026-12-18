"""
core/plugin_api.py -- the tiny public API that AI-written plugins may use.

Import from here in a plugin instead of reaching into core internals:

    from core.plugin_api import SkipHook

    async def on_tick(ctx):
        data = await http_json(ctx, "https://api.example.com/status")
        if not data:
            raise SkipHook("API unavailable this tick")   # logged, NOT quarantined

`SkipHook` is the supported way to say "nothing to do / transient failure"
without the plugin being moved to plugins_backup.
"""

from __future__ import annotations

from typing import Any


class SkipHook(Exception):
    """
    Raise inside any hook to end it quietly.

    Use for transient conditions (network down, nothing new, user offline).
    Any other exception quarantines the plugin, per design.
    """


async def http_json(ctx: Any, url: str, *, method: str = "GET", **kwargs: Any) -> Any:
    """Small httpx helper: returns parsed JSON or None (never raises)."""
    client = getattr(ctx, "http", None) or ctx.get("http")
    if client is None:
        raise SkipHook("no shared http client available")
    try:
        resp = await client.request(method, url, timeout=20.0, **kwargs)
        if resp.status_code >= 400:
            return None
        return resp.json()
    except Exception:  # noqa: BLE001 - plugins treat this as "no data"
        return None


async def http_text(ctx: Any, url: str, *, method: str = "GET", **kwargs: Any) -> str | None:
    client = getattr(ctx, "http", None) or ctx.get("http")
    if client is None:
        raise SkipHook("no shared http client available")
    try:
        resp = await client.request(method, url, timeout=20.0, **kwargs)
        return resp.text if resp.status_code < 400 else None
    except Exception:  # noqa: BLE001
        return None


__all__ = ["SkipHook", "http_json", "http_text"]