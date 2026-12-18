"""
tools/plugin_tool.py -- the AI's self-extension tools.

`stage_plugin` is the single most important tool in the harness: it is how the
agent turns "from now on, every time you boot, message me the CPU temperature"
into a real, persistent, reviewable plugin file instead of a vague promise.

All management tools (disable / enable / rollback / delete / read) operate on
$PI_AGENT_HOME/plugins and $PI_AGENT_HOME/plugins_backup.
"""

from __future__ import annotations

from typing import Any

import config
from core.context import ToolContext
from core.utils import esc, truncate
from plugin_manager import PluginError
from tools.registry import P, ToolRegistry, ToolResult, schema


def register(registry: ToolRegistry) -> None:
    # ------------------------------------------------------------------ #
    @registry.tool(
        "stage_plugin",
        "Create a NEW persistent Python plugin that changes how you behave forever (scheduled checks, "
        "boot greetings, custom automations, integrations). Use this whenever the user asks for a lasting "
        "behaviour change that built-in tools do not already cover -- never just say 'I'll remember'. "
        "The file must be self-contained, lowercase_snake_case.py, and may define async hooks: "
        "on_boot(ctx), on_tick(ctx), on_message(ctx, text), on_file_added(ctx, path), on_email(ctx, email), "
        "plus optional on_install(ctx)/on_unload(ctx). The ctx exposes send_telegram, send_document, "
        "run_agent, storage_path, memory, logger, config, find_files, save_report, kv_get, kv_set, http, now. "
        "The plugin is syntax-checked and safety-scanned, then shown to the user for explicit approval "
        "before it is installed and hot-loaded. Blocked: subprocess, os.system, eval/exec, ctypes, "
        "shutil.rmtree, sys.exit, signals. Use asyncio (never time.sleep) and ctx.http for network calls.",
        schema(
            {
                "filename": P("string", "lowercase_snake_case.py, e.g. boot_status.py"),
                "code": P("string", "Complete Python source of the plugin"),
                "summary": P("string", "One or two sentences for the approval message: what it does and when it runs"),
            },
            required=["filename", "code", "summary"],
        ),
        tags=("plugins",),
    )
    async def stage_plugin(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if ctx.plugins is None:
            return ToolResult(ok=False, text="Plugin manager is not available.")
        filename = str(args.get("filename") or "").strip()
        code = str(args.get("code") or "")
        summary = str(args.get("summary") or "").strip()
        try:
            outcome = await ctx.plugins.stage(filename=filename, code=code, summary=summary, ctx=ctx)
        except PluginError as exc:
            return ToolResult(ok=False, text=f"Plugin rejected before approval: {exc}")
        status = outcome.get("status")
        message = outcome.get("message", "")
        if status == "approved":
            return ToolResult(text=message)
        if status == "blocked":
            return ToolResult(ok=False, text=message)
        return ToolResult(text=f"Plugin not installed ({status}). {message}")

    # ------------------------------------------------------------------ #
    @registry.tool(
        "list_plugins",
        "List installed plugins with their description, hooks and load time, plus any staged plugins "
        "waiting for approval.",
        schema(),
        tags=("plugins",),
    )
    async def list_plugins(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if ctx.plugins is None:
            return ToolResult(ok=False, text="Plugin manager is not available.")
        loaded = ctx.plugins.list_loaded()
        staged = ctx.plugins.list_staged()
        if not loaded and not staged:
            return ToolResult(text="No plugins installed yet. Ask me for an automation and I'll stage one.")
        lines = [f"<b>Installed plugins ({len(loaded)})</b>"]
        for item in loaded:
            lines.append(
                f"• <code>{esc(item['name'])}</code> — {esc(item['description'] or 'no description')}\n"
                f"   hooks: {esc(', '.join(item['hooks']) or 'none')}"
                + (f" · v{esc(item['version'])}" if item.get("version") else "")
            )
        if staged:
            lines.append(f"\n<b>Staged (awaiting approval)</b>: {esc(', '.join(staged))}")
        return ToolResult(text="\n".join(lines))

    # ------------------------------------------------------------------ #
    @registry.tool(
        "read_plugin",
        "Show the full source code of an installed or staged plugin so the user can review it.",
        schema({"name": P("string", "Plugin name, e.g. boot_status")}, required=["name"]),
        tags=("plugins",),
    )
    async def read_plugin(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if ctx.plugins is None:
            return ToolResult(ok=False, text="Plugin manager is not available.")
        try:
            code = ctx.plugins.read_code(str(args["name"]))
        except PluginError as exc:
            return ToolResult(ok=False, text=str(exc))
        return ToolResult(text=f"<pre>{esc(truncate(code, 3400))}</pre>")

    # ------------------------------------------------------------------ #
    @registry.tool(
        "disable_plugin",
        "Disable an installed plugin: it stops running immediately and is kept in plugins_backup so it can "
        "be re-enabled later.",
        schema({"name": P("string", "Plugin name")}, required=["name"]),
        tags=("plugins",),
    )
    async def disable_plugin(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if ctx.plugins is None:
            return ToolResult(ok=False, text="Plugin manager is not available.")
        try:
            return ToolResult(text=await ctx.plugins.disable(str(args["name"]), ctx))
        except PluginError as exc:
            return ToolResult(ok=False, text=str(exc))

    # ------------------------------------------------------------------ #
    @registry.tool(
        "enable_plugin",
        "Re-enable the most recently disabled version of a plugin.",
        schema({"name": P("string", "Plugin name")}, required=["name"]),
        tags=("plugins",),
    )
    async def enable_plugin(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if ctx.plugins is None:
            return ToolResult(ok=False, text="Plugin manager is not available.")
        try:
            return ToolResult(text=await ctx.plugins.enable(str(args["name"])))
        except PluginError as exc:
            return ToolResult(ok=False, text=str(exc))

    # ------------------------------------------------------------------ #
    @registry.tool(
        "rollback_plugin",
        "Restore the most recent backup of a plugin (for example after it broke or was disabled) and "
        "hot-load it immediately.",
        schema({"name": P("string", "Plugin name")}, required=["name"]),
        tags=("plugins",),
    )
    async def rollback_plugin(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if ctx.plugins is None:
            return ToolResult(ok=False, text="Plugin manager is not available.")
        try:
            return ToolResult(text=await ctx.plugins.rollback(str(args["name"])))
        except PluginError as exc:
            return ToolResult(ok=False, text=str(exc))

    # ------------------------------------------------------------------ #
    @registry.tool(
        "delete_plugin",
        "Permanently remove a plugin (a soft-delete copy is kept in plugins_backup). Requires the user's "
        "approval tap.",
        schema({"name": P("string", "Plugin name")}, required=["name"]),
        tags=("plugins",),
    )
    async def delete_plugin(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if ctx.plugins is None:
            return ToolResult(ok=False, text="Plugin manager is not available.")
        name = str(args["name"]).replace(".py", "")
        if ctx.approvals is None:
            return ToolResult(ok=False, text="Approvals are unavailable; refusing to delete.")
        decision = await ctx.approvals.request_and_wait(
            kind="plugin_action",
            title=f"Delete plugin '{name}'?",
            body=f"The plugin <code>{esc(name)}</code> will be removed from the active plugins folder. "
            f"A copy is kept in plugins_backup so this can be undone.",
            payload={"action": "delete", "name": name},
        )
        if not decision.approved:
            return ToolResult(text=f"Not deleted ({decision.reason}).")
        try:
            result = await ctx.plugins.delete(name)
        except PluginError as exc:
            return ToolResult(ok=False, text=str(exc))
        await ctx.approvals.finish(decision.approval, result)
        return ToolResult(text=result)

    # ------------------------------------------------------------------ #
    @registry.tool(
        "plugin_logs",
        "Show recent plugin hook failures (quarantined or logged errors).",
        schema({"limit": P("integer", "How many entries (default 10)")}),
        tags=("plugins",),
    )
    async def plugin_logs(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        rows = await ctx.db.plugin_errors(limit=int(args.get("limit") or 10))
        if not rows:
            return ToolResult(text="No plugin errors recorded. 🎉")
        lines = ["<b>Recent plugin errors</b>"]
        for row in rows:
            lines.append(
                f"• <code>{esc(row['plugin'])}</code>.{esc(row['hook'])} at {esc(row['ts'])}\n"
                f"   <code>{esc(truncate(row.get('error') or '', 300))}</code>"
            )
        return ToolResult(text="\n".join(lines))

    # ------------------------------------------------------------------ #
    @registry.tool(
        "list_plugin_backups",
        "List backups of plugins (old versions, disabled/broken/deleted copies) available for rollback.",
        schema(),
        tags=("plugins",),
    )
    async def list_plugin_backups(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if not config.PLUGINS_BACKUP_DIR.exists():
            return ToolResult(text="No plugin backups yet.")
        files = sorted(config.PLUGINS_BACKUP_DIR.glob("*.py"), key=lambda p: p.stat().st_mtime, reverse=True)[:40]
        if not files:
            return ToolResult(text="No plugin backups yet.")
        lines = ["<b>Plugin backups</b>"]
        for path in files:
            size = path.stat().st_size
            lines.append(f"• <code>{esc(path.name)}</code> ({size} B)")
        return ToolResult(text="\n".join(lines))