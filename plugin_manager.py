"""
plugin_manager.py -- the safe self-extension engine.

This is the part that lets the AI *actually* grow new permanent behaviour without
ever touching the protected core.  Flow for every generated plugin:

    stage_plugin(filename, code)                       [tools/plugin_tool.py]
        |
        v
    validate filename (lowercase_snake_case.py, no path parts)
        |
        v
    ast.parse()  +  AST safety scan (hard blocks + warnings)
        |
        v
    save to $PI_AGENT_HOME/plugins_staging/<name>.py
        |
        v
    Telegram preview with  Approve / Reject / View code
        |
        v  (user taps Approve)
    backup old version -> plugins_backup/<name>-<ts>.py
        |
        v
    move into $PI_AGENT_HOME/plugins/<name>.py  and hot-load it
        |
        v
    runs now (on_install) and on every future boot (on_boot)

Failure policy: every hook call is wrapped in try/except + a timeout.  A plugin
that raises (or hangs) is quarantined to plugins_backup/<name>-<ts>.broken.py,
unloaded, and the traceback is sent to Telegram.  The core bot never crashes
because of a plugin.

Security notes
--------------
* Plugins are NOT sandboxed by the OS -- they run in-process.  The protection is
  a hard AST blocklist (no subprocess/os.system/eval/exec/ctypes/shutil.rmtree/
  sys.exit...), the mandatory human Approve tap, and per-hook isolation.
* Never lower this bar for convenience.  If a plugin needs a blocked primitive,
  that belongs in the immutable core, reviewed by a human.
"""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import inspect
import logging
import shutil
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import config
from core.context import ToolContext, build_plugin_context
from core.plugin_api import SkipHook
from core.utils import ensure_parent, esc, local_now, now_iso, safe_path, slugify, truncate, write_text

HOOKS = ("on_boot", "on_tick", "on_message", "on_file_added", "on_email")
OPTIONAL_HOOKS = ("on_install", "on_unload")

# Dotted names that are only referenced as attributes (os.system, subprocess.run...)
BLOCKED_CALLS: dict[str, str] = {
    "os.system": "shell execution",
    "os.popen": "shell execution",
    "os.remove": "file deletion outside the plugin context",
    "os.unlink": "file deletion outside the plugin context",
    "os.rmdir": "directory deletion outside the plugin context",
    "os.fork": "process forking",
    "os.execv": "process replacement",
    "os.execve": "process replacement",
    "os.execvp": "process replacement",
    "os.kill": "signalling processes",
    "shutil.rmtree": "recursive deletion",
    "shutil.move": "moving files outside the sandbox",
    "subprocess.run": "child processes",
    "subprocess.Popen": "child processes",
    "subprocess.call": "child processes",
    "subprocess.check_output": "child processes",
    "subprocess.check_call": "child processes",
    "eval": "dynamic code execution",
    "exec": "dynamic code execution",
    "compile": "dynamic code execution",
    "__import__": "dynamic imports",
    "ctypes.CDLL": "native code",
    "ctypes.cdll.LoadLibrary": "native code",
    "sys.exit": "terminating the agent process",
    "os._exit": "terminating the agent process",
    "signal.alarm": "signals",
    "atexit.register": "process-exit hooks",
    "builtins.eval": "dynamic code execution",
    "builtins.exec": "dynamic code execution",
}

# Bare function names that bypass the dotted check via `from os import system`.
BLOCKED_BARE_NAMES: dict[str, str] = {
    "system": "shell execution",
    "popen": "shell execution",
    "execv": "process replacement",
    "execve": "process replacement",
    "execvp": "process replacement",
    "fork": "process forking",
    "rmtree": "recursive deletion",
    "Popen": "child processes",
}

BLOCKED_IMPORTS: dict[str, str] = {
    "subprocess": "child processes",
    "ctypes": "native code",
    "pty": "pseudo-terminals",
    "multiprocessing": "process spawning",
    "telnetlib": "raw network protocols",
    "ftplib": "raw network protocols",
    "paramiko": "raw SSH",
    "signal": "signals",
    "atexit": "process-exit hooks",
}

# Imports that are fine but get a warning so the user sees them in the preview.
WARN_IMPORTS: dict[str, str] = {
    "socket": "raw sockets -- prefer ctx.http",
    "urllib": "network access -- prefer ctx.http",
    "requests": "blocking HTTP -- prefer ctx.http (httpx)",
    "ssl": "TLS internals",
}

MAX_HOOK_ERRORS_BEFORE_QUARANTINE = 1  # spec: quarantine on first unhandled exception


class PluginError(RuntimeError):
    pass


@dataclass
class Finding:
    severity: str  # "block" | "warn"
    line: int
    message: str

    def render(self) -> str:
        icon = "⛔" if self.severity == "block" else "⚠️"
        return f"{icon} line {self.line}: {self.message}"


@dataclass
class LoadedPlugin:
    name: str
    path: Path
    module: Any
    meta: dict[str, Any] = field(default_factory=dict)
    loaded_at: str = ""
    hooks: list[str] = field(default_factory=list)
    failures: int = 0

    @property
    def description(self) -> str:
        return str(self.meta.get("description") or (inspect.getdoc(self.module) or "").split("\n")[0] or "")


class PluginManager:
    def __init__(
        self,
        cfg: config.Settings,
        db: Any,
        tg: Any,
        logger: logging.Logger | None = None,
    ) -> None:
        self.cfg = cfg
        self.db = db
        self.tg = tg
        self.log = logger or logging.getLogger("plugins")
        self.loaded: dict[str, LoadedPlugin] = {}
        self.tool_ctx: ToolContext | None = None
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def bind(self, tool_ctx: ToolContext) -> None:
        self.tool_ctx = tool_ctx

    async def load_all(self) -> list[str]:
        """Import every active plugin.  Called once during startup, before on_boot."""
        loaded: list[str] = []
        config.PLUGINS_DIR.mkdir(parents=True, exist_ok=True)
        for path in sorted(config.PLUGINS_DIR.glob("*.py")):
            if path.name.startswith("_") or path.name == "__init__.py":
                continue
            try:
                plugin = self._load_module(path)
                self.loaded[plugin.name] = plugin
                loaded.append(plugin.name)
                self.log.info("loaded plugin %s (%s)", plugin.name, ", ".join(plugin.hooks) or "no hooks")
            except Exception:  # noqa: BLE001
                self.log.exception("failed to load plugin %s", path.name)
                self._quarantine_file(path, reason="import failed", details=traceback.format_exc())
        return loaded

    def _load_module(self, path: Path) -> LoadedPlugin:
        name = path.stem
        if not path.exists():
            raise PluginError(f"plugin file missing: {path}")
        code = path.read_text(encoding="utf-8", errors="replace")
        findings = scan_code(code, name)
        blocks = [f for f in findings if f.severity == "block"]
        if blocks:
            raise PluginError("refusing to load: " + "; ".join(b.message for b in blocks))

        module_name = f"pi_plugins.{name}"
        # Drop a previous incarnation so hot-reload really re-executes the file.
        sys.modules.pop(module_name, None)
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise PluginError(f"cannot build import spec for {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(module_name, None)
            raise

        meta = dict(getattr(module, "PLUGIN_META", {}) or {})
        meta.setdefault("name", name)
        hooks = [h for h in (*HOOKS, *OPTIONAL_HOOKS) if callable(getattr(module, h, None))]
        return LoadedPlugin(
            name=name,
            path=path,
            module=module,
            meta=meta,
            loaded_at=now_iso(),
            hooks=hooks,
        )

    async def reload(self, name: str) -> str:
        path = config.PLUGINS_DIR / f"{name}.py"
        if not path.exists():
            raise PluginError(f"no active plugin named {name!r}")
        plugin = self._load_module(path)
        self.loaded[name] = plugin
        return f"reloaded {name}"

    def unload(self, name: str) -> bool:
        plugin = self.loaded.pop(name, None)
        if plugin is None:
            return False
        sys.modules.pop(f"pi_plugins.{name}", None)
        return True

    # ------------------------------------------------------------------ #
    # Staging + approval
    # ------------------------------------------------------------------ #
    def validate_filename(self, filename: str) -> str:
        """Enforce lowercase_snake_case.py, no directories, no traversal."""
        raw = str(filename or "").strip()
        if not raw:
            raise PluginError("filename is required")
        raw = raw.replace("\\", "/")
        if "/" in raw or raw.startswith("."):
            raise PluginError("filename must be a bare file name (no paths)")
        if not raw.endswith(".py"):
            raw += ".py"
        stem = raw[:-3]
        import re

        if not re.fullmatch(r"[a-z][a-z0-9_]{1,48}", stem):
            raise PluginError(
                "filename must be lowercase snake_case (letters, digits, underscores), "
                "start with a letter, 2-49 chars -- e.g. boot_status.py"
            )
        if stem in {
            "main", "config", "orchestrator", "plugin_manager", "approvals", "worker", "prompts",
            "tools", "core", "plugins", "subprocess", "asyncio", "os", "sys", "json", "httpx",
        }:
            raise PluginError(f"{stem!r} is reserved by the core or the standard library")
        return f"{stem}.py"

    async def stage(
        self,
        *,
        filename: str,
        code: str,
        summary: str = "",
        ctx: ToolContext | None = None,
    ) -> dict[str, Any]:
        """
        Validate, scan, save to staging, then ask the user via Telegram.

        Returns {"status": "approved"|"rejected"|"timeout"|"blocked", "name":..., "message":...}
        """
        ctx = ctx or self.tool_ctx
        if ctx is None:
            raise PluginError("PluginManager is not bound to a ToolContext yet")
        if not self.cfg.telegram_bot_token:  # pragma: no cover - defensive
            raise PluginError("Telegram not configured")

        name = self.validate_filename(filename)
        stem = name[:-3]
        code = (code or "").strip() + "\n"
        if len(code) > self.cfg.plugin_max_code_chars:
            raise PluginError(f"code is too large ({len(code)} chars; max {self.cfg.plugin_max_code_chars})")

        findings = scan_code(code, stem)
        blocks = [f for f in findings if f.severity == "block"]
        if blocks:
            detail = "\n".join(f.render() for f in blocks)
            self.log.warning("plugin %s blocked by safety scan:\n%s", name, detail)
            return {
                "status": "blocked",
                "name": stem,
                "message": (
                    "The safety scan refused this plugin. Blocked constructs:\n"
                    + detail
                    + "\n\nRewrite it using only: ctx.send_telegram, ctx.send_document, ctx.run_agent, "
                    "ctx.storage_path, ctx.memory, ctx.http, ctx.logger, asyncio, json, datetime, and pure-python helpers."
                ),
            }

        staged_path = config.PLUGINS_STAGING_DIR / name
        ensure_parent(staged_path)
        write_text(staged_path, code)

        warnings = [f.render() for f in findings if f.severity == "warn"]
        preview = self._preview(stem, code, summary, warnings)
        description = summary or _module_docstring(code) or "no description provided"

        if ctx.approvals is None:
            return {"status": "staged", "name": stem, "message": f"Staged at {staged_path} (approvals unavailable)."}

        decision = await ctx.approvals.request_and_wait(
            kind="plugin",
            title=f"New plugin: {stem}",
            body=preview,
            payload={
                "filename": name,
                "description": description,
                "summary": summary,
                "warnings": warnings,
                "staged_path": str(staged_path),
                "code": code,
            },
            approve_label="✅ Install plugin",
            reject_label="❌ Discard",
        )

        if decision.approved:
            message = await self.install(
                name,
                description=description,
                summary=summary,
                warnings=warnings,
                chat_id=ctx.chat_id,
            )
            # Close the approval message with the outcome.
            try:
                await ctx.approvals.finish(decision.approval, f"Installed {stem}. It runs now and on every boot.")
            except Exception:  # noqa: BLE001
                pass
            return {"status": "approved", "name": stem, "message": message}
        # Rejected / expired: remove the staged file, keep nothing behind.
        try:
            staged_path.unlink(missing_ok=True)
        except OSError:
            pass
        return {
            "status": decision.reason or "rejected",
            "name": stem,
            "message": f"Plugin {stem} was not installed ({decision.reason}). Nothing changed.",
        }

    def _preview(self, stem: str, code: str, summary: str, warnings: list[str]) -> str:
        head = truncate(code, 2200)
        warn_block = "\n".join(warnings) if warnings else "none"
        return (
            f"<b>Summary</b>: {esc(summary or _module_docstring(code) or '(none given)')}\n\n"
            f"<b>File</b>: <code>plugins/{esc(stem)}.py</code> · {len(code.splitlines())} lines\n"
            f"<b>Safety warnings</b>: {esc(warn_block)}\n\n"
            f"<b>Code preview</b>\n<pre>{esc(head)}</pre>"
            + ("\n<i>… truncated; tap View details for the full code.</i>" if len(code) > 2200 else "")
        )

    async def install(
        self,
        filename: str,
        *,
        description: str = "",
        summary: str = "",
        warnings: Iterable[str] = (),
        chat_id: int | None = None,
    ) -> str:
        """Move staged -> active, backing up any previous version, then hot-load."""
        name = self.validate_filename(filename)
        stem = name[:-3]
        staged = config.PLUGINS_STAGING_DIR / name
        if not staged.exists():
            raise PluginError(f"no staged plugin named {name}")

        code = staged.read_text(encoding="utf-8", errors="replace")
        blocks = [f for f in scan_code(code, stem) if f.severity == "block"]
        if blocks:  # re-scan at install time: never trust a stale staging area
            raise PluginError("blocked at install time: " + "; ".join(b.message for b in blocks))

        async with self._lock:
            active = config.PLUGINS_DIR / name
            backup_note = ""
            if active.exists():
                backup = self._backup_path(stem, suffix=".py")
                ensure_parent(backup)
                shutil.copy2(active, backup)
                backup_note = f" (previous version backed up to {backup.name})"

            ensure_parent(active)
            shutil.move(str(staged), str(active))
            self.unload(stem)
            plugin = self._load_module(active)
            self.loaded[stem] = plugin

        self.log.info("installed plugin %s%s", stem, backup_note)
        result = (
            f"Installed and hot-loaded <b>{esc(stem)}</b>{esc(backup_note)}.\n"
            f"Hooks: {esc(', '.join(plugin.hooks) or 'none')}"
        )
        # Optional on_install hook: let the plugin say hello immediately.
        if callable(getattr(plugin.module, "on_install", None)):
            hook_status = await self.run_hook_for(stem, "on_install")
            if hook_status not in {"ok", "skipped"}:
                result += f"\n<i>(on_install: {hook_status})</i>"
        return f"Installed plugin {stem}. It is active now and will load on every boot."

    async def reject_staged(self, filename: str) -> None:
        name = self.validate_filename(filename)
        (config.PLUGINS_STAGING_DIR / name).unlink(missing_ok=True)

    # ------------------------------------------------------------------ #
    # Hooks
    # ------------------------------------------------------------------ #
    async def run_hook(
        self,
        hook: str,
        *,
        tool_ctx: ToolContext | None = None,
        extra: dict[str, Any] | None = None,
        hook_arg: Any = None,
    ) -> dict[str, str]:
        """
        Run `hook` on every loaded plugin.  Returns {plugin_name: "ok"|"error message"}.
        """
        results: dict[str, str] = {}
        for name in list(self.loaded):
            results[name] = await self.run_hook_for(name, hook, tool_ctx=tool_ctx, extra=extra, hook_arg=hook_arg)
        return results

    async def run_hook_for(
        self,
        name: str,
        hook: str,
        *,
        tool_ctx: ToolContext | None = None,
        extra: dict[str, Any] | None = None,
        hook_arg: Any = None,
    ) -> str:
        plugin = self.loaded.get(name)
        if plugin is None:
            return "not loaded"
        fn = getattr(plugin.module, hook, None)
        if not callable(fn):
            return "skipped"
        ctx = tool_ctx or self.tool_ctx
        if ctx is None:
            return "no context"

        plugin_logger = logging.getLogger(f"plugin.{name}")
        plugin_ctx = build_plugin_context(ctx, plugin_name=name, plugin_logger=plugin_logger)
        if extra:
            plugin_ctx.update(extra)
        plugin_ctx["hook"] = hook

        # Hooks are documented as on_message(ctx, text), on_file_added(ctx, path),
        # on_email(ctx, email) -- but on_boot(ctx)/on_tick(ctx) take only ctx.
        # Support both signatures by inspecting the function.
        try:
            params = [
                p
                for p in inspect.signature(fn).parameters.values()
                if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            ]
        except (TypeError, ValueError):
            params = []
        call_with_arg = len(params) >= 2

        started = time.monotonic()
        try:
            result = fn(plugin_ctx, hook_arg) if call_with_arg else fn(plugin_ctx)
            if inspect.isawaitable(result):
                await asyncio.wait_for(result, timeout=self.cfg.plugin_hook_timeout)
        except asyncio.TimeoutError:
            elapsed = int((time.monotonic() - started) * 1000)
            self.log.error("plugin %s.%s timed out after %.1fs", name, hook, self.cfg.plugin_hook_timeout)
            await self.db.log_plugin_run(name, hook, False, elapsed, f"timeout after {self.cfg.plugin_hook_timeout}s")
            await self._quarantine(name, reason=f"{hook} timed out", details=f"hook exceeded {self.cfg.plugin_hook_timeout}s")
            return "timeout: plugin quarantined"
        except SkipHook as exc:
            # The documented "nothing to do / transient failure" signal: log it
            # and keep the plugin installed.
            elapsed = int((time.monotonic() - started) * 1000)
            self.log.debug("plugin %s.%s skipped: %s", name, hook, exc)
            try:
                await self.db.log_plugin_run(name, hook, True, elapsed, f"skip: {exc}" or None)
            except Exception:  # noqa: BLE001
                pass
            return f"skipped: {exc}"
        except Exception as exc:  # noqa: BLE001 - plugin failures must never escape
            elapsed = int((time.monotonic() - started) * 1000)
            tb = traceback.format_exc()
            self.log.error("plugin %s.%s failed: %s", name, hook, exc)
            try:
                await self.db.log_plugin_run(name, hook, False, elapsed, tb[-1800:])
            except Exception:  # noqa: BLE001
                pass
            if bool(plugin.meta.get("quarantine_on_error", True)):
                await self._quarantine(name, reason=f"{hook} raised {type(exc).__name__}", details=tb)
                return f"error: {exc} (plugin quarantined)"
            return f"error: {exc} (logged, plugin kept)"
        else:
            elapsed = int((time.monotonic() - started) * 1000)
            plugin.failures = 0
            try:
                await self.db.log_plugin_run(name, hook, True, elapsed, None)
            except Exception:  # noqa: BLE001
                pass
            return "ok"

    async def _quarantine(self, name: str, *, reason: str, details: str) -> None:
        """Disable a broken plugin, keep the evidence, and tell the user."""
        plugin = self.loaded.get(name)
        path = plugin.path if plugin else config.PLUGINS_DIR / f"{name}.py"
        self.unload(name)
        try:
            target = self._backup_path(name, suffix=".broken.py")
            ensure_parent(target)
            if path.exists():
                shutil.move(str(path), str(target))
        except OSError as exc:
            self.log.error("could not quarantine %s: %s", name, exc)
            target = path

        text = (
            f"⚠️ <b>Plugin {esc(name)} disabled itself</b>\n"
            f"Reason: {esc(reason)}\n"
            f"Moved to: <code>{esc(target.name)}</code>\n\n"
            f"<pre>{esc(truncate(details, 2200))}</pre>\n\n"
            f"Ask me to <i>rollback_plugin {esc(name)}</i> to restore a previous version, or send me "
            f"the fix and I'll stage a new one."
        )
        self.log.error("quarantined plugin %s -> %s (%s)", name, target, reason)
        await self._notify(self.cfg.allowed_telegram_id, text)

    # ------------------------------------------------------------------ #
    # Management
    # ------------------------------------------------------------------ #
    def list_loaded(self) -> list[dict[str, Any]]:
        out = []
        for name, plugin in sorted(self.loaded.items()):
            out.append(
                {
                    "name": name,
                    "description": plugin.description,
                    "hooks": plugin.hooks,
                    "loaded_at": plugin.loaded_at,
                    "path": str(plugin.path),
                    "version": plugin.meta.get("version", ""),
                }
            )
        return out

    def list_staged(self) -> list[str]:
        if not config.PLUGINS_STAGING_DIR.exists():
            return []
        return sorted(p.name for p in config.PLUGINS_STAGING_DIR.glob("*.py"))

    async def disable(self, name: str, ctx: ToolContext | None = None) -> str:
        plugin = self.loaded.get(name) or (self.loaded.get(name[:-3]) if name.endswith(".py") else None)
        stem = plugin.name if plugin else name.replace(".py", "")
        path = config.PLUGINS_DIR / f"{stem}.py"
        if not path.exists():
            raise PluginError(f"no active plugin named {stem!r}")
        if plugin and callable(getattr(plugin.module, "on_unload", None)):
            try:
                await self.run_hook_for(stem, "on_unload")
            except Exception:  # noqa: BLE001
                pass
        target = self._backup_path(stem, suffix=".disabled.py")
        ensure_parent(target)
        shutil.move(str(path), str(target))
        self.unload(stem)
        self.log.info("disabled plugin %s -> %s", stem, target.name)
        return f"Disabled plugin {stem}. It is kept at {target.name} and can be restored with enable_plugin."

    async def enable(self, name: str) -> str:
        stem = name.replace(".py", "")
        candidates = sorted(config.PLUGINS_BACKUP_DIR.glob(f"{stem}-*.disabled.py"), reverse=True)
        if not candidates:
            raise PluginError(f"no disabled backup found for {stem!r}")
        source = candidates[0]
        active = config.PLUGINS_DIR / f"{stem}.py"
        if active.exists():
            backup = self._backup_path(stem, suffix=".py")
            shutil.copy2(active, backup)
        shutil.copy2(source, active)
        plugin = self._load_module(active)
        self.loaded[stem] = plugin
        return f"Re-enabled {stem} from {source.name}."

    async def rollback(self, name: str) -> str:
        """Restore the most recent backup (including .disabled/.broken versions)."""
        stem = name.replace(".py", "")
        candidates = [
            p
            for p in config.PLUGINS_BACKUP_DIR.glob(f"{stem}-*.py")
            if p.name.endswith((".py",))
        ]
        if not candidates:
            raise PluginError(f"no backups found for {stem!r} in plugins_backup/")
        source = max(candidates, key=lambda p: p.stat().st_mtime)
        active = config.PLUGINS_DIR / f"{stem}.py"
        if active.exists():
            keep = self._backup_path(stem, suffix=".before_rollback.py")
            shutil.copy2(active, keep)
            self.log.info("saved current %s -> %s", stem, keep.name)
        self.unload(stem)
        shutil.copy2(source, active)
        plugin = self._load_module(active)
        self.loaded[stem] = plugin
        return f"Rolled back {stem} to {source.name} and hot-loaded it."

    async def delete(self, name: str) -> str:
        """Soft delete: keep a copy in plugins_backup so the user can undo."""
        stem = name.replace(".py", "")
        path = config.PLUGINS_DIR / f"{stem}.py"
        staged = config.PLUGINS_STAGING_DIR / f"{stem}.py"
        if not path.exists() and not staged.exists():
            raise PluginError(f"no plugin named {stem!r}")
        self.unload(stem)
        moved: list[str] = []
        if path.exists():
            target = self._backup_path(stem, suffix=".deleted.py")
            ensure_parent(target)
            shutil.move(str(path), str(target))
            moved.append(target.name)
        if staged.exists():
            staged.unlink(missing_ok=True)
        return f"Deleted {stem}" + (f" (copy kept as {moved[0]})" if moved else "")

    def read_code(self, name: str) -> str:
        stem = name.replace(".py", "")
        for base in (config.PLUGINS_DIR, config.PLUGINS_STAGING_DIR):
            path = base / f"{stem}.py"
            if path.exists():
                return path.read_text(encoding="utf-8", errors="replace")
        raise PluginError(f"no plugin file named {stem!r}")

    def _backup_path(self, stem: str, suffix: str = ".py") -> Path:
        # Millisecond precision so several events in the same second never collide.
        stamp = local_now().strftime("%Y%m%d-%H%M%S") + f"{int(time.time() * 1000) % 1000:03d}"
        return config.PLUGINS_BACKUP_DIR / f"{stem}-{stamp}{suffix}"

    async def _notify(self, chat_id: int | None, text: str) -> None:
        if not chat_id or not self.tg:
            return
        try:
            await self.tg.send_message(int(chat_id), text)
        except Exception:  # noqa: BLE001 - notification failure is not critical
            self.log.warning("could not notify %s about a plugin event", chat_id)


# --------------------------------------------------------------------------- #
# Static safety scan
# --------------------------------------------------------------------------- #
class _SafetyVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.findings: list[Finding] = []

    def _block(self, node: ast.AST, message: str) -> None:
        self.findings.append(Finding("block", getattr(node, "lineno", 0), message))

    def _warn(self, node: ast.AST, message: str) -> None:
        self.findings.append(Finding("warn", getattr(node, "lineno", 0), message))

    # ---- imports ------------------------------------------------------ #
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".")[0]
            if root in BLOCKED_IMPORTS:
                self._block(node, f"import of '{alias.name}' is not allowed ({BLOCKED_IMPORTS[root]})")
            elif root in WARN_IMPORTS:
                self._warn(node, f"import of '{alias.name}' -- {WARN_IMPORTS[root]}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        root = (node.module or "").split(".")[0]
        if root in BLOCKED_IMPORTS:
            self._block(node, f"import from '{node.module}' is not allowed ({BLOCKED_IMPORTS[root]})")
        elif root in WARN_IMPORTS:
            self._warn(node, f"import from '{node.module}' -- {WARN_IMPORTS[root]}")
        self.generic_visit(node)

    # ---- calls -------------------------------------------------------- #
    def visit_Call(self, node: ast.Call) -> None:
        name = _dotted(node.func)
        if name in BLOCKED_CALLS:
            self._block(node, f"call to '{name}' is not allowed ({BLOCKED_CALLS[name]})")
        elif name in BLOCKED_BARE_NAMES:
            # catches `from os import system; system(...)` style evasion
            self._block(node, f"call to '{name}' is not allowed ({BLOCKED_BARE_NAMES[name]})")
        # open(path, "w") outside the sandbox is impossible to prove statically:
        # warn so the human reviewer sees it.
        if name == "open":
            mode = ""
            if len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
                mode = str(node.args[1].value)
            if any(ch in mode for ch in "wa+"):
                self._warn(node, "open() in write mode -- use ctx.storage_path() so writes stay inside /mnt/pendrive")
        if isinstance(node.func, ast.Attribute) and node.func.attr in {"unlink", "rmdir", "remove"}:
            self._warn(node, f".{node.func.attr}() -- deletion should be checked by the human approver")
        if name in {"requests.get", "requests.post", "urllib.request.urlopen"}:
            self._warn(node, f"'{name}' is blocking; use ctx.http (httpx.AsyncClient) instead")
        if name == "time.sleep":
            self._warn(node, "time.sleep() blocks the event loop; use 'await asyncio.sleep(...)'")
        self.generic_visit(node)

    # ---- misc --------------------------------------------------------- #
    def visit_Global(self, node: ast.Global) -> None:
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:
        if isinstance(node.test, ast.Constant) and node.test.value is True:
            if not any(isinstance(n, (ast.Await,)) for n in ast.walk(node)):
                self._block(node, "`while True` without any `await`: would freeze the whole agent")
        self.generic_visit(node)


def _dotted(node: ast.AST) -> str:
    parts: list[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
    elif isinstance(current, ast.Call):
        parts.append(_dotted(current.func))
    if not parts:
        return ""
    return ".".join(reversed(parts))


def scan_code(code: str, name: str = "plugin") -> list[Finding]:
    """
    Parse and statically scan plugin source.

    Raises PluginError for unparseable code (so the model can fix it), returns
    findings otherwise.  Anything with severity "block" must not be installed.
    """
    try:
        tree = ast.parse(code, filename=f"{name}.py")
    except SyntaxError as exc:
        raise PluginError(f"SyntaxError at line {exc.lineno}: {exc.msg}") from exc

    visitor = _SafetyVisitor()
    visitor.visit(tree)

    # Sanity: at least one recognised hook must exist.
    defined = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    if not defined.intersection({*HOOKS, *OPTIONAL_HOOKS}):
        visitor.findings.append(
            Finding(
                "warn",
                1,
                "no standard hook found (on_boot/on_tick/on_message/on_file_added/on_email) -- "
                "the plugin will load but never run",
            )
        )

    # Top-level blocking work would freeze startup.
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call_name = _dotted(node.value.func)
            if call_name in {"time.sleep", "input"}:
                visitor.findings.append(
                    Finding("block", getattr(node, "lineno", 1), f"top-level {call_name}() would block startup")
                )

    return visitor.findings


def _module_docstring(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    doc = ast.get_docstring(tree) or ""
    return doc.strip().split("\n")[0][:200]