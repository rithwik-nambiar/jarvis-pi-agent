#!/usr/bin/env python3
"""
main.py -- the immutable core entrypoint.

    python main.py            run the bot (systemd does this)
    python main.py --check    validate config + storage and exit (no network)

Responsibilities
  * startup: config validation, storage tree, SQLite, NVIDIA client, Telegram,
    tool registry, MCP servers, plugins, approvals, orchestrator, worker
  * Telegram long polling with a strict single-user auth middleware
  * inline approval buttons (approve / reject / view code)
  * post_init boot sequence: boot message -> plugin on_boot hooks -> pending approvals
  * heartbeat file for the watchdog, graceful SIGTERM shutdown
Disabled by design: no Docker, no browser, no vector DB, no local LLM.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import httpx

import config
import prompts
from approvals import ApprovalManager
from core.context import MemoryFacade, ToolContext
from core.db import Database
from core.llm import LLMClient
from core.mcp_client import MCPManager
from core.telegram_client import IncomingCallback, IncomingMessage, TelegramClient, inline_keyboard
from core.utils import (
    ensure_parent,
    human_bytes,
    local_now,
    now_iso,
    setup_logger,
    truncate,
    unique_path,
    write_text,
)
from orchestrator import Orchestrator
from plugin_manager import PluginManager
from tools import build_registry
from worker import Worker, write_example_jobs

VERSION = "1.0.0"


class AgentApp:
    # ------------------------------------------------------------------ #
    def __init__(self) -> None:
        self.cfg = config.SETTINGS
        self.log = setup_logger("agent", "agent.log", console=True)
        self.db = Database()
        self.llm = LLMClient(self.cfg, logging.getLogger("llm"))
        self.tg = TelegramClient(self.cfg.telegram_bot_token, self.cfg, logging.getLogger("telegram"))
        self.http: httpx.AsyncClient | None = None
        self.registry: Any = None
        self.tool_failures: dict[str, str] = {}
        self.mcp: MCPManager | None = None
        self.approvals: ApprovalManager | None = None
        self.plugins: PluginManager | None = None
        self.orchestrator: Orchestrator | None = None
        self.worker: Worker | None = None
        self.tool_ctx: ToolContext | None = None

        self.queue: asyncio.Queue[IncomingMessage] = asyncio.Queue(maxsize=64)
        self._tasks: list[asyncio.Task[Any]] = []
        self._stop = asyncio.Event()
        self.boot_time = time.time()
        self.boot_reason = "cold start"
        self.storage_warning = ""
        self._pending_uploads: dict[str, tuple[int, Path]] = {}
        self._fb_tokens: dict[str, Path] = {}
        self._priv_unlocked_until: float = 0.0
        self._last_priv_file: Path | None = None
        self._awaiting_priv_pw: dict[int, tuple[str, Path | None, int | None]] = {}
        self._awaiting_mkdir: dict[int, Path] = {}

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #
    async def setup(self) -> None:
        config.ensure_dirs()
        self.log.info("=" * 70)
        self.log.info("Pi Agent v%s starting (pid %d)", VERSION, os.getpid())
        self.log.info("Storage root: %s", config.ROOT)
        for name, path in (
            ("files", config.FILES_DIR),
            ("inbox", config.INBOX_DIR),
            ("reports", config.REPORTS_DIR),
            ("memory", config.MEMORY_DIR),
            ("jobs", config.JOBS_DIR),
            ("plugins", config.PLUGINS_DIR),
            ("logs", config.LOGS_DIR),
        ):
            self.log.info("  %-8s %s", name, path)

        problems = self.cfg.validate()
        for problem in problems:
            self.log.warning("config: %s", problem)

        # If the pendrive failed to mount (nofail in fstab), storage silently
        # falls back to a directory on the microSD.  That split-brain is worth
        # shouting about: everything would still "work" but data would be lost
        # on the next reflash.
        self.storage_warning = ""
        if str(config.ROOT).startswith("/mnt/") and not os.path.ismount(config.ROOT):
            self.storage_warning = (
                f"⚠️ <b>Storage warning</b>: <code>{config.ROOT}</code> is <b>not a mount point</b>. "
                f"I am writing to the microSD instead of the pen drive — data will be lost on a reflash.\n"
                f"Check <code>sudo mount -a</code> and <code>findmnt -M {config.ROOT}</code>, then restart the service."
            )
            self.log.error("STORAGE: %s is not a mount point", config.ROOT)

        # --- storage + database ------------------------------------- #
        await self.db.connect()
        self.log.info("SQLite ready at %s (FTS5=%s)", self.db.path, self.db.fts_enabled)
        await self.db.kv_set("last_boot", now_iso())
        await self.db.kv_set("version", VERSION)

        # --- shared HTTP client (trafilatura fetches, APIs) ---------- #
        self.http = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, connect=10.0),
            headers={"User-Agent": self.cfg.user_agent},
            limits=httpx.Limits(max_connections=6, max_keepalive_connections=3),
            follow_redirects=True,
        )

        # --- Telegram + LLM ----------------------------------------- #
        await self.llm.start()
        await self.tg.start()
        bot_name = self.tg.me.get("username") or "agent"
        self.log.info("bot @%s · owner id %s", bot_name, self.cfg.allowed_telegram_id)

        # --- context, approvals, plugins ---------------------------- #
        self.tool_ctx = ToolContext(
            chat_id=self.cfg.allowed_telegram_id,
            cfg=self.cfg,
            db=self.db,
            tg=self.tg,
            llm=self.llm,
            logger=self.log,
            http=self.http,
            memory=MemoryFacade(self.db),
        )
        self.approvals = ApprovalManager(self.tool_ctx, logging.getLogger("approvals"))
        self.plugins = PluginManager(self.cfg, self.db, self.tg, logging.getLogger("plugins"))
        self.tool_ctx.approvals = self.approvals
        self.tool_ctx.plugins = self.plugins
        self.plugins.bind(self.tool_ctx)

        # --- tools + MCP -------------------------------------------- #
        self.registry, self.tool_failures = build_registry(self.log)
        self.tool_ctx.registry = self.registry
        if self.cfg.mcp_servers:
            self.mcp = MCPManager(self.cfg, logging.getLogger("mcp"))
            counts = await self.mcp.start(self.registry)
            self.log.info("MCP servers: %s", counts or "none")
            self.tool_ctx.mcp = self.mcp

        # --- orchestrator + worker ---------------------------------- #
        self.orchestrator = Orchestrator(
            cfg=self.cfg,
            db=self.db,
            llm=self.llm,
            tg=self.tg,
            registry=self.registry,
            approvals=self.approvals,
            plugins=self.plugins,
            logger=logging.getLogger("orchestrator"),
            mcp=self.mcp,
            http=self.http,
        )
        self.worker = Worker(
            cfg=self.cfg,
            db=self.db,
            tg=self.tg,
            orchestrator=self.orchestrator,
            plugins=self.plugins,
            logger=logging.getLogger("worker"),
        )

        # Let plugins call the *real* agent (with tools), and let the
        # schedule_job tool refresh the worker without a restart.
        assert self.tool_ctx is not None
        self.tool_ctx.extra["run_agent"] = self.orchestrator.run_agent
        self.tool_ctx.extra["reload_jobs"] = self.worker.reload_jobs

        # --- approval resume handlers (survive restarts) ------------ #
        self._register_resume_handlers()

        # --- plugins ------------------------------------------------ #
        loaded = await self.plugins.load_all()
        self.log.info("plugins loaded: %s", ", ".join(loaded) or "none")

        # --- seed example jobs + profile ---------------------------- #
        if not any(config.JOBS_DIR.glob("*.json")):
            seeded = write_example_jobs(overwrite=False)
            if seeded:
                self.log.info("seeded example jobs (disabled): %s", ", ".join(seeded))
        try:
            from tools.memory_tool import ensure_profile

            await ensure_profile(self.db)
        except Exception:  # noqa: BLE001 - optional
            self.log.debug("profile bootstrap skipped", exc_info=True)

        # --- RAM footprint ------------------------------------------ #
        try:
            from tools.system_tool import process_rss_bytes

            rss = process_rss_bytes()
            self.log.info("startup RSS: %s", human_bytes(rss) if rss else "unknown")
        except Exception:  # noqa: BLE001
            pass
        self.log.info("=" * 70)

    # ------------------------------------------------------------------ #
    def _register_resume_handlers(self) -> None:
        assert self.approvals and self.plugins and self.tool_ctx

        async def resume_plugin(row: dict[str, Any]) -> str:
            payload = row.get("payload") or {}
            filename = payload.get("filename") or ""
            if not filename:
                raise ValueError("approval has no filename")
            return await self.plugins.install(  # type: ignore[union-attr]
                filename,
                description=payload.get("description", ""),
                summary=payload.get("summary", ""),
                warnings=payload.get("warnings") or [],
                chat_id=row.get("chat_id"),
            )

        async def resume_email(row: dict[str, Any]) -> str:
            payload = row.get("payload") or {}
            draft_id = int(payload.get("draft_id") or 0)
            if not draft_id:
                raise ValueError("approval has no draft_id")
            from tools.email_tool import send_draft_now

            return await send_draft_now(self.tool_ctx, draft_id)  # type: ignore[arg-type]

        async def resume_plugin_action(row: dict[str, Any]) -> str:
            payload = row.get("payload") or {}
            if payload.get("action") == "delete":
                return await self.plugins.delete(str(payload.get("name") or ""))  # type: ignore[union-attr]
            raise ValueError(f"unsupported plugin action: {payload.get('action')}")

        async def resume_job(row: dict[str, Any]) -> str:
            payload = row.get("payload") or {}
            name = str(payload.get("name") or "")
            await self.db.delete_job(name)
            try:
                from core.utils import safe_path

                safe_path(f"{name}.json", root=config.JOBS_DIR).unlink(missing_ok=True)
            except OSError:
                pass
            return f"Deleted scheduled job {name}."

        self.approvals.register_resume_handler("plugin", resume_plugin)
        self.approvals.register_resume_handler("email", resume_email)
        self.approvals.register_resume_handler("plugin_action", resume_plugin_action)
        self.approvals.register_resume_handler("job", resume_job)

    # ------------------------------------------------------------------ #
    # Post-init (the "post_init" boot hooks)
    # ------------------------------------------------------------------ #
    async def post_init(self) -> None:
        assert self.plugins and self.approvals and self.tool_ctx
        owner = self.cfg.allowed_telegram_id
        await self.tg.set_commands(
            [
                ("files", "Browse, move, create folders & fetch files"),
                ("find", "Offline search inside private vault"),
                ("status", "Pi health, RAM, temperature, disk"),
                ("plugins", "Installed automations"),
                ("jobs", "Scheduled jobs"),
                ("index", "Re-index your files"),
                ("memory", "What I remember about you"),
                ("reset", "Forget the current conversation"),
                ("help", "What I can do"),
            ]
        )
        await self._send_boot_message()
        if getattr(self, "storage_warning", ""):
            try:
                await self.tg.send_message(owner, self.storage_warning)
            except Exception:  # noqa: BLE001
                pass
        try:
            await self.plugins.run_hook("on_boot")
        except Exception:  # noqa: BLE001
            self.log.exception("on_boot hooks failed")
        try:
            await self.approvals.notify_pending_on_boot(owner)
        except Exception:  # noqa: BLE001
            pass
        if self.tool_failures:
            await self.tg.send_message(
                owner,
                "⚠️ Some tool modules failed to load:\n"
                + "\n".join(f"• <code>{k}</code>: {v}" for k, v in self.tool_failures.items()),
            )

    async def _send_boot_message(self) -> None:
        from tools.system_tool import collect_status, read_cpu_temp  # local import keeps boot lean

        status = await collect_status(self.tool_ctx)  # type: ignore[arg-type]
        mem = status.get("memory") or {}
        total = mem.get("MemTotal") or 0
        avail = mem.get("MemAvailable") or 0
        pend = status.get("pendrive") or {}
        db_stats = status.get("db") or {}
        plugins = status.get("plugins") or []
        temp = status.get("temp_c")
        uptime = status.get("uptime_s")
        text = prompts.BOOT_TEMPLATE.format(
            reason=f"<i>{self.boot_reason}</i>",
            now=local_now().strftime("%Y-%m-%d %H:%M"),
            uptime=f"{uptime / 3600:.1f}h" if uptime else "—",
            temp=f"{temp:.1f} °C" if temp is not None else "n/a",
            ram_used=human_bytes(total - avail) if total else "?",
            ram_total=human_bytes(total) if total else "?",
            free=human_bytes(pend.get("free", 0)) if pend else "?",
            plugins=f"{len(plugins)}" + (f" ({', '.join(p['name'] for p in plugins[:5])})" if plugins else ""),
            docs=db_stats.get("files_indexed", 0),
            db_size=human_bytes(db_stats.get("db_bytes", 0)),
        )
        await self.tg.send_message(self.cfg.allowed_telegram_id, text)

    # ------------------------------------------------------------------ #
    # Runtime
    # ------------------------------------------------------------------ #
    async def run(self) -> None:
        assert self.approvals and self.worker
        self._install_signal_handlers()
        self._tasks = [
            asyncio.create_task(self.tg.poll_forever(self.on_update, store=self.db), name="poll"),
            asyncio.create_task(self._consume_messages(), name="consumer"),
            asyncio.create_task(self._heartbeat_loop(), name="heartbeat"),
        ]
        await self.worker.start()
        await self.approvals.start_expiry_loop()
        self.log.info("running -- waiting for Telegram updates")
        await self._stop.wait()
        await self.shutdown()

    def _install_signal_handlers(self) -> None:
        def _request_stop(*_: Any) -> None:
            self.log.info("shutdown requested")
            self._stop.set()

        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, _request_stop)
            except (NotImplementedError, RuntimeError, ValueError):
                # Windows / restricted env: fall back to classic signals.
                try:
                    signal.signal(sig, lambda *a: _request_stop())
                except (ValueError, OSError):
                    pass

    async def shutdown(self) -> None:
        self.log.info("shutting down…")
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        try:
            if self.worker:
                await self.worker.stop()
            if self.approvals:
                await self.approvals.stop()
            if self.mcp:
                await self.mcp.close()
            if self.http:
                await self.http.aclose()
            await self.llm.close()
            await self.tg.close()
            await self.db.close()
        except Exception:  # noqa: BLE001
            self.log.exception("error during shutdown")
        self.log.info("stopped.")

    # ------------------------------------------------------------------ #
    # Heartbeat (read by deploy/watchdog.py)
    # ------------------------------------------------------------------ #
    async def _heartbeat_loop(self) -> None:
        path = config.STATE_DIR / "heartbeat"
        try:
            while True:
                payload = {
                    "ts": now_iso(),
                    "pid": os.getpid(),
                    "uptime_s": round(time.time() - self.boot_time),
                    "queue": self.queue.qsize(),
                    "version": VERSION,
                }
                try:
                    write_text(path, json.dumps(payload))
                except OSError:
                    pass
                await asyncio.sleep(max(5, self.cfg.heartbeat_seconds))
        except asyncio.CancelledError:
            raise

    # ------------------------------------------------------------------ #
    # Update routing + auth
    # ------------------------------------------------------------------ #
    def _authorized(self, user_id: int) -> bool:
        return int(user_id) == int(self.cfg.allowed_telegram_id)

    async def on_update(self, update: Any) -> None:
        """Called by the long-poll loop. Must never block for long."""
        if not self._authorized(update.user_id):
            self.log.warning(
                "ignored update from unauthorized user %s (chat %s)",
                update.user_id,
                getattr(update, "chat_id", "?"),
            )
            if isinstance(update, IncomingCallback):
                await self.tg.answer_callback(update.callback_id, "Not authorized.", alert=True)
            return

        if isinstance(update, IncomingCallback):
            # Handle immediately (out of band) so an in-flight turn waiting on an
            # approval can be resolved while the consumer is busy.
            asyncio.create_task(self._handle_callback(update), name="callback")
            return

        if self.queue.full():
            await self.tg.send_message(update.chat_id, "⏳ I'm still working on the previous request — one moment.")
            return
        await self.queue.put(update)

    async def _handle_callback(self, cb: IncomingCallback) -> None:
        assert self.approvals
        try:
            if (cb.data or "").startswith("fb:"):
                await self._handle_fb_callback(cb)
                return
            if (cb.data or "").startswith("upl:"):
                await self._handle_upload_choice(cb)
                return
            handled = await self.approvals.handle_callback(cb)
            if not handled:
                await self.tg.answer_callback(cb.callback_id, "Unknown button")
        except Exception:  # noqa: BLE001
            self.log.exception("callback handling failed")
            await self.tg.answer_callback(cb.callback_id, "Something went wrong", alert=True)

    async def _consume_messages(self) -> None:
        while True:
            msg = await self.queue.get()
            try:
                await self._handle_message(msg)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self.log.exception("failed to handle message")
                try:
                    await self.tg.send_message(
                        msg.chat_id, f"⚠️ I hit an internal error: <code>{truncate(str(exc), 400)}</code>"
                    )
                except Exception:  # noqa: BLE001
                    pass
            finally:
                self.queue.task_done()

    # ------------------------------------------------------------------ #
    # Message handlers
    # ------------------------------------------------------------------ #
    async def _handle_message(self, msg: IncomingMessage) -> None:
        assert self.plugins and self.orchestrator and self.tool_ctx
        if msg.kind in {"document", "photo"}:
            await self._handle_upload(msg)
            return
        if msg.kind in {"voice", "audio", "video"}:
            await self.tg.send_message(
                msg.chat_id,
                "🎤 I can't transcribe audio on the Pi (it would need a speech model I deliberately don't run). "
                "Send it as text, or upload it as a file and I'll store it.",
            )
            return

        text = (msg.text or "").strip()
        if not text:
            return
        if text.startswith("/"):
            await self._handle_command(msg, text)
            return

        if msg.chat_id in self._awaiting_mkdir and not text.startswith("/"):
            import html as _html, re as _re
            parent = self._awaiting_mkdir.pop(msg.chat_id)
            clean = _re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip()).strip("_-")
            if not clean:
                await self.tg.send_message(msg.chat_id, "❌ Invalid folder name. Use letters, numbers, - or _.")
                return
            new_dir = (parent / clean).resolve()
            if not new_dir.is_relative_to(self._fb_root()):
                await self.tg.send_message(msg.chat_id, "❌ Folder path is outside your pen drive.")
                return
            new_dir.mkdir(parents=True, exist_ok=True)
            rel = str(new_dir.relative_to(self._fb_root()))
            await self.tg.send_message(msg.chat_id, f"📁 Created <code>{_html.escape(rel)}/</code>")
            await self._show_file_browser(msg.chat_id, new_dir)
            return

        if msg.chat_id in self._awaiting_priv_pw:
            import hashlib, hmac, os, time
            pending = self._awaiting_priv_pw.pop(msg.chat_id, None)
            try:
                await self.tg.delete_message(msg.chat_id, msg.message_id)
            except Exception:
                pass
            expected = os.environ.get("PRIVATE_PASSWORD_HASH", "")
            given = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
            if expected and hmac.compare_digest(given, expected):
                self._priv_unlocked_until = time.time() + 300
                p_action, p_path, _ = pending
                await self.tg.send_message(msg.chat_id, "🔓 Private vault unlocked for 5 minutes.")
                if p_action.startswith("find:"):
                    await self._run_vault_find(msg.chat_id, p_action[5:])
                elif p_action == "send_priv" and p_path is not None and p_path.is_file():
                    await self.tg.send_document(msg.chat_id, p_path, caption=p_path.name)
                elif p_action == "reset":
                    n = await self.db.clear_history(msg.chat_id)
                    await self.tg.send_message(
                        msg.chat_id,
                        f"🧹 Cleared {n} messages from this conversation. Memory and files are untouched.",
                    )
                elif p_path is not None:
                    await self._show_file_browser(msg.chat_id, p_path, edit_msg_id=None)
            else:
                await self.tg.send_message(msg.chat_id, "❌ Wrong password. Private vault stays locked.")
            return

        _low = text.lower()
        if not text.startswith("/"):
            _mentioned_priv = self._find_private_by_name(text)
            if _mentioned_priv is not None:
                self._last_priv_file = _mentioned_priv
        if any(v in _low for v in ("send", "give", "fetch", "share")) and not text.startswith("/"):
            _priv_hit = self._find_private_by_name(text)
            if _priv_hit is None and any(p in _low.split() for p in ("that", "it", "this")):
                _priv_hit = self._last_priv_file
            if _priv_hit is not None:
                import html as _html
                if self._is_priv_unlocked():
                    await self.tg.send_document(msg.chat_id, _priv_hit, caption=_priv_hit.name)
                else:
                    self._awaiting_priv_pw[msg.chat_id] = ("send_priv", _priv_hit, None)
                    await self.tg.send_message(
                        msg.chat_id,
                        f"🔒 <code>{_html.escape(_priv_hit.name)}</code> is in your private vault.\n"
                        f"Enter your password to send it (I will not read its contents):",
                    )
                return

        # Let plugins observe (never block) the message.
        try:
            await self.plugins.run_hook(
                "on_message", tool_ctx=self.tool_ctx, extra={"text": text}, hook_arg=text
            )
        except Exception:  # noqa: BLE001
            self.log.exception("on_message hooks failed")

        await self.orchestrator.handle_message(msg.chat_id, text, sender_name=msg.username)

    @staticmethod
    def _private_subfolder(filename: str) -> str:
        low = filename.lower()
        if any(k in low for k in ("aadhaar", "aadhar", "passport", "pan", "license", "licence", "voter")):
            return "ids"
        if any(k in low for k in ("admission", "marksheet", "degree", "certificate", "hall", "exam", "school", "college")):
            return "education"
        if any(k in low for k in ("fee", "bill", "receipt", "bank", "salary", "tax", "invoice")):
            return "finance"
        return "other"

    def _find_private_by_name(self, text: str) -> Path | None:
        priv_root = config.FILES_DIR / "private"
        if not priv_root.exists():
            return None
        low = text.lower()
        stop = {"send", "give", "fetch", "get", "share", "show", "me", "my", "the", "a", "an", "file", "pdf", "please", "from", "private", "vault"}
        words = [w for w in "".join(c if c.isalnum() else " " for c in low).split() if len(w) >= 3 and w not in stop]
        if not words:
            return None
        best_path, best_score = None, 0
        for p in priv_root.rglob("*"):
            if not p.is_file():
                continue
            score = sum(1 for w in words if w in p.name.lower())
            if score > best_score:
                best_score = score
                best_path = p
        return best_path if best_score > 0 else None

    def _is_priv_unlocked(self) -> bool:
        import time
        return time.time() < self._priv_unlocked_until

    def _fb_id(self, path: Path) -> str:
        import secrets
        resolved = path.resolve()
        for k, v in self._fb_tokens.items():
            if v == resolved:
                return k
        tok = secrets.token_hex(3)
        self._fb_tokens[tok] = resolved
        return tok

    def _fb_root(self) -> Path:
        return (getattr(config, "ROOT", None) or Path("/mnt/pendrive")).resolve()

    async def _run_vault_find(self, chat_id: int, query: str) -> None:
        import asyncio, html as _html
        from local_vault_search import search_private_locally

        await self.tg.send_message(chat_id, f"🔍 Searching private vault locally for <code>{_html.escape(query)}</code> (offline, zero cloud AI)...")
        hits = await asyncio.to_thread(search_private_locally, config.FILES_DIR / "private", query)
        if not hits:
            await self.tg.send_message(chat_id, f"No matching text found in your private vault for <code>{_html.escape(query)}</code>.")
            return
        for h in hits:
            p = h["path"]
            rel = str(p.relative_to(self._fb_root()))
            snippet = "\n".join(f"• {_html.escape(ln)}" for ln in h["lines"])
            tok = self._fb_id(p)
            await self.tg.send_message(
                chat_id,
                f"🔒 <code>{_html.escape(rel)}</code>\n{snippet}",
                buttons={"inline_keyboard": [[{"text": f"📤 Send {p.name[:24]}", "callback_data": f"fb:send:{tok}"}]]},
            )

    async def _show_file_browser(self, chat_id: int, folder: Path, edit_msg_id: int | None = None) -> None:
        import html as _html
        root = self._fb_root()
        target = folder.resolve()
        if not target.is_relative_to(root):
            target = root

        if target == root:
            dirs = [d for d in (config.FILES_DIR, config.INBOX_DIR, config.REPORTS_DIR) if d.exists()]
            files: list[Path] = []
            title = "🗂 <b>Your Pen Drive</b>"
        else:
            dirs = sorted((p for p in target.iterdir() if p.is_dir() and not p.name.startswith(".")), key=lambda p: p.name.lower())
            files = sorted((p for p in target.iterdir() if p.is_file() and not p.name.startswith(".")), key=lambda p: p.name.lower())
            rel = str(target.relative_to(root))
            title = f"📁 <b>{_html.escape(rel)}/</b>"

        rows: list[list[dict[str, str]]] = []
        for d in dirs[:20]:
            icon = "🔒" if d.name == "private" else "📁"
            rows.append([{"text": f"{icon} {d.name}/", "callback_data": f"fb:dir:{self._fb_id(d)}"}])
        for f in files[:25]:
            sz = human_bytes(f.stat().st_size)
            rows.append([{"text": f"📄 {f.name[:32]} ({sz})", "callback_data": f"fb:file:{self._fb_id(f)}"}])

        if not rows:
            title += "\n<i>(empty folder)</i>"
        if target != root:
            rows.append([{"text": "➕ New folder", "callback_data": f"fb:mkdir:{self._fb_id(target)}"}])
            rows.append([{"text": "⬅️ Back", "callback_data": f"fb:dir:{self._fb_id(target.parent)}"}])

        markup = {"inline_keyboard": rows}
        if edit_msg_id is not None:
            await self.tg.edit_message(chat_id, edit_msg_id, title, buttons=markup)
        else:
            await self.tg.send_message(chat_id, title, buttons=markup)

    async def _handle_fb_callback(self, cb: IncomingCallback) -> None:
        import html as _html, shutil as _shutil
        parts = (cb.data or "").split(":")
        if len(parts) < 3:
            await self.tg.answer_callback(cb.callback_id, "Invalid button")
            return
        action = parts[1]
        tok = parts[2]
        dest_tok = parts[3] if len(parts) > 3 else ""
        path = self._fb_tokens.get(tok)
        root = self._fb_root()
        if path is None or not path.resolve().is_relative_to(root):
            await self.tg.answer_callback(cb.callback_id, "Item expired — run /files again", alert=True)
            return

        priv_root_chk = (config.FILES_DIR / "private").resolve()
        if path.resolve().is_relative_to(priv_root_chk) and not self._is_priv_unlocked():
            self._awaiting_priv_pw[cb.chat_id] = (action, path if action == "dir" else path.parent, cb.message_id)
            await self.tg.answer_callback(cb.callback_id, "Password required")
            await self.tg.send_message(cb.chat_id, "🔒 Enter your private vault password:")
            return

        if action == "dir":
            await self.tg.answer_callback(cb.callback_id)
            await self._show_file_browser(cb.chat_id, path, edit_msg_id=cb.message_id)
            return

        if action == "file":
            if not path.is_file():
                await self.tg.answer_callback(cb.callback_id, "File missing", alert=True)
                return
            await self.tg.answer_callback(cb.callback_id)
            rel = str(path.relative_to(root))
            sz = human_bytes(path.stat().st_size)
            is_priv = path.resolve().is_relative_to(priv_root_chk)
            btn_rows = [
                [{"text": "📤 Fetch / Send", "callback_data": f"fb:send:{tok}"}, {"text": "📁 Move", "callback_data": f"fb:move:{tok}"}],
            ]
            if not is_priv:
                btn_rows.append([{"text": "🔒 Move to private", "callback_data": f"fb:priv:{tok}"}])
            btn_rows.append([
                {"text": "🗑 Delete", "callback_data": f"fb:askdel:{tok}"},
                {"text": "⬅️ Back", "callback_data": f"fb:dir:{self._fb_id(path.parent)}"},
            ])
            tag = " 🔒 <i>(private — contents hidden)</i>" if is_priv else ""
            await self.tg.edit_message(
                cb.chat_id, cb.message_id,
                f"📄 <code>{_html.escape(rel)}</code>\nSize: {sz}{tag}",
                buttons={"inline_keyboard": btn_rows},
            )
            return

        if action == "send":
            if not path.is_file():
                await self.tg.answer_callback(cb.callback_id, "File missing", alert=True)
                return
            await self.tg.answer_callback(cb.callback_id, "Sending file...")
            await self.tg.send_document(cb.chat_id, path, caption=path.name)
            return

        if action == "priv":
            priv_dir = config.FILES_DIR / "private" / self._private_subfolder(path.name)
            priv_dir.mkdir(parents=True, exist_ok=True)
            dest = unique_path(priv_dir / path.name)
            _shutil.move(str(path), str(dest))
            if self.tool_ctx and self.tool_ctx.db:
                try:
                    self.tool_ctx.db.remove_file_row(str(path))
                    self.tool_ctx.db.upsert_file(
                        path=str(dest), name=dest.name, size=dest.stat().st_size,
                        mtime=dest.stat().st_mtime, mime="application/octet-stream",
                        sha1="", text="", error="private (contents excluded)",
                    )
                except Exception:
                    pass
            await self.tg.answer_callback(cb.callback_id, "Moved to private")
            await self._show_file_browser(cb.chat_id, priv_dir, edit_msg_id=cb.message_id)
            return

        if action == "mkdir":
            self._awaiting_mkdir[cb.chat_id] = path
            rel = str(path.relative_to(root))
            await self.tg.answer_callback(cb.callback_id)
            await self.tg.send_message(cb.chat_id, f"➕ Type the new folder name to create inside <code>{_html.escape(rel)}/</code>:")
            return

        if action == "move":
            if not path.is_file():
                await self.tg.answer_callback(cb.callback_id, "File missing", alert=True)
                return
            await self.tg.answer_callback(cb.callback_id)
            dest_dirs: list[Path] = []
            for base in (config.FILES_DIR, config.INBOX_DIR, config.REPORTS_DIR):
                if base.exists():
                    dest_dirs.append(base)
                    dest_dirs.extend(sorted((d for d in base.rglob("*") if d.is_dir() and not d.name.startswith(".")), key=lambda d: str(d).lower()))
            mrows = []
            for d in dest_dirs[:24]:
                if d.resolve() == path.parent.resolve():
                    continue
                rel_d = str(d.relative_to(root))
                icon = "🔒" if "/private" in str(d) or d.name == "private" else "📁"
                mrows.append([{"text": f"{icon} {rel_d}/"[:42], "callback_data": f"fb:moveto:{tok}:{self._fb_id(d)}"}])
            mrows.append([{"text": "⬅️ Cancel", "callback_data": f"fb:file:{tok}"}])
            await self.tg.edit_message(cb.chat_id, cb.message_id, f"📁 Move <code>{_html.escape(path.name)}</code> to:", buttons={"inline_keyboard": mrows})
            return

        if action == "moveto":
            dest_dir = self._fb_tokens.get(dest_tok)
            if dest_dir is None or not dest_dir.resolve().is_relative_to(root) or not path.is_file():
                await self.tg.answer_callback(cb.callback_id, "Destination expired — run /files again", alert=True)
                return
            dest_is_priv = dest_dir.resolve().is_relative_to(priv_root_chk)
            if dest_is_priv and not self._is_priv_unlocked():
                self._awaiting_priv_pw[cb.chat_id] = ("dir", dest_dir, cb.message_id)
                await self.tg.answer_callback(cb.callback_id, "Password required")
                await self.tg.send_message(cb.chat_id, "🔒 Enter your private vault password first:")
                return
            dest_dir.mkdir(parents=True, exist_ok=True)
            new_path = unique_path(dest_dir / path.name)
            _shutil.move(str(path), str(new_path))
            if self.tool_ctx and self.tool_ctx.db:
                try:
                    self.tool_ctx.db.remove_file_row(str(path))
                    if dest_is_priv:
                        self.tool_ctx.db.upsert_file(
                            path=str(new_path), name=new_path.name, size=new_path.stat().st_size,
                            mtime=new_path.stat().st_mtime, mime="application/octet-stream",
                            sha1="", text="", error="private (contents excluded)",
                        )
                    else:
                        from tools.files_tool import index_single
                        await index_single(self.tool_ctx, new_path)
                except Exception:
                    pass
            await self.tg.answer_callback(cb.callback_id, f"Moved to {dest_dir.name}/")
            await self._show_file_browser(cb.chat_id, dest_dir, edit_msg_id=cb.message_id)
            return

        if action == "askdel":
            await self.tg.answer_callback(cb.callback_id)
            await self.tg.edit_message(
                cb.chat_id, cb.message_id,
                f"⚠️ Delete <code>{_html.escape(path.name)}</code> permanently?",
                buttons={"inline_keyboard": [[{"text": "✅ Yes, delete", "callback_data": f"fb:del:{tok}"}, {"text": "Cancel", "callback_data": f"fb:file:{tok}"}]]},
            )
            return

        if action == "del":
            parent = path.parent
            if path.is_file():
                path.unlink()
            if self.tool_ctx and self.tool_ctx.db:
                try:
                    self.tool_ctx.db.remove_file_row(str(path))
                except Exception:
                    pass
            await self.tg.answer_callback(cb.callback_id, "Deleted")
            await self._show_file_browser(cb.chat_id, parent, edit_msg_id=cb.message_id)
            return

    async def _handle_upload(self, msg: IncomingMessage) -> None:
        import html as _html, secrets

        name = msg.file_name or f"upload-{msg.message_id}"
        safe_name = "".join(ch for ch in name if ch.isalnum() or ch in "._- ") or f"upload-{msg.message_id}"
        config.INBOX_DIR.mkdir(parents=True, exist_ok=True)
        dest = unique_path(config.INBOX_DIR / safe_name)
        path = await self.tg.download_file(msg.file_id, dest, max_mb=self.cfg.telegram_download_max_mb)
        size = path.stat().st_size if path.exists() else 0

        token = secrets.token_hex(4)
        self._pending_uploads[token] = (msg.chat_id, Path(path))
        buttons = {
            "inline_keyboard": [
                [
                    {"text": "🔒 Private (no read)", "callback_data": f"upl:priv:{token}"},
                    {"text": "📂 Auto-file & read", "callback_data": f"upl:auto:{token}"},
                ],
                [{"text": "🗑 Discard", "callback_data": f"upl:drop:{token}"}],
            ]
        }
        await self.tg.send_message(
            msg.chat_id,
            f"📥 Received <code>{_html.escape(Path(path).name)}</code> ({human_bytes(size)}).\n"
            f"I have <b>not</b> read or indexed it yet. How should I handle it?",
            buttons=buttons,
        )

    async def _handle_upload_choice(self, cb: IncomingCallback) -> None:
        import html as _html, shutil as _shutil

        parts = (cb.data or "").split(":", 2)
        if len(parts) != 3:
            await self.tg.answer_callback(cb.callback_id, "Invalid button")
            return
        _, action, token = parts
        entry = self._pending_uploads.pop(token, None)
        if not entry:
            await self.tg.answer_callback(cb.callback_id, "Already handled or expired", alert=True)
            return
        chat_id, src = entry

        if action == "drop":
            try:
                if src.exists():
                    src.unlink()
            except Exception:
                pass
            await self.tg.answer_callback(cb.callback_id, "Discarded")
            await self.tg.send_message(chat_id, f"🗑 Discarded <code>{_html.escape(src.name)}</code>.")
            return

        if action == "priv":
            sub = self._private_subfolder(src.name)
            priv_dir = config.FILES_DIR / "private" / sub
            priv_dir.mkdir(parents=True, exist_ok=True)
            dest = unique_path(priv_dir / src.name)
            _shutil.move(str(src), str(dest))
            if self.tool_ctx and self.tool_ctx.db:
                try:
                    self.tool_ctx.db.upsert_file(
                        path=str(dest), name=dest.name, size=dest.stat().st_size,
                        mtime=dest.stat().st_mtime, mime="application/octet-stream",
                        sha1="", text="", error="private (contents excluded)",
                    )
                    self.tool_ctx.db.remember(
                        f"Private file stored (contents locked, unreadable): files/private/{sub}/{dest.name}",
                        kind="private_file",
                        tags=f"private,{sub}",
                        source="upload:private",
                    )
                except Exception:
                    pass
            await self.tg.answer_callback(cb.callback_id, "Saved privately")
            await self.tg.send_message(
                chat_id,
                f"🔒 Saved privately to <code>files/private/{sub}/{_html.escape(dest.name)}</code>.\n"
                f"I did <b>not</b> read, OCR, or send its contents to any AI. Ask me to send it anytime.",
            )
            return

        if action == "auto":
            await self.tg.answer_callback(cb.callback_id, "Processing...")
            filed = None
            final_path = src
            try:
                from tools.files_tool import classify_and_file_upload, index_single
                await index_single(self.tool_ctx, src)
                filed = await classify_and_file_upload(self.tool_ctx, src)
                final_path = Path(filed["path"])
            except Exception as exc:
                self.log.warning("auto-file failed: %s", exc)
            try:
                await self.plugins.run_hook("on_file_added", tool_ctx=self.tool_ctx, extra={"path": str(final_path)}, hook_arg=str(final_path))
            except Exception:
                self.log.exception("on_file_added hooks failed")
            if filed and filed.get("moved"):
                lines = [f"📂 Filed <code>{_html.escape(filed['rel_path'])}</code>"]
                if filed.get("summary"):
                    lines.append(f"<b>What it is:</b> {_html.escape(filed['summary'])}")
                if filed.get("key_facts"):
                    lines.append(f"<b>Key details:</b> {_html.escape(filed['key_facts'])}")
                await self.tg.send_message(chat_id, "\n".join(lines))
            else:
                await self.tg.send_message(chat_id, f"📥 Saved &amp; indexed <code>{_html.escape(final_path.name)}</code> in inbox.")

    async def _handle_command(self, msg: IncomingMessage, text: str) -> None:
        assert self.tool_ctx and self.registry
        parts = text.split(maxsplit=1)
        cmd = parts[0].lower().split("@")[0]
        arg = parts[1].strip() if len(parts) > 1 else ""
        chat_id = msg.chat_id

        async def tool(name: str, args: dict[str, Any]) -> str:
            result = await self.registry.call(name, args, self.tool_ctx)  # type: ignore[union-attr]
            return result.text

        if cmd in {"/start", "/help"}:
            await self.tg.send_message(chat_id, self._help_text())
            return
        if cmd == "/find":
            if not arg:
                await self.tg.send_message(chat_id, "Usage: <code>/find comedk rank</code>")
                return
            if not self._is_priv_unlocked():
                self._awaiting_priv_pw[chat_id] = (f"find:{arg}", None, None)
                await self.tg.send_message(chat_id, "🔒 Enter your private vault password to run offline search:")
                return
            await self._run_vault_find(chat_id, arg)
            return
        if cmd == "/files":
            await self._show_file_browser(chat_id, self._fb_root())
            return
        if cmd == "/status":
            await self.tg.send_message(chat_id, await tool("system_status", {}))
            return
        if cmd == "/plugins":
            await self.tg.send_message(chat_id, await tool("list_plugins", {}))
            return
        if cmd == "/jobs":
            await self.tg.send_message(chat_id, await tool("list_jobs", {}))
            return
        if cmd == "/index":
            await self.tg.send_message(chat_id, "🗂 Indexing your files…")
            await self.tg.send_message(chat_id, await tool("reindex_files", {"force": False}))
            return
        if cmd == "/memory":
            await self.tg.send_message(chat_id, await tool("list_memories", {"limit": 20}))
            return
        if cmd == "/profile":
            await self.tg.send_message(chat_id, await tool("read_profile", {}))
            return
        if cmd == "/remember":
            if not arg:
                await self.tg.send_message(chat_id, "Usage: /remember <fact>")
                return
            await self.db.remember(arg, kind="fact")
            await self.tg.send_message(chat_id, "🧠 Noted.")
            return
        if cmd == "/reset":
            import time
            self._awaiting_priv_pw[chat_id] = ("reset", None, time.time())
            await self.tg.send_message(
                chat_id,
                "🔒 Enter your password to reset conversation history (your message will be auto-deleted).",
            )
            return
        if cmd == "/digest":
            assert self.orchestrator and self.worker
            await self.tg.send_message(chat_id, "📰 Building your briefing…")
            answer = await self.orchestrator.run_agent(prompts.DIGEST_PROMPT, system_extra=prompts.WORKER_SYSTEM)
            await self.tg.send_message(chat_id, answer or "Nothing to report.")
            return
        if cmd == "/hunt":
            if not self.orchestrator:
                return
            await self.tg.send_message(chat_id, "🔍 Hunting for opportunities…")
            answer = await self.orchestrator.run_agent(
                prompts.HUNT_PROMPT.format(kind=arg or "mixed"), system_extra=prompts.WORKER_SYSTEM
            )
            await self.tg.send_message(chat_id, answer or "No strong matches right now.")
            return
        if cmd == "/id":
            await self.tg.send_message(chat_id, f"Your Telegram id: <code>{msg.user_id}</code>")
            return
        if cmd == "/version":
            await self.tg.send_message(chat_id, f"J.A.R.V.I.S. v{VERSION} · models: {self.cfg.model_fast} / {self.cfg.model_smart}")
            return
        if cmd == "/boot":
            await self._send_boot_message()
            return

        await self.tg.send_message(
            chat_id,
            f"Unknown command <code>{truncate(cmd, 40)}</code>. " + self._help_text(),
        )

    def _help_text(self) -> str:
        return (
            "<b>J.A.R.V.I.S. online, Sir.</b> Talk to me normally — I can:\n\n"
            "📁 <b>Files</b> — search and send anything in your files folder, save what you upload\n"
            "🔎 <b>Research</b> — search the web and write cited reports into reports/\n"
            "📬 <b>Email</b> — triage unread mail and draft replies (sending always needs your tap)\n"
            "✅ <b>Tasks & agenda</b> — add tasks, see your day\n"
            "🧠 <b>Memory</b> — remember preferences, projects and decisions\n"
            "🧩 <b>New automations</b> — say “from now on, every morning…” and I'll write a plugin,\n"
            "    show you the code, and install it after you approve. It survives reboots.\n"
            "🖥 <b>System</b> — CPU temperature, RAM, disk, uptime\n\n"
            "Commands: /files /find /status /plugins /jobs /index /memory /profile /digest /hunt /reset /help\n"
            "Try: <i>“send me my latest invoice”</i>, <i>“research electric bikes under ₹1L and save a report”</i>, "
            "<i>“whenever you reboot, tell me the CPU temperature”</i>."
        )


# --------------------------------------------------------------------------- #
# Entrypoint
# --------------------------------------------------------------------------- #
async def _run_app() -> int:
    app = AgentApp()
    problems = app.cfg.validate()
    fatal = [p for p in problems if "TELEGRAM" in p or "NVIDIA" in p]
    if fatal:
        print("FATAL: configuration incomplete:", file=sys.stderr)
        for problem in fatal:
            print(f"  - {problem}", file=sys.stderr)
        print(f"\nEdit {config.CODE_DIR / '.env'} (see .env.example).", file=sys.stderr)
        return 2
    try:
        await app.setup()
        await app.post_init()
        await app.run()
        return 0
    except asyncio.CancelledError:
        return 0
    except Exception:
        app.log.exception("FATAL during startup")
        return 1


def _check() -> int:
    """`--check`: validate config + storage without touching the network."""
    problems = config.SETTINGS.validate()
    print(f"Pi Agent v{VERSION} configuration check\n")
    print(config.describe_paths())
    try:
        config.ensure_dirs()
        print("storage tree: OK")
    except OSError as exc:
        print(f"storage tree: FAILED ({exc})")
        return 1
    if str(config.ROOT).startswith("/mnt/") and not os.path.ismount(config.ROOT):
        print(f"storage mount: WARNING — {config.ROOT} is not a mount point (check fstab / mount -a)")
    import sqlite3

    try:
        conn = sqlite3.connect(str(config.DB_PATH))
        conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS _fts_probe USING fts5(x)")
        conn.execute("DROP TABLE _fts_probe")
        conn.close()
        print("SQLite FTS5: OK")
    except sqlite3.Error as exc:
        print(f"SQLite FTS5: unavailable ({exc}) — search will fall back to LIKE")
    print(f"\ncapabilities: {config.SETTINGS.capabilities()}")
    if problems:
        print("\nproblems:")
        for problem in problems:
            print(f"  ! {problem}")
        return 1
    print("\nall required settings present ✔")
    return 0


def main() -> int:
    if "--check" in sys.argv:
        return _check()
    try:
        return asyncio.run(_run_app())
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())