#!/usr/bin/env python3
"""
Offline smoke test -- no network, no Telegram, no NVIDIA key needed.

It boots the real components against a temporary PI_AGENT_HOME and fake
Telegram/LLM objects, then exercises:

  config/storage · SQLite + FTS5 · cron scheduler · path sandbox · HTML sanitiser
  tool registry (all modules) · memory/profile · files indexing + search
  approval flow (approve via simulated button tap) · plugin stage/install/hook/
  quarantine · orchestrator turn with a tool call · worker job scheduling math

Run:  python scripts/smoke_test.py
Exit code 0 == everything passed.
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

# Must be set before config is imported.
_TMP = tempfile.mkdtemp(prefix="pi-agent-smoke-")
os.environ["PI_AGENT_HOME"] = _TMP
os.environ.setdefault("TELEGRAM_BOT_TOKEN", "test-token")
os.environ.setdefault("ALLOWED_TELEGRAM_ID", "42")
os.environ.setdefault("NVIDIA_API_KEY", "nvapi-test")
os.environ.setdefault("SEARCH_PROVIDER", "none")
os.environ.setdefault("EMAIL_BACKEND", "none")
os.environ["JOBS_AUTOLOAD"] = "true"

import config  # noqa: E402

PASS = 0
FAIL: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASS
    if condition:
        PASS += 1
        print(f"  ✓ {name}")
    else:
        FAIL.append(f"{name} {detail}")
        print(f"  ✗ {name} {detail}")


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
class FakeTG:
    def __init__(self) -> None:
        self.messages: list[dict] = []
        self.documents: list[dict] = []
        self.edits: list[dict] = []
        self.answers: list[dict] = []
        self.actions = 0

    async def send_message(self, chat_id, text, *, buttons=None, parse_mode="HTML", reply_to=None, silent=False):
        self.messages.append({"chat_id": chat_id, "text": text, "buttons": buttons})
        return {"message_id": len(self.messages)}

    async def edit_message(self, chat_id, message_id, text, *, buttons=None, parse_mode="HTML", keep_markup=False):
        self.edits.append({"chat_id": chat_id, "message_id": message_id, "text": text, "buttons": buttons})
        return True

    async def send_document(self, chat_id, path, caption="", filename=None, buttons=None):
        self.documents.append({"chat_id": chat_id, "path": str(path), "caption": caption})
        return {"message_id": len(self.messages) + 1000}

    async def answer_callback(self, callback_id, text=None, alert=False):
        self.answers.append({"id": callback_id, "text": text, "alert": alert})

    async def send_chat_action(self, chat_id, action="typing"):
        self.actions += 1

    async def download_file(self, file_id, dest, max_mb=None):
        dest = Path(dest)
        dest.write_bytes(b"%PDF-1.4 fake")
        return dest

    async def get_file(self, file_id):
        return {"file_path": "x", "file_size": 10}

    def last_text(self) -> str:
        return self.messages[-1]["text"] if self.messages else ""


class FakeLLM:
    """Scripted LLM: first call asks for system_status, second answers."""

    def __init__(self) -> None:
        self.calls = 0
        self.usage_totals = {"calls": 0}

    def pick_model(self, task: str = "chat") -> str:
        return f"fake-{task}"

    async def chat(self, messages, **kwargs):
        from core.llm import LLMResponse, ToolCall

        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                content="",
                tool_calls=[ToolCall(id="c1", name="system_status", arguments={}, raw_arguments="{}")],
                model="fake",
            )
        return LLMResponse(content="Here is your status, all good.", model="fake")

    async def text(self, prompt, **kwargs) -> str:
        return "summary"

    async def json_call(self, prompt, **kwargs):
        return {"ok": True}

    def stats(self):
        return {"calls": self.calls}


class FakeHTTP:
    async def aclose(self):
        return None


# --------------------------------------------------------------------------- #
async def main() -> int:
    print(f"\nPI_AGENT_HOME = {_TMP}\n")

    # ---------------- config / storage ---------------- #
    print("config & storage")
    config.ensure_dirs()
    check("storage tree created", all(p.is_dir() for p in config.ALLOWED_ROOTS))
    check("settings validate (test env)", config.SETTINGS.validate() == [], str(config.SETTINGS.validate()))
    check("caps describe services", config.SETTINGS.capabilities()["search"] is False)

    # ---------------- utils / sandbox ---------------- #
    print("\nutils & sandbox")
    from core.utils import (
        PathTraversalError,
        chunk_text,
        human_bytes,
        parse_json_blob,
        safe_path,
        sanitize_html,
    )

    check("human_bytes", human_bytes(1536) == "1.5 KB", human_bytes(1536))
    check("chunk_text splits", all(len(c) <= 100 for c in chunk_text("x " * 300, 100)))
    check("json blob from prose", parse_json_blob('sure: {"a": 1} done') == {"a": 1})
    check("json from fence", parse_json_blob('```json\n{"b": 2}\n```') == {"b": 2})
    for bad in ("../etc/passwd", "/etc/passwd", "..\\..\\windows", "~/secrets"):
        try:
            safe_path(bad, root=config.FILES_DIR)
            check(f"blocks {bad}", False)
        except (PathTraversalError, ValueError):
            check(f"blocks {bad}", True)
    check("allows normal name", safe_path("notes/a.md", root=config.FILES_DIR).name == "a.md")
    html = sanitize_html('<b>hi</b> <script>x</script> <i>there')
    check("html keeps allowed tags", "<b>hi</b>" in html and "<script>" not in html)
    check("html closes open tags", html.count("<i>") == html.count("</i>"))

    # ---------------- scheduler ---------------- #
    print("\nscheduler")
    from core.scheduler import cron_matches, normalize_interval, parse_cron, validate_cron
    import datetime as dt

    check("interval 30m", normalize_interval("30m") == 1800)
    check("interval 2h", normalize_interval("2h") == 7200)
    check("interval bad", normalize_interval("nope") is None)
    check("cron valid", validate_cron("*/15 7-9 * * 1-5"))
    check("cron invalid", not validate_cron("61 * * * *"))
    check("cron parse sunday", 0 in parse_cron("0 8 * * 7")[4])
    at = dt.datetime(2026, 8, 3, 7, 30)  # Monday
    check("cron matches", cron_matches("30 7 * * 1", at))
    check("cron no match", not cron_matches("30 8 * * 1", at))

    # ---------------- database ---------------- #
    print("\ndatabase & FTS5")
    from core.db import Database

    db = Database()
    await db.connect()
    check("fts5 available", db.fts_enabled)
    await db.add_message(42, "user", "hello")
    await db.add_message(42, "assistant", "hi")
    recent = await db.recent_messages(42, 10)
    check("history order", [r["role"] for r in recent] == ["user", "assistant"])
    mid = await db.remember("Prefers short answers", kind="preference")
    check("memory stored", (await db.search_memory("short"))[0]["id"] == mid)
    await db.add_task("Pay invoice", due="2026-12-31")
    check("task listed", (await db.list_tasks())[0]["title"] == "Pay invoice")
    await db.upsert_file(
        str(config.FILES_DIR / "invoice.md"), "invoice.md", "files", "text/markdown", 100, 1.0, "abc",
        "Electric bike invoice total 1,20,000 rupees. Warranty until 2028.",
    )
    hits = await db.search_files("warranty")
    check("fts finds content", hits and "invoice.md" in hits[0]["path"], str(hits[:1]))
    check("fts snippet present", bool(hits and "<<" in (hits[0].get("snip") or "")), str(hits[:1]))
    check("stats counts files", (await db.stats())["files_indexed"] == 1)
    await db.kv_set("k", {"v": 1})
    check("kv roundtrip", (await db.kv_get("k"))["v"] == 1)

    # ---------------- tool registry ---------------- #
    print("\ntool registry")
    from tools import build_registry

    registry, failures = build_registry()
    check("all tool modules load", not failures, str(failures))
    expected = {
        "system_status", "schedule_job", "list_jobs", "stage_plugin", "list_plugins",
        "search_files", "send_file", "read_file", "reindex_files",
        "remember", "recall", "update_profile",
        "web_search", "deep_research", "rss_digest",
        "email_check_unread", "email_send_draft", "task_add", "event_list", "agenda",
    }
    names = set(registry.names())
    check("expected tools registered", expected <= names, str(sorted(expected - names)))
    schemas = registry.schemas()
    check("schemas are function-shaped", all(s["type"] == "function" and "parameters" in s["function"] for s in schemas))
    check("schema names match", {s["function"]["name"] for s in schemas} == names)

    # ---------------- approvals ---------------- #
    print("\napprovals (simulated button tap)")
    from approvals import ApprovalManager
    from core.context import MemoryFacade, ToolContext
    from core.telegram_client import IncomingCallback
    from plugin_manager import PluginManager

    tg = FakeTG()
    llm = FakeLLM()
    ctx = ToolContext(
        chat_id=42, cfg=config.SETTINGS, db=db, tg=tg, llm=llm,
        logger=__import__("logging").getLogger("smoke"), http=FakeHTTP(), memory=MemoryFacade(db),
    )
    approvals = ApprovalManager(ctx)
    ctx.approvals = approvals
    plugins = PluginManager(config.SETTINGS, db, tg)
    ctx.plugins = plugins
    plugins.bind(ctx)

    async def approve_when_asked(title_hint: str) -> None:
        """Simulate the owner tapping Approve on the newest matching request."""
        for _ in range(600):
            for msg in reversed(tg.messages):  # newest first: ignore stale requests
                if title_hint not in msg.get("text", ""):
                    continue
                buttons = msg.get("buttons") or {}
                for row in buttons.get("inline_keyboard", []):
                    for button in row:
                        if button["callback_data"].endswith(":approve"):
                            await approvals.handle_callback(
                                IncomingCallback(
                                    chat_id=42, user_id=42, data=button["callback_data"],
                                    callback_id="cb", message_id=len(tg.messages),
                                )
                            )
                            return
            await asyncio.sleep(0.01)
        raise AssertionError(f"no approval button appeared for {title_hint!r}")

    tap = asyncio.create_task(approve_when_asked("Do the thing?"))
    decision = await asyncio.wait_for(
        approvals.request_and_wait(kind="test", title="Do the thing?", body="body", payload={}), timeout=20
    )
    await tap
    check("approve resolves", decision.approved is True)
    check("approval persisted", (await db.get_approval(decision.approval["id"]))["status"] == "approved")

    # unauthorized tap is refused
    row = await approvals.request(kind="test", title="Second?", body="b", payload={})
    await approvals.handle_callback(
        IncomingCallback(chat_id=42, user_id=999, data=f"ap:{row['id']}:approve", callback_id="cb2", message_id=1)
    )
    check("unauthorized tap refused", (await db.get_approval(row["id"]))["status"] == "pending")
    check("unauthorized alert sent", any(a["alert"] for a in tg.answers))

    # ---------------- telegram form encoding ---------------- #
    print("\ntelegram parameter encoding")
    from core.telegram_client import _form_value, inline_keyboard

    check("dict -> JSON (reply_markup)", _form_value({"inline_keyboard": []}) == '{"inline_keyboard": []}')
    check("list -> JSON (allowed_updates)", _form_value(["message"]) == '["message"]')
    check("bool -> true/false", _form_value(False) == "false" and _form_value(True) == "true")
    check("int -> str", _form_value(30) == "30")
    check("str passthrough", _form_value("x") == "x")
    check("keyboard shape", inline_keyboard([[("A", "b")]])["inline_keyboard"][0][0]["callback_data"] == "b")

    # ---------------- plugin lifecycle ---------------- #
    print("\nplugin stage → approve → hot-load → hook")
    from plugin_manager import scan_code

    bad = "import os\nasync def on_boot(ctx):\n    os.system('rm -rf /')\n"
    findings = scan_code(bad, "evil")
    check("scan blocks os.system", any(f.severity == "block" for f in findings))
    sneaky = "from os import system\nasync def on_boot(ctx):\n    system('id')\n"
    check("scan blocks bare system()", any(f.severity == "block" for f in scan_code(sneaky, "sneaky")))
    try:
        scan_code("async def broken(:\n", "broken")
        check("syntax error rejected", False)
    except Exception:
        check("syntax error rejected", True)
    for name in ("../evil.py", "Bad-Name.py", "boot.py.bak", "subprocess.py"):
        try:
            plugins.validate_filename(name)
            check(f"filename rejected: {name}", False)
        except Exception:
            check(f"filename rejected: {name}", True)

    plugin_code = '''"""Smoke test plugin."""
PLUGIN_META = {"name": "smoke_plugin", "version": "1.0", "description": "says hello on boot"}

async def on_boot(ctx):
    await ctx.send_telegram("smoke plugin booted")
    await ctx.kv_set("booted", True)

async def on_tick(ctx):
    if not await ctx.kv_get("booted"):
        await ctx.send_telegram("not booted yet")
'''
    stage_task = asyncio.create_task(plugins.stage(filename="smoke_plugin.py", code=plugin_code, summary="smoke", ctx=ctx))
    tap = asyncio.create_task(approve_when_asked("New plugin: smoke_plugin"))
    outcome = await asyncio.wait_for(stage_task, timeout=20)
    await tap
    check("stage approved", outcome["status"] == "approved", str(outcome))
    check("plugin active file", (config.PLUGINS_DIR / "smoke_plugin.py").exists())
    check("plugin hot-loaded", "smoke_plugin" in plugins.loaded)
    before = len(tg.messages)
    await plugins.run_hook("on_boot")
    check("hook sent message", any("smoke plugin booted" in m["text"] for m in tg.messages[before:]))
    check("hook used kv", await db.kv_get("plugin:smoke_plugin:booted") is True)

    # quarantine on error
    broken = 'PLUGIN_META = {"name": "broken_plugin"}\nasync def on_tick(ctx):\n    raise RuntimeError("boom")\n'
    path = config.PLUGINS_DIR / "broken_plugin.py"
    path.write_text(broken, encoding="utf-8")
    plugin = plugins._load_module(path)
    plugins.loaded["broken_plugin"] = plugin
    status = await plugins.run_hook_for("broken_plugin", "on_tick")
    check("broken plugin quarantined", "quarantined" in status, status)
    check("broken plugin removed from plugins/", not path.exists())
    check("broken file kept in backup", any(config.PLUGINS_BACKUP_DIR.glob("broken_plugin-*.broken.py")))
    check("plugin unloaded", "broken_plugin" not in plugins.loaded)

    # disable / enable / rollback
    msg = await plugins.disable("smoke_plugin")
    check("disable works", "Disabled" in msg and not (config.PLUGINS_DIR / "smoke_plugin.py").exists())
    msg = await plugins.enable("smoke_plugin")
    check("enable works", (config.PLUGINS_DIR / "smoke_plugin.py").exists(), msg)
    msg = await plugins.rollback("smoke_plugin")
    check("rollback works", "Rolled back" in msg, msg)

        # ---------------- view-code path (long code) ---------------- #
    print("\napproval 'view details' with long code")
    long_code = "\n".join(f"line_{i} = {i}" for i in range(1200))
    row = await approvals.request(
        kind="plugin", title="Install big.py?", body="preview", payload={"code": long_code}
    )
    before = len(tg.messages)
    await approvals.handle_callback(
        IncomingCallback(chat_id=42, user_id=42, data=f"ap:{row['id']}:view", callback_id="v", message_id=1)
    )
    view_msgs = [m["text"] for m in tg.messages[before:]]
    check("view sends multiple chunks", len(view_msgs) >= 2, str(len(view_msgs)))
    check("every <pre> is balanced", all(t.count("<pre>") == t.count("</pre>") for t in view_msgs))
    check("no message exceeds Telegram's 4096 cap", all(len(t) <= 4096 for t in view_msgs), str(max(map(len, view_msgs))))
    check("all code lines delivered", "line_1199" in view_msgs[-1])

    # ---------------- example plugin end-to-end ---------------- #
    print("\nexample boot_status plugin (shipped)")
    import shutil as _shutil

    example_src = PROJECT / "examples" / "plugins" / "boot_status.py"
    target = config.PLUGINS_DIR / "boot_status.py"
    _shutil.copy2(example_src, target)
    plugins.loaded["boot_status"] = plugins._load_module(target)
    before = len(tg.messages)
    status = await plugins.run_hook_for("boot_status", "on_boot")
    check("example plugin on_boot runs", status == "ok", status)
    check("example plugin messaged", any("I'm up" in m["text"] for m in tg.messages[before:]), tg.messages[-1]["text"][:80])
    status = await plugins.run_hook_for("boot_status", "on_tick")
    check("example plugin on_tick quiet when cool (SkipHook)", status.startswith(("ok", "skipped")), status)
    check("SkipHook does NOT quarantine the plugin", "boot_status" in plugins.loaded)

    # ---------------- memory / profile ---------------- #
    print("\nmemory & profile")
    from tools.memory_tool import ensure_profile

    profile = await ensure_profile(db)
    check("profile created", config.PROFILE_PATH.exists() and "About me" in profile)
    from tools.memory_tool import append_profile_line

    append_profile_line("Goals", "- Ship the Pi agent")
    check("profile append", "Ship the Pi agent" in config.PROFILE_PATH.read_text(encoding="utf-8"))

    # ---------------- orchestrator turn ---------------- #
    print("\norchestrator turn (fake LLM + fake Telegram)")
    from orchestrator import Orchestrator

    orchestrator = Orchestrator(
        cfg=config.SETTINGS, db=db, llm=llm, tg=tg, registry=registry,
        approvals=approvals, plugins=plugins, http=FakeHTTP(),
    )
    before = len(tg.messages)
    await orchestrator.handle_message(42, "what's the temperature?")
    after = [m["text"] for m in tg.messages[before:]]
    check("final answer delivered", any("all good" in t for t in after), str(after[-2:]))
    check("assistant reply stored", (await db.recent_messages(42, 4))[-1]["role"] == "assistant")
    check("llm called twice (tool + answer)", llm.calls == 2, str(llm.calls))

    # ---------------- worker ---------------- #
    print("\nworker job scheduling")
    from worker import Worker

    worker = Worker(cfg=config.SETTINGS, db=db, tg=tg, orchestrator=orchestrator, plugins=plugins)
    await worker.reload_jobs()
    check("jobs load", isinstance(await db.list_jobs(), list))
    await db.upsert_job("smoke_interval", "interval", "60", action="agent", payload={"prompt": "hi"})

    async def job_row(name: str) -> dict:
        return next(j for j in await db.list_jobs() if j["name"] == name)

    due, nxt = await worker._due(await job_row("smoke_interval"), dt.datetime.now())
    check("interval job schedules first run", due is False and nxt is not None, str((due, nxt)))

    past = (dt.datetime.now() - dt.timedelta(seconds=5)).isoformat(timespec="seconds")
    await db.set_job_run("smoke_interval", last_run=past, next_run=past)
    due, nxt = await worker._due(await job_row("smoke_interval"), dt.datetime.now())
    check("interval job fires when due", due is True, str((due, nxt)))

    # ---------------- plugin safety of example ---------------- #
    print("\nexample plugin passes the scanner")
    example = (PROJECT / "examples" / "plugins" / "boot_status.py").read_text(encoding="utf-8")
    findings = scan_code(example, "boot_status")
    check("boot_status has no blocks", not [f for f in findings if f.severity == "block"],
          str([f.message for f in findings if f.severity == "block"]))

    # ---------------- done ---------------- #
    await db.close()
    if not os.environ.get("PI_AGENT_SMOKE_KEEP"):
        import shutil

        shutil.rmtree(_TMP, ignore_errors=True)  # leave no test data behind
    else:
        print(f"\n(temp storage kept at {_TMP})")
    print("\n" + "=" * 60)
    print(f"PASSED {PASS} · FAILED {len(FAIL)}")
    for failure in FAIL:
        print(f"  ✗ {failure}")
    print("=" * 60)
    return 0 if not FAIL else 1


if __name__ == "__main__":
    # Hard ceiling: a hung approval must fail the test, not hang the terminal.
    try:
        raise SystemExit(asyncio.run(asyncio.wait_for(main(), timeout=120)))
    except (asyncio.TimeoutError, TimeoutError):
        print("\n✗ SMOKE TEST TIMED OUT")
        raise SystemExit(1)
