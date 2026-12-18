"""
tools/system_tool.py -- health, resource telemetry, scheduled jobs, service control.

This module doubles as the reference implementation for every other tool file:
a module-level `register(registry)` function that attaches handlers with clean
JSON schemas, handlers that return ToolResult, and approval gating for anything
destructive.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import config
from core.context import ToolContext
from core.utils import disk_usage, ensure_parent, esc, human_bytes, human_delta, now_iso, read_text, safe_path, write_text
from tools.registry import P, ToolRegistry, ToolResult, schema

# --------------------------------------------------------------------------- #
# Telemetry helpers (all defensive: every read may fail on odd kernels)
# --------------------------------------------------------------------------- #


def read_cpu_temp() -> float | None:
    """SoC temperature in °C from the standard thermal zone."""
    for zone in ("/sys/class/thermal/thermal_zone0/temp", "/sys/class/hwmon/hwmon0/temp1_input"):
        try:
            raw = Path(zone).read_text().strip()
            value = float(raw)
            return value / 1000.0 if value > 1000 else value
        except (OSError, ValueError):
            continue
    return None


def read_meminfo() -> dict[str, int]:
    """Parse /proc/meminfo into bytes ({} on non-Linux)."""
    out: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            parts = rest.strip().split()
            if parts and parts[0].isdigit():
                out[key.strip()] = int(parts[0]) * 1024
    except OSError:
        return {}
    return out


def read_uptime() -> float | None:
    try:
        return float(Path("/proc/uptime").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def process_rss_bytes() -> int | None:
    """Current process RSS, preferring /proc (accurate) over ru_maxrss (peak)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except Exception:  # noqa: BLE001
        return None


def load_average() -> tuple[float, float, float] | None:
    try:
        return os.getloadavg()
    except (OSError, AttributeError):
        return None


async def collect_status(ctx: ToolContext) -> dict[str, Any]:
    """One dict with everything the status message needs."""
    mem = read_meminfo()
    pend = disk_usage(config.ROOT) if config.ROOT.exists() else {}
    sd = disk_usage(Path("/") if sys.platform != "win32" else config.ROOT)
    db_stats = await ctx.db.stats()
    temp = read_cpu_temp()
    uptime = read_uptime()
    load = load_average()
    rss = process_rss_bytes()
    plugins = []
    if ctx.plugins is not None:
        plugins = ctx.plugins.list_loaded()
    return {
        "temp_c": temp,
        "uptime_s": uptime,
        "load": load,
        "memory": mem,
        "rss": rss,
        "pendrive": pend,
        "sd": sd,
        "db": db_stats,
        "plugins": plugins,
        "llm": ctx.llm.stats() if ctx.llm else {},
        "pending_approvals": db_stats.get("approvals_pending", 0),
        "time": now_iso(),
    }


def format_status(s: dict[str, Any], cfg: config.Settings) -> str:
    mem = s.get("memory") or {}
    total = mem.get("MemTotal")
    avail = mem.get("MemAvailable")
    used_pct = ((total - avail) / total * 100) if total and avail else None
    swap_total = mem.get("SwapTotal") or 0
    swap_free = mem.get("SwapFree") or 0
    load = s.get("load")
    temp = s.get("temp_c")
    uptime = s.get("uptime_s")
    pend = s.get("pendrive") or {}
    sd = s.get("sd") or {}
    rss = s.get("rss")
    db = s.get("db") or {}
    plugins = s.get("plugins") or []

    lines = [
        "🖥 <b>J.A.R.V.I.S. status</b>",
        f"🌡 CPU temp: <b>{f'{temp:.1f} °C' if temp is not None else 'n/a'}</b>",
        f"⏱ Uptime: <b>{human_delta(uptime) if uptime else 'n/a'}</b>"
        + (f" · load {load[0]:.2f}/{load[1]:.2f}/{load[2]:.2f}" if load else ""),
        "",
        "🧠 <b>Memory</b>",
        (
            f"RAM: {human_bytes(total - avail)} used / {human_bytes(total)} total "
            f"({used_pct:.0f}%) · {human_bytes(avail)} free"
            if total and avail
            else "RAM: n/a"
        ),
        (f"Swap: {human_bytes(swap_total - swap_free)} / {human_bytes(swap_total)}" if swap_total else "Swap: off"),
        (f"Agent process RSS: <b>{human_bytes(rss)}</b>" if rss else ""),
        "",
        "💾 <b>Storage</b>",
        (
            f"Pen drive: {human_bytes(pend.get('used', 0))} used / {human_bytes(pend.get('total', 0))} "
            f"· <b>{human_bytes(pend.get('free', 0))} free</b>"
            if pend
            else "Pen drive: not mounted"
        ),
        f"microSD: {human_bytes(sd.get('free', 0))} free of {human_bytes(sd.get('total', 0))}" if sd else "",
        "",
        "🗂 <b>Agent</b>",
        f"Indexed files: {db.get('files_indexed', 0)} (FTS5: {'on' if db.get('fts5') else 'off'}) · "
        f"memory entries: {db.get('memory', 0)} · tasks: {db.get('tasks_open', 0)}",
        f"Plugins loaded: {len(plugins)}" + (f" ({', '.join(p['name'] for p in plugins[:6])})" if plugins else ""),
        f"Pending approvals: {s.get('pending_approvals', 0)}",
    ]
    llm = s.get("llm") or {}
    if llm:
        lines.append(
            f"LLM calls this boot: {llm.get('calls', 0)} · tokens in/out: "
            f"{llm.get('prompt_tokens', 0)}/{llm.get('completion_tokens', 0)}"
        )
    return "\n".join(line for line in lines if line is not None)


# --------------------------------------------------------------------------- #
# Tool registration
# --------------------------------------------------------------------------- #


def register(registry: ToolRegistry) -> None:
    # ---------------------------- status -------------------------------- #
    @registry.tool(
        "system_status",
        "Show Raspberry Pi health: CPU temperature, RAM/swap usage, agent process RSS, "
        "pen-drive and microSD free space, uptime/load, DB size, plugin and approval counts. "
        "Use for any question about the Pi's state, temperature, memory or disk space.",
        schema(),
        tags=("system",),
    )
    async def system_status(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        status = await collect_status(ctx)
        return ToolResult(text=format_status(status, ctx.cfg), data=status)

    # ---------------------------- jobs ---------------------------------- #
    @registry.tool(
        "schedule_job",
        "Create or update a recurring background job (cron or interval). "
        "action='agent' runs the given prompt through the agent and messages you the result; "
        "action='digest' sends a morning briefing; action='hunt' runs proactive opportunity hunting; "
        "action='plugin' calls a plugin hook. Jobs persist across reboots.",
        schema(
            {
                "name": P("string", "Unique snake_case job name, e.g. morning_digest"),
                "kind": P("string", "interval | cron", enum=["interval", "cron"]),
                "schedule": P(
                    "string",
                    "For interval: seconds or '30m'/'2h'. For cron: 5-field cron in server local time, e.g. '30 7 * * *'",
                ),
                "action": P("string", "agent | digest | hunt | plugin", enum=["agent", "digest", "hunt", "plugin"]),
                "prompt": P("string", "Prompt to run for action=agent (optional otherwise)"),
                "plugin": P("string", "Plugin name for action=plugin"),
                "hook": P("string", "Plugin hook for action=plugin, e.g. on_tick"),
                "enabled": P("boolean", "Whether the job is active (default true)"),
            },
            required=["name", "kind", "schedule", "action"],
        ),
        tags=("system", "jobs"),
    )
    async def schedule_job(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        name = str(args["name"]).strip().lower()
        if not name.replace("_", "").isalnum():
            return ToolResult(ok=False, text="Job name must be snake_case letters/digits/underscore.")
        spec = {
            "name": name,
            "kind": str(args.get("kind", "interval")),
            "schedule": str(args["schedule"]).strip(),
            "action": str(args.get("action", "agent")),
            "prompt": str(args.get("prompt") or ""),
            "plugin": str(args.get("plugin") or ""),
            "hook": str(args.get("hook") or "on_tick"),
            "enabled": bool(args.get("enabled", True)),
        }
        if spec["kind"] not in ("interval", "cron"):
            return ToolResult(ok=False, text="kind must be 'interval' or 'cron'")
        from core.scheduler import normalize_interval, validate_cron

        if spec["kind"] == "interval":
            seconds = normalize_interval(spec["schedule"])
            if not seconds or seconds < 30:
                return ToolResult(ok=False, text="interval must be >= 30 seconds (e.g. 1800, 30m, 2h)")
            spec["schedule"] = str(seconds)
        else:
            if not validate_cron(spec["schedule"]):
                return ToolResult(ok=False, text=f"invalid cron expression: {spec['schedule']!r}")
        target = safe_path(f"{name}.json", root=config.JOBS_DIR)
        ensure_parent(target)
        write_text(target, json.dumps(spec, indent=2))
        await ctx.db.upsert_job(
            name=name,
            kind=spec["kind"],
            schedule=spec["schedule"],
            action=spec["action"],
            payload={k: v for k, v in spec.items() if k not in ("name", "kind", "schedule", "action", "enabled")},
            enabled=spec["enabled"],
            source="file",
        )
        reload = ctx.extra.get("reload_jobs")
        if reload:
            try:
                await reload()
            except Exception:  # noqa: BLE001
                pass
        return ToolResult(text=f"Scheduled job '{name}' ({spec['kind']} {spec['schedule']}) written to {target}.")

    @registry.tool(
        "list_jobs",
        "List all scheduled background jobs with their schedule, enabled state and last run.",
        schema(),
        tags=("system", "jobs"),
    )
    async def list_jobs(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        jobs = await ctx.db.list_jobs()
        if not jobs:
            return ToolResult(text="No scheduled jobs yet.")
        lines = ["<b>Scheduled jobs</b>"]
        for j in jobs:
            state = "✅" if j["enabled"] else "⏸"
            lines.append(
                f"{state} <code>{esc(j['name'])}</code> — {esc(j['kind'])} {esc(j['schedule'])} · "
                f"action={esc(j['action'])} · last run: {esc(j.get('last_run') or 'never')}"
                + (f" · <i>error: {esc(j['last_error'])}</i>" if j.get("last_error") else "")
            )
        return ToolResult(text="\n".join(lines))

    @registry.tool(
        "manage_job",
        "Enable, disable or delete a scheduled job by name.",
        schema(
            {
                "name": P("string", "Job name"),
                "action": P("string", "enable | disable | delete", enum=["enable", "disable", "delete"]),
            },
            required=["name", "action"],
        ),
        tags=("system", "jobs"),
    )
    async def manage_job(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        name = str(args["name"]).strip().lower()
        action = str(args["action"])
        jobs = {j["name"]: j for j in await ctx.db.list_jobs()}
        if name not in jobs:
            return ToolResult(ok=False, text=f"No job named {name!r}.")
        if action == "delete":
            decision = None
            if ctx.approvals:
                decision = await ctx.approvals.request_and_wait(
                    kind="job",
                    title=f"Delete scheduled job '{name}'?",
                    body=f"The job <code>{esc(name)}</code> will stop running permanently.",
                    payload={"name": name},
                )
                if not decision.approved:
                    return ToolResult(text=f"Not deleted ({decision.reason}).")
            await ctx.db.delete_job(name)
            try:
                safe_path(f"{name}.json", root=config.JOBS_DIR).unlink(missing_ok=True)
            except OSError:
                pass
            return ToolResult(text=f"Deleted job {name}.")
        enabled = action == "enable"
        await ctx.db.set_job_enabled(name, enabled)
        return ToolResult(text=f"Job {name} {'enabled' if enabled else 'disabled'}.")
    # ---------------------------- service ------------------------------- #
    @registry.tool(
        "restart_agent",
        "Restart the agent systemd service (useful after changing .env). Gated by approval; "
        "the bot will go offline for a few seconds and then send a boot message.",
        schema(),
        tags=("system",),
    )
    async def restart_agent(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if ctx.approvals is None:
            return ToolResult(ok=False, text="Approvals unavailable.")
        decision = await ctx.approvals.request_and_wait(
            kind="service",
            title="Restart the agent service?",
            body="The bot will disconnect for ~10 seconds and re-send its boot message.",
            payload={"action": "restart"},
        )
        if not decision.approved:
            return ToolResult(text=f"Restart not performed ({decision.reason}).")
        return ToolResult(
            text="Restart approved. Run `sudo systemctl restart pi-agent` on the Pi "
            "(the service cannot restart itself reliably; the watchdog will also do it if it dies)."
        )

    # ---------------------------- shell --------------------------------- #
    SAFE_BINARIES = {"df", "free", "uptime", "vcgencmd", "ls", "cat", "ip", "iwconfig", "uname", "date"}

    @registry.tool(
        "run_diagnostic_command",
        "Run a single, read-only system diagnostic command on the Pi (df, free, uptime, vcgencmd, "
        "uname, date, ip, iwconfig). Requires approval. No shell metacharacters allowed.",
        schema(
            {
                "command": P("string", "e.g. 'df -h /mnt/pendrive' or 'vcgencmd measure_temp'"),
            },
            required=["command"],
        ),
        tags=("system", "dangerous"),
    )
    async def run_diagnostic_command(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        command = str(args.get("command") or "").strip()
        if not command:
            return ToolResult(ok=False, text="command is required")
        if any(ch in command for ch in ";&|`$><\n"):
            return ToolResult(ok=False, text="Shell metacharacters are not allowed.")
        argv = command.split()
        if argv[0] not in SAFE_BINARIES:
            return ToolResult(ok=False, text=f"Only these binaries are allowed: {', '.join(sorted(SAFE_BINARIES))}")
        if ctx.approvals is None:
            return ToolResult(ok=False, text="Approvals unavailable.")
        decision = await ctx.approvals.request_and_wait(
            kind="shell",
            title="Run diagnostic command?",
            body=f"<code>{esc(command)}</code>",
            payload={"command": command},
        )
        if not decision.approved:
            return ToolResult(text=f"Command not run ({decision.reason}).")
        try:
            proc = await asyncio_create_subprocess(argv)
            out = (proc.stdout or "") + (proc.stderr or "")
            return ToolResult(text=f"<pre>{esc(out[:3000])}</pre>", data={"exit": proc.returncode})
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, text=f"command failed: {exc}")

    # ---------------------------- files sanity -------------------------- #
    @registry.tool(
        "disk_cleanup",
        "Show the biggest files/folders in the agent storage and stale logs that could be cleaned up. "
        "Read-only report, no deletion.",
        schema({"limit": P("integer", "How many entries (default 10)")}),
        tags=("system",),
    )
    async def disk_cleanup(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        limit = int(args.get("limit") or 10)
        entries: list[tuple[int, str]] = []
        for root in (config.FILES_DIR, config.INBOX_DIR, config.REPORTS_DIR, config.LOGS_DIR):
            if not root.exists():
                continue
            for path in root.rglob("*"):
                try:
                    if path.is_file():
                        entries.append((path.stat().st_size, str(path)))
                except OSError:
                    continue
        entries.sort(reverse=True)
        lines = ["<b>Largest files in storage</b>"]
        for size, path in entries[:limit]:
            lines.append(f"{human_bytes(size)} — <code>{esc(path)}</code>")
        lines.append("")
        for root in (config.FILES_DIR, config.INBOX_DIR, config.REPORTS_DIR, config.LOGS_DIR):
            if root.exists():
                total = 0
                for path in root.rglob("*"):
                    try:
                        if path.is_file():
                            total += path.stat().st_size
                    except OSError:
                        continue
                lines.append(f"{esc(root.name)}: {human_bytes(total)} on disk")
        return ToolResult(text="\n".join(lines))


async def asyncio_create_subprocess(argv: list[str]) -> subprocess.CompletedProcess:
    import asyncio

    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=20)
    except asyncio.TimeoutError:
        proc.kill()
        raise TimeoutError("command timed out after 20s")
    return subprocess.CompletedProcess(
        argv, proc.returncode or 0, stdout.decode("utf-8", "replace"), stderr.decode("utf-8", "replace")
    )