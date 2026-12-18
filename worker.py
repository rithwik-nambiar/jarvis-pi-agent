"""
worker.py -- the lightweight background scheduler (runs inside the same process).

Responsibilities
  1. Cron/interval jobs from $PI_AGENT_HOME/jobs/*.json (and the jobs DB table):
     proactive digests, opportunity hunting, arbitrary agent prompts, plugin hooks.
  2. Plugin `on_tick` hooks every PLUGIN_TICK_SECONDS.
  3. Housekeeping: DB pruning, WAL checkpoint/vacuum, stale approval cleanup.

It is NOT a separate process: one asyncio loop keeps RAM low on the Zero 2 W.
All work is wrapped so a broken job or plugin can never take the bot down.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timedelta
from typing import Any

import config
import prompts
from core.db import Database
from core.scheduler import cron_matches, next_run_time, normalize_interval
from core.telegram_client import TelegramClient
from core.utils import esc, human_delta, local_now, now_iso, truncate, write_text

TICK_MIN = 10  # seconds; the loop itself


class Worker:
    def __init__(
        self,
        *,
        cfg: config.Settings,
        db: Database,
        tg: TelegramClient,
        orchestrator: Any,
        plugins: Any,
        logger: logging.Logger | None = None,
    ) -> None:
        self.cfg = cfg
        self.db = db
        self.tg = tg
        self.orchestrator = orchestrator
        self.plugins = plugins
        self.log = logger or logging.getLogger("worker")
        self._task: asyncio.Task[None] | None = None
        self._reload_task: asyncio.Task[None] | None = None
        self._running_jobs: set[str] = set()
        self._last_plugin_tick = 0.0
        self._last_reload = 0.0
        self._last_maintenance = 0.0
        self._last_error_notice: dict[str, str] = {}

    # ------------------------------------------------------------------ #
    async def start(self) -> None:
        if self._task is not None:
            return
        await self.reload_jobs()
        self._task = asyncio.create_task(self._loop(), name="worker")
        self.log.info("worker started (%d jobs loaded)", len(await self.db.list_jobs()))

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._task = None
        self.log.info("worker stopped")

    # ------------------------------------------------------------------ #
    # Job loading
    # ------------------------------------------------------------------ #
    async def reload_jobs(self) -> dict[str, int]:
        """Sync jobs/*.json into the jobs table (files win; stale file-jobs removed)."""
        counts = {"files": 0, "errors": 0, "removed": 0}
        if not self.cfg.jobs_autoload:
            return counts
        config.JOBS_DIR.mkdir(parents=True, exist_ok=True)
        seen: set[str] = set()
        for path in sorted(config.JOBS_DIR.glob("*.json")):
            try:
                spec = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                self.log.warning("bad job file %s: %s", path.name, exc)
                counts["errors"] += 1
                continue
            name = str(spec.get("name") or path.stem).strip()
            if not name:
                continue
            seen.add(name)
            kind = str(spec.get("kind") or "interval")
            schedule = str(spec.get("schedule") or spec.get("interval") or "3600")
            if kind == "interval":
                seconds = normalize_interval(schedule)
                if not seconds:
                    self.log.warning("job %s has an invalid interval %r", name, schedule)
                    counts["errors"] += 1
                    continue
                schedule = str(seconds)
            action = str(spec.get("action") or "agent")
            payload = {
                "prompt": spec.get("prompt") or spec.get("message") or "",
                "plugin": spec.get("plugin") or "",
                "hook": spec.get("hook") or "on_tick",
                "kind": spec.get("hunt_kind") or spec.get("category") or "mixed",
            }
            await self.db.upsert_job(
                name=name,
                kind=kind,
                schedule=schedule,
                action=action,
                payload=payload,
                enabled=bool(spec.get("enabled", True)),
                source="file",
            )
            counts["files"] += 1

        # Remove file-sourced jobs whose definition file is gone.
        for job in await self.db.list_jobs():
            if job.get("source") == "file" and job["name"] not in seen:
                await self.db.delete_job(job["name"])
                counts["removed"] += 1

        self._last_reload = time.monotonic()
        return counts

    async def list_jobs(self) -> list[dict[str, Any]]:
        return await self.db.list_jobs()

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    async def _loop(self) -> None:
        while True:
            try:
                await self._tick()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - the scheduler itself must survive
                self.log.exception("worker tick failed")
            await asyncio.sleep(TICK_MIN)

    async def _tick(self) -> None:
        now = local_now()
        # Cheap periodic reload of job definitions (edited by hand on the pendrive).
        if time.monotonic() - self._last_reload > 120:
            await self.reload_jobs()

        if self.cfg.plugin_tick_seconds > 0 and time.monotonic() - self._last_plugin_tick >= self.cfg.plugin_tick_seconds:
            self._last_plugin_tick = time.monotonic()
            asyncio.create_task(self._plugin_ticks(), name="plugin-ticks")

        for job in await self.db.list_jobs(enabled_only=True):
            if job["name"] in self._running_jobs:
                continue
            try:
                due, next_run = await self._due(job, now)
            except Exception:  # noqa: BLE001
                self.log.exception("could not evaluate job %s", job["name"])
                continue
            if not due:
                continue
            self._running_jobs.add(job["name"])
            asyncio.create_task(self._run_job(job, next_run), name=f"job-{job['name']}")

        # Housekeeping roughly every 6 hours.
        if time.monotonic() - self._last_maintenance > 6 * 3600:
            self._last_maintenance = time.monotonic()
            asyncio.create_task(self._maintenance(), name="maintenance")

    # ------------------------------------------------------------------ #
    async def _due(self, job: dict[str, Any], now: datetime) -> tuple[bool, str | None]:
        """Decide whether a job fires now, rolling next_run forward if needed."""
        kind = job["kind"]
        schedule = job["schedule"]
        next_run_raw = job.get("next_run")
        last_run_raw = job.get("last_run")

        if not next_run_raw:
            nxt = next_run_time(kind, schedule, now)
            if nxt is None:
                return False, None
            await self.db.set_job_run(job["name"], last_run=last_run_raw or "", next_run=nxt.isoformat(timespec="seconds"))
            return False, nxt.isoformat(timespec="seconds")

        try:
            next_run = datetime.fromisoformat(next_run_raw)
        except ValueError:
            next_run = now

        if kind == "interval":
            # Anchored on the previous next_run so restarts don't drift.
            if now < next_run:
                return False, next_run_raw
            seconds = normalize_interval(schedule) or 3600
            following = now + timedelta(seconds=seconds)
        else:
            # Cron: fire once, on a matching minute, at/after the scheduled time.
            if not cron_matches(schedule, now) or now < next_run:
                # If we somehow missed the slot (Pi was off), roll forward instead
                # of firing stale work hours later.
                if now >= next_run + timedelta(minutes=2) and not cron_matches(schedule, now):
                    following = next_run_time("cron", schedule, now) or (now + timedelta(hours=1))
                    await self.db.set_job_run(
                        job["name"], last_run=last_run_raw or "", next_run=following.isoformat(timespec="seconds")
                    )
                return False, next_run_raw
            following = next_run_time("cron", schedule, now) or (now + timedelta(hours=1))

        return True, following.isoformat(timespec="seconds")

    async def _run_job(self, job: dict[str, Any], next_run: str | None) -> None:
        name = job["name"]
        started = time.monotonic()
        error: str | None = None
        try:
            result = await self._execute_job(job)
            if result:
                await self.tg.send_message(self.cfg.allowed_telegram_id, result)
            self.log.info("job %s finished in %.1fs", name, time.monotonic() - started)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
            self.log.exception("job %s failed", name)
            if self._last_error_notice.get(name) != error:
                self._last_error_notice[name] = error
                try:
                    await self.tg.send_message(
                        self.cfg.allowed_telegram_id,
                        f"⚠️ Scheduled job <code>{esc(name)}</code> failed:\n<code>{esc(truncate(error, 800))}</code>",
                    )
                except Exception:  # noqa: BLE001
                    pass
        finally:
            self._running_jobs.discard(name)
            try:
                await self.db.set_job_run(name, last_run=now_iso(), next_run=next_run, error=error)
            except Exception:  # noqa: BLE001
                self.log.warning("could not record run for job %s", name)

    async def _execute_job(self, job: dict[str, Any]) -> str:
        action = job["action"]
        payload = job.get("payload") or {}
        if action == "plugin":
            plugin = payload.get("plugin") or ""
            hook = payload.get("hook") or "on_tick"
            if self.plugins is None:
                return ""
            status = await self.plugins.run_hook_for(plugin, hook)
            return "" if status in {"ok", "skipped"} else f"⚠️ Plugin job <code>{esc(plugin)}</code>: {esc(status)}"

        if action == "digest":
            return await self.orchestrator.run_agent(prompts.DIGEST_PROMPT, system_extra=prompts.WORKER_SYSTEM)

        if action == "hunt":
            kind = payload.get("kind") or "mixed"
            return await self.orchestrator.run_agent(
                prompts.HUNT_PROMPT.format(kind=kind), system_extra=prompts.WORKER_SYSTEM
            )

        prompt = (payload.get("prompt") or "").strip()
        if not prompt:
            self.log.warning("job %s has no prompt", job["name"])
            return ""
        return await self.orchestrator.run_agent(prompt, system_extra=prompts.WORKER_SYSTEM)

    # ------------------------------------------------------------------ #
    async def _plugin_ticks(self) -> None:
        if self.plugins is None:
            return
        try:
            results = await self.plugins.run_hook("on_tick")
            bad = {k: v for k, v in results.items() if v not in {"ok", "skipped", "not loaded"}}
            if bad:
                self.log.warning("plugin on_tick issues: %s", bad)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            self.log.exception("plugin tick run failed")

    # ------------------------------------------------------------------ #
    async def _maintenance(self) -> None:
        try:
            removed = await self.db.prune()
            last_vacuum = await self.db.kv_get("last_vacuum", "")
            if not last_vacuum or (local_now() - datetime.fromisoformat(last_vacuum)).days >= 7:
                await self.db.vacuum()
                await self.db.kv_set("last_vacuum", local_now().isoformat(timespec="seconds"))
            self.log.info("maintenance: %s", removed)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            self.log.exception("maintenance failed")

    # ------------------------------------------------------------------ #
    def status(self) -> dict[str, Any]:
        return {
            "running_jobs": sorted(self._running_jobs),
            "last_reload_s_ago": round(time.monotonic() - self._last_reload) if self._last_reload else None,
            "plugin_tick_seconds": self.cfg.plugin_tick_seconds,
        }


# --------------------------------------------------------------------------- #
# Default job templates (copy into $PI_AGENT_HOME/jobs/ to enable)
# --------------------------------------------------------------------------- #
EXAMPLE_JOBS: dict[str, dict[str, Any]] = {
    "morning_digest.json": {
        "name": "morning_digest",
        "kind": "cron",
        "schedule": "30 7 * * *",
        "action": "digest",
        "enabled": False,
        "comment": "Daily briefing: tasks, agenda, unread email. Set enabled=true once you like it.",
    },
    "opportunity_hunt.json": {
        "name": "opportunity_hunt",
        "kind": "cron",
        "schedule": "0 18 * * 1,4",
        "action": "hunt",
        "hunt_kind": "mixed",
        "enabled": False,
        "comment": "Monday/Thursday evening scan for jobs, gigs and deadlines matching profile.md.",
    },
    "hourly_news.json": {
        "name": "hourly_news",
        "kind": "interval",
        "schedule": "10800",
        "action": "agent",
        "prompt": "Check my RSS feeds and news for anything urgent about my projects. Only message me if something matters; otherwise reply with an empty string.",
        "enabled": False,
        "comment": "Every 3 hours. Agent is told to stay silent when nothing matters.",
    },
}


def write_example_jobs(directory=None, overwrite: bool = False) -> list[str]:
    """Seed example job files (disabled) so the user can flip one on."""
    directory = directory or config.JOBS_DIR
    written: list[str] = []
    for filename, spec in EXAMPLE_JOBS.items():
        path = directory / filename
        if path.exists() and not overwrite:
            continue
        write_text(path, json.dumps(spec, indent=2) + "\n")
        written.append(filename)
    return written