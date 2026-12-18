"""
tools/calendar_tool.py -- local SQLite tasks/events plus optional Google Calendar.

Design notes
------------
* Everything lives in the local database first.  Google Calendar is a mirror:
  `google_event_create` writes the event to Google and, on success, also stores
  a local row carrying the `gcal_id`.
* Read-only / additive local tools (`task_add`, `task_list`, `task_done`,
  `event_add`, `event_list`, `agenda`) run without an approval tap.  Anything
  that destroys data (`task_delete`, `event_delete`) or pushes to the outside
  world (`google_event_create`) self-gates with `ctx.approvals.request_and_wait`
  and only proceeds when the user taps Approve.
* Timestamps are stored as timezone-aware ISO strings in `cfg.timezone`
  (`2026-12-17T15:00:00+05:30`), which keeps lexicographic SQL sorting correct.
* No google-api-python-client: see tools/google_auth.py for the 30-line REST
  client used here.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Any
from urllib.parse import quote

import config
from core.context import ToolContext
from core.utils import esc, truncate
from tools.google_auth import GoogleError, google_configured, google_error_text, google_request
from tools.registry import P, ToolRegistry, ToolResult, schema

GCAL_API = "https://www.googleapis.com/calendar/v3/calendars"
DEFAULT_DURATION_MIN = 60
MAX_TEXT = 3500

_WEEKDAYS = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thurs": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}
_DAY_WORDS = {
    "noon": (12, 0),
    "midnight": (0, 0),
    "morning": (9, 0),
    "afternoon": (14, 0),
    "evening": (19, 0),
    "night": (21, 0),
}


# --------------------------------------------------------------------------- #
# Time helpers (shared with email_tool via a lazy import of parse_when)
# --------------------------------------------------------------------------- #


def zone(cfg: config.Settings) -> dt.tzinfo:
    """The configured timezone, falling back to the host's local zone."""
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(cfg.timezone or "UTC")
    except Exception:  # noqa: BLE001 - missing tzdata on a slim image
        return dt.datetime.now().astimezone().tzinfo or dt.timezone.utc


def iso(value: dt.datetime) -> str:
    """Timezone-aware ISO string, seconds precision (SQL- and Google-friendly)."""
    if value.tzinfo is None:
        raise ValueError("refusing to store a naive datetime")
    return value.isoformat(timespec="seconds")


def _parse_time(text: str) -> tuple[int, int] | None:
    """'15:00' / '3pm' / 'at 9' / 'evening' -> (hour, minute)."""
    cleaned = text.strip().strip(",.").replace(" at ", " ")
    cleaned = re.sub(r"^(at|@)\s+", "", cleaned).strip()
    if not cleaned:
        return None
    for word, hhmm in _DAY_WORDS.items():
        if cleaned.startswith(word):
            return hhmm
    m = re.match(r"^(\d{1,2})[:.](\d{2})\s*(am|pm)?", cleaned)
    if m:
        hour, minute = int(m.group(1)), int(m.group(2))
        meridiem = m.group(3)
    else:
        m = re.match(r"^(\d{1,2})\s*(am|pm)", cleaned)
        if not m:
            return None
        hour, minute, meridiem = int(m.group(1)), 0, m.group(2)
    if meridiem == "pm" and hour < 12:
        hour += 12
    if meridiem == "am" and hour == 12:
        hour = 0
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return hour, minute


def parse_when(when: str | None, tz: dt.tzinfo, *, default_hour: int | None = 9) -> dt.datetime | None:
    """
    Lenient natural-language date parser for the handful of forms a user types:

        ISO                    2026-12-25 / 2026-12-25 18:00 / 2026-12-25T18:00:00
        relative               in 30 minutes / in 2 hours / in 3 days / in 1 week
        day words              today / tonight / tomorrow [15:00] [at 3pm]
        weekdays               friday 9am / next tue 14:00
        bare time              15:00 (today, or tomorrow when already past)

    Returns a timezone-aware datetime, or None when nothing sensible matched.
    """
    raw = (when or "").strip()
    if not raw:
        return None
    now = dt.datetime.now(tz)

    # ---- relative: "in 2 hours" ---------------------------------------- #
    m = re.match(r"^in\s+(\d+)\s*(min|mins|minute|minutes|hour|hours|hr|hrs|day|days|week|weeks)$", raw.lower())
    if m:
        amount = int(m.group(1))
        unit = m.group(2)
        if unit.startswith("min"):
            return now + dt.timedelta(minutes=amount)
        if unit.startswith(("hour", "hr")):
            return now + dt.timedelta(hours=amount)
        if unit.startswith("day"):
            return now + dt.timedelta(days=amount)
        return now + dt.timedelta(weeks=amount)

    # ---- ISO / numeric formats ----------------------------------------- #
    for candidate in (raw, raw.replace("Z", "+00:00")):
        try:
            parsed = dt.datetime.fromisoformat(candidate)
        except ValueError:
            continue
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=tz)
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw) and default_hour is not None:
            parsed = parsed.replace(hour=default_hour)
        return parsed

    lowered = raw.lower()
    rest = lowered

    # ---- day words ----------------------------------------------------- #
    day: dt.date | None = None
    explicit_time = False
    for word, offset in (("today", 0), ("tonight", 0), ("tomorrow", 1), ("yesterday", -1)):
        if rest == word or rest.startswith(f"{word} "):
            day = (now + dt.timedelta(days=offset)).date()
            rest = rest[len(word):].strip(" ,")
            explicit_time = offset == 0 and word == "tonight"
            break

    # ---- weekday names -------------------------------------------------- #
    if day is None:
        m = re.match(r"^(next\s+)?([a-z]+)\b", rest)
        index = None
        if m:
            word = m.group(2)
            index = _WEEKDAYS.get(word, _WEEKDAYS.get(word[:-1]) if word.endswith("s") else None)
        if m and index is not None:
            ahead = (index - now.weekday()) % 7
            if ahead == 0 and not m.group(1):
                ahead = 7  # "friday" said on a Friday means the next one
            if m.group(1) and ahead <= 7:
                ahead += 7
            day = (now + dt.timedelta(days=ahead)).date()
            rest = rest[m.end():].strip(" ,")

    # ---- time of day ---------------------------------------------------- #
    hhmm = _parse_time(rest)
    if hhmm is None and not rest:
        hhmm = _parse_time(lowered)

    if day is None and hhmm is None:
        return None
    if day is None:
        day = now.date()
        assert hhmm is not None
        candidate = dt.datetime.combine(day, dt.time(hhmm[0], hhmm[1]), tzinfo=tz)
        if candidate <= now:  # "15:00" typed at 16:00 -> tomorrow
            candidate += dt.timedelta(days=1)
        return candidate

    if hhmm is not None:
        hour, minute = hhmm
    elif explicit_time:
        hour, minute = 20, 0  # "tonight"
    elif default_hour is not None:
        hour, minute = default_hour, 0
    else:
        hour, minute = 0, 0
    return dt.datetime.combine(day, dt.time(hour, minute), tzinfo=tz)


def _friendly(value: dt.datetime, tz: dt.tzinfo, now: dt.datetime | None = None) -> str:
    """'Fri 20 Dec 15:00' plus a relative hint when it is close by."""
    local = value.astimezone(tz)
    now = now or dt.datetime.now(tz)
    stamp = local.strftime("%a %d %b %H:%M")
    delta_days = (local.date() - now.date()).days
    if delta_days == 0:
        return f"today {local.strftime('%H:%M')}"
    if delta_days == 1:
        return f"tomorrow {local.strftime('%H:%M')}"
    if delta_days == -1:
        return f"yesterday {local.strftime('%H:%M')}"
    if -1 < delta_days < 7:
        return stamp
    return local.strftime("%a %d %b %Y %H:%M")


def _friendly_iso(value: str | None, tz: dt.tzinfo) -> str:
    """Render a stored ISO string; falls back to the raw text when unparseable."""
    if not value:
        return ""
    try:
        parsed = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return str(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=tz)
    return _friendly(parsed, tz)


def _day_bounds(tz: dt.tzinfo, offset_days: int = 0) -> tuple[dt.datetime, dt.datetime]:
    start = dt.datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0) + dt.timedelta(days=offset_days)
    return start, start + dt.timedelta(days=1)


def _rfc3339(value: dt.datetime, tz: dt.tzinfo) -> str:
    return value.astimezone(tz).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Google Calendar (read + create)
# --------------------------------------------------------------------------- #


def google_ready(cfg: config.Settings) -> bool:
    return google_configured(cfg)


async def gcal_list(ctx: ToolContext, start: dt.datetime, end: dt.datetime, limit: int = 25) -> list[dict[str, Any]]:
    """Upcoming events from the configured Google calendar (raises GoogleError)."""
    cfg = ctx.cfg
    tz = zone(cfg)
    calendar_id = cfg.google_calendar_id or "primary"
    url = f"{GCAL_API}/{quote(calendar_id, safe='')}/events"
    status, body = await google_request(
        ctx,
        "GET",
        url,
        params={
            "timeMin": _rfc3339(start, tz),
            "timeMax": _rfc3339(end, tz),
            "singleEvents": "true",
            "orderBy": "startTime",
            "maxResults": max(1, min(limit, 50)),
        },
        timeout=30.0,
    )
    if status >= 400:
        raise GoogleError(google_error_text(status, body))
    items = body.get("items") if isinstance(body, dict) else None
    return [item for item in (items or []) if isinstance(item, dict)]


async def gcal_create(
    ctx: ToolContext,
    *,
    title: str,
    start: dt.datetime,
    end: dt.datetime,
    location: str = "",
    notes: str = "",
) -> dict[str, Any]:
    """Create an event in Google Calendar; returns the created resource."""
    cfg = ctx.cfg
    tz = zone(cfg)
    calendar_id = cfg.google_calendar_id or "primary"
    url = f"{GCAL_API}/{quote(calendar_id, safe='')}/events"
    payload: dict[str, Any] = {
        "summary": title,
        "start": {"dateTime": _rfc3339(start, tz), "timeZone": cfg.timezone},
        "end": {"dateTime": _rfc3339(end, tz), "timeZone": cfg.timezone},
    }
    if location:
        payload["location"] = location
    if notes:
        payload["description"] = notes
    status, body = await google_request(ctx, "POST", url, json_body=payload, timeout=30.0)
    if status >= 400:
        raise GoogleError(google_error_text(status, body))
    return body if isinstance(body, dict) else {}


def _gcal_when(event: dict[str, Any], tz: dt.tzinfo) -> tuple[dt.datetime | None, str]:
    """Start datetime + display string for a Google event resource."""
    start = event.get("start") or {}
    raw = start.get("dateTime") or start.get("date") or ""
    if not raw:
        return None, "(no time)"
    try:
        parsed = dt.datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None, str(raw)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=tz)
    if start.get("date") and not start.get("dateTime"):
        return parsed, parsed.strftime("%a %d %b (all day)")
    return parsed, _friendly(parsed, tz)


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #


def _due_label(due: str | None, tz: dt.tzinfo, now: dt.datetime) -> str:
    if not due:
        return ""
    try:
        parsed = dt.datetime.fromisoformat(str(due).replace("Z", "+00:00"))
    except ValueError:
        return str(due)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=tz)
    local = parsed.astimezone(tz)
    if local < now:
        days = (now.date() - local.date()).days
        return f"overdue {days}d" if days else "overdue"
    return _friendly(local, tz, now)


def _task_lines(tasks: list[dict[str, Any]], tz: dt.tzinfo, *, show_notes: bool = False) -> list[str]:
    now = dt.datetime.now(tz)
    lines: list[str] = []
    for task in tasks:
        if task.get("status") == "done":
            lines.append(f"✅ <s>{esc(task.get('title'))}</s> <i>#{task['id']}</i>")
            continue
        priority = str(task.get("priority") or "normal").lower()
        mark = {"high": "🔴", "low": "🔹"}.get(priority, "•")
        flags = [priority] if priority != "normal" else []
        label = _due_label(task.get("due"), tz, now)
        if label:
            flags.append(label)
        line = f"{mark} <b>#{task['id']}</b> {esc(task.get('title'))}"
        if flags:
            line += f" <i>({' · '.join(esc(f) for f in flags)})</i>"
        lines.append(line)
        if show_notes and task.get("notes"):
            lines.append(f"   <i>{esc(truncate(str(task['notes']), 160))}</i>")
    return lines


def _event_lines(events: list[dict[str, Any]], tz: dt.tzinfo) -> list[str]:
    lines: list[str] = []
    for event in events:
        line = f"📌 <b>{esc(event.get('title'))}</b> — {esc(_friendly_iso(event.get('start_ts'), tz))} <i>#{event.get('id')}</i>"
        if event.get("location"):
            line += f"\n   📍 {esc(event['location'])}"
        lines.append(line)
    return lines


def _format_tasks(tasks: list[dict[str, Any]], tz: dt.tzinfo, header: str, *, show_notes: bool = False) -> str:
    lines = [f"<b>{esc(header)}</b> ({len(tasks)})", *_task_lines(tasks, tz, show_notes=show_notes)]
    return truncate("\n".join(lines), MAX_TEXT)


def _format_events(events: list[dict[str, Any]], tz: dt.tzinfo, header: str) -> str:
    lines = [f"<b>{esc(header)}</b> ({len(events)})", *_event_lines(events, tz)]
    return truncate("\n".join(lines), MAX_TEXT)


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #


def register(registry: ToolRegistry) -> None:
    # ---------------------------- tasks ---------------------------------- #
    @registry.tool(
        "task_add",
        "Add a task to the local todo list. `due` accepts ISO ('2026-12-20 15:00'), a date "
        "('2026-12-20') or natural language ('tomorrow 15:00', 'friday 9am', 'in 3 days').",
        schema(
            {
                "title": P("string", "What needs doing"),
                "notes": P("string", "Optional extra detail"),
                "due": P("string", "Optional due date/time"),
                "priority": P("string", "low | normal | high", enum=["low", "normal", "high"]),
            },
            required=["title"],
        ),
        tags=("calendar", "tasks"),
    )
    async def task_add(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        title = str(args.get("title") or "").strip()
        if not title:
            return ToolResult(ok=False, text="title is required")
        tz = zone(ctx.cfg)
        due_raw = str(args.get("due") or "").strip()
        due_iso: str | None = None
        if due_raw:
            parsed = parse_when(due_raw, tz)
            if parsed is None:
                return ToolResult(
                    ok=False,
                    text=f"Could not understand the due date {due_raw!r}. Try '2026-12-20 15:00', 'tomorrow 15:00' or 'in 3 days'.",
                )
            due_iso = iso(parsed)
        priority = str(args.get("priority") or "normal").lower()
        if priority not in {"low", "normal", "high"}:
            priority = "normal"
        task_id = await ctx.db.add_task(
            title, notes=str(args.get("notes") or ""), due=due_iso, priority=priority, source="user"
        )
        when = f" · due {esc(_friendly_iso(due_iso, tz))}" if due_iso else ""
        return ToolResult(
            text=f"✅ Task <b>#{task_id}</b> added: {esc(title)}{when}" + (f" ({priority})" if priority != "normal" else ""),
            data={"task_id": task_id, "due": due_iso},
        )

    @registry.tool(
        "task_list",
        "List tasks from the local todo list with their due dates and priorities. "
        "status='open' (default), 'done' or 'all'.",
        schema(
            {
                "status": P("string", "open | done | all", enum=["open", "done", "all"]),
                "limit": P("integer", "Max tasks to show (default 25)"),
            }
        ),
        tags=("calendar", "tasks"),
    )
    async def task_list(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        status = str(args.get("status") or "open").lower()
        if status not in {"open", "done", "all"}:
            status = "open"
        limit = max(1, min(int(args.get("limit") or 25), 60))
        tasks = await ctx.db.list_tasks(status=status, limit=limit)
        if not tasks:
            return ToolResult(text=f"No {status} tasks. 🎉", data={"tasks": []})
        header = {"open": "Open tasks", "done": "Completed tasks", "all": "All tasks"}[status]
        return ToolResult(
            text=_format_tasks(tasks, zone(ctx.cfg), header),
            data={"tasks": tasks},
        )

    @registry.tool(
        "task_done",
        "Mark a task as completed by its id (ids are shown by task_list).",
        schema({"id": P("integer", "Task id")}, required=["id"]),
        tags=("calendar", "tasks"),
    )
    async def task_done(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        task_id = int(args.get("id") or 0)
        if task_id <= 0:
            return ToolResult(ok=False, text="id must be a positive integer")
        ok = await ctx.db.complete_task(task_id)
        if not ok:
            return ToolResult(ok=False, text=f"No open task with id #{task_id}.")
        return ToolResult(text=f"✅ Task #{task_id} marked done.", data={"task_id": task_id})

    @registry.tool(
        "task_delete",
        "Permanently delete a task by id. Requires an Approve tap before anything is deleted.",
        schema({"id": P("integer", "Task id")}, required=["id"]),
        tags=("calendar", "tasks", "dangerous"),
    )
    async def task_delete(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        task_id = int(args.get("id") or 0)
        if task_id <= 0:
            return ToolResult(ok=False, text="id must be a positive integer")
        if ctx.approvals is None:
            return ToolResult(ok=False, text="Approvals are unavailable, so nothing was deleted.")
        decision = await ctx.approvals.request_and_wait(
            kind="calendar",
            title=f"Delete task #{task_id}?",
            body=f"Task <b>#{task_id}</b> will be removed from the todo list permanently.",
            payload={"action": "task_delete", "id": task_id},
        )
        if not decision.approved:
            return ToolResult(text=f"Nothing deleted ({decision.reason}).")
        deleted = await ctx.db.delete_task(task_id)
        if not deleted:
            await ctx.approvals.finish(decision.approval, f"No task with id #{task_id}.", ok=False)
            return ToolResult(ok=False, text=f"No task with id #{task_id}.")
        await ctx.approvals.finish(decision.approval, f"Task #{task_id} deleted.")
        return ToolResult(text=f"🗑 Task #{task_id} deleted.")

    # ---------------------------- events --------------------------------- #
    @registry.tool(
        "event_add",
        "Add a local calendar event. `start` takes ISO ('2026-12-20T15:00') or natural language "
        "('tomorrow 15:00', 'friday 9am'); duration_minutes defaults to 60.",
        schema(
            {
                "title": P("string", "Event title"),
                "start": P("string", "When it starts"),
                "duration_minutes": P("integer", "Length in minutes (default 60)"),
                "location": P("string", "Optional location"),
                "notes": P("string", "Optional notes"),
            },
            required=["title", "start"],
        ),
        tags=("calendar", "events"),
    )
    async def event_add(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        title = str(args.get("title") or "").strip()
        if not title:
            return ToolResult(ok=False, text="title is required")
        tz = zone(ctx.cfg)
        raw_start = str(args.get("start") or "").strip()
        start = parse_when(raw_start, tz)
        if start is None:
            return ToolResult(
                ok=False,
                text=f"Could not understand the start time {raw_start!r}. Try '2026-12-20 15:00' or 'tomorrow 15:00'.",
            )
        minutes = int(args.get("duration_minutes") or DEFAULT_DURATION_MIN)
        minutes = max(5, min(minutes, 24 * 60))
        event_id = await ctx.db.add_event(
            title,
            iso(start),
            iso(start + dt.timedelta(minutes=minutes)),
            location=str(args.get("location") or ""),
            notes=str(args.get("notes") or ""),
        )
        return ToolResult(
            text=f"📅 Event <b>#{event_id}</b> added: {esc(title)} — {esc(_friendly(start, tz))} ({minutes} min)",
            data={"event_id": event_id, "start_ts": iso(start)},
        )

    @registry.tool(
        "event_list",
        "List local calendar events. range='today' (default), 'week' or 'upcoming' (next 30 days); "
        "or pass explicit start/end ISO timestamps.",
        schema(
            {
                "range": P("string", "today | week | upcoming", enum=["today", "week", "upcoming"]),
                "start": P("string", "Optional range start (ISO)"),
                "end": P("string", "Optional range end (ISO)"),
                "limit": P("integer", "Max events (default 50)"),
            }
        ),
        tags=("calendar", "events"),
    )
    async def event_list(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        tz = zone(ctx.cfg)
        limit = max(1, min(int(args.get("limit") or 50), 100))
        start_s, end_s, label = _resolve_range(args, tz, ctx.cfg)
        if start_s is None or end_s is None:
            return ToolResult(ok=False, text="Could not understand that range; use today/week/upcoming or ISO start/end.")
        events = await ctx.db.list_events(start_s, end_s, limit=limit)
        if not events:
            return ToolResult(text=f"No events in {esc(label)}. 📭", data={"events": []})
        return ToolResult(
            text=_format_events(events, tz, f"Events — {label}") + f"\n<i>{esc(start_s)} → {esc(end_s)}</i>",
            data={"events": events, "start": start_s, "end": end_s},
        )

    @registry.tool(
        "event_delete",
        "Delete a local calendar event by id. Requires an Approve tap before anything is deleted. "
        "(Deletes the local copy only; a Google Calendar event must be removed in Google.)",
        schema({"id": P("integer", "Event id")}, required=["id"]),
        tags=("calendar", "events", "dangerous"),
    )
    async def event_delete(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        event_id = int(args.get("id") or 0)
        if event_id <= 0:
            return ToolResult(ok=False, text="id must be a positive integer")
        if ctx.approvals is None:
            return ToolResult(ok=False, text="Approvals are unavailable, so nothing was deleted.")
        decision = await ctx.approvals.request_and_wait(
            kind="calendar",
            title=f"Delete event #{event_id}?",
            body=f"Event <b>#{event_id}</b> will be removed from the local calendar.",
            payload={"action": "event_delete", "id": event_id},
        )
        if not decision.approved:
            return ToolResult(text=f"Nothing deleted ({decision.reason}).")
        deleted = await ctx.db.delete_event(event_id)
        if not deleted:
            await ctx.approvals.finish(decision.approval, f"No event with id #{event_id}.", ok=False)
            return ToolResult(ok=False, text=f"No event with id #{event_id}.")
        await ctx.approvals.finish(decision.approval, f"Event #{event_id} deleted.")
        return ToolResult(text=f"🗑 Event #{event_id} deleted.")

    # ---------------------------- google ---------------------------------- #
    @registry.tool(
        "google_event_create",
        "Create an event in the Google Calendar (and store it locally). Requires an Approve tap. "
        "start/end accept ISO or natural language such as 'tomorrow 15:00'.",
        schema(
            {
                "title": P("string", "Event title"),
                "start": P("string", "Start (ISO or natural language)"),
                "end": P("string", "Optional end; defaults to start + duration_minutes"),
                "duration_minutes": P("integer", "Length in minutes when no end is given (default 60)"),
                "location": P("string", "Optional location"),
                "notes": P("string", "Optional description"),
            },
            required=["title", "start"],
        ),
        tags=("calendar", "events", "google"),
    )
    async def google_event_create(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        cfg = ctx.cfg
        if not google_ready(cfg):
            return ToolResult(
                ok=False,
                text="Google Calendar is not configured (set GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET and "
                "GOOGLE_REFRESH_TOKEN in .env). The local event_add tool still works.",
            )
        if ctx.approvals is None:
            return ToolResult(ok=False, text="Approvals are unavailable, so nothing was created.")
        title = str(args.get("title") or "").strip()
        if not title:
            return ToolResult(ok=False, text="title is required")
        tz = zone(cfg)
        start = parse_when(str(args.get("start") or ""), tz)
        if start is None:
            return ToolResult(ok=False, text=f"Could not understand the start time {args.get('start')!r}.")
        end = parse_when(str(args.get("end") or ""), tz) if args.get("end") else None
        if end is None:
            minutes = max(5, min(int(args.get("duration_minutes") or DEFAULT_DURATION_MIN), 24 * 60))
            end = start + dt.timedelta(minutes=minutes)
        if end <= start:
            end = start + dt.timedelta(minutes=DEFAULT_DURATION_MIN)

        decision = await ctx.approvals.request_and_wait(
            kind="calendar",
            title="Create this Google Calendar event?",
            body=(
                f"📅 <b>{esc(title)}</b>\n"
                f"🕒 {esc(_friendly(start, tz))} → {esc(_friendly(end, tz))}\n"
                f"📆 Calendar: <code>{esc(cfg.google_calendar_id or 'primary')}</code>"
                + (f"\n📍 {esc(args['location'])}" if args.get("location") else "")
            ),
            payload={
                "action": "google_event_create",
                "title": title,
                "start": iso(start),
                "end": iso(end),
                "location": str(args.get("location") or ""),
                "notes": str(args.get("notes") or ""),
            },
            approve_label="✅ Create",
        )
        if not decision.approved:
            return ToolResult(text=f"Event not created ({decision.reason}).")

        try:
            created = await gcal_create(
                ctx,
                title=title,
                start=start,
                end=end,
                location=str(args.get("location") or ""),
                notes=str(args.get("notes") or ""),
            )
        except GoogleError as exc:
            await ctx.approvals.finish(decision.approval, f"Google Calendar error: {exc}", ok=False)
            return ToolResult(ok=False, text=f"Google Calendar error: {exc}")

        gcal_id = str(created.get("id") or "") or None
        event_id = await ctx.db.add_event(
            title,
            iso(start),
            iso(end),
            location=str(args.get("location") or ""),
            notes=str(args.get("notes") or ""),
            gcal_id=gcal_id,
        )
        result = f"📅 Created '{title}' in Google Calendar — {_friendly(start, tz)} (local #{event_id})"
        await ctx.approvals.finish(decision.approval, result)
        return ToolResult(text=f"✅ {esc(result)}", data={"event_id": event_id, "gcal_id": gcal_id})

    # ---------------------------- agenda ---------------------------------- #
    @registry.tool(
        "agenda",
        "One-shot briefing: today's open tasks (including overdue), today's local events and, when "
        "Google Calendar is configured, the next 7 days of Google events. Use for 'what's on today?', "
        "'morning briefing' or 'what do I have to do?'.",
        schema({"days": P("integer", "How many days ahead for Google events (default 7, max 30)")}),
        tags=("calendar", "agenda"),
    )
    async def agenda(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        cfg = ctx.cfg
        tz = zone(cfg)
        now = dt.datetime.now(tz)
        today_start, today_end = _day_bounds(tz)

        tasks = await ctx.db.list_tasks(status="open", limit=60)
        due_today: list[dict[str, Any]] = []
        undated: list[dict[str, Any]] = []
        for task in tasks:
            due = task.get("due")
            if not due:
                undated.append(task)
                continue
            try:
                parsed = dt.datetime.fromisoformat(str(due).replace("Z", "+00:00"))
            except ValueError:
                continue
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=tz)
            if parsed.astimezone(tz) <= today_end:
                due_today.append(task)

        events = await ctx.db.list_events(iso(today_start), iso(today_end), limit=40)

        lines = [f"🗓 <b>Agenda — {esc(now.strftime('%A %d %B'))}</b>"]
        lines.append("")
        if due_today:
            lines.append(f"<b>Todo due/overdue ({len(due_today)})</b>")
            lines.extend(_task_lines(due_today, tz))
        else:
            lines.append("<b>Todo</b>\nNothing due today. ✅")
        if undated:
            lines.append(f"<i>+ {len(undated)} open task(s) without a due date</i>")
        lines.append("")
        if events:
            lines.append(f"<b>Today's events ({len(events)})</b>")
            lines.extend(_event_lines(events, tz))
        else:
            lines.append("<b>Today's events</b>\nNothing scheduled. 📭")

        days = max(1, min(int(args.get("days") or 7), 30))
        if google_ready(cfg):
            try:
                upcoming = await gcal_list(ctx, now, now + dt.timedelta(days=days), limit=15)
            except GoogleError as exc:
                lines.append("")
                lines.append(f"<i>Google Calendar unavailable: {esc(exc)}</i>")
                upcoming = []
            if upcoming:
                lines.append("")
                lines.append(f"<b>Google Calendar — next {days}d ({len(upcoming)})</b>")
                for item in upcoming:
                    _, when = _gcal_when(item, tz)
                    lines.append(f"📅 {esc(when)} — {esc(item.get('summary') or '(no title)')}")

        return ToolResult(
            text=truncate("\n".join(lines), MAX_TEXT),
            data={"tasks_due": due_today, "events": events},
            reveal_to_user=False,
        )


def _resolve_range(
    args: dict[str, Any], tz: dt.tzinfo, cfg: config.Settings
) -> tuple[str | None, str | None, str]:
    """(start_iso, end_iso, label) for event_list, from range= or start/end."""
    start_raw = str(args.get("start") or "").strip()
    end_raw = str(args.get("end") or "").strip()
    if start_raw or end_raw:
        start = parse_when(start_raw, tz, default_hour=0) if start_raw else _day_bounds(tz)[0]
        end = parse_when(end_raw, tz, default_hour=23) if end_raw else None
        if start is None or end is None:
            return None, None, ""
        if end <= start:
            end = start + dt.timedelta(days=1)
        return iso(start), iso(end), f"{_friendly(start, tz)} → {_friendly(end, tz)}"

    which = str(args.get("range") or "today").lower()
    if which == "week":
        start, end = _day_bounds(tz), _day_bounds(tz, 7)[0]
        return iso(start[0]), iso(end), "this week"
    if which in {"upcoming", "next", "month"}:
        now = dt.datetime.now(tz)
        return iso(now), iso(now + dt.timedelta(days=30)), "upcoming 30 days"
    start, end = _day_bounds(tz)
    return iso(start), iso(end), "today"
