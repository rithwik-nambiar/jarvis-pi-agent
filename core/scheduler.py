"""
core/scheduler.py -- a ~120-line cron/interval scheduler.

No APScheduler, no cron daemon: on a Pi Zero the cheapest scheduler is arithmetic
in the same asyncio loop that already exists.

Supported cron syntax (5 fields, server-local time):
    *  *  *  *  *      minute hour day-of-month month day-of-week
    */15 * * * *       step values
    0 7-9 * * 1-5      ranges
    30 6,12,18 * * 0   lists      (day-of-week: 0 or 7 = Sunday)
"""

from __future__ import annotations

import datetime as dt
import logging
import re
from typing import Iterable

log = logging.getLogger("scheduler")

_FIELD_BOUNDS = [
    (0, 59),  # minute
    (0, 23),  # hour
    (1, 31),  # day of month
    (1, 12),  # month
    (0, 7),  # day of week (7 == Sunday)
]

_INTERVAL_RE = re.compile(r"^\s*(\d+)\s*([smhdw]?)\s*$", re.IGNORECASE)
_UNIT_SECONDS = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}


def normalize_interval(value: str | int) -> int | None:
    """'1800' | '30m' | '2h' | '1d' -> seconds (None if unparseable)."""
    if isinstance(value, int):
        return value if value > 0 else None
    match = _INTERVAL_RE.match(str(value or ""))
    if not match:
        return None
    amount = int(match.group(1))
    unit = match.group(2).lower()
    seconds = amount * _UNIT_SECONDS[unit]
    return seconds if seconds > 0 else None


def _parse_field(field: str, low: int, high: int) -> set[int] | None:
    field = field.strip()
    if not field:
        return None
    values: set[int] = set()
    for part in field.split(","):
        part = part.strip()
        if not part:
            return None
        step = 1
        if "/" in part:
            rng, _, step_s = part.partition("/")
            if not step_s.isdigit():
                return None
            step = int(step_s)
            if step <= 0:
                return None
            part = rng or "*"
        if part == "*":
            start, end = low, high
        elif "-" in part[1:]:
            a, _, b = part.partition("-")
            if not (a.isdigit() and b.isdigit()):
                return None
            start, end = int(a), int(b)
        elif part.isdigit():
            start = end = int(part)
        else:
            return None
        if start < low or end > high or start > end:
            return None
        values.update(range(start, end + 1, step))
    return values or None


def parse_cron(expr: str) -> list[set[int]] | None:
    """Return [minutes, hours, doms, months, dows] or None if invalid."""
    fields = (expr or "").split()
    if len(fields) != 5:
        return None
    parsed: list[set[int]] = []
    for index, (field, (low, high)) in enumerate(zip(fields, _FIELD_BOUNDS)):
        values = _parse_field(field, low, high)
        if values is None:
            return None
        if index == 4 and 7 in values:  # normalise Sunday: 7 -> 0
            values = (values - {7}) | {0}
        parsed.append(values)
    return parsed


def validate_cron(expr: str) -> bool:
    return parse_cron(expr) is not None


def cron_matches(expr: str, when: dt.datetime) -> bool:
    parsed = parse_cron(expr)
    if not parsed:
        return False
    minutes, hours, doms, months, dows = parsed
    cron_dow = when.isoweekday() % 7  # Mon=1..Sun=0
    return (
        when.minute in minutes
        and when.hour in hours
        and when.day in doms
        and when.month in months
        and cron_dow in dows
    )


def next_cron_time(expr: str, after: dt.datetime | None = None, horizon_days: int = 370) -> dt.datetime | None:
    """Next matching local time strictly after `after` (minute granularity)."""
    parsed = parse_cron(expr)
    if not parsed:
        return None
    when = (after or dt.datetime.now()).replace(second=0, microsecond=0) + dt.timedelta(minutes=1)
    limit = when + dt.timedelta(days=horizon_days)
    minutes, hours, doms, months, dows = parsed
    while when < limit:
        if when.month not in months:
            # jump to the first day of next month
            first_next = (when.replace(day=1) + dt.timedelta(days=32)).replace(day=1, hour=0, minute=0)
            when = first_next
            continue
        if when.day not in doms:
            when = (when + dt.timedelta(days=1)).replace(hour=0, minute=0)
            continue
        if (when.isoweekday() % 7) not in dows:
            when = (when + dt.timedelta(days=1)).replace(hour=0, minute=0)
            continue
        if when.hour not in hours:
            when = (when + dt.timedelta(hours=1)).replace(minute=0)
            continue
        if when.minute not in minutes:
            when = when + dt.timedelta(minutes=1)
            continue
        return when
    return None


def next_run_time(kind: str, schedule: str, after: dt.datetime | None = None) -> dt.datetime | None:
    """Unified next-run calculation for both job kinds."""
    after = after or dt.datetime.now()
    if kind == "interval":
        seconds = normalize_interval(schedule)
        if not seconds:
            return None
        return after + dt.timedelta(seconds=seconds)
    if kind == "cron":
        return next_cron_time(schedule, after)
    return None


def describe(kind: str, schedule: str) -> str:
    """Human-readable schedule description for Telegram."""
    if kind == "interval":
        seconds = normalize_interval(schedule) or 0
        if seconds % 86400 == 0:
            return f"every {seconds // 86400} day(s)"
        if seconds % 3600 == 0:
            return f"every {seconds // 3600} hour(s)"
        if seconds % 60 == 0:
            return f"every {seconds // 60} minute(s)"
        return f"every {seconds}s"
    return f"cron `{schedule}`"


def iter_next_times(expr: str, count: int = 5, after: dt.datetime | None = None) -> list[dt.datetime]:
    """Preview the next N firings (handy when the user schedules something)."""
    out: list[dt.datetime] = []
    cursor = after or dt.datetime.now()
    for _ in range(count):
        nxt = next_cron_time(expr, cursor)
        if nxt is None:
            break
        out.append(nxt)
        cursor = nxt
    return out