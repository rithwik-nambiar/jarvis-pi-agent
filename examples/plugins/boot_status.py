"""
Boot status: reports CPU temperature, RAM and free pen-drive space on every boot,
and warns when the Pi runs hot.

This is the reference plugin -- copy it to /mnt/pendrive/plugins/ to enable it:

    cp examples/plugins/boot_status.py /mnt/pendrive/plugins/

It is also exactly the kind of file the agent writes for a request like
"from next time you're powered on, message me that you're up with the CPU
temperature and free pen-drive space".
"""

from __future__ import annotations

import shutil

from core.plugin_api import SkipHook

PLUGIN_META = {
    "name": "boot_status",
    "version": "1.0",
    "description": "Reports CPU temperature, RAM and free pen-drive space after every boot; "
    "alerts once if the SoC goes above 78 °C.",
}

TEMP_ZONE = "/sys/class/thermal/thermal_zone0/temp"
HOT_C = 78.0
COOLDOWN_SECONDS = 3600


def _cpu_temp() -> float | None:
    try:
        with open(TEMP_ZONE, encoding="ascii") as fh:  # read-only, inside /sys
            raw = int(fh.read().strip())
        return raw / 1000.0
    except (OSError, ValueError):
        return None


def _mem() -> tuple[float, float] | None:
    """(used_gb, total_gb) from /proc/meminfo."""
    try:
        values: dict[str, int] = {}
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                parts = rest.split()
                if parts and parts[0].isdigit():
                    values[key] = int(parts[0])
        total = values.get("MemTotal", 0)
        available = values.get("MemAvailable", 0)
        if not total:
            return None
        return ((total - available) / 1024 / 1024, total / 1024 / 1024)
    except OSError:
        return None


def _free_gb(path: str = "/mnt/pendrive") -> float | None:
    try:
        return shutil.disk_usage(path).free / 1024**3
    except OSError:
        return None


async def on_boot(ctx):
    """Say hello with the numbers the user cares about."""
    temp = _cpu_temp()
    mem = _mem()
    free = _free_gb()

    parts = ["🟢 I'm up again."]
    if temp is not None:
        parts.append(f"CPU {temp:.1f} °C")
    if mem:
        parts.append(f"RAM {mem[0]:.0f}/{mem[1]:.0f} MB")
    if free is not None:
        parts.append(f"{free:.1f} GB free on the pen drive")
    else:
        parts.append("⚠️ pen drive not mounted!")

    await ctx.send_telegram(" · ".join(parts))


async def on_tick(ctx):
    """One thermal guard, with an hour of cooldown so it never nags."""
    temp = _cpu_temp()
    if temp is None or temp < HOT_C:
        raise SkipHook("temperature normal")

    import time

    last = float(await ctx.kv_get("last_hot_alert", 0) or 0)
    now = time.time()
    if now - last < COOLDOWN_SECONDS:
        raise SkipHook("cooldown")

    await ctx.kv_set("last_hot_alert", now)
    await ctx.send_telegram(
        f"🔥 <b>The Pi is running hot: {temp:.1f} °C</b>\n"
        f"Check airflow, and consider `sudo systemctl stop pi-agent` until it cools."
    )
