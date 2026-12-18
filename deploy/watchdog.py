#!/usr/bin/env python3
"""
watchdog.py -- dependency-free crash protection and git auto-rollback for pi-agent.

Runs as a systemd oneshot (pi-agent-watchdog.service), fired by a timer 90 s
after boot and every 10 minutes afterwards.  It is deliberately stdlib-only so
it keeps working when the app's virtualenv, the network or the LLM provider are
broken: the watchdog has to be the last thing standing.

On every run it does one of:

  1. Service down      -> restart it (up to two attempts, 30 s each).  Log
                          CRITICAL if it is still down afterwards.
  2. Fast crash loop   -> the process keeps dying within 20 s of starting;
                          reset /opt/pi-agent to the last known-good commit
                          (recorded by rule 4) and restart.
  3. Hung event loop   -> systemd says "active" but the heartbeat file is older
                          than HEARTBEAT_MAX_AGE; restart the service.
  4. Healthy           -> record the current `git rev-parse HEAD` as the new
                          last-good commit, for use by rule 2.

Everything is appended to $PI_AGENT_HOME/logs/watchdog.log (plus stderr).

Manual use:
    sudo /usr/bin/python3 /opt/pi-agent/deploy/watchdog.py --status
    sudo /usr/bin/python3 /opt/pi-agent/deploy/watchdog.py --dry-run

The process always exits 0: a failing watchdog must not fail its own unit.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# --------------------------------------------------------------------------- #
# Configuration (all overridable through the environment / systemd unit)
# --------------------------------------------------------------------------- #


def _env_int(name: str, default: int) -> int:
    """Read a positive integer env var, falling back quietly on garbage."""
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return int(float(raw))
    except ValueError:
        return default


HOME = Path(os.environ.get("PI_AGENT_HOME") or "/mnt/pendrive").expanduser()
REPO_DIR = Path(os.environ.get("REPO_DIR") or "/opt/pi-agent").expanduser()
SERVICE = (os.environ.get("SERVICE") or "pi-agent").strip()
HEARTBEAT_MAX_AGE = _env_int("HEARTBEAT_MAX_AGE", 300)  # seconds
BOOT_GRACE = _env_int("BOOT_GRACE", 120)  # startup allowance after a (re)start

STATE_DIR = HOME / "state"
LOGS_DIR = HOME / "logs"
STATE_FILE = STATE_DIR / "watchdog_state.json"
LAST_GOOD_FILE = STATE_DIR / "last_good_commit"
HEARTBEAT_FILE = STATE_DIR / "heartbeat"
LOG_FILE = LOGS_DIR / "watchdog.log"

FAST_CRASH_SECONDS = 20  # "died within 20 s of starting"
FAST_CRASH_BURST = 2  # consecutive observations before rolling back
MAX_RESTART_ATTEMPTS = 2
RESTART_WAIT_SECONDS = 30
HEALTHY_MIN_UPTIME = 60  # only remember HEAD after the process proved itself
GIT_TIMEOUT = 60
SYSTEMCTL_TIMEOUT = 20  # the spec'd timeout for systemctl queries

# Only ever hand git a plain object name read back from our own state file.
COMMIT_RE = re.compile(r"^[0-9a-fA-F]{4,64}$")

STATE_DEFAULTS = {
    "consecutive_fast_crashes": 0,
    "last_start_mono": 0,
    "last_check_epoch": 0,
    "last_action": "none",
}

DRY_RUN = False


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #


def log(level: str, msg: str, *args: object) -> None:
    """Append one timestamped line to the watchdog log; mirror to stdio."""
    if args:
        try:
            msg = msg % args
        except (TypeError, ValueError):  # never let formatting kill the run
            msg = "%s %s" % (msg, args)
    line = "%s %-8s [watchdog] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), level, msg)
    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        # Unwritable pendrive: stderr/journald is still a useful fallback.
        pass
    stream = sys.stderr if level in ("ERROR", "CRITICAL") else sys.stdout
    print(line, file=stream, flush=True)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def _as_int(value: object, default: int = 0) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _fmt_seconds(value: float | None) -> str:
    return "unknown" if value is None else "%.0fs" % value


def run(cmd: list[str], timeout: float = SYSTEMCTL_TIMEOUT):
    """Run a command without a shell; return CompletedProcess or None on error."""
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        log("ERROR", "command failed: %s (%s)", " ".join(cmd), exc)
        return None


def now_monotonic_us() -> int:
    """CLOCK_MONOTONIC in microseconds, the same clock systemd reports."""
    return time.monotonic_ns() // 1000


def process_uptime(start_mono_us: int) -> float | None:
    """Seconds since systemd started the main process, or None if unknown."""
    if not start_mono_us:
        return None
    return max(0.0, (now_monotonic_us() - start_mono_us) / 1_000_000.0)


# --------------------------------------------------------------------------- #
# systemd / heartbeat probes
# --------------------------------------------------------------------------- #


def service_state() -> tuple[str, int]:
    """
    Return (ActiveState, ExecMainStartTimestampMonotonic).

    The monotonic start value is in microseconds since boot and is compared with
    time.monotonic() below, so no wall-clock/reboot arithmetic is needed.
    """
    proc = run(
        [
            "systemctl",
            "show",
            "-p",
            "ActiveState",
            "-p",
            "ExecMainStartTimestampMonotonic",
            "--",
            SERVICE,
        ]
    )
    if proc is not None and proc.returncode == 0:
        state = "unknown"
        start_mono = 0
        for line in proc.stdout.splitlines():
            key, _, value = line.partition("=")
            value = value.strip()
            if key == "ActiveState":
                state = value or "unknown"
            elif key == "ExecMainStartTimestampMonotonic":
                start_mono = _as_int(value)
        return state, start_mono

    # No systemd / older release: fall back to the coarse is-active probe.
    proc = run(["systemctl", "is-active", "--quiet", SERVICE])
    active = proc is not None and proc.returncode == 0
    return ("active" if active else "inactive"), 0


def wait_until_active(seconds: int = RESTART_WAIT_SECONDS) -> bool:
    """Poll the unit for up to `seconds`; returns True if it is active."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        state, _ = service_state()
        if state == "active":
            return True
        time.sleep(3)
    state, _ = service_state()
    return state == "active"


def heartbeat_age() -> float | None:
    """Seconds since the heartbeat file was last written, or None if absent."""
    try:
        return max(0.0, time.time() - HEARTBEAT_FILE.stat().st_mtime)
    except OSError:
        return None


# --------------------------------------------------------------------------- #
# Git helpers
# --------------------------------------------------------------------------- #


def git(*args: str, timeout: float = 30.0):
    return run(["git", "-C", str(REPO_DIR), *args], timeout=timeout)


def git_head() -> str | None:
    proc = git("rev-parse", "HEAD")
    if proc is not None and proc.returncode == 0:
        head = proc.stdout.strip()
        if COMMIT_RE.match(head):
            return head
    return None


def git_verify(commit: str) -> bool:
    """Only a plain object name may reach git; then confirm it resolves."""
    if not commit or not COMMIT_RE.match(commit):
        return False
    proc = git("rev-parse", "--verify", commit)
    return proc is not None and proc.returncode == 0


def read_last_good() -> str:
    try:
        return LAST_GOOD_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def write_last_good(sha: str) -> None:
    if not COMMIT_RE.match(sha):
        return
    if DRY_RUN:
        log("INFO", "[dry-run] would record last-good commit %s", sha[:12])
        return
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = LAST_GOOD_FILE.with_suffix(".tmp")
        tmp.write_text(sha + "\n", encoding="utf-8")
        tmp.replace(LAST_GOOD_FILE)  # atomic on the same filesystem
        log("INFO", "recorded last-good commit %s", sha[:12])
    except OSError as exc:
        log("ERROR", "cannot write %s: %s", LAST_GOOD_FILE, exc)


# --------------------------------------------------------------------------- #
# Persistent watchdog state
# --------------------------------------------------------------------------- #


def load_state() -> dict:
    state = dict(STATE_DEFAULTS)
    try:
        raw = STATE_FILE.read_text(encoding="utf-8")
    except OSError:
        return state
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        log("WARNING", "ignoring corrupt state file %s", STATE_FILE)
        return state
    if isinstance(data, dict):
        for key in STATE_DEFAULTS:
            if key in data:
                state[key] = data[key]
    return state


def save_state(state: dict) -> None:
    if DRY_RUN:
        return
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, sort_keys=True), encoding="utf-8")
        tmp.replace(STATE_FILE)
    except OSError as exc:
        log("ERROR", "cannot write %s: %s", STATE_FILE, exc)


# --------------------------------------------------------------------------- #
# Recovery actions
# --------------------------------------------------------------------------- #


def restart_and_confirm(reason: str) -> bool:
    """Restart the service and wait for it to become active."""
    if DRY_RUN:
        log("INFO", "[dry-run] would restart %s (%s)", SERVICE, reason)
        return False
    log("WARNING", "restarting %s (%s)", SERVICE, reason)
    proc = run(["systemctl", "restart", SERVICE], timeout=GIT_TIMEOUT)
    if proc is None or proc.returncode != 0:
        detail = "" if proc is None else (proc.stderr or proc.stdout).strip()
        log("ERROR", "systemctl restart %s failed: %s", SERVICE, detail or "no output")
        return False
    if wait_until_active(RESTART_WAIT_SECONDS):
        log("INFO", "%s is active again (%s)", SERVICE, reason)
        return True
    log("ERROR", "%s did not become active within %ss (%s)",
        SERVICE, RESTART_WAIT_SECONDS, reason)
    return False


def rollback(reason: str) -> bool:
    """
    Reset the checkout to the last-good commit, then restart.

    Safety: LAST_GOOD_FILE must exist and its contents must resolve through
    `git rev-parse --verify`.  On first boot (no file) we only restart.
    """
    target = read_last_good()
    if not target:
        log("WARNING", "%s, but %s does not exist yet (first boot); restarting only",
            reason, LAST_GOOD_FILE)
        restart_and_confirm(reason)
        return False
    if not git_verify(target):
        log("ERROR", "last-good commit %r does not resolve in %s; skipping rollback",
            target, REPO_DIR)
        restart_and_confirm(reason)
        return False
    if DRY_RUN:
        log("INFO", "[dry-run] would git reset --hard %s in %s, then restart %s",
            target[:12], REPO_DIR, SERVICE)
        return False

    log("CRITICAL", "%s: rolling %s back to %s", reason, REPO_DIR, target[:12])
    proc = git("reset", "--hard", target, timeout=GIT_TIMEOUT)
    if proc is None or proc.returncode != 0:
        detail = "" if proc is None else (proc.stderr or proc.stdout).strip()
        log("ERROR", "git reset --hard %s failed: %s", target[:12], detail or "no output")
    else:
        log("INFO", "%s is now at %s", REPO_DIR, target[:12])
    restart_and_confirm(reason)
    return True


def handle_down(state: str) -> None:
    """Rule 1: the unit is not active -- bring it back or shout."""
    log("ERROR", "%s is not active (state=%s)", SERVICE, state)

    if state == "failed" and not DRY_RUN:
        # Clear systemd's start-limit latch so restart is allowed to try again.
        run(["systemctl", "reset-failed", SERVICE])

    for attempt in range(1, MAX_RESTART_ATTEMPTS + 1):
        if DRY_RUN:
            log("INFO", "[dry-run] would restart %s (attempt %d/%d)",
                SERVICE, attempt, MAX_RESTART_ATTEMPTS)
            return
        # "restart" also starts an inactive unit, so it covers both cases.
        proc = run(["systemctl", "restart", SERVICE], timeout=GIT_TIMEOUT)
        if proc is None or proc.returncode != 0:
            detail = "" if proc is None else (proc.stderr or proc.stdout).strip()
            log("ERROR", "attempt %d/%d: systemctl restart failed: %s",
                attempt, MAX_RESTART_ATTEMPTS, detail or "no output")
        if wait_until_active(RESTART_WAIT_SECONDS):
            log("INFO", "%s came back after attempt %d/%d",
                SERVICE, attempt, MAX_RESTART_ATTEMPTS)
            return
        log("ERROR", "attempt %d/%d: %s still not active after %ss",
            attempt, MAX_RESTART_ATTEMPTS, SERVICE, RESTART_WAIT_SECONDS)

    log("CRITICAL", "%s is still down after %d attempts; manual intervention needed",
        SERVICE, MAX_RESTART_ATTEMPTS)


# --------------------------------------------------------------------------- #
# Healthy-service checks
# --------------------------------------------------------------------------- #


def check_active(start_mono: int, health_state: dict) -> str:
    """The unit is active: look for fast crashes and a hung event loop."""
    uptime = process_uptime(start_mono)
    age = heartbeat_age()
    fast_crashes = _as_int(health_state.get("consecutive_fast_crashes"))
    previous_start = _as_int(health_state.get("last_start_mono"))

    # Rule 2: a *new* process younger than the danger window means it restarted
    # very recently -- likely systemd's Restart=always hiding a boot loop.
    if uptime is not None and uptime < FAST_CRASH_SECONDS:
        if start_mono and start_mono != previous_start:
            fast_crashes += 1
            health_state["consecutive_fast_crashes"] = fast_crashes
            log("WARNING", "%s restarted %.0fs ago (fast crash #%d/%d)",
                SERVICE, uptime, fast_crashes, FAST_CRASH_BURST)
        if fast_crashes >= FAST_CRASH_BURST:
            log("CRITICAL", "%s died within %ss of starting %d times in a row; rolling back",
                SERVICE, FAST_CRASH_SECONDS, fast_crashes)
            rollback("fast crash loop")
            health_state["consecutive_fast_crashes"] = 0
            return "rollback"
        # Still inside the danger window: leave the heartbeat alone, it has not
        # had a chance to be written yet.
        return "none"

    # Survived the danger window, so the loop counter is no longer meaningful.
    health_state["consecutive_fast_crashes"] = 0

    # Rule 3: allow BOOT_GRACE seconds for a fresh process to write its first
    # heartbeat before treating a stale/missing file as a hang.
    if uptime is not None and uptime < BOOT_GRACE:
        log("INFO", "%s up %.0fs (< boot grace %ss); heartbeat not checked yet",
            SERVICE, uptime, BOOT_GRACE)
        return "none"

    if age is None:
        log("WARNING", "heartbeat file %s is missing while %s is active; assuming hung",
            HEARTBEAT_FILE, SERVICE)
        restart_and_confirm("missing heartbeat")
        return "hang"
    if age > HEARTBEAT_MAX_AGE:
        log("WARNING", "heartbeat stale by %.0fs (limit %ss) while %s is active; restarting hung service",
            age, HEARTBEAT_MAX_AGE, SERVICE)
        restart_and_confirm("stale heartbeat")
        return "hang"

    log("INFO", "healthy: uptime=%s heartbeat_age=%s",
        _fmt_seconds(uptime), _fmt_seconds(age))

    # Rule 4: a process that has survived HEALTHY_MIN_UPTIME and is still
    # heartbeating is running a good commit -- remember it for a future rollback.
    if uptime is not None and uptime > HEALTHY_MIN_UPTIME:
        head = git_head()
        if head and head != read_last_good():
            write_last_good(head)
    return "none"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def print_status() -> None:
    state, start_mono = service_state()
    uptime = process_uptime(start_mono)
    age = heartbeat_age()
    info = {
        "service": SERVICE,
        "active_state": state,
        "process_uptime_seconds": None if uptime is None else round(uptime, 1),
        "heartbeat_age_seconds": None if age is None else round(age, 1),
        "heartbeat_max_age_seconds": HEARTBEAT_MAX_AGE,
        "boot_grace_seconds": BOOT_GRACE,
        "repo_dir": str(REPO_DIR),
        "git_head": git_head(),
        "last_good_commit": read_last_good() or None,
        "last_good_file": str(LAST_GOOD_FILE),
        "state": load_state(),
    }
    print(json.dumps(info, indent=2, sort_keys=True))
    log("INFO", "status: active_state=%s uptime=%s heartbeat_age=%s",
        state, _fmt_seconds(uptime), _fmt_seconds(age))


def main(argv: list[str] | None = None) -> None:
    global DRY_RUN

    parser = argparse.ArgumentParser(
        description="pi-agent crash protection and git auto-rollback watchdog",
        epilog="Always exits 0; inspect the log or use --status for results.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="log what would happen without restarting, resetting or writing",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="print service, heartbeat and git status as JSON, then exit",
    )
    args = parser.parse_args(argv)
    DRY_RUN = bool(args.dry_run)

    if args.status:
        print_status()
        return

    health_state = load_state()
    state, start_mono = service_state()
    log(
        "INFO",
        "check: service=%s state=%s start_mono=%d fast_crashes=%d dry_run=%s",
        SERVICE,
        state,
        start_mono,
        _as_int(health_state.get("consecutive_fast_crashes")),
        DRY_RUN,
    )

    if state in ("activating", "reloading", "deactivating"):
        # systemd is already busy with the unit; never fight it.
        log("INFO", "%s is %s; leaving it alone", SERVICE, state)
        action = "none"
    elif state != "active":
        handle_down(state)
        action = "down"
    else:
        action = check_active(start_mono, health_state)

    if action in ("down", "hang", "rollback"):
        # We restarted the service ourselves: store the new start time so our
        # own restart is not mistaken for a fast crash on the next run.
        _, new_start = service_state()
        health_state["last_start_mono"] = new_start
    else:
        health_state["last_start_mono"] = start_mono

    if action == "rollback":
        health_state["consecutive_fast_crashes"] = 0
    health_state["last_check_epoch"] = int(time.time())
    health_state["last_action"] = action
    save_state(health_state)


if __name__ == "__main__":
    # Rule 5: a watchdog that fails must still exit cleanly, or the oneshot
    # unit goes failed and the timer keeps firing it anyway.
    try:
        main()
    except SystemExit:
        sys.exit(0)
    except BaseException as exc:  # noqa: BLE001 - deliberate catch-all
        try:
            log("CRITICAL", "unhandled error: %r", exc)
        except Exception:
            pass
        sys.exit(0)
    sys.exit(0)