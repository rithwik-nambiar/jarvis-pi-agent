# pi-agent deployment

Deployment layer for the Telegram AI agent on a Raspberry Pi Zero 2 W
(512 MB RAM, Raspberry Pi OS Lite 64-bit). Code lives at `/opt/pi-agent`;
all persistent state lives on the USB pen drive at `/mnt/pendrive`.

## What each file does

| File | Purpose |
|---|---|
| `pi-agent.service` | Main unit: venv python, `.env`, `PI_AGENT_HOME`, 300 MB memory cap, journald logging, auto-restart. |
| `pi-agent-watchdog.service` | One-shot unit that runs `watchdog.py`. |
| `pi-agent-watchdog.timer` | Fires the watchdog 90 s after boot, then every 10 minutes. |
| `watchdog.py` | Stdlib-only health check: restart if down, restart if the heartbeat is stale, roll back git after repeated fast crashes, record the last-good commit. |
| `setup_pi.sh` | Idempotent installer: packages, storage tree, `.env`, venv, units. |
| `README.md` | This file. |

## Install (two commands)

With the repo already at `/opt/pi-agent` and the pendrive mounted:

```bash
sudo bash /opt/pi-agent/deploy/setup_pi.sh
sudo nano /opt/pi-agent/.env    # then fill TELEGRAM_BOT_TOKEN, ALLOWED_TELEGRAM_ID, NVIDIA_API_KEY and restart
```

`setup_pi.sh` accepts an optional service user (`sudo PI_USER=agent bash ...`),
refuses to run if `/mnt/pendrive` is not a mount, and is safe to re-run.

## Reading the watchdog log

```bash
tail -f /mnt/pendrive/logs/watchdog.log
journalctl -u pi-agent-watchdog -n 50 --no-pager
sudo /usr/bin/python3 /opt/pi-agent/deploy/watchdog.py --status   # JSON snapshot
```

`--dry-run` logs what the watchdog would do without restarting or resetting.

## Manual rollback

```bash
git -C /opt/pi-agent log --oneline -n 10
git -C /opt/pi-agent reset --hard <sha>
sudo systemctl restart pi-agent
```

The last commit the watchdog considered healthy is in
`/mnt/pendrive/state/last_good_commit`.

## Disabling the watchdog

```bash
sudo systemctl disable --now pi-agent-watchdog.timer
```

The agent keeps running and `pi-agent.service` still restarts on crash;
only automatic heartbeat restarts and git rollback stop. Re-enable with
`sudo systemctl enable --now pi-agent-watchdog.timer`.