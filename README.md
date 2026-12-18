# Pi Agent — a personal AI agent for a Raspberry Pi Zero 2 W

A single-process, 24/7 personal assistant you control entirely through **Telegram**,
running on a **Raspberry Pi Zero 2 W (512 MB RAM)** with all persistent state on a
**USB pen drive** so a microSD reflash never loses anything.

It talks to **NVIDIA NIM** (build.nvidia.com, OpenAI-compatible), searches the web,
reads your files, triages email, tracks tasks, and — most importantly — **writes new
Python plugins for itself** when you ask for a lasting behaviour, shows you the code,
and installs it only after you tap **Approve**. Those plugins survive every reboot.

```
Telegram  ──►  main.py (auth + long poll)
                  │
                  ├── orchestrator.py ── NVIDIA NIM  (fast / smart / coder models)
                  │        └── tools/*  ── files · research · email · tasks · system · MCP
                  │
                  ├── approvals.py  ── Approve / Reject / View-code buttons (SQLite-backed)
                  ├── plugin_manager.py ── stage → scan → approve → hot-load → quarantine
                  ├── worker.py ── cron/interval jobs + plugin on_tick
                  └── SQLite (WAL + FTS5) on /mnt/pendrive/memory/agent.db

Immutable core:  main.py · orchestrator.py · plugin_manager.py · approvals.py · worker.py · core/ · tools/
AI-writable:     /mnt/pendrive/plugins/*.py
```

**No Docker. No Chromium/Playwright. No Postgres/Redis. No vector DB. No local LLM.**
One async Python process, lightweight HTTP calls, SQLite FTS5 for local search,
target RSS well under ~140 MB (measured, see [Tuning](#tuning-memory)).

---

## Contents

1. [What you need](#1-what-you-need)
2. [Flash the SD card & first boot](#2-flash-the-sd-card--first-boot)
3. [Prepare the USB pen drive](#3-prepare-the-usb-pen-drive)
4. [Get your keys (NVIDIA + Telegram)](#4-get-your-keys)
5. [Install the agent](#5-install-the-agent)
6. [Optional services: search, email, Google, MCP](#6-optional-services)
7. [How it works](#7-how-it-works)
8. [Operating it](#8-operating-it)
9. [Tuning memory](#9-tuning-memory)
10. [Troubleshooting](#10-troubleshooting)
11. [Security model & known limits](#11-security-model)

---

## 1. What you need

| Item | Notes |
|---|---|
| Raspberry Pi Zero 2 W | 512 MB RAM, quad-core Cortex-A53 |
| microSD card | 8 GB+ (the OS only; your data lives on the pen drive) |
| USB flash drive | 8 GB+; a small, low-power one is best — the OTG port's current is limited |
| micro-USB **OTG adapter** | the Zero 2 W has no USB-A ports; the data port is the one labelled **USB**, not **PWR IN** |
| Power supply | 5 V / 2.5 A via **PWR IN**. Adding a pen drive makes a good supply matter. |
| Raspberry Pi OS **Lite 64-bit** | Bookworm or Trixie. No desktop. |
| NVIDIA API key | free tier at <https://build.nvidia.com> |
| Telegram account + bot token | from [@BotFather](https://t.me/BotFather) |

> If you use a power-hungry drive, put a **powered USB hub** between the Pi and the drive.
> Brown-outs show up as random disconnects in `dmesg`.

---

## 2. Flash the SD card & first boot

Use [Raspberry Pi Imager](https://www.raspberrypi.com/software/):

1. Choose **Raspberry Pi OS Lite (64-bit)**.
2. Click the gear / “Edit settings” and set:
   - hostname `pi-agent`
   - **enable SSH** with your public key
   - Wi-Fi SSID + password + country
   - username (default below assumes `pi`)
3. Flash, insert, boot. Wait ~2 minutes, then:

```bash
ssh pi@pi-agent.local        # or the IP from your router
sudo apt update && sudo apt full-upgrade -y
sudo reboot
```

Set the timezone (cron jobs use local time):

```bash
sudo timedatectl set-timezone Asia/Kolkata     # <-- your zone
```

---

## 3. Prepare the USB pen drive

⚠️ **This erases the drive.** Make sure you picked the right device (`lsblk`).

### 3.1 Find the device

Plug the drive into the **USB** (data) micro-USB port through the OTG adapter, then:

```bash
lsblk -o NAME,SIZE,TYPE,MOUNTPOINT,FSTYPE
```

You should see something like `sda` with `sda1`. If nothing appears:

```bash
dmesg | tail -20
```

If there is no new device, enable OTG host mode:

```bash
echo 'dtoverlay=dwc2,dr_mode=host' | sudo tee -a /boot/firmware/config.txt
sudo reboot
```

### 3.2 Format it ext4

```bash
# replace /dev/sda1 with YOUR partition (confirm with lsblk!)
sudo umount /dev/sda1 2>/dev/null || true
sudo wipefs -a /dev/sda1
sudo mkfs.ext4 -L pendrive -m 1 /dev/sda1
```

`-m 1` reserves only 1 % for root instead of 5 % — on a small drive that matters.
ext4 is used because it supports permissions, is journaled (survives yanks better
than FAT32), and lets SQLite WAL work correctly.

### 3.3 Find the UUID and mount it persistently

```bash
sudo blkid /dev/sda1
# /dev/sda1: UUID="1f3c9a2e-...." TYPE="ext4" LABEL="pendrive"
```

Create the mount point and add an **fstab** entry (use YOUR uuid):

```bash
sudo mkdir -p /mnt/pendrive
echo 'UUID=1f3c9a2e-XXXX-XXXX-XXXX-XXXXXXXXXXXX  /mnt/pendrive  ext4  defaults,noatime,nofail,x-systemd.device-timeout=10  0  2' \
  | sudo tee -a /etc/fstab
sudo systemctl daemon-reload
sudo mount -a
findmnt -M /mnt/pendrive       # must print the mount
df -h /mnt/pendrive
```

Why these options:

| Option | Why |
|---|---|
| `UUID=` | survives device renumbering (`sda` → `sdb`) |
| `noatime` | far fewer writes → flash lasts longer |
| `nofail` | the Pi still boots (and the bot starts) if the drive is missing; the agent then reports the problem |
| `x-systemd.device-timeout=10` | don't hang boot for 90 s on a dead drive |

> **Do not** mount with `sync`. It is dramatically slower with SQLite.
> Write a label on the drive: `sudo e2label /dev/sda1 pendrive`.

### 3.4 Give your user ownership

The service runs as `pi`, so the drive must be writable by `pi`:

```bash
sudo chown -R pi:pi /mnt/pendrive
sudo chmod 750 /mnt/pendrive
```

The installer creates the storage tree; if you want to do it now:

```bash
mkdir -p /mnt/pendrive/{files,inbox,reports,memory,jobs,plugins,plugins_staging,plugins_backup,logs,state}
```

---

## 4. Get your keys

### 4.1 NVIDIA API key

1. Sign in at <https://build.nvidia.com>.
2. Open any model (e.g. `meta/llama-3.3-70b-instruct`) → **Get API Key**.
3. Copy the `nvapi-…` key. The endpoint is OpenAI-compatible:
   `https://integrate.api.nvidia.com/v1/chat/completions`.

Pick the models you actually have access to and put their slugs in `.env`:

| Setting | Suggested | Used for |
|---|---|---|
| `MODEL_FAST` | `meta/llama-3.1-8b-instruct` | chat, triage, summaries |
| `MODEL_SMART` | `meta/llama-3.3-70b-instruct` | research, planning, long reasoning |
| `MODEL_CODER` | `qwen/qwen2.5-coder-32b-instruct` | plugin authoring, JSON jobs |

Any model slug from build.nvidia.com works, including `deepseek-ai/deepseek-r1`
(its reasoning content is handled) or the Nemotron models.

### 4.2 Telegram bot + your numeric id

1. In Telegram, message **@BotFather** → `/newbot` → choose a name and a username
   ending in `bot`. Copy the token (`123456789:AA…`).
2. Get **your** numeric user id: message **@userinfobot** (or @RawDataBot). It looks
   like `1234567890`. This is `ALLOWED_TELEGRAM_ID`.
3. Start a chat with your new bot and press **Start**, otherwise it cannot message you.

The bot ignores every update whose `from.id` is not `ALLOWED_TELEGRAM_ID`, including
approval button taps — verified twice (middleware + approval handler).

---

## 5. Install the agent

Code lives at `/opt/pi-agent`; data lives on the pen drive.

```bash
# --- from your computer: copy the project to the Pi ---
rsync -a --exclude venv --exclude .env --exclude __pycache__ \
      ./pi-agent/  pi@pi-agent.local:/tmp/pi-agent/

# --- on the Pi ---
sudo mkdir -p /opt/pi-agent
sudo rsync -a --exclude venv /tmp/pi-agent/ /opt/pi-agent/
sudo chown -R pi:pi /opt/pi-agent
```

Create the config:

```bash
cd /opt/pi-agent
cp .env.example .env
nano .env          # TELEGRAM_BOT_TOKEN, ALLOWED_TELEGRAM_ID, NVIDIA_API_KEY, TIMEZONE
chmod 600 .env
```

Validate *before* starting (no network needed):

```bash
cd /opt/pi-agent
python3 -m venv venv
venv/bin/pip install --no-cache-dir -r requirements.txt
venv/bin/python main.py --check
```

A good run prints the storage tree, `SQLite FTS5: OK`, capabilities and
`all required settings present ✔`.

Before you trust a fresh checkout, run the offline integration test — no network,
no keys, and it covers the approval flow, plugin staging/quarantine and a full
agent turn against a fake model:

```bash
python scripts/smoke_test.py        # expect: PASSED 80 · FAILED 0
```

See [TESTING.md](TESTING.md) for the on-Pi acceptance checklist.

Now install the systemd unit + first boot:

```bash
sudo bash /opt/pi-agent/deploy/setup_pi.sh          # or: sudo bash deploy/setup_pi.sh pi
```

The installer is idempotent: OS packages, storage tree, venv, units, `enable --now`.
Then:

```bash
sudo systemctl status pi-agent --no-pager
journalctl -u pi-agent -n 50 --no-pager
```

You should receive a boot message on Telegram within ~20 seconds: CPU temperature,
RAM, free pen-drive space, plugin count and index size. If not, check the journal.

### Run it by hand (debugging)

```bash
cd /opt/pi-agent
sudo systemctl stop pi-agent
venv/bin/python main.py          # Ctrl-C to stop
```

---

## 6. Optional services

### 6.1 Web search / deep research

Set **one** provider in `.env` and restart:

```ini
SEARCH_PROVIDER=brave
BRAVE_API_KEY=...        # https://api.search.brave.com — free tier
# or
SEARCH_PROVIDER=tavily
TAVILY_API_KEY=...       # https://tavily.com — free tier
# or
SEARCH_PROVIDER=searxng
SEARXNG_URL=https://searx.example.com   # must allow format=json
```

Without a provider, `web_search`/`deep_research` return a clear "not configured"
message instead of failing silently.

### 6.2 Email (IMAP/SMTP — easiest, works with Gmail)

Gmail requires an **App Password**: Google Account → Security → 2-Step Verification
→ App passwords. (Normal passwords do not work.)

```ini
EMAIL_BACKEND=imap
EMAIL_ADDRESS=you@gmail.com
EMAIL_DISPLAY_NAME=Your Name
IMAP_HOST=imap.gmail.com
IMAP_PORT=993
IMAP_SSL=true
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_STARTTLS=true
EMAIL_PASSWORD=abcd efgh ijkl mnop
```

Reads/summaries/drafts are automatic. **Sending always requires an Approve tap** —
there is no code path that sends mail without it.

### 6.3 Gmail REST or Google Calendar (optional, OAuth refresh token)

You need a Google Cloud project with the Gmail and/or Calendar API enabled and an
OAuth client of type "Desktop app". Then obtain a refresh token once, on any machine:

```bash
pip install --user google-auth-oauthlib
python - <<'PY'
from google_auth_oauthlib.flow import InstalledAppFlow
flow = InstalledAppFlow.from_client_secrets_file(
    "client_secret.json",
    ["https://www.googleapis.com/auth/gmail.modify",
     "https://www.googleapis.com/auth/calendar"])
creds = flow.run_local_server(port=0)
print("refresh_token:", creds.refresh_token)
PY
```

Put `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_REFRESH_TOKEN` in `.env`, and
optionally `EMAIL_BACKEND=gmail_api`. Tokens are refreshed with plain httpx; no
Google SDK is installed on the Pi.

### 6.4 MCP servers

Remote HTTP/SSE MCP servers only (they cost no local RAM):

```ini
MCP_SERVERS=[{"name":"github","url":"https://your-mcp-host/mcp","transport":"http","headers":{"Authorization":"Bearer ..."}}]
```

Their tools appear to the model as `mcp_<server>_<tool>`. A server that is down is
logged and skipped; the rest of the agent keeps working.

---

## 7. How it works

### 7.1 The turn loop (`orchestrator.py`)

```
your message
  → system prompt (profile.md + recent memory + plugins + tools)
  → NVIDIA NIM chat with tool schemas
  → tool calls? execute, append results, ask again   (max MAX_STEPS = 8)
  → final answer → Telegram (HTML-sanitised, auto-split at 3900 chars)
```

Model routing is heuristic: `plugin/code` → coder model, research-ish → smart model,
everything else → fast model. Every call has timeouts, retries with jitter, and a
fallback if a model rejects tool schemas.

### 7.2 Approvals (`approvals.py`)

Three kinds of things need a human tap:

| Action | Where gated |
|---|---|
| send an email | `email_send_draft` tool |
| install a plugin | `stage_plugin` → preview |
| delete plugin / job / file, destructive tools | `request_and_wait` inside the tool |
| shell diagnostic | `run_diagnostic_command` |

The pending decision is written to SQLite **before** the Telegram message is sent, so
if the Pi reboots mid-approval the buttons in the old message still work: the resume
handler for that kind (`plugin`, `email`, `plugin_action`, `job`) executes it.

### 7.3 Plugins (`plugin_manager.py`)

When you ask for a lasting behaviour, the agent must call `stage_plugin`. The pipeline:

1. filename must match `lowercase_snake_case.py` (no paths, no reserved names);
2. `ast.parse()` + AST safety scan — **hard blocks**: `subprocess`, `os.system`,
   `eval/exec/compile`, `ctypes`, `shutil.rmtree`, `sys.exit`, `signal`, `atexit`,
   imports of `multiprocessing`/`pty`/`paramiko`, `while True` with no `await`;
   **warnings**: network imports, write-mode `open()`, `time.sleep`, deletions;
3. saved to `plugins_staging/`, sent to you with Approve / Reject / View code;
4. on Approve: previous version copied to `plugins_backup/<name>-<ts>.py`, the new
   file moved into `plugins/` and **hot-loaded immediately**;
5. every hook runs under a timeout in `try/except`. A raise (or a hang) quarantines
   the plugin to `plugins_backup/<name>-<ts>.broken.py`, unloads it, and sends you
   the traceback. The bot never crashes because of a plugin.

Hooks: `on_boot(ctx)`, `on_tick(ctx)`, `on_message(ctx, text)`, `on_file_added(ctx, path)`,
`on_email(ctx, email)`, plus optional `on_install(ctx)` / `on_unload(ctx)`.

The context is a **dict**, not the app: `send_telegram`, `send_document`, `run_agent`,
`storage_path`, `memory`, `logger`, `config`, `find_files`, `save_report`, `kv_get`,
`kv_set`, `http`, `now`.

```python
PLUGIN_META = {"name": "boot_status", "version": "1.0", "description": "..."}

async def on_boot(ctx):
    temp = open("/sys/class/thermal/thermal_zone0/temp").read().strip()
    import shutil
    free = shutil.disk_usage("/mnt/pendrive").free / 1024**3
    await ctx.send_telegram(f"Up again · CPU {int(temp)/1000:.1f} °C · {free:.1f} GB free")
```

A ready example lives at `examples/plugins/boot_status.py`:

```bash
cp /opt/pi-agent/examples/plugins/boot_status.py /mnt/pendrive/plugins/
sudo systemctl restart pi-agent
```

Manage from Telegram: *“list my plugins”*, *“disable boot_status”*, *“roll back
boot_status”*, *“delete boot_status”* — each maps to a tool.

### 7.4 Scheduled jobs (`worker.py`)

Jobs live in `/mnt/pendrive/jobs/*.json` (or are created by the `schedule_job` tool).
They are plain JSON, edited by hand or by the agent:

```json
{
  "name": "morning_digest",
  "kind": "cron",
  "schedule": "30 7 * * *",
  "action": "digest",
  "enabled": true
}
```

| `kind` | `schedule` |
|---|---|
| `interval` | seconds (`3600`) or `30m` / `2h` / `1d` |
| `cron` | standard 5-field cron in the Pi's local time |

`action`: `agent` (runs `prompt`), `digest` (tasks + agenda + email briefing),
`hunt` (opportunity hunting against `profile.md`), `plugin` (calls a hook).
The agent can create these for you: *“every weekday at 8am, send me a digest”*.

### 7.5 Storage layout

```
/mnt/pendrive/
├── files/              your documents — searched, read, sent
├── inbox/              anything you upload to the bot
├── reports/            deep-research reports (Markdown) + opportunities/
├── memory/
│   ├── profile.md      who you are, goals, preferences (injected every turn)
│   └── agent.db        SQLite: history, memory, tasks, events, FTS5 index,
│                       approvals, jobs, plugin logs, drafts
├── jobs/               scheduled job definitions (JSON)
├── plugins/            active AI-written plugins
├── plugins_staging/    awaiting your approval
├── plugins_backup/     old versions, .disabled/.broken/.deleted copies
├── logs/               agent.log · worker.log · watchdog.log
└── state/              heartbeat, telegram offset, last_good_commit
```

---

## 8. Operating it

```bash
# live logs
journalctl -u pi-agent -f
tail -f /mnt/pendrive/logs/agent.log

# health snapshot (no network)
cd /opt/pi-agent && venv/bin/python main.py --check

# restart / stop
sudo systemctl restart pi-agent
sudo systemctl stop pi-agent

# watchdog: crash-loop protection + git auto-rollback
cat /mnt/pendrive/logs/watchdog.log
sudo /usr/bin/python3 /opt/pi-agent/deploy/watchdog.py --status
sudo systemctl disable --now pi-agent-watchdog.timer   # turn it off
```

**Updating the code** (core files only — plugins are managed by the agent):

```bash
cd /opt/pi-agent
git fetch && git status          # review first
sudo systemctl stop pi-agent
git pull --ff-only
venv/bin/pip install --no-cache-dir -r requirements.txt
venv/bin/python main.py --check
sudo systemctl start pi-agent
```

**Backups** — everything that matters is on the pen drive:

```bash
sudo systemctl stop pi-agent
sudo tar czf /mnt/pendrive/backup-$(date +%F).tgz -C /mnt/pendrive \
     memory plugins jobs files inbox reports
sudo systemctl start pi-agent
# then copy the tarball somewhere off-device
```

The watchdog records the last commit that produced a healthy heartbeat in
`state/last_good_commit`; if the service crashes twice within 20 s of starting it
runs `git reset --hard <that commit>` and restarts. Manual equivalent:

```bash
git -C /opt/pi-agent log --oneline -10
git -C /opt/pi-agent reset --hard <sha>
sudo systemctl restart pi-agent
```

---

## 9. Tuning memory

Memory budget this design targets on Raspberry Pi OS Lite 64-bit (check your own
device with `/status`, which prints the agent's real RSS):

| Component | Expected RSS |
|---|---|
| Python + asyncio + httpx + SQLite (idle) | ~55–80 MB |
| During a research turn (2 concurrent page fetches) | ~90–130 MB |
| Hard caps in the unit (`MemoryHigh=220M`, `MemoryMax=300M`) | headroom for spikes |

These are estimates from the dependency set, not bench numbers from a physical
Zero 2 W — measure before you trust them. `/status` is the ground truth.

Why it stays small: no Telegram framework, no LLM SDK, no web server, no browser,
no embeddings, lazy imports for PDF/DOCX parsing and `trafilatura`.

If you want a smaller footprint:

- `MODEL_*` choice does not affect local RAM (inference is remote).
- Lower `HISTORY_MESSAGES` (12 → 8) and `HISTORY_CHAR_BUDGET`.
- Set `PLUGIN_TICK_SECONDS=300` if you have no tick plugins.
- `trafilatura` is the heaviest import; removing it from requirements falls back to a
  regex HTML stripper (worse extraction, ~15 MB less).
- Add swap as a safety net, not a habit: `sudo dphys-swapfile setup` (100 MB is plenty).

Check actual usage any time with `/status` in Telegram (shows agent RSS, RAM, temp).

---

## 10. Troubleshooting

| Symptom | Check / fix |
|---|---|
| `FATAL: configuration incomplete` | `.env` missing token/id/NVIDIA key |
| Service restarts every 10 s | `journalctl -u pi-agent -n 100`; usually a bad `.env` or DB permission |
| No boot message | Is `ALLOWED_TELEGRAM_ID` your id? Did you press Start in the bot chat? |
| `409 Conflict` in logs | a second instance is polling — `sudo systemctl stop pi-agent`, kill stray `python main.py` |
| Drive not mounted | `findmnt -M /mnt/pendrive`; `sudo mount -a`; check `UUID` in fstab; `dmesg \| tail` |
| Drive letters change | you used `/dev/sdX` instead of `UUID=` in fstab |
| SQLite `disk I/O error` | drive yanked/unmounted; remount, the DB recovers from WAL |
| `database is locked` | another process has the DB; stop duplicates; don't mount `sync` |
| Research says "not configured" | `SEARCH_PROVIDER` + key not set, or service not restarted |
| Email fails on Gmail | you need an **App Password**, not your account password |
| Plugin won't install | the safety scan blocked it — the message names the construct; ask the agent to rewrite |
| Plugin disappeared | it raised/hung and was quarantined — `plugins_backup/*.broken.py`, see `/plugins` or “plugin logs” |
| Memory grows over days | `/status`; worker prunes automatically every 6 h and vacuums weekly |
| CPU temp > 80 °C | airflow, heatsink; `boot_status` warns you |
| `trafilatura` fails to install | remove it from requirements; extraction falls back automatically |

Logs: `/mnt/pendrive/logs/{agent,worker,watchdog}.log` and `journalctl -u pi-agent`.

---

## 11. Security model

What is protected:

- **Single user.** Every update is checked against `ALLOWED_TELEGRAM_ID`; button
  callbacks are checked again in the approval manager. Unauthorized taps get an
  "Not authorized" alert and nothing else.
- **Secrets** live only in `.env` (chmod 600), loaded by dotenv; the settings dump
  printed at boot is redacted.
- **Path sandbox.** Every file tool and plugin storage call goes through
  `safe_path()`, which rejects `..`, absolute paths outside the storage roots,
  null bytes and symlink escapes. Sending a file is capped at Telegram's 50 MB.
- **Plugins are untrusted.** They are AST-scanned, human-approved, hot-loaded, run
  with timeouts, and quarantined on failure. They receive a narrow context, not the
  database handle or bot token.
- **Sending/deleting is gated.** Email send, plugin install/delete, job/file delete
  and shell diagnostics require an explicit Approve tap.

What it is **not**:

- A sandbox. An approved plugin runs in-process with the agent's OS permissions.
  Read the code before you tap Approve — that is exactly why the preview exists.
  If you need true isolation, run plugins as a separate unprivileged service, which
  this design deliberately avoids (RAM).
- A multi-user assistant. It is built for one owner.
- Immune to prompt injection from fetched web pages or emails. Tool output is
  labelled as data in the prompt, and gated actions still require your tap, but
  treat surprising instructions in fetched content with suspicion.

**Rotating keys:** edit `.env` and `sudo systemctl restart pi-agent`. To revoke a
leaked Telegram token, `/revoke` it in @BotFather and replace it.