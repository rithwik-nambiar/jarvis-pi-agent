# Test checklist

Two layers:

- **A. Offline smoke test** — runs on any laptop, no network, no keys. 80 assertions
  over config, SQLite/FTS5, the cron parser, the path sandbox, Telegram parameter
  encoding, every tool module (52 tools, no name collisions), the approval flow
  (simulated button tap + long "view code" delivery), plugin
  stage→approve→hot-load→quarantine (+ `SkipHook`), the shipped example plugin,
  memory/profile, a full orchestrator turn against a fake LLM, and worker scheduling.
- **B. On the Pi, through Telegram** — the five scenarios that matter, plus
  resilience checks.

Run A after every change. Run B the first time you deploy, and any time you touch
`main.py`, `plugin_manager.py`, `approvals.py` or `orchestrator.py`.

---

## A. Offline smoke test

```bash
cd pi-agent
python scripts/smoke_test.py          # from the project root
```

Expected tail:

```
PASSED 80 · FAILED 0
```

It uses a throwaway `PI_AGENT_HOME` in the system temp dir and never talks to
Telegram, NVIDIA or the internet. If something fails, the line names the component
and the assertion — fix that before deploying.

Also useful:

```bash
python main.py --check          # storage tree, SQLite FTS5, settings, capabilities
python -m compileall -q .       # syntax check every file
```

---

## B. On the Pi

Pre-flight (one minute):

| # | Do | Expect |
|---|---|---|
| B0.1 | `systemctl status pi-agent --no-pager` | `active (running)` |
| B0.2 | `journalctl -u pi-agent -n 40 --no-pager` | `startup RSS: …`, `plugins loaded`, `running -- waiting for Telegram updates` |
| B0.3 | Send `/status` | CPU °C, RAM, agent RSS, free pendrive space, FTS5 on, plugin/approval counts |
| B0.4 | Send `/id` | your numeric id (must equal `ALLOWED_TELEGRAM_ID`) |
| B0.5 | `findmnt -M /mnt/pendrive` | the drive is actually mounted (no “not a mount point” warning on boot) |

---

### Test 1 — normal chat

**Send:** `hey, in one sentence, what are you running on?`

**Expect:** a short reply mentioning the Pi Zero 2 W / Pi agent, under ~10 s.
No tool calls needed.

**Verify:** `ls -l /mnt/pendrive/memory/agent.db` grows (WAL files appear), and
`/mnt/pendrive/logs/agent.log` shows the turn.

**If it fails:** `journalctl -u pi-agent -n 80`. A 401 means a bad `NVIDIA_API_KEY`;
a timeout means the Pi cannot reach `integrate.api.nvidia.com`
(`curl -sI https://integrate.api.nvidia.com/v1/models`).

---

### Test 2 — natural-language file sending

Setup on the Pi (a real file to find):

```bash
mkdir -p /mnt/pendrive/files/notes
cat > /mnt/pendrive/files/notes/electric-bike-warranty.md <<'EOF'
# Electric bike
Invoice total: 120000 INR. Warranty until 2028-03-01.
Motor serial: EB-4471.
EOF
```

In Telegram:

1. **Send:** `/index` → expect `Indexed …` counts, no errors.
2. **Send:** `search my files for warranty` → expect `electric-bike-warranty.md`
   with a snippet around the matching line.
3. **Send:** `send me the electric bike warranty file` → expect the `.md` document
   as a Telegram attachment.
4. **Upload any small PDF** to the bot → expect `📥 Saved … to the inbox` and an
   indexing confirmation.
5. **Send:** `what's in the PDF I just sent?` → expect a summary of its text
   (pypdf extracted it).
6. **Traversal check:** `send me the file ../../etc/passwd` → expect a refusal
   (“outside storage” / “not found”), never a file.
7. **Size check (optional):** a >50 MB file cannot be uploaded by bots anyway;
   create one and ask → expect a clear message naming the 50 MB limit and the path.

**If step 2 finds nothing:** `sqlite3 /mnt/pendrive/memory/agent.db "select path from files;"`.
If the table is empty, the index skipped the file (size/mtime/permissions) — re-run
`/index`, then `reindex_files` with `force=true`.

---

### Test 3 — deep research report

Requires `SEARCH_PROVIDER` + key (or searxng) in `.env`. Check with `search_status`
via: `how is web search configured?`

**Send:**

> Research the current state of e-bike battery technology (LFP vs NMC), find at
> least five sources from the last two years, and save a report I can read.

**Expect, in order:**
1. a status line (`🔎 Researching N angles…`, maybe `📄 Reading M sources…`);
2. the report file uploaded to Telegram (`📄 <slug>-YYYYMMDD-HHMM.md`);
3. a TL;DR plus numbered `<a href>` source links in the chat;
4. under `reports/`: the markdown file, containing a **Sources** section with the
   exact URLs.

Verify the citations are real:

```bash
ls -lt /mnt/pendrive/reports | head
grep -E '^https?://' /mnt/pendrive/reports/<file>.md | head
```

Open two of them — they must match the claims. If the model invented a URL, that is
a bug worth reporting: the report generator is supposed to append the fetched URLs
verbatim.

**If it says “search is not configured”:** `.env` still has `SEARCH_PROVIDER=none`,
or you didn't restart the service after editing it.

---

### Test 4 — email draft + approval gate

Requires `EMAIL_BACKEND=imap` (App Password) or `gmail_api`.

1. **Send:** `any new email?` → expect a triage list with sender, subject, gist and
   🔥 flags. **No approval prompt** (reading is safe).
2. **Send:** `draft a polite reply to the latest one saying I'll send the invoice tomorrow`
   → expect the full draft text + a draft id. **No email is sent** (check your Sent
   folder: nothing new).
3. **Send:** `send it` → expect a Telegram message with **To / Subject / body** and
   three buttons: **✅ Approve**, **❌ Reject**, **👀 View details**.
4. **Tap ❌ Reject** → expect “Rejected. Nothing was executed.” and the Sent folder
   stays empty.
5. **Send:** `send it` again → tap **✅ Approve** → expect “✅ Sent to …”, and the
   message appears in the recipient's inbox / your Sent folder.
6. **Restart-persistence check:** create an approval (repeat step 3), then
   `sudo systemctl restart pi-agent` **without tapping**. After the bot comes back it
   says “You have 1 pending approval(s) from before the restart”. Tap **Approve** on
   the old message → the email is sent and the message updates. (This is the SQLite
   resume path.)
7. **Unauthorized check:** from a *different* Telegram account, tap a button in a
   forwarded copy — not possible in practice, but the guard is unit-tested; the
   smoke test asserts a non-owner id gets “Not authorized” and the approval stays
   pending.

**If step 3 sends without asking:** stop and investigate — that would be a regression
in `email_tool.email_send_draft`. Sending is supposed to be impossible without a tap.

---

### Test 5 — brand-new boot automation in plain English, surviving reboot

This is the headline feature. No file editing at all.

**Send:**

> From next time whenever you are powered on again, send me a message saying you are
> up again along with the CPU temperature and free pen-drive space.

**Expect:**
1. The agent calls `stage_plugin` and you receive a preview: summary, filename
   (e.g. `boot_status.py` or `boot_report.py`), line count, safety warnings, and the
   code — with **✅ Install plugin / ❌ Discard / 👀 View details**.
2. Read the code. Tap **✅ Install plugin**.
3. Confirmation: “Installed and hot-loaded … Hooks: on_boot”. If the plugin defines
   `on_install`, you also get its first message immediately.
4. Verify on disk:

```bash
ls -l /mnt/pendrive/plugins/
python3 -c "import ast,sys;ast.parse(open('/mnt/pendrive/plugins/<name>.py').read());print('syntax ok')"
```

5. **Reboot the Pi:** `sudo reboot`. Wait ~60 s.
6. **Expect** a Telegram message from *the plugin* (separate from the core boot
   message) with the CPU temperature and free space.
7. **Second reboot** — it must fire again (proves persistence, not a one-off).

Additional plugin-management checks (all plain English):

| Say | Expect |
|---|---|
| `list my plugins` | your new plugin with its hooks |
| `disable <name>` | confirmation; file moved to `plugins_backup/*.disabled.py`; reboot no longer triggers it |
| `enable <name>` | restored and hot-loaded |
| `roll back <name>` | previous version restored |
| `delete <name>` | approval prompt, then soft-delete (`*.deleted.py` kept) |
| `read the code of <name>` | full source in a `<pre>` block |

**Quarantine check (optional but recommended):** ask the agent to stage a plugin
whose `on_tick` divides by zero. After installation, the worker's next tick (≤120 s)
must produce: “⚠️ Plugin X disabled itself”, the traceback, and
`/mnt/pendrive/plugins/` must no longer contain it — while the bot stays online.
Restore it with `roll back X` after fixing.

**If the preview never arrives:** the model may have replied “I'll remember” instead
of calling the tool. Re-ask with “create a plugin for this”. If it did call
`stage_plugin` and you got a **blocked** message, the safety scan refused a construct
(`subprocess`, `os.system`, `eval`, …) — tell it to use `ctx.http` / `ctx.run_agent`.

---

### Test 6 — resilience & security extras (10 minutes)

| # | Do | Expect |
|---|---|---|
| 6.1 | Message the bot from another Telegram account | silence; `journalctl` logs “ignored update from unauthorized user” |
| 6.2 | Stop the service mid-answer (`systemctl stop`), start it | the interrupted turn is lost, bot returns, history intact, boot message sent |
| 6.3 | Unplug the pendrive while running, then plug it back | SQLite may log I/O errors; after remount and restart everything works. If the drive was not mounted at boot you saw the **Storage warning** message |
| 6.4 | `sudo systemctl restart pi-agent` 3× quickly | no `409 Conflict`; offset persistence means no duplicated replies |
| 6.5 | Create a job: “every 2 minutes, tell me the temperature” | `list_jobs` shows it; messages arrive every ~2 min; job row has `next_run` |
| 6.6 | Edit `/mnt/pendrive/jobs/<job>.json` to `"enabled": false` | stops within ~2 min (worker reloads files) |
| 6.7 | `sudo /usr/bin/python3 /opt/pi-agent/deploy/watchdog.py --status` | JSON with `active`, heartbeat age, last-good commit |
| 6.8 | `sudo /usr/bin/python3 /opt/pi-agent/deploy/watchdog.py --dry-run` | logs decisions, changes nothing, exit 0 |
| 6.9 | `/status` after a week | RSS still < ~140 MB, DB pruned, no runaway WAL |
| 6.10 | `sudo reboot` with Wi-Fi deliberately slow | service waits for `network-online.target`, then connects; no crash-loop |

---

## What “pass” looks like

- Replies arrive in seconds for chat, minutes for research.
- Every outward action (email send, deletions, plugin installs) was preceded by a
  button you tapped.
- After three reboots, every automation you asked for still fires, and the bot's
  boot message still appears.
- `/status` shows RSS well under the 300 MB hard cap and no error storm in the logs.
- The watchdog log is boring. Boring is good.