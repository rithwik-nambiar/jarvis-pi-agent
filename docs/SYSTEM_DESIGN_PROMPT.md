# J.A.R.V.I.S. — Raspberry Pi Zero 2 W Personal AI Agent Prompt

Build a complete, production-ready personal AI agent harness designed specifically for a **Raspberry Pi Zero 2 W (512 MB RAM, Raspberry Pi OS Lite 64-bit)** with a USB pen drive mounted persistently at `/mnt/pendrive`.

## Core Requirements
- Controlled privately through **Telegram** (locked strictly to one `ALLOWED_TELEGRAM_ID`).
- Zero Docker, headless Chromium/Playwright, Postgres/Redis, heavy vector DBs, or local LLMs.
- One lightweight async Python process (`asyncio`) targeting ~40–60 MB idle RSS.
- All persistent state stored on `/mnt/pendrive` (`files/`, `inbox/`, `reports/`, `memory/`, `jobs/`, `plugins/`, `plugins_staging/`, `plugins_backup/`, `logs/`).

## Architecture: Protected Core + Self-Extending Plugins
1. **Immutable core:** `main.py`, `orchestrator.py`, `plugin_manager.py`, `approvals.py`, `worker.py`, `core/*`, `tools/*`.
2. **AI-writable plugins (`/mnt/pendrive/plugins/*.py`):** When asked for a new lasting behavior (*"from next time whenever you power on, send me your CPU temp and free space"*), the AI calls `stage_plugin(filename, code)`, passes AST syntax & safety checks, sends a Telegram **Approve / Reject / View code** preview, backs up older versions, hot-loads on approval, and auto-disables broken plugins on error.

## Built-in Capabilities
1. **3-button upload privacy gate:** On Telegram file upload, pauses before reading and offers:
   - `🔒 Private (no read)` — filename-only sorting (`ids/`, `education/`, `finance/`, `other/`), zero OCR/LLM, password-locked.
   - `📂 Auto-file & read` — OCR/extract, AI classify & move, SQLite FTS5 index, remember key facts.
   - `🗑 Discard` — remove from inbox.
2. **Offline private vault search (`/find <query>`):** Password-gated, 100% on-device (`pdftotext -layout` → `pypdf` → offline `tesseract-ocr`). Zero cloud AI calls, zero DB storage.
3. **Interactive Telegram file browser (`/files`):** Inline button navigation with Fetch/Send, Move, New folder, Move to private, and confirmed Delete.
4. **Email triage & full-inbox search:** `email_check_unread`, `email_search` (ALL, READ, UNREAD), `email_read`, `email_draft_reply`, approval-gated `email_send_draft`.
5. **Deep research, tasks, calendar, memory & MCP:** Multi-step web research saved to `/mnt/pendrive/reports/`, local SQLite tasks/events, `profile.md`, and optional remote HTTP/SSE MCP servers.
6. **Provider-agnostic persona:** J.A.R.V.I.S. persona, memory, files, and plugins live locally — swap LLM providers anytime by changing `NVIDIA_BASE_URL`, `NVIDIA_API_KEY`, and model slugs in `.env`.
