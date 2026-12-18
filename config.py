"""
config.py -- Central configuration for the Pi Zero 2 W personal agent harness.

Everything is environment-driven (12-factor style).  Nothing secret is ever
hard-coded.  Values come from, in order of precedence:

  1. Real environment variables (e.g. exported by systemd via EnvironmentFile).
  2. The `.env` file next to this module (loaded by python-dotenv, and it does
     NOT override real env vars -- systemd wins).

Storage layout (all persistent state lives on the USB pen drive so a microSD
reflash never loses memory, plugins, files or logs):

  $PI_AGENT_HOME/                 (default: /mnt/pendrive)
      files/            user documents, PDFs, photos, notes
      inbox/            drop folder for incoming files
      reports/          saved research reports (markdown / pdf)
      memory/           profile.md + SQLite databases
      jobs/             scheduled job definitions (*.json)
      plugins/          active AI-written plugins (*.py)
      plugins_staging/  staged plugins waiting for approval
      plugins_backup/   backups + auto-disabled/broken plugins
      logs/             runtime + worker logs
      state/            runtime scratch (heartbeat, offsets, tmp)

IMPORTANT: this module is part of the *immutable core*.  The AI never rewrites
it; behaviour changes are expressed as plugins under $PI_AGENT_HOME/plugins/.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterable

# --------------------------------------------------------------------------- #
# .env loading
# --------------------------------------------------------------------------- #

# CODE_DIR is where the python source lives (this file's directory).
CODE_DIR = Path(__file__).resolve().parent

try:  # python-dotenv is a hard requirement, but stay importable without it.
    from dotenv import load_dotenv

    load_dotenv(CODE_DIR / ".env", override=False)
    _DOTENV_LOADED = (CODE_DIR / ".env").exists()
except Exception:  # pragma: no cover - defensive
    _DOTENV_LOADED = False


def _env(key: str, default: str | None = None) -> str | None:
    val = os.environ.get(key)
    if val is None:
        return default
    val = val.strip()
    return val if val != "" else default


def _env_int(key: str, default: int) -> int:
    raw = _env(key)
    if raw is None:
        return default
    try:
        return int(float(raw))
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    raw = _env(key)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(key: str, default: bool) -> bool:
    raw = _env(key)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes", "on", "y"}


def _env_list(key: str, default: Iterable[str] = ()) -> list[str]:
    raw = _env(key)
    if raw is None:
        return list(default)
    return [p.strip() for p in raw.replace(";", ",").split(",") if p.strip()]


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #


def _default_home() -> str:
    """Pen drive mount point on the Pi; a local folder for dev on a PC."""
    explicit = _env("PI_AGENT_HOME")
    if explicit:
        return explicit
    if sys.platform == "win32":
        return str(Path.home() / "pi-agent-data")
    return "/mnt/pendrive"


ROOT = Path(_default_home()).expanduser()

FILES_DIR = ROOT / "files"
INBOX_DIR = ROOT / "inbox"
REPORTS_DIR = ROOT / "reports"
MEMORY_DIR = ROOT / "memory"
JOBS_DIR = ROOT / "jobs"
PLUGINS_DIR = ROOT / "plugins"
PLUGINS_STAGING_DIR = ROOT / "plugins_staging"
PLUGINS_BACKUP_DIR = ROOT / "plugins_backup"
LOGS_DIR = ROOT / "logs"
STATE_DIR = ROOT / "state"
TMP_DIR = STATE_DIR / "tmp"

PROFILE_PATH = MEMORY_DIR / "profile.md"
DB_PATH = MEMORY_DIR / "agent.db"

# Directories that plugins/tools are allowed to write inside.  Anything else is
# rejected by the sandbox helpers in core/utils.py.
ALLOWED_ROOTS: tuple[Path, ...] = (
    FILES_DIR,
    INBOX_DIR,
    REPORTS_DIR,
    MEMORY_DIR,
    JOBS_DIR,
    PLUGINS_DIR,
    PLUGINS_STAGING_DIR,
    PLUGINS_BACKUP_DIR,
    LOGS_DIR,
    STATE_DIR,
)


def ensure_dirs() -> None:
    """Create the whole storage tree.  Safe to call repeatedly."""
    for d in ALLOWED_ROOTS:
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError as exc:  # pragma: no cover - only on a broken mount
            print(f"[config] FATAL: cannot create {d}: {exc}", file=sys.stderr)
            raise


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


@dataclass
class MCPServerConfig:
    """A remote MCP (Model Context Protocol) server endpoint."""

    name: str
    url: str
    transport: str = "http"  # "http" (streamable HTTP) or "sse"
    headers: dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    timeout: float = 20.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MCPServerConfig":
        return cls(
            name=str(d.get("name") or "server"),
            url=str(d.get("url") or ""),
            transport=str(d.get("transport") or "http").lower(),
            headers={str(k): str(v) for k, v in (d.get("headers") or {}).items()},
            enabled=bool(d.get("enabled", True)),
            timeout=float(d.get("timeout", 20.0)),
        )


@dataclass
class Settings:
    # ---- Telegram --------------------------------------------------------
    telegram_bot_token: str = ""
    allowed_telegram_id: int = 0
    telegram_chunk_chars: int = 3800
    telegram_max_upload_mb: int = 50  # Bot API hard limit for uploads
    telegram_download_max_mb: int = 20  # Bot API hard limit for getFile

    # ---- NVIDIA NIM (OpenAI-compatible) ----------------------------------
    nvidia_api_key: str = ""
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    model_fast: str = "meta/llama-3.1-8b-instruct"
    model_smart: str = "meta/llama-3.3-70b-instruct"
    model_coder: str = "qwen/qwen2.5-coder-32b-instruct"
    llm_timeout: float = 90.0
    llm_max_retries: int = 3
    llm_max_tokens: int = 1536
    llm_temperature: float = 0.3
    llm_disable_tools_on_error: bool = True

    # ---- Agent loop ------------------------------------------------------
    max_steps: int = 8  # hard cap on tool calls per user turn
    history_messages: int = 12  # recent turns replayed to the model
    history_char_budget: int = 12000
    approval_timeout_seconds: int = 900
    approval_poll_seconds: int = 2

    # ---- Search / research ----------------------------------------------
    search_provider: str = "none"  # brave | tavily | searxng | none
    brave_api_key: str = ""
    tavily_api_key: str = ""
    searxng_url: str = ""
    research_max_sources: int = 8
    research_max_subqueries: int = 4
    fetch_timeout: float = 25.0
    fetch_max_bytes: int = 3_000_000
    user_agent: str = "PiAgent/1.0 (+personal assistant)"

    # ---- Email -----------------------------------------------------------
    email_backend: str = "none"  # imap | gmail_api | none
    email_address: str = ""
    email_display_name: str = ""
    imap_host: str = ""
    imap_port: int = 993
    imap_ssl: bool = True
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_starttls: bool = True
    email_password: str = ""  # IMAP/SMTP app password
    email_max_body_chars: int = 4000
    email_allowlist_senders: list[str] = field(default_factory=list)
    email_urgent_keywords: list[str] = field(default_factory=list)

    # ---- Google (Calendar + optional Gmail REST) -------------------------
    google_client_id: str = ""
    google_client_secret: str = ""
    google_refresh_token: str = ""
    google_calendar_id: str = "primary"
    timezone: str = "Asia/Kolkata"

    # ---- Plugins / worker ------------------------------------------------
    plugin_tick_seconds: int = 120
    plugin_hook_timeout: float = 20.0
    plugin_max_code_chars: int = 60_000
    worker_enabled: bool = True
    worker_tick_seconds: int = 20
    jobs_autoload: bool = True
    heartbeat_seconds: int = 30

    # ---- Misc ------------------------------------------------------------
    log_level: str = "INFO"
    log_max_bytes: int = 1_500_000
    log_backup_count: int = 3
    mcp_servers: list[MCPServerConfig] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    @classmethod
    def load(cls) -> "Settings":
        s = cls(
            telegram_bot_token=_env("TELEGRAM_BOT_TOKEN", "") or "",
            allowed_telegram_id=_env_int("ALLOWED_TELEGRAM_ID", 0),
            telegram_chunk_chars=_env_int("TELEGRAM_CHUNK_CHARS", 3800),
            telegram_max_upload_mb=_env_int("TELEGRAM_MAX_UPLOAD_MB", 50),
            telegram_download_max_mb=_env_int("TELEGRAM_DOWNLOAD_MAX_MB", 20),
            nvidia_api_key=_env("NVIDIA_API_KEY", "") or "",
            nvidia_base_url=_env("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1") or "",
            model_fast=_env("MODEL_FAST", "meta/llama-3.1-8b-instruct") or "",
            model_smart=_env("MODEL_SMART", "meta/llama-3.3-70b-instruct") or "",
            model_coder=_env("MODEL_CODER", "qwen/qwen2.5-coder-32b-instruct") or "",
            llm_timeout=_env_float("LLM_TIMEOUT", 90.0),
            llm_max_retries=_env_int("LLM_MAX_RETRIES", 3),
            llm_max_tokens=_env_int("LLM_MAX_TOKENS", 1536),
            llm_temperature=_env_float("LLM_TEMPERATURE", 0.3),
            llm_disable_tools_on_error=_env_bool("LLM_DISABLE_TOOLS_ON_ERROR", True),
            max_steps=_env_int("MAX_STEPS", 8),
            history_messages=_env_int("HISTORY_MESSAGES", 12),
            history_char_budget=_env_int("HISTORY_CHAR_BUDGET", 12000),
            approval_timeout_seconds=_env_int("APPROVAL_TIMEOUT_SECONDS", 900),
            search_provider=(_env("SEARCH_PROVIDER", "none") or "none").lower(),
            brave_api_key=_env("BRAVE_API_KEY", "") or "",
            tavily_api_key=_env("TAVILY_API_KEY", "") or "",
            searxng_url=_env("SEARXNG_URL", "") or "",
            research_max_sources=_env_int("RESEARCH_MAX_SOURCES", 8),
            research_max_subqueries=_env_int("RESEARCH_MAX_SUBQUERIES", 4),
            fetch_timeout=_env_float("FETCH_TIMEOUT", 25.0),
            fetch_max_bytes=_env_int("FETCH_MAX_BYTES", 3_000_000),
            user_agent=_env("USER_AGENT", "PiAgent/1.0 (+personal assistant)") or "",
            email_backend=(_env("EMAIL_BACKEND", "none") or "none").lower(),
            email_address=_env("EMAIL_ADDRESS", "") or "",
            email_display_name=_env("EMAIL_DISPLAY_NAME", "") or "",
            imap_host=_env("IMAP_HOST", "") or "",
            imap_port=_env_int("IMAP_PORT", 993),
            imap_ssl=_env_bool("IMAP_SSL", True),
            smtp_host=_env("SMTP_HOST", "") or "",
            smtp_port=_env_int("SMTP_PORT", 587),
            smtp_starttls=_env_bool("SMTP_STARTTLS", True),
            email_password=_env("EMAIL_PASSWORD", "") or "",
            email_max_body_chars=_env_int("EMAIL_MAX_BODY_CHARS", 4000),
            email_allowlist_senders=_env_list("EMAIL_ALLOWLIST_SENDERS"),
            email_urgent_keywords=_env_list(
                "EMAIL_URGENT_KEYWORDS",
                ["urgent", "asap", "invoice", "deadline", "payment", "action required"],
            ),
            google_client_id=_env("GOOGLE_CLIENT_ID", "") or "",
            google_client_secret=_env("GOOGLE_CLIENT_SECRET", "") or "",
            google_refresh_token=_env("GOOGLE_REFRESH_TOKEN", "") or "",
            google_calendar_id=_env("GOOGLE_CALENDAR_ID", "primary") or "primary",
            timezone=_env("TIMEZONE", "Asia/Kolkata") or "Asia/Kolkata",
            plugin_tick_seconds=_env_int("PLUGIN_TICK_SECONDS", 120),
            plugin_hook_timeout=_env_float("PLUGIN_HOOK_TIMEOUT", 20.0),
            plugin_max_code_chars=_env_int("PLUGIN_MAX_CODE_CHARS", 60_000),
            worker_enabled=_env_bool("WORKER_ENABLED", True),
            worker_tick_seconds=_env_int("WORKER_TICK_SECONDS", 20),
            jobs_autoload=_env_bool("JOBS_AUTOLOAD", True),
            heartbeat_seconds=_env_int("HEARTBEAT_SECONDS", 30),
            log_level=(_env("LOG_LEVEL", "INFO") or "INFO").upper(),
            log_max_bytes=_env_int("LOG_MAX_BYTES", 1_500_000),
            log_backup_count=_env_int("LOG_BACKUP_COUNT", 3),
        )
        s.mcp_servers = _parse_mcp_servers(_env("MCP_SERVERS"))
        return s

    # ------------------------------------------------------------------ #
    def validate(self) -> list[str]:
        """Return a list of human-readable problems (empty == good to go)."""
        problems: list[str] = []
        if not self.telegram_bot_token:
            problems.append("TELEGRAM_BOT_TOKEN is missing")
        if not self.allowed_telegram_id:
            problems.append("ALLOWED_TELEGRAM_ID is missing (bot would be locked out)")
        if not self.nvidia_api_key:
            problems.append("NVIDIA_API_KEY is missing (no LLM calls possible)")
        if self.search_provider not in {"none", "brave", "tavily", "searxng"}:
            problems.append(f"SEARCH_PROVIDER={self.search_provider!r} is not supported")
        if self.search_provider == "brave" and not self.brave_api_key:
            problems.append("SEARCH_PROVIDER=brave but BRAVE_API_KEY is empty")
        if self.search_provider == "tavily" and not self.tavily_api_key:
            problems.append("SEARCH_PROVIDER=tavily but TAVILY_API_KEY is empty")
        if self.search_provider == "searxng" and not self.searxng_url:
            problems.append("SEARCH_PROVIDER=searxng but SEARXNG_URL is empty")
        if self.email_backend == "imap":
            if not (self.imap_host and self.email_address and self.email_password):
                problems.append("EMAIL_BACKEND=imap needs IMAP_HOST, EMAIL_ADDRESS, EMAIL_PASSWORD")
        if self.email_backend == "gmail_api":
            if not (self.google_client_id and self.google_client_secret and self.google_refresh_token):
                problems.append("EMAIL_BACKEND=gmail_api needs GOOGLE_CLIENT_ID/SECRET/REFRESH_TOKEN")
        if self.max_steps < 1 or self.max_steps > 24:
            problems.append("MAX_STEPS should be between 1 and 24")
        return problems

    def capabilities(self) -> dict[str, bool]:
        return {
            "search": self.search_provider != "none",
            "email": self.email_backend != "none",
            "google": bool(self.google_refresh_token and self.google_client_id),
            "mcp": any(m.enabled for m in self.mcp_servers),
        }

    def redacted(self) -> dict[str, Any]:
        """Settings dump that is safe to log / print at boot."""
        d = asdict(self)
        for k in (
            "telegram_bot_token",
            "nvidia_api_key",
            "brave_api_key",
            "tavily_api_key",
            "email_password",
            "google_client_secret",
            "google_refresh_token",
        ):
            if d.get(k):
                d[k] = "***set***"
        d["mcp_servers"] = [
            {"name": m.name, "url": m.url, "transport": m.transport, "enabled": m.enabled}
            for m in self.mcp_servers
        ]
        return d


def _parse_mcp_servers(raw: str | None) -> list[MCPServerConfig]:
    """MCP_SERVERS is JSON:  [{"name":"github","url":"https://...","headers":{...}}]"""
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        print(f"[config] MCP_SERVERS is not valid JSON ({exc}); ignoring", file=sys.stderr)
        return []
    servers: list[MCPServerConfig] = []
    if isinstance(data, dict):  # tolerate {"github": {"url": ...}}
        data = [dict(v, name=k) for k, v in data.items()]
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and item.get("url"):
                servers.append(MCPServerConfig.from_dict(item))
    return servers


# A module-level singleton, imported everywhere as `from config import SETTINGS`.
SETTINGS = Settings.load()


def describe_paths() -> str:
    lines = [f"{'PI_AGENT_HOME':<20} {ROOT}"]
    for name in ("files", "inbox", "reports", "memory", "jobs", "plugins", "logs"):
        lines.append(f"  {name:<18} {ROOT / name}")
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover - tiny self-check helper
    ensure_dirs()
    print(describe_paths())
    print(json.dumps(SETTINGS.redacted(), indent=2, default=str))
    for problem in SETTINGS.validate():
        print(f"! {problem}")
