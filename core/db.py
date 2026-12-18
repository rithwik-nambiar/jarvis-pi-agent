"""
core/db.py -- the single SQLite database (on the pen drive).

One file, `$PI_AGENT_HOME/memory/agent.db`, holds:
  * chat history + rolling summaries
  * long-term memory / profile facts (episodic memory)
  * tasks, calendar events, email drafts
  * the FTS5 full-text index of files (no embeddings, no vector DB)
  * pending approvals (human-in-the-loop pause/resume state)
  * scheduled jobs + plugin run logs

Design notes for the Pi:
  * WAL + synchronous=NORMAL: fast, crash-safe enough, gentle on cheap flash.
  * Every public method is awaitable and runs in the default thread executor,
    so a slow pen-drive fsync never stalls the asyncio event loop.
  * FTS5 is checked at startup; if the libsqlite3 on the device lacks it we
    silently degrade to LIKE queries (self.fts_enabled == False).
"""

from __future__ import annotations

import asyncio
import functools
import json
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import config
from core.utils import now_iso, utcnow

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id   INTEGER NOT NULL,
    role      TEXT NOT NULL,              -- user | assistant | system | tool
    content   TEXT NOT NULL,
    name      TEXT,
    ts        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id DESC);

CREATE TABLE IF NOT EXISTS summaries (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id   INTEGER NOT NULL,
    content   TEXT NOT NULL,
    ts        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_summaries_chat ON summaries(chat_id, id DESC);

CREATE TABLE IF NOT EXISTS memory (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    kind      TEXT NOT NULL DEFAULT 'fact',   -- fact | preference | project | decision | event
    content   TEXT NOT NULL,
    tags      TEXT NOT NULL DEFAULT '',
    source    TEXT NOT NULL DEFAULT 'user',
    ts        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_kind ON memory(kind, id DESC);

CREATE TABLE IF NOT EXISTS tasks (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    title        TEXT NOT NULL,
    notes        TEXT NOT NULL DEFAULT '',
    due          TEXT,
    priority     TEXT NOT NULL DEFAULT 'normal',  -- low | normal | high
    status       TEXT NOT NULL DEFAULT 'open',    -- open | done | cancelled
    source       TEXT NOT NULL DEFAULT 'user',
    created_at   TEXT NOT NULL,
    completed_at TEXT,
    reminded_at  TEXT
);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status, due);

CREATE TABLE IF NOT EXISTS events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    title      TEXT NOT NULL,
    start_ts   TEXT NOT NULL,
    end_ts     TEXT,
    location   TEXT NOT NULL DEFAULT '',
    notes      TEXT NOT NULL DEFAULT '',
    gcal_id    TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_start ON events(start_ts);

CREATE TABLE IF NOT EXISTS files (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    path       TEXT NOT NULL UNIQUE,
    root       TEXT NOT NULL DEFAULT 'files',
    name       TEXT NOT NULL,
    mime       TEXT NOT NULL DEFAULT '',
    size       INTEGER NOT NULL DEFAULT 0,
    mtime      REAL NOT NULL DEFAULT 0,
    sha1       TEXT NOT NULL DEFAULT '',
    text_len   INTEGER NOT NULL DEFAULT 0,
    indexed_at TEXT NOT NULL,
    error      TEXT
);
CREATE INDEX IF NOT EXISTS idx_files_name ON files(name);

CREATE TABLE IF NOT EXISTS approvals (
    id          TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,                 -- plugin | email | calendar | shell | plugin_action
    title       TEXT NOT NULL,
    body        TEXT NOT NULL DEFAULT '',
    payload     TEXT NOT NULL DEFAULT '{}',    -- JSON: the action to perform
    status      TEXT NOT NULL DEFAULT 'pending', -- pending | approved | rejected | expired | done | failed
    chat_id     INTEGER NOT NULL DEFAULT 0,
    message_id  INTEGER,
    created_at  TEXT NOT NULL,
    decided_at  TEXT,
    result      TEXT
);
CREATE INDEX IF NOT EXISTS idx_approvals_status ON approvals(status, created_at DESC);

CREATE TABLE IF NOT EXISTS jobs (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL UNIQUE,
    kind       TEXT NOT NULL DEFAULT 'interval', -- interval | cron | daily
    schedule   TEXT NOT NULL DEFAULT '',         -- seconds for interval, cron expr otherwise
    action     TEXT NOT NULL DEFAULT 'agent',    -- agent | tool | plugin | digest | hunt
    payload    TEXT NOT NULL DEFAULT '{}',
    enabled    INTEGER NOT NULL DEFAULT 1,
    source     TEXT NOT NULL DEFAULT 'file',     -- file | db | builtin
    last_run   TEXT,
    next_run   TEXT,
    last_error TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS plugin_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    plugin      TEXT NOT NULL,
    hook        TEXT NOT NULL,
    ok          INTEGER NOT NULL DEFAULT 1,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    error       TEXT,
    ts          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_plugin_log_plugin ON plugin_log(plugin, id DESC);

CREATE TABLE IF NOT EXISTS email_drafts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    account    TEXT NOT NULL DEFAULT '',
    uid        TEXT,
    to_addr    TEXT NOT NULL DEFAULT '',
    cc_addr    TEXT NOT NULL DEFAULT '',
    subject    TEXT NOT NULL DEFAULT '',
    body       TEXT NOT NULL DEFAULT '',
    in_reply_to TEXT,
    status     TEXT NOT NULL DEFAULT 'draft',  -- draft | sent | discarded
    created_at TEXT NOT NULL,
    sent_at    TEXT
);

CREATE TABLE IF NOT EXISTS kv (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    ts    TEXT NOT NULL
);
"""

FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(
    path UNINDEXED,
    name,
    body,
    tokenize = 'unicode61 remove_diacritics 2'
);
"""


def dbcall(fn: Callable[..., Any]) -> Callable[..., Any]:
    """
    Turn a synchronous DB method into an awaitable that runs in a worker thread.
    Keeps the event loop responsive when the pen drive is slow.
    """

    @functools.wraps(fn)
    async def wrapper(self: "Database", *args: Any, **kwargs: Any) -> Any:
        return await asyncio.to_thread(fn, self, *args, **kwargs)

    return wrapper


class Database:
    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path or config.DB_PATH)
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.RLock()
        self.fts_enabled = False

    # ------------------------------------------------------------------ #
    # Connection / schema
    # ------------------------------------------------------------------ #
    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("Database.connect() was never awaited")
        return self._conn

    def _connect_sync(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=8000")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(SCHEMA)
        try:
            conn.executescript(FTS_SCHEMA)
            conn.execute("SELECT count(*) FROM files_fts").fetchone()
            self.fts_enabled = True
        except sqlite3.OperationalError:
            self.fts_enabled = False  # libsqlite3 without FTS5 -> LIKE fallback
        conn.commit()
        self._conn = conn

    @dbcall
    def connect(self) -> None:
        self._connect_sync()

    @dbcall
    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.commit()
                    self._conn.close()
                finally:
                    self._conn = None

    # ------------------------------------------------------------------ #
    # Low-level helpers (synchronous, call inside @dbcall methods)
    # ------------------------------------------------------------------ #
    def _exec(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur

    def _query(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self.conn.execute(sql, params).fetchall())

    def _one(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
        with self._lock:
            return self.conn.execute(sql, params).fetchone()

    # ------------------------------------------------------------------ #
    # Chat history
    # ------------------------------------------------------------------ #
    @dbcall
    def add_message(self, chat_id: int, role: str, content: str, name: str | None = None) -> int:
        cur = self._exec(
            "INSERT INTO messages (chat_id, role, content, name, ts) VALUES (?,?,?,?,?)",
            (chat_id, role, content, name, now_iso()),
        )
        return int(cur.lastrowid or 0)

    @dbcall
    def recent_messages(self, chat_id: int, limit: int = 12) -> list[dict[str, Any]]:
        rows = self._query(
            "SELECT role, content, name, ts FROM messages WHERE chat_id=? ORDER BY id DESC LIMIT ?",
            (chat_id, limit),
        )
        return [dict(r) for r in reversed(rows)]

    @dbcall
    def history_size(self, chat_id: int) -> int:
        row = self._one("SELECT count(*) AS c FROM messages WHERE chat_id=?", (chat_id,))
        return int(row["c"]) if row else 0

    @dbcall
    def clear_history(self, chat_id: int) -> int:
        cur = self._exec("DELETE FROM messages WHERE chat_id=?", (chat_id,))
        return cur.rowcount

    @dbcall
    def delete_old_messages(self, chat_id: int, keep: int = 20) -> int:
        """Drop everything but the newest `keep` messages (after summarising)."""
        cur = self._exec(
            """DELETE FROM messages WHERE chat_id=? AND id NOT IN
               (SELECT id FROM messages WHERE chat_id=? ORDER BY id DESC LIMIT ?)""",
            (chat_id, chat_id, max(0, keep)),
        )
        return cur.rowcount

    @dbcall
    def add_summary(self, chat_id: int, content: str) -> int:
        cur = self._exec(
            "INSERT INTO summaries (chat_id, content, ts) VALUES (?,?,?)", (chat_id, content, now_iso())
        )
        return int(cur.lastrowid or 0)

    @dbcall
    def latest_summary(self, chat_id: int) -> str | None:
        row = self._one("SELECT content FROM summaries WHERE chat_id=? ORDER BY id DESC LIMIT 1", (chat_id,))
        return row["content"] if row else None

    # ------------------------------------------------------------------ #
    # Long-term memory
    # ------------------------------------------------------------------ #
    @dbcall
    def remember(self, content: str, kind: str = "fact", tags: str = "", source: str = "user") -> int:
        cur = self._exec(
            "INSERT INTO memory (kind, content, tags, source, ts) VALUES (?,?,?,?,?)",
            (kind, content.strip(), tags, source, now_iso()),
        )
        return int(cur.lastrowid or 0)

    @dbcall
    def search_memory(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        like = f"%{(query or '').strip()}%"
        rows = self._query(
            """
            SELECT id, kind, content, tags, ts FROM memory
            WHERE content LIKE ? OR tags LIKE ?
            ORDER BY id DESC LIMIT ?
            """,
            (like, like, limit),
        )
        return [dict(r) for r in rows]

    @dbcall
    def list_memory(self, kind: str | None = None, limit: int = 30) -> list[dict[str, Any]]:
        if kind:
            rows = self._query(
                "SELECT id, kind, content, tags, ts FROM memory WHERE kind=? ORDER BY id DESC LIMIT ?",
                (kind, limit),
            )
        else:
            rows = self._query(
                "SELECT id, kind, content, tags, ts FROM memory ORDER BY id DESC LIMIT ?", (limit,)
            )
        return [dict(r) for r in rows]

    @dbcall
    def forget(self, mem_id: int) -> bool:
        return self._exec("DELETE FROM memory WHERE id=?", (mem_id,)).rowcount > 0

    # ------------------------------------------------------------------ #
    # Tasks
    # ------------------------------------------------------------------ #
    @dbcall
    def add_task(
        self, title: str, notes: str = "", due: str | None = None, priority: str = "normal", source: str = "user"
    ) -> int:
        cur = self._exec(
            """INSERT INTO tasks (title, notes, due, priority, status, source, created_at)
               VALUES (?,?,?,?, 'open', ?, ?)""",
            (title.strip(), notes, due, priority, source, now_iso()),
        )
        return int(cur.lastrowid or 0)

    @dbcall
    def list_tasks(self, status: str = "open", limit: int = 25) -> list[dict[str, Any]]:
        rows = self._query(
            """SELECT id, title, notes, due, priority, status, created_at FROM tasks
               WHERE (?='all' OR status=?)
               ORDER BY CASE WHEN due IS NULL THEN 1 ELSE 0 END, due ASC, id DESC LIMIT ?""",
            (status, status, limit),
        )
        return [dict(r) for r in rows]

    @dbcall
    def complete_task(self, task_id: int) -> bool:
        return (
            self._exec(
                "UPDATE tasks SET status='done', completed_at=? WHERE id=? AND status!='done'",
                (now_iso(), task_id),
            ).rowcount
            > 0
        )

    @dbcall
    def delete_task(self, task_id: int) -> bool:
        return self._exec("DELETE FROM tasks WHERE id=?", (task_id,)).rowcount > 0

    @dbcall
    def due_tasks(self, before_iso: str) -> list[dict[str, Any]]:
        rows = self._query(
            "SELECT id, title, due, priority FROM tasks WHERE status='open' AND due IS NOT NULL AND due<=?",
            (before_iso,),
        )
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ #
    # Events
    # ------------------------------------------------------------------ #
    @dbcall
    def add_event(self, title: str, start_ts: str, end_ts: str | None = None, location: str = "", notes: str = "", gcal_id: str | None = None) -> int:
        cur = self._exec(
            """INSERT INTO events (title, start_ts, end_ts, location, notes, gcal_id, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (title, start_ts, end_ts, location, notes, gcal_id, now_iso()),
        )
        return int(cur.lastrowid or 0)

    @dbcall
    def list_events(self, start_iso: str, end_iso: str, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._query(
            """SELECT id, title, start_ts, end_ts, location, gcal_id FROM events
               WHERE start_ts >= ? AND start_ts <= ? ORDER BY start_ts ASC LIMIT ?""",
            (start_iso, end_iso, limit),
        )
        return [dict(r) for r in rows]

    @dbcall
    def delete_event(self, event_id: int) -> bool:
        return self._exec("DELETE FROM events WHERE id=?", (event_id,)).rowcount > 0

    # ------------------------------------------------------------------ #
    # File index (FTS5)
    # ------------------------------------------------------------------ #
    @dbcall
    def upsert_file(
        self,
        path: str,
        name: str,
        root: str,
        mime: str,
        size: int,
        mtime: float,
        sha1: str,
        text: str,
        error: str | None = None,
    ) -> None:
        body = text or ""
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO files (path, root, name, mime, size, mtime, sha1, text_len, indexed_at, error)
                VALUES (?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(path) DO UPDATE SET
                    root=excluded.root, name=excluded.name, mime=excluded.mime, size=excluded.size,
                    mtime=excluded.mtime, sha1=excluded.sha1, text_len=excluded.text_len,
                    indexed_at=excluded.indexed_at, error=excluded.error
                """,
                (path, root, name, mime, size, mtime, sha1, len(body), now_iso(), error),
            )
            if self.fts_enabled:
                self.conn.execute("DELETE FROM files_fts WHERE path=?", (path,))
                if body:
                    self.conn.execute(
                        "INSERT INTO files_fts (path, name, body) VALUES (?,?,?)", (path, name, body)
                    )
            self.conn.commit()

    @dbcall
    def get_file_row(self, path: str) -> dict[str, Any] | None:
        row = self._one("SELECT * FROM files WHERE path=?", (path,))
        return dict(row) if row else None

    @dbcall
    def remove_file_row(self, path: str) -> None:
        with self._lock:
            self.conn.execute("DELETE FROM files WHERE path=?", (path,))
            if self.fts_enabled:
                self.conn.execute("DELETE FROM files_fts WHERE path=?", (path,))
            self.conn.commit()

    @dbcall
    def all_indexed_paths(self) -> set[str]:
        return {r["path"] for r in self._query("SELECT path FROM files")}

    @dbcall
    def indexed_stats(self) -> dict[str, Any]:
        row = self._one("SELECT count(*) AS docs, coalesce(sum(text_len),0) AS chars FROM files")
        return {"docs": int(row["docs"]) if row else 0, "chars": int(row["chars"]) if row else 0}

    @dbcall
    def search_files(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """FTS5 + bm25 ranking, with a LIKE fallback for odd queries / no FTS5."""
        terms = [t for t in _fts_terms(query)]
        if self.fts_enabled and terms:
            match = " OR ".join(f'"{t}"' for t in terms)
            try:
                rows = self._query(
                    """
                    SELECT f.path, f.name, f.root, f.size, f.mime, f.mtime,
                           snippet(files_fts, 2, '<<', '>>', ' … ', 14) AS snip,
                           bm25(files_fts) AS score
                    FROM files_fts
                    JOIN files f ON f.path = files_fts.path
                    WHERE files_fts MATCH ?
                    ORDER BY score ASC
                    LIMIT ?
                    """,
                    (match, limit),
                )
                if rows:
                    return [dict(r) for r in rows]
            except sqlite3.OperationalError:
                pass  # malformed MATCH -> fall through to LIKE
        like = f"%{(query or '').strip()}%"
        rows = self._query(
            """
            SELECT path, name, root, size, mime, mtime, substr(name,1,120) AS snip, 0 AS score
            FROM files WHERE name LIKE ? OR path LIKE ?
            ORDER BY mtime DESC LIMIT ?
            """,
            (like, like, limit),
        )
        return [dict(r) for r in rows]

    @dbcall
    def file_by_name(self, name: str, limit: int = 8) -> list[dict[str, Any]]:
        rows = self._query(
            "SELECT path, name, root, size, mime, mtime FROM files WHERE name LIKE ? ORDER BY mtime DESC LIMIT ?",
            (f"%{name}%", limit),
        )
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ #
    # Approvals (human-in-the-loop)
    # ------------------------------------------------------------------ #
    @dbcall
    def create_approval(self, kind: str, title: str, body: str, payload: dict[str, Any], chat_id: int) -> str:
        approval_id = uuid.uuid4().hex[:12]
        self._exec(
            """INSERT INTO approvals (id, kind, title, body, payload, status, chat_id, created_at)
               VALUES (?,?,?,?,?, 'pending', ?, ?)""",
            (approval_id, kind, title, body, json.dumps(payload, default=str), chat_id, now_iso()),
        )
        return approval_id

    @dbcall
    def get_approval(self, approval_id: str) -> dict[str, Any] | None:
        row = self._one("SELECT * FROM approvals WHERE id=?", (approval_id,))
        if not row:
            return None
        data = dict(row)
        try:
            data["payload"] = json.loads(data.get("payload") or "{}")
        except json.JSONDecodeError:
            data["payload"] = {}
        return data

    @dbcall
    def set_approval(
        self,
        approval_id: str,
        status: str,
        *,
        message_id: int | None = None,
        result: str | None = None,
    ) -> None:
        self._exec(
            """UPDATE approvals SET status=?,
                   decided_at=CASE WHEN ? IN ('approved','rejected','expired') THEN ? ELSE decided_at END,
                   message_id=coalesce(?, message_id),
                   result=coalesce(?, result)
               WHERE id=?""",
            (status, status, now_iso(), message_id, result, approval_id),
        )

    @dbcall
    def pending_approvals(self, chat_id: int | None = None) -> list[dict[str, Any]]:
        if chat_id is None:
            rows = self._query("SELECT * FROM approvals WHERE status='pending' ORDER BY created_at ASC")
        else:
            rows = self._query(
                "SELECT * FROM approvals WHERE status='pending' AND chat_id=? ORDER BY created_at ASC", (chat_id,)
            )
        out: list[dict[str, Any]] = []
        for row in rows:
            data = dict(row)
            try:
                data["payload"] = json.loads(data.get("payload") or "{}")
            except json.JSONDecodeError:
                data["payload"] = {}
            out.append(data)
        return out

    @dbcall
    def expire_stale_approvals(self, older_than_seconds: int) -> int:
        from datetime import timedelta

        cutoff = (utcnow() - timedelta(seconds=older_than_seconds)).isoformat(timespec="seconds")
        return self._exec(
            "UPDATE approvals SET status='expired', decided_at=? WHERE status='pending' AND created_at < ?",
            (now_iso(), cutoff),
        ).rowcount

    # ------------------------------------------------------------------ #
    # Jobs
    # ------------------------------------------------------------------ #
    @dbcall
    def upsert_job(
        self,
        name: str,
        kind: str,
        schedule: str,
        action: str = "agent",
        payload: dict[str, Any] | None = None,
        enabled: bool = True,
        source: str = "file",
    ) -> None:
        self._exec(
            """
            INSERT INTO jobs (name, kind, schedule, action, payload, enabled, source, created_at)
            VALUES (?,?,?,?,?,?,?,?)
            ON CONFLICT(name) DO UPDATE SET
                kind=excluded.kind, schedule=excluded.schedule, action=excluded.action,
                payload=excluded.payload, enabled=excluded.enabled, source=excluded.source
            """,
            (name, kind, schedule, action, json.dumps(payload or {}, default=str), int(bool(enabled)), source, now_iso()),
        )

    @dbcall
    def list_jobs(self, enabled_only: bool = False) -> list[dict[str, Any]]:
        sql = "SELECT * FROM jobs" + (" WHERE enabled=1" if enabled_only else "") + " ORDER BY name"
        out = []
        for row in self._query(sql):
            data = dict(row)
            try:
                data["payload"] = json.loads(data.get("payload") or "{}")
            except json.JSONDecodeError:
                data["payload"] = {}
            out.append(data)
        return out

    @dbcall
    def set_job_run(self, name: str, *, last_run: str, next_run: str | None, error: str | None = None) -> None:
        self._exec(
            "UPDATE jobs SET last_run=?, next_run=?, last_error=? WHERE name=?",
            (last_run, next_run, error, name),
        )

    @dbcall
    def set_job_enabled(self, name: str, enabled: bool) -> bool:
        return self._exec("UPDATE jobs SET enabled=? WHERE name=?", (int(bool(enabled)), name)).rowcount > 0

    @dbcall
    def delete_job(self, name: str) -> bool:
        return self._exec("DELETE FROM jobs WHERE name=?", (name,)).rowcount > 0

    # ------------------------------------------------------------------ #
    # Plugin logs
    # ------------------------------------------------------------------ #
    @dbcall
    def log_plugin_run(self, plugin: str, hook: str, ok: bool, duration_ms: int, error: str | None = None) -> None:
        self._exec(
            "INSERT INTO plugin_log (plugin, hook, ok, duration_ms, error, ts) VALUES (?,?,?,?,?,?)",
            (plugin, hook, int(bool(ok)), duration_ms, error, now_iso()),
        )

    @dbcall
    def plugin_errors(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._query(
            "SELECT plugin, hook, error, ts FROM plugin_log WHERE ok=0 ORDER BY id DESC LIMIT ?", (limit,)
        )
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ #
    # Email drafts
    # ------------------------------------------------------------------ #
    @dbcall
    def save_draft(
        self, to_addr: str, subject: str, body: str, account: str = "", uid: str | None = None, in_reply_to: str | None = None, cc: str = ""
    ) -> int:
        cur = self._exec(
            """INSERT INTO email_drafts (account, uid, to_addr, cc_addr, subject, body, in_reply_to, status, created_at)
               VALUES (?,?,?,?,?,?,?, 'draft', ?)""",
            (account, uid, to_addr, cc, subject, body, in_reply_to, now_iso()),
        )
        return int(cur.lastrowid or 0)

    @dbcall
    def get_draft(self, draft_id: int) -> dict[str, Any] | None:
        row = self._one("SELECT * FROM email_drafts WHERE id=?", (draft_id,))
        return dict(row) if row else None

    @dbcall
    def list_drafts(self, status: str = "draft", limit: int = 10) -> list[dict[str, Any]]:
        rows = self._query(
            "SELECT id, to_addr, subject, status, created_at FROM email_drafts WHERE status=? ORDER BY id DESC LIMIT ?",
            (status, limit),
        )
        return [dict(r) for r in rows]

    @dbcall
    def mark_draft(self, draft_id: int, status: str) -> None:
        self._exec(
            "UPDATE email_drafts SET status=?, sent_at=CASE WHEN ?='sent' THEN ? ELSE sent_at END WHERE id=?",
            (status, status, now_iso(), draft_id),
        )

    # ------------------------------------------------------------------ #
    # Key/value scratch state (Telegram offset, heartbeat, etc.)
    # ------------------------------------------------------------------ #
    @dbcall
    def kv_set(self, key: str, value: Any) -> None:
        self._exec(
            """INSERT INTO kv (key, value, ts) VALUES (?,?,?)
               ON CONFLICT(key) DO UPDATE SET value=excluded.value, ts=excluded.ts""",
            (key, json.dumps(value, default=str), now_iso()),
        )

    @dbcall
    def kv_get(self, key: str, default: Any = None) -> Any:
        row = self._one("SELECT value FROM kv WHERE key=?", (key,))
        if not row:
            return default
        try:
            return json.loads(row["value"])
        except json.JSONDecodeError:
            return default

    # ------------------------------------------------------------------ #
    # Stats / maintenance
    # ------------------------------------------------------------------ #
    @dbcall
    def stats(self) -> dict[str, Any]:
        def count(table: str) -> int:
            try:
                row = self._one(f"SELECT count(*) AS c FROM {table}")  # noqa: S608 - fixed table names
                return int(row["c"]) if row else 0
            except sqlite3.Error:
                return 0

        return {
            "messages": count("messages"),
            "memory": count("memory"),
            "tasks_open": len(self._query("SELECT id FROM tasks WHERE status='open'")),
            "files_indexed": count("files"),
            "approvals_pending": len(self._query("SELECT id FROM approvals WHERE status='pending'")),
            "fts5": self.fts_enabled,
            "db_bytes": self.path.stat().st_size if self.path.exists() else 0,
        }

    @dbcall
    def vacuum(self) -> None:
        with self._lock:
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self.conn.execute("VACUUM")
            self.conn.commit()

    @dbcall
    def prune(self, keep_messages: int = 800) -> dict[str, int]:
        """Housekeeping for a 24/7 device: keep the DB small."""
        removed_msgs = self._exec(
            """DELETE FROM messages WHERE id NOT IN
               (SELECT id FROM messages ORDER BY id DESC LIMIT ?)""",
            (keep_messages,),
        ).rowcount
        removed_logs = self._exec(
            "DELETE FROM plugin_log WHERE id NOT IN (SELECT id FROM plugin_log ORDER BY id DESC LIMIT 500)"
        ).rowcount
        removed_appr = self._exec(
            "DELETE FROM approvals WHERE status!='pending' AND created_at < datetime('now','-30 day')"
        ).rowcount
        return {"messages": removed_msgs, "plugin_log": removed_logs, "approvals": removed_appr}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _fts_terms(query: str) -> list[str]:
    """Turn free text into safe FTS5 terms (no operators, no injection)."""
    import re

    raw = re.findall(r"[\wÀ-ɏ]{2,}", (query or "").lower())
    seen: list[str] = []
    for term in raw:
        if term not in seen:
            seen.append(term)
    return seen[:8]
