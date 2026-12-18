"""
core/utils.py -- small shared helpers (paths, sandboxing, logging, formatting).

Kept dependency-free and cheap to import: every import in this project shows up
in the RSS budget of a 512 MB Raspberry Pi Zero 2 W.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import hashlib
import html
import logging
from html.parser import HTMLParser
import mimetypes
import os
import random
import re
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Sequence, TypeVar

import config

T = TypeVar("T")

# --------------------------------------------------------------------------- #
# Time
# --------------------------------------------------------------------------- #

UTC = _dt.timezone.utc


def utcnow() -> _dt.datetime:
    return _dt.datetime.now(UTC)


def now_iso() -> str:
    return utcnow().isoformat(timespec="seconds")


def local_now(tz_name: str | None = None) -> _dt.datetime:
    """Local time on the Pi, using the configured timezone when tzdata exists."""
    name = tz_name or config.SETTINGS.timezone
    try:
        from zoneinfo import ZoneInfo

        return _dt.datetime.now(ZoneInfo(name))
    except Exception:
        return _dt.datetime.now()


def human_delta(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    if seconds < 86400:
        return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"
    return f"{seconds // 86400}d{(seconds % 86400) // 3600:02d}h"


def parse_iso(value: str | None) -> _dt.datetime | None:
    if not value:
        return None
    try:
        dt = _dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #


def human_bytes(num: float | int | None) -> str:
    if num is None:
        return "?"
    step = 1024.0
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num) < step or unit == "TB":
            return f"{num:.0f} {unit}" if unit == "B" else f"{num:.1f} {unit}"
        num /= step
    return f"{num:.1f} TB"


def truncate(text: str, limit: int, suffix: str = "…") -> str:
    if text is None:
        return ""
    if len(text) <= limit:
        return text
    return text[: max(0, limit - len(suffix))].rstrip() + suffix


def esc(value: Any) -> str:
    """Escape text for Telegram HTML parse mode."""
    return html.escape(str(value if value is not None else ""), quote=False)


def slugify(text: str, max_len: int = 60) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "").strip().lower()).strip("-")
    return (slug or "untitled")[:max_len]


def chunk_text(text: str, limit: int = 3800) -> list[str]:
    """
    Split a long message into Telegram-sized pieces, preferring paragraph and
    line boundaries so code blocks and lists stay readable.
    """
    text = text or ""
    if len(text) <= limit:
        return [text] if text else []
    chunks: list[str] = []
    remaining = text
    while len(remaining) > limit:
        window = remaining[:limit]
        cut = -1
        for sep in ("\n\n", "\n", ". ", " "):
            idx = window.rfind(sep)
            if idx > limit * 0.5:
                cut = idx + len(sep)
                break
        if cut <= 0:
            cut = limit
        chunks.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks


def strip_code_fences(text: str) -> str:
    """Remove a single wrapping ```lang ... ``` fence (models love adding it)."""
    t = (text or "").strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if len(lines) >= 2:
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            return "\n".join(lines).strip()
    return t


# --------------------------------------------------------------------------- #
# Filesystem sandbox
# --------------------------------------------------------------------------- #


class PathTraversalError(ValueError):
    """Raised when a requested path escapes the allowed storage roots."""


def _resolve(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return Path(os.path.abspath(str(path)))


def is_within(root: Path, candidate: Path) -> bool:
    root_r = _resolve(root)
    cand_r = _resolve(candidate)
    return cand_r == root_r or root_r in cand_r.parents


def safe_path(
    rel: str | Path,
    root: Path = config.FILES_DIR,
    *,
    must_exist: bool = False,
    allow_roots: Sequence[Path] | None = None,
) -> Path:
    """
    Join `rel` onto `root`, refusing anything that escapes the sandbox.

    Blocks: ../../etc/passwd, absolute paths outside the roots, symlink escapes,
    null bytes and Windows-style separators masquerading as path traversal.
    """
    raw = str(rel or "").strip().replace("\\", "/")
    if not raw:
        raise PathTraversalError("empty path")
    if "\x00" in raw:
        raise PathTraversalError("null byte in path")

    roots = [Path(r) for r in (allow_roots or config.ALLOWED_ROOTS)]
    # Reject absolute paths that are not already inside an allowed root.
    candidate = Path(raw)
    if candidate.is_absolute():
        target = _resolve(candidate)
        if not any(is_within(r, target) for r in roots):
            raise PathTraversalError(f"absolute path outside storage: {raw}")
    else:
        if raw.startswith("~"):
            raise PathTraversalError("home-relative paths are not allowed")
        # Any '..' component is rejected outright: simpler and stricter than
        # relying purely on the resolved-path check.
        if any(part == ".." for part in candidate.parts):
            raise PathTraversalError(f"path traversal attempt: {raw}")
        target = _resolve(Path(root) / candidate)
        if not any(is_within(r, target) or is_within(target, r) for r in roots):
            raise PathTraversalError(f"path outside storage roots: {raw}")

    if must_exist and not target.exists():
        raise FileNotFoundError(str(target))
    return target


def resolve_storage(*parts: str | Path, root: Path = config.FILES_DIR, must_exist: bool = False) -> Path:
    """Convenience wrapper: resolve_storage("reports", "x.md")."""
    rel = "/".join(str(p) for p in parts if str(p) != "")
    return safe_path(rel, root=root, must_exist=must_exist)


def ensure_parent(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def unique_path(path: Path) -> Path:
    """Avoid clobbering: notes.txt -> notes-1.txt -> notes-2.txt ..."""
    if not path.exists():
        return path
    stem, suffix, parent = path.stem, path.suffix, path.parent
    for i in range(1, 1000):
        cand = parent / f"{stem}-{i}{suffix}"
        if not cand.exists():
            return cand
    return parent / f"{stem}-{random.randint(1000, 9999)}{suffix}"


def guess_mime(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    return mime or "application/octet-stream"


def file_sha1(path: Path, chunk: int = 1 << 16) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def read_text(path: Path, max_bytes: int = 2_000_000, errors: str = "replace") -> str:
    data = path.read_bytes()[:max_bytes]
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            return data.decode(enc, errors=errors)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return data.decode("utf-8", errors="replace")


def write_text(path: Path, text: str) -> Path:
    ensure_parent(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)  # atomic on the same filesystem
    return path


def disk_usage(path: Path) -> dict[str, int]:
    try:
        usage = os.statvfs(str(path)) if hasattr(os, "statvfs") else None
    except OSError:
        usage = None
    if usage is not None:
        total = usage.f_blocks * usage.f_frsize
        free = usage.f_bavail * usage.f_frsize
        return {"total": total, "free": free, "used": total - free}
    import shutil

    total, used, free = shutil.disk_usage(str(path))
    return {"total": total, "used": used, "free": free}


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #


_LOG_CONFIGURED: set[str] = set()


def setup_logger(
    name: str,
    filename: str | None = None,
    level: str | None = None,
    *,
    console: bool = False,
) -> logging.Logger:
    """
    Logger writing to $PI_AGENT_HOME/logs/<filename> with rotation.

    Deliberately tiny: one file handler, one optional stderr handler, no
    formatters that allocate heavily (this runs on a zero-2-w).
    """
    logger = logging.getLogger(name)
    if name in _LOG_CONFIGURED:
        return logger

    lvl = getattr(logging, (level or config.SETTINGS.log_level or "INFO").upper(), logging.INFO)
    logger.setLevel(lvl)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s [%(name)s] %(message)s", "%Y-%m-%d %H:%M:%S")

    target = config.LOGS_DIR / (filename or f"{name}.log")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        handler: logging.Handler = RotatingFileHandler(
            target,
            maxBytes=config.SETTINGS.log_max_bytes,
            backupCount=config.SETTINGS.log_backup_count,
            encoding="utf-8",
        )
    except OSError:
        handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(fmt)
    logger.addHandler(handler)

    if console:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(ch)

    _LOG_CONFIGURED.add(name)
    return logger


# --------------------------------------------------------------------------- #
# Async helpers
# --------------------------------------------------------------------------- #


async def retry_async(
    fn: Callable[[], Awaitable[T]],
    *,
    attempts: int = 3,
    base_delay: float = 1.5,
    max_delay: float = 20.0,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    logger: logging.Logger | None = None,
    label: str = "operation",
    give_up_on: tuple[type[BaseException], ...] = (),
) -> T:
    """Exponential backoff with jitter; re-raises the final exception."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return await fn()
        except give_up_on:
            raise
        except retry_on as exc:
            if attempt >= attempts:
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1))) * (0.7 + random.random() * 0.6)
            if logger:
                logger.warning("%s failed (attempt %d/%d): %s -- retrying in %.1fs", label, attempt, attempts, exc, delay)
            await asyncio.sleep(delay)


async def gather_limited(coros: Iterable[Awaitable[T]], limit: int = 3) -> list[Any]:
    """
    Run coroutines with a small concurrency cap (Pi-friendly).

    Exceptions are returned as values rather than raised, so one bad fetch never
    kills a whole research run.  Results keep input order.
    """
    sem = asyncio.Semaphore(max(1, limit))

    async def _run(coro: Awaitable[T]) -> Any:
        async with sem:
            try:
                return await coro
            except Exception as exc:  # noqa: BLE001 - collect, never explode
                return exc

    tasks = [asyncio.create_task(_run(c)) for c in coros]
    if not tasks:
        return []
    return list(await asyncio.gather(*tasks))


def parse_json_blob(text: str) -> Any:
    """
    Best-effort JSON extraction from an LLM reply: strips fences, finds the
    first balanced {...} or [...] block.
    """
    import json

    t = strip_code_fences(text or "").strip()
    if not t:
        return None
    for candidate in (t,):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    # Scan for a balanced block.
    for opener, closer in (("{", "}"), ("[", "]")):
        start = t.find(opener)
        if start == -1:
            continue
        depth = 0
        in_str = False
        escape = False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    blob = t[start : i + 1]
                    try:
                        return json.loads(blob)
                    except json.JSONDecodeError:
                        break
    return None


def rss_parse(xml_text: str, limit: int = 10) -> list[dict[str, str]]:
    """
    Minimal RSS 2.0 / Atom reader (no feedparser dependency).

    Returns [{title, link, published, summary}].
    """
    import xml.etree.ElementTree as ET

    out: list[dict[str, str]] = []
    try:
        root = ET.fromstring(xml_text.encode("utf-8", "replace") if isinstance(xml_text, str) else xml_text)
    except ET.ParseError:
        return out

    def _text(node, *names: str) -> str:
        for name in names:
            found = node.find(name)
            if found is not None and (found.text or found.attrib.get("href")):
                return (found.text or found.attrib.get("href") or "").strip()
        # namespaced variants
        for child in node:
            tag = child.tag.split("}")[-1]
            if tag in names and (child.text or child.attrib.get("href")):
                return (child.text or child.attrib.get("href") or "").strip()
        return ""

    items = list(root.iter("item")) or list(root.iter("{http://www.w3.org/2005/Atom}entry"))
    if not items:
        items = [el for el in root.iter() if el.tag.split("}")[-1] in {"item", "entry"}]
    for item in items[:limit]:
        out.append(
            {
                "title": truncate(_text(item, "title"), 200),
                "link": _text(item, "link", "guid"),
                "published": _text(item, "pubDate", "published", "updated"),
                "summary": truncate(re.sub(r"<[^>]+>", " ", _text(item, "description", "summary")), 400),
            }
        )
    return out


def html_to_text(raw_html: str) -> str:
    """Crude but dependency-free HTML -> text fallback."""
    text = re.sub(r"(?is)<(script|style|noscript|svg|head)[^>]*>.*?</\1>", " ", raw_html)
    text = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>", "\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()


_TG_TAGS = {"b", "strong", "i", "em", "u", "s", "strike", "code", "pre", "a", "br"}


class _TGSanitizer(HTMLParser):
    """Keeps only the tags Telegram HTML mode accepts, closes what's left open."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.out: list[str] = []
        self.stack: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag not in _TG_TAGS:
            return  # drop unknown tag, keep its text
        if tag == "br":
            self.out.append("\n")
            return
        if tag == "a":
            href = next((v for k, v in attrs if k == "href" and v), "")
            if href.startswith(("http://", "https://", "tg://")):
                self.out.append(f'<a href="{html.escape(href, quote=True)}">')
                self.stack.append(tag)
            return
        self.out.append(f"<{tag}>")
        self.stack.append(tag)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag.lower() in _TG_TAGS and tag.lower() != "br" and self.stack and self.stack[-1] == tag.lower():
            self.stack.pop()
            self.out.append(f"</{tag.lower()}>")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _TG_TAGS and tag != "br" and tag in self.stack:
            # close anything opened after it, then it
            while self.stack:
                open_tag = self.stack.pop()
                self.out.append(f"</{open_tag}>")
                if open_tag == tag:
                    break

    def handle_data(self, data: str) -> None:
        self.out.append(data)

    def handle_entityref(self, name: str) -> None:
        self.out.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self.out.append(f"&#{name};")

    def handle_comment(self, data: str) -> None:
        return

    def result(self) -> str:
        while self.stack:
            self.out.append(f"</{self.stack.pop()}>")
        return "".join(self.out)


def sanitize_html(text: str) -> str:
    """
    Make model output safe for Telegram's HTML parse mode.

    Keeps <b> <i> <u> <s> <code> <pre> <a href> <br>, drops everything else
    (text preserved), and balances unclosed tags.  Falls back to the original
    text if the parser chokes.
    """
    if not text or "<" not in text:
        return text or ""
    try:
        parser = _TGSanitizer()
        parser.feed(text)
        parser.close()
        return parser.result()
    except Exception:  # noqa: BLE001 - never break message delivery over formatting
        return text


def is_probably_text(mime: str, path: Path) -> bool:
    if mime.startswith("text/"):
        return True
    return path.suffix.lower() in {".md", ".txt", ".csv", ".json", ".yaml", ".yml", ".log", ".py", ".toml", ".ini", ".rst"}
