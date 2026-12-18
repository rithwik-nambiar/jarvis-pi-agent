"""
tools/email_tool.py -- email triage + action with two interchangeable backends.

Backends (chosen by EMAIL_BACKEND):
  * "imap"       stdlib imaplib for reading, smtplib for sending.  Works with
                 Gmail app passwords and any other IMAP/SMTP provider.  Every
                 blocking socket call is pushed onto a worker thread with
                 asyncio.to_thread, and every connection is closed in a
                 `finally` block.
  * "gmail_api"  a compact Gmail REST client built on httpx + the shared OAuth
                 refresh-token helper in tools/google_auth.py.  No SDK.
  * "none"       every tool returns a friendly "Email is not configured" result
                 instead of raising.

Safety model
------------
Reading, triage and drafting are safe, so those tools run without a prompt.
`email_send_draft` is the only path that can put words in the user's mouth and
it always stops on `ctx.approvals.request_and_wait(kind="email", ...)`; without
an explicit Approve tap nothing leaves the machine.  `send_draft_now()` is the
module-level entry point used by the approval resume handler after a restart.
"""

from __future__ import annotations

import asyncio
import base64
import datetime as dt
import email
import email.utils
import imaplib
import logging
import re
import smtplib
import ssl
from email.header import decode_header
from email.message import EmailMessage, Message
from typing import Any

import config
from core.context import ToolContext
from core.utils import esc, html_to_text, truncate
from tools.google_auth import GoogleError, google_configured, google_error_text, google_request
from tools.registry import P, ToolRegistry, ToolResult, schema

LOG = logging.getLogger("email")

IMAP_TIMEOUT = 30
SMTP_TIMEOUT = 30
PREVIEW_CHARS = 3000  # body bytes pulled per message while listing
MAX_LIST = 25
MAX_TEXT = 3500
GIST_CHARS = 180
SNIPPET_CHARS = 500
DRAFT_BODY_CHARS = 2200

GMAIL_API = "https://gmail.googleapis.com/gmail/v1/users/me/messages"

_SECTION_RE = re.compile(rb"BODY(?:\.PEEK)?\[([^\]]*)\]", re.IGNORECASE)
_QUOTE_RE = re.compile(
    r"^(?:on .{5,120}wrote:|-{2,}\s*original message\s*-{2,}|_{5,}|>{1,})",
    re.IGNORECASE | re.MULTILINE,
)
_TAG_RE = re.compile(r"<[^>]+>")


class EmailError(RuntimeError):
    """A mail problem worth showing the user (never a crash)."""


# --------------------------------------------------------------------------- #
# Configuration helpers
# --------------------------------------------------------------------------- #


def _backend(cfg: config.Settings) -> str:
    return (cfg.email_backend or "none").strip().lower()


def email_ready(cfg: config.Settings) -> str | None:
    """None when email is usable, else a human-readable reason."""
    backend = _backend(cfg)
    if backend == "none":
        return (
            "Email is not configured (EMAIL_BACKEND=none). Set EMAIL_BACKEND=imap with "
            "IMAP_HOST/EMAIL_ADDRESS/EMAIL_PASSWORD (or EMAIL_BACKEND=gmail_api with the "
            "Google OAuth values) in .env and restart the agent."
        )
    if backend == "imap":
        missing = [
            name
            for name, value in (
                ("IMAP_HOST", cfg.imap_host),
                ("EMAIL_ADDRESS", cfg.email_address),
                ("EMAIL_PASSWORD", cfg.email_password),
            )
            if not value
        ]
        if missing:
            return f"Email is not configured: {', '.join(missing)} missing for EMAIL_BACKEND=imap."
    elif backend == "gmail_api":
        if not google_configured(cfg):
            return (
                "Email is not configured: EMAIL_BACKEND=gmail_api needs GOOGLE_CLIENT_ID, "
                "GOOGLE_CLIENT_SECRET and GOOGLE_REFRESH_TOKEN."
            )
    else:
        return f"Email is not configured: unknown EMAIL_BACKEND={backend!r} (use imap, gmail_api or none)."
    return None


def _guard(cfg: config.Settings) -> ToolResult | None:
    problem = email_ready(cfg)
    return ToolResult(ok=False, text=problem) if problem else None


def _zone(cfg: config.Settings) -> dt.tzinfo:
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(cfg.timezone or "UTC")
    except Exception:  # noqa: BLE001 - missing tzdata
        return dt.datetime.now().astimezone().tzinfo or dt.timezone.utc


def _when(raw: str | None, cfg: config.Settings) -> str:
    """Human-friendly local timestamp from a raw mail Date header."""
    if not raw:
        return ""
    try:
        parsed = email.utils.parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return truncate(str(raw), 40)
    if parsed is None:
        return truncate(str(raw), 40)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    local = parsed.astimezone(_zone(cfg))
    now = dt.datetime.now(_zone(cfg))
    if local.date() == now.date():
        return f"today {local.strftime('%H:%M')}"
    if (now.date() - local.date()).days == 1:
        return f"yesterday {local.strftime('%H:%M')}"
    return local.strftime("%a %d %b %H:%M")


# --------------------------------------------------------------------------- #
# MIME decoding helpers
# --------------------------------------------------------------------------- #


def _decode_mime(raw: Any) -> str:
    """RFC2047-decode a header value ('=?utf-8?...?=' et al)."""
    if raw is None:
        return ""
    text = str(raw)
    if not text:
        return ""
    try:
        chunks = decode_header(text)
    except Exception:  # noqa: BLE001 - malformed headers are common in the wild
        return text
    parts: list[str] = []
    for value, charset in chunks:
        if isinstance(value, (bytes, bytearray)):
            codec = charset or "utf-8"
            try:
                parts.append(bytes(value).decode(codec, "replace"))
            except LookupError:
                parts.append(bytes(value).decode("utf-8", "replace"))
        else:
            parts.append(str(value))
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def _split_addr(raw: str | None) -> tuple[str, str]:
    """'Ada Lovelace <a@b.c>' -> ('Ada Lovelace', 'a@b.c')."""
    name, addr = email.utils.parseaddr(raw or "")
    return (_decode_mime(name) or addr, addr)


def _html_lenient(raw: str) -> str:
    """Strip tags only when the message really looks like HTML."""
    return html_to_text(raw) if _TAG_RE.search(raw) else raw


def _part_text(part: Message) -> str:
    """Decode one MIME part to text, using its declared charset."""
    payload = part.get_payload(decode=True)
    if payload is None:
        raw = part.get_payload()
        return str(raw) if isinstance(raw, str) else ""
    charset = part.get_content_charset()
    for codec in (charset, "utf-8", "cp1252", "latin-1"):
        if not codec:
            continue
        try:
            return payload.decode(codec, "replace")
        except LookupError:
            continue
    return payload.decode("utf-8", "replace")


def _message_text(msg: Message) -> str:
    """Plain text from a parsed message; HTML is stripped only as a fallback."""
    if msg.is_multipart():
        plain: list[str] = []
        html_parts: list[str] = []
        for part in msg.walk():
            if part.is_multipart():
                continue
            disposition = str(part.get("Content-Disposition") or "").lower()
            if "attachment" in disposition:
                continue
            ctype = part.get_content_type()
            if ctype == "text/plain":
                plain.append(_part_text(part))
            elif ctype == "text/html":
                html_parts.append(_part_text(part))
        if plain:
            return "\n".join(chunk for chunk in plain if chunk.strip())
        if html_parts:
            return html_to_text("\n".join(html_parts))
        return ""
    ctype = msg.get_content_type()
    text = _part_text(msg)
    return html_to_text(text) if ctype == "text/html" else text


def _clean_body(text: str, limit: int) -> str:
    """Tidy whitespace, drop the quoted tail and cap the length."""
    body = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    body = re.sub(r"[ \t]+\n", "\n", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    match = _QUOTE_RE.search(body)
    if match and match.start() > 0:  # drop the quoted tail, keep a pure-quote body intact
        body = body[: match.start()].rstrip()
    if len(body) > limit:
        body = body[:limit].rstrip() + "\n… (truncated)"
    return body


def _gist(text: str) -> str:
    """One-line gist from a snippet: first meaningful line, collapsed."""
    for line in (text or "").replace("\r", "").split("\n"):
        cleaned = re.sub(r"\s+", " ", line).strip(" >|-*_\t")
        if len(cleaned) >= 12:
            return truncate(cleaned, GIST_CHARS)
    return truncate(re.sub(r"\s+", " ", (text or "").strip()), GIST_CHARS) or "(no preview)"


# --------------------------------------------------------------------------- #
# IMAP (blocking -- always called through asyncio.to_thread)
# --------------------------------------------------------------------------- #


def _imap_connect(cfg: config.Settings) -> imaplib.IMAP4:
    host = cfg.imap_host
    if not host:
        raise EmailError("IMAP_HOST is not configured")
    try:
        if cfg.imap_ssl:
            client: imaplib.IMAP4 = imaplib.IMAP4_SSL(host, int(cfg.imap_port), timeout=IMAP_TIMEOUT)
        else:
            client = imaplib.IMAP4(host, int(cfg.imap_port), timeout=IMAP_TIMEOUT)
            client.starttls()
        client.login(cfg.email_address, cfg.email_password)
    except (imaplib.IMAP4.error, OSError, ssl.SSLError) as exc:
        raise EmailError(f"IMAP login to {host} failed: {exc}") from exc
    return client


def _as_bytes(value: Any) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, bytearray):
        return bytes(value)
    if isinstance(value, str):
        return value.encode("latin-1", "replace")
    return b""


def _section_key(name: bytes) -> str:
    key = name.decode("ascii", "replace").strip().upper()
    if key.startswith("HEADER"):
        return "headers"
    if key == "TEXT":
        return "text"
    if key == "1" or key.startswith("1."):
        return "part1"
    return key.lower()


def _parse_fetch(data: list[Any] | None) -> dict[str, bytes]:
    """
    imaplib FETCH output -> {section: literal bytes}.

    imaplib hands back a list mixing meta strings and (meta, literal) tuples; a
    section only carries a literal when its marker is the last one in a meta
    chunk, so earlier markers in the same chunk are empty sections.
    """
    out: dict[str, bytes] = {}
    for element in data or []:
        if isinstance(element, tuple):
            meta = _as_bytes(element[0] if element else b"")
            literal = _as_bytes(element[1]) if len(element) > 1 else b""
            names = _SECTION_RE.findall(meta)
            for name in names[:-1]:
                out.setdefault(_section_key(name), b"")
            if names:
                out[_section_key(names[-1])] = literal
        else:
            for name in _SECTION_RE.findall(_as_bytes(element)):
                out.setdefault(_section_key(name), b"")
    return out


def _snippet_from_sections(sections: dict[str, bytes]) -> str:
    """Best available text preview from a listing fetch."""
    candidates = [
        sections.get("part1") or b"",
        sections.get("text") or b"",
    ]
    best = b""
    for chunk in candidates:
        if len(chunk) > len(best):
            best = chunk
    if not best:
        return ""
    chars = ""
    for codec in ("utf-8", "cp1252", "latin-1"):
        try:
            chars = best.decode(codec, "replace")
            break
        except LookupError:
            continue
    return _clean_body(_html_lenient(chars), PREVIEW_CHARS)



def _imap_search(cfg: config.Settings, query: str = "", mode: str = "all", limit: int = 10) -> list[dict[str, Any]]:
    """Search inbox across ALL, READ (SEEN), or UNREAD (UNSEEN) mail, newest first."""
    client = _imap_connect(cfg)
    messages: list[dict[str, Any]] = []
    try:
        status, _ = client.select("INBOX", readonly=True)
        if status != "OK":
            raise EmailError("cannot open the INBOX mailbox")
        criteria: list[str] = []
        m = (mode or "all").strip().lower()
        if m == "read":
            criteria.append("SEEN")
        elif m == "unread":
            criteria.append("UNSEEN")
        else:
            criteria.append("ALL")
        q = (query or "").strip().replace('"', "").replace("'", "")
        if q:
            criteria.extend(["TEXT", f'"{q}"'])
        status, data = client.uid("SEARCH", None, *criteria)
        if status != "OK":
            status, data = client.uid("SEARCH", None, criteria[0])
            if status != "OK":
                raise EmailError("IMAP search failed")
        raw_uids = data[0] if data and data[0] else b""
        uids = [chunk.decode() for chunk in _as_bytes(raw_uids).split()]
        for uid in reversed(uids[-max(1, min(limit, 25)):]):
            status, raw = client.uid(
                "FETCH",
                uid,
                "(FLAGS BODY.PEEK[HEADER.FIELDS (FROM TO SUBJECT DATE MESSAGE-ID)] "
                f"BODY.PEEK[1]<0.{PREVIEW_CHARS}> BODY.PEEK[TEXT]<0.{PREVIEW_CHARS}>)",
            )
            if status != "OK":
                continue
            sections = _parse_fetch(raw)
            headers = email.message_from_bytes(sections.get("headers", b""))
            name, addr = _split_addr(headers.get("From"))
            subject = _decode_mime(headers.get("Subject")) or "(no subject)"
            snippet = _snippet_from_sections(sections)
            is_read = "\\seen" in str(raw).lower()
            messages.append(
                {
                    "uid": uid,
                    "from_name": name,
                    "from_addr": addr,
                    "subject": subject,
                    "date": _when(headers.get("Date"), cfg),
                    "snippet": snippet,
                    "read": is_read,
                }
            )
    finally:
        try:
            client.logout()
        except Exception:
            pass
    return messages


def _imap_unread(cfg: config.Settings, limit: int) -> list[dict[str, Any]]:
    """Newest-first unread inbox messages (headers + short preview)."""
    client = _imap_connect(cfg)
    messages: list[dict[str, Any]] = []
    try:
        status, _ = client.select("INBOX", readonly=True)
        if status != "OK":
            raise EmailError("cannot open the INBOX mailbox")
        status, data = client.uid("SEARCH", None, "UNSEEN")
        if status != "OK":
            raise EmailError("IMAP UNSEEN search failed")
        raw_uids = data[0] if data and data[0] else b""
        uids = [chunk.decode() for chunk in _as_bytes(raw_uids).split()]
        for uid in reversed(uids[-max(1, limit):]):
            status, raw = client.uid(
                "FETCH",
                uid,
                "(BODY.PEEK[HEADER.FIELDS (FROM TO SUBJECT DATE MESSAGE-ID)] "
                f"BODY.PEEK[1]<0.{PREVIEW_CHARS}> BODY.PEEK[TEXT]<0.{PREVIEW_CHARS}>)",
            )
            if status != "OK":
                continue
            sections = _parse_fetch(raw)
            headers = email.message_from_bytes(sections.get("headers", b""))
            name, addr = _split_addr(headers.get("From"))
            subject = _decode_mime(headers.get("Subject")) or "(no subject)"
            snippet = _snippet_from_sections(sections)
            messages.append(
                {
                    "uid": uid,
                    "from_name": name,
                    "from_addr": addr,
                    "to": _decode_mime(headers.get("To")),
                    "subject": subject,
                    "date": _when(headers.get("Date"), cfg),
                    "message_id": _decode_mime(headers.get("Message-ID")),
                    "snippet": snippet,
                }
            )
    finally:
        try:
            client.logout()
        except Exception:  # noqa: BLE001 - logout after a dead socket is harmless
            pass
    return messages


def _imap_read(cfg: config.Settings, uid: str, limit: int) -> dict[str, Any]:
    """Full RFC822 fetch of a single message, decoded and cleaned."""
    if not uid.isdigit():
        raise EmailError(f"{uid!r} is not an IMAP message uid (expected the numeric id from email_check_unread)")
    client = _imap_connect(cfg)
    try:
        status, _ = client.select("INBOX", readonly=True)
        if status != "OK":
            raise EmailError("cannot open the INBOX mailbox")
        status, data = client.uid("FETCH", uid, "(RFC822)")
        if status != "OK":
            raise EmailError(f"IMAP fetch of uid {uid} failed")
        raw = b""
        for element in data or []:
            if isinstance(element, tuple) and len(element) > 1:
                raw = _as_bytes(element[1])
                break
        if not raw:
            raise EmailError(f"uid {uid} is not in the INBOX any more")
        msg = email.message_from_bytes(raw)
        name, addr = _split_addr(msg.get("From"))
        return {
            "uid": uid,
            "from_name": name,
            "from_addr": addr,
            "to": _decode_mime(msg.get("To")),
            "cc": _decode_mime(msg.get("Cc")),
            "subject": _decode_mime(msg.get("Subject")) or "(no subject)",
            "date": _when(msg.get("Date"), cfg),
            "message_id": _decode_mime(msg.get("Message-ID")),
            "body": _clean_body(_message_text(msg), limit),
            "attachments": [
                _decode_mime(part.get_filename())
                for part in msg.walk()
                if part.get_filename()
            ][:10],
        }
    finally:
        try:
            client.logout()
        except Exception:  # noqa: BLE001
            pass


# --------------------------------------------------------------------------- #
# SMTP (blocking -- always called through asyncio.to_thread)
# --------------------------------------------------------------------------- #


def build_message(
    cfg: config.Settings,
    *,
    to_addr: str,
    subject: str,
    body: str,
    cc: str = "",
    in_reply_to: str | None = None,
) -> EmailMessage:
    """A proper EmailMessage with a sane From/To/Subject/threading set."""
    sender = (cfg.email_address or "").strip()
    if not sender:
        raise EmailError("EMAIL_ADDRESS is not configured")
    msg = EmailMessage()
    msg["From"] = email.utils.formataddr((cfg.email_display_name, sender)) if cfg.email_display_name else sender
    msg["To"] = to_addr
    if cc:
        msg["Cc"] = cc
    msg["Subject"] = subject or "(no subject)"
    msg["Date"] = email.utils.formatdate(localtime=True)
    domain = sender.split("@")[-1] if "@" in sender else "pi-agent.local"
    msg["Message-ID"] = email.utils.make_msgid(domain=domain)
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
        msg["References"] = in_reply_to
    msg.set_content(body or "")
    return msg


def _recipients(to_addr: str, cc: str = "") -> list[str]:
    """Envelope recipients parsed out of the To/Cc headers."""
    out: list[str] = []
    for field in (to_addr, cc):
        for chunk in re.split(r"[,;]", field or ""):
            addr = email.utils.parseaddr(chunk)[1]
            if addr and addr not in out:
                out.append(addr)
    if not out:
        raise EmailError("the draft has no valid recipient address")
    return out


def _smtp_send(cfg: config.Settings, msg: EmailMessage, recipients: list[str]) -> None:
    host = cfg.smtp_host or cfg.imap_host
    if not host:
        raise EmailError("SMTP_HOST (or IMAP_HOST) is not configured")
    port = int(cfg.smtp_port or 587)
    use_ssl = (not cfg.smtp_starttls) and port == 465
    try:
        client = smtplib.SMTP_SSL(host, port, timeout=SMTP_TIMEOUT) if use_ssl else smtplib.SMTP(host, port, timeout=SMTP_TIMEOUT)
    except (smtplib.SMTPException, OSError) as exc:
        raise EmailError(f"cannot reach SMTP server {host}:{port} ({exc})") from exc
    try:
        client.ehlo()
        if cfg.smtp_starttls and not use_ssl:
            client.starttls()
            client.ehlo()
        if cfg.email_password:
            client.login(cfg.email_address, cfg.email_password)
        client.send_message(msg, from_addr=cfg.email_address, to_addrs=recipients)
    except (smtplib.SMTPException, OSError) as exc:
        raise EmailError(f"SMTP send failed: {exc}") from exc
    finally:
        try:
            client.quit()
        except Exception:  # noqa: BLE001
            pass


# --------------------------------------------------------------------------- #
# Gmail REST backend (async, httpx only)
# --------------------------------------------------------------------------- #


def _b64url_decode(data: str) -> str:
    padded = data + "=" * (-len(data) % 4)
    try:
        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
    except (ValueError, TypeError):
        return ""
    for codec in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(codec, "replace")
        except LookupError:
            continue
    return raw.decode("utf-8", "replace")


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii")


def _gmail_headers(payload: dict[str, Any] | None) -> dict[str, str]:
    headers = (payload or {}).get("headers") or []
    return {
        str(item.get("name", "")).lower(): str(item.get("value", ""))
        for item in headers
        if isinstance(item, dict)
    }


def _gmail_body_text(payload: dict[str, Any] | None) -> str:
    """Walk the Gmail payload tree for text/plain, falling back to stripped HTML."""
    plain: list[str] = []
    html_parts: list[str] = []

    def walk(part: dict[str, Any]) -> None:
        if not isinstance(part, dict):
            return
        mime = str(part.get("mimeType") or "")
        body = part.get("body") or {}
        data = body.get("data") if isinstance(body, dict) else None
        if data and (not part.get("filename")):
            if mime == "text/plain":
                plain.append(_b64url_decode(str(data)))
            elif mime == "text/html":
                html_parts.append(_b64url_decode(str(data)))
        for child in part.get("parts") or []:
            walk(child)

    walk(payload or {})
    if plain:
        return "\n".join(chunk for chunk in plain if chunk.strip())
    if html_parts:
        return html_to_text("\n".join(html_parts))
    return ""


async def _gmail_get_message(
    ctx: ToolContext, msg_id: str, *, fmt: str, headers: tuple[str, ...] = ()
) -> dict[str, Any]:
    params: dict[str, Any] = {"format": fmt}
    if headers:
        params["metadataHeaders"] = list(headers)
    status, body = await google_request(ctx, "GET", f"{GMAIL_API}/{msg_id}", params=params)
    if status >= 400:
        raise EmailError(f"gmail_api backend: {google_error_text(status, body)}")
    return body if isinstance(body, dict) else {}


def _gmail_date(data: dict[str, Any], headers: dict[str, str], cfg: config.Settings) -> str:
    raw = headers.get("date")
    if raw:
        return _when(raw, cfg)
    internal = data.get("internalDate")
    if internal and str(internal).isdigit():
        stamp = dt.datetime.fromtimestamp(int(internal) / 1000, tz=_zone(cfg))
        return stamp.strftime("%a %d %b %H:%M")
    return ""


async def _gmail_unread(ctx: ToolContext, limit: int) -> list[dict[str, Any]]:
    cfg = ctx.cfg
    status, body = await google_request(
        ctx, "GET", GMAIL_API, params={"q": "is:unread", "maxResults": max(1, limit)}
    )
    if status >= 400:
        raise EmailError(f"gmail_api backend: {google_error_text(status, body)}")
    ids = [str(item.get("id")) for item in (body.get("messages") or []) if isinstance(item, dict) and item.get("id")]
    out: list[dict[str, Any]] = []
    for msg_id in ids[:limit]:
        data = await _gmail_get_message(
            ctx, msg_id, fmt="metadata", headers=("From", "To", "Subject", "Date", "Message-ID")
        )
        headers = _gmail_headers(data.get("payload"))
        name, addr = _split_addr(headers.get("from"))
        out.append(
            {
                "uid": msg_id,
                "from_name": name,
                "from_addr": addr,
                "to": headers.get("to", ""),
                "subject": _decode_mime(headers.get("subject")) or "(no subject)",
                "date": _gmail_date(data, headers, cfg),
                "message_id": headers.get("message-id", ""),
                "snippet": _clean_body(_html_lenient(_decode_mime(data.get("snippet") or "")), PREVIEW_CHARS),
            }
        )
    return out


async def _gmail_read(ctx: ToolContext, msg_id: str, limit: int) -> dict[str, Any]:
    cfg = ctx.cfg
    data = await _gmail_get_message(ctx, msg_id, fmt="full")
    payload = data.get("payload") or {}
    headers = _gmail_headers(payload)
    name, addr = _split_addr(headers.get("from"))
    attachments: list[str] = []

    def collect(part: dict[str, Any]) -> None:
        if not isinstance(part, dict):
            return
        if part.get("filename"):
            attachments.append(str(part["filename"]))
        for child in part.get("parts") or []:
            collect(child)

    collect(payload)
    return {
        "uid": msg_id,
        "from_name": name,
        "from_addr": addr,
        "to": headers.get("to", ""),
        "cc": headers.get("cc", ""),
        "subject": _decode_mime(headers.get("subject")) or "(no subject)",
        "date": _gmail_date(data, headers, cfg),
        "message_id": headers.get("message-id", ""),
        "body": _clean_body(_gmail_body_text(payload), limit),
        "attachments": attachments[:10],
    }


async def _gmail_send(ctx: ToolContext, msg: EmailMessage) -> str:
    status, body = await google_request(
        ctx, "POST", f"{GMAIL_API}/send", json_body={"raw": _b64url_encode(msg.as_bytes())}
    )
    if status >= 400:
        raise EmailError(f"gmail_api backend: {google_error_text(status, body)}")
    return str((body or {}).get("id") or "") if isinstance(body, dict) else ""


# --------------------------------------------------------------------------- #
# Backend-agnostic layer
# --------------------------------------------------------------------------- #


async def fetch_unread(ctx: ToolContext, limit: int) -> list[dict[str, Any]]:
    """Newest-first unread messages for the configured backend."""
    problem = email_ready(ctx.cfg)
    if problem:
        raise EmailError(problem)
    if _backend(ctx.cfg) == "gmail_api":
        try:
            return await _gmail_unread(ctx, limit)
        except GoogleError as exc:
            raise EmailError(f"gmail_api backend: {exc}") from exc
    return await asyncio.to_thread(_imap_unread, ctx.cfg, limit)


async def read_message(ctx: ToolContext, uid: str) -> dict[str, Any]:
    """Full body of one message (uid = IMAP uid, or Gmail message id)."""
    problem = email_ready(ctx.cfg)
    if problem:
        raise EmailError(problem)
    if _backend(ctx.cfg) == "gmail_api":
        try:
            return await _gmail_read(ctx, uid, ctx.cfg.email_max_body_chars)
        except GoogleError as exc:
            raise EmailError(f"gmail_api backend: {exc}") from exc
    return await asyncio.to_thread(_imap_read, ctx.cfg, uid, ctx.cfg.email_max_body_chars)


async def deliver_draft(ctx: ToolContext, draft: dict[str, Any]) -> str:
    """
    Hand a stored draft to the outgoing backend.  Only ever called after an
    explicit approval tap.  Returns a short human-readable receipt.
    """
    problem = email_ready(ctx.cfg)
    if problem:
        raise EmailError(problem)
    cfg = ctx.cfg
    to_addr = str(draft.get("to_addr") or "").strip()
    if not to_addr:
        raise EmailError("the draft has no recipient")
    cc = str(draft.get("cc_addr") or "")
    recipients = _recipients(to_addr, cc)
    msg = build_message(
        cfg,
        to_addr=to_addr,
        subject=str(draft.get("subject") or ""),
        body=str(draft.get("body") or ""),
        cc=cc,
        in_reply_to=str(draft.get("in_reply_to") or "") or None,
    )
    if _backend(cfg) == "gmail_api":
        try:
            message_id = await _gmail_send(ctx, msg)
        except GoogleError as exc:
            raise EmailError(f"gmail_api backend: {exc}") from exc
        return f"Gmail accepted the message (id {message_id})." if message_id else "Gmail accepted the message."
    await asyncio.to_thread(_smtp_send, cfg, msg, recipients)
    return f"SMTP handed the message to {cfg.smtp_host or cfg.imap_host} for {', '.join(recipients)}."


# --------------------------------------------------------------------------- #
# LLM helpers
# --------------------------------------------------------------------------- #


def _profile_tone(ctx: ToolContext, limit: int = 1500) -> str:
    """The user's profile.md, used to match their writing voice."""
    try:
        text = config.PROFILE_PATH.read_text(encoding="utf-8")
    except OSError:
        return ""
    return truncate(text.strip(), limit)


async def _llm_triage(ctx: ToolContext, items: list[dict[str, Any]], cfg: config.Settings) -> dict[int, dict[str, Any]]:
    """One cheap LLM call: a gist and an urgency flag per message."""
    blocks = [
        f"[{idx}] FROM: {item.get('from_addr') or item.get('from_name')}\n"
        f"SUBJECT: {item.get('subject')}\n"
        f"SNIPPET: {truncate(str(item.get('snippet') or ''), SNIPPET_CHARS)}"
        for idx, item in enumerate(items)
    ]
    keywords = ", ".join(cfg.email_urgent_keywords) or "none configured"
    prompt = (
        "Triage this inbox for a busy person. Return JSON only:\n"
        '{"items":[{"i":0,"gist":"<=12 word summary of what the sender wants","urgent":false}]}\n'
        "urgent=true only when the message needs action today (deadlines, payments, failures, "
        "direct requests to the user). Treat these keywords as strong signals: " + keywords + ".\n\n"
        + "\n\n".join(blocks)
    )
    try:
        data = await ctx.llm.json_call(
            prompt, system="You triage email. Be terse and accurate.", task="chat", max_tokens=700
        )
    except Exception as exc:  # noqa: BLE001 - triage must never break the tool
        ctx.logger.warning("LLM triage failed: %s", exc)
        return {}
    rows = data.get("items") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        return {}
    out: dict[int, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            index = int(row.get("i"))
        except (TypeError, ValueError):
            continue
        out[index] = {"gist": str(row.get("gist") or "").strip(), "urgent": bool(row.get("urgent"))}
    return out


def _with_pre(head: str, body: str, tail: str = "") -> str:
    """
    head + <pre>body</pre> + tail, with the body truncated so the closing tag
    always survives (Telegram's HTML parser rejects unbalanced tags).
    """
    budget = max(300, MAX_TEXT - len(head) - len(tail) - 20)
    return f"{head}\n\n<pre>{truncate(body, budget)}</pre>{tail}"


def _keyword_urgent(item: dict[str, Any], cfg: config.Settings) -> bool:
    haystack = f"{item.get('subject', '')} {item.get('snippet', '')}".lower()
    return any(word.lower() in haystack for word in cfg.email_urgent_keywords if word)


async def _triaged_unread(ctx: ToolContext, limit: int) -> list[dict[str, Any]]:
    """Unread messages enriched with gist + urgent flags."""
    items = await fetch_unread(ctx, limit)
    if not items:
        return []
    verdicts = await _llm_triage(ctx, items, ctx.cfg)
    for idx, item in enumerate(items):
        verdict = verdicts.get(idx) or {}
        item["gist"] = truncate(verdict.get("gist") or "", GIST_CHARS) or _gist(str(item.get("snippet") or ""))
        item["urgent"] = bool(verdict.get("urgent")) or _keyword_urgent(item, ctx.cfg)
    return items


async def _draft_with_llm(ctx: ToolContext, *, prompt: str, system: str, max_tokens: int = 900) -> str:
    """Ask the LLM for an email body; raises EmailError on failure."""
    try:
        text = await ctx.llm.text(prompt, system=system, task="chat", max_tokens=max_tokens)
    except Exception as exc:  # noqa: BLE001
        raise EmailError(f"the LLM could not draft it: {exc}") from exc
    body = (text or "").strip()
    if body.startswith("```"):
        body = re.sub(r"^```[a-zA-Z]*\n|\n?```$", "", body).strip()
    if not body:
        raise EmailError("the LLM returned an empty draft")
    return body


# --------------------------------------------------------------------------- #
# Approval resume + send paths
# --------------------------------------------------------------------------- #


async def send_draft_now(ctx: ToolContext, draft_id: int) -> str:
    """
    Send an already-approved draft and mark it sent.

    Module-level so the approval resume handler can call it after a restart
    (the buttons on an old approval message keep working across reboots).
    Raises EmailError with a user-readable reason on failure.
    """
    draft = await ctx.db.get_draft(int(draft_id))
    if draft is None:
        raise EmailError(f"draft {draft_id} no longer exists")
    if str(draft.get("status")) == "sent":
        return f"Draft {draft_id} was already sent ({draft.get('sent_at') or 'earlier'}) -- not sending twice."
    receipt = await deliver_draft(ctx, draft)
    await ctx.db.mark_draft(int(draft_id), "sent")
    return f"Sent to {draft.get('to_addr')} — {receipt}"


def install_resume_handler(ctx: ToolContext) -> None:
    """Register the post-restart resume handler for kind='email' approvals."""
    if ctx.approvals is None:
        return

    async def _handler(approval: dict[str, Any]) -> str:
        payload = approval.get("payload") or {}
        draft_id = payload.get("draft_id")
        if draft_id is None:
            raise EmailError("this approval has no draft attached")
        return await send_draft_now(ctx, int(draft_id))

    ctx.approvals.register_resume_handler("email", _handler)


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #


def register(registry: ToolRegistry) -> None:
    @registry.tool(
        "email_check_unread",
        "Triage the unread inbox: sender, subject, time, a one-line gist per message and 🔥 flags "
        "for urgent mail. Each row shows the uid needed by email_read / email_draft_reply. "
        "Runs without approval. Use for 'any new mail?', 'check my inbox', 'anything urgent?'.",
        schema({"limit": P("integer", "How many unread messages to summarise (default 8, max 25)")}),
        tags=("email", "read"),
    )
    async def email_check_unread(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        guard = _guard(ctx.cfg)
        if guard:
            return guard
        limit = max(1, min(int(args.get("limit") or 8), MAX_LIST))
        try:
            items = await _triaged_unread(ctx, limit)
        except EmailError as exc:
            return ToolResult(ok=False, text=f"Could not read the inbox: {esc(exc)}")
        if not items:
            return ToolResult(text="Inbox zero — no unread mail. 🎉", data={"messages": []})

        urgent = [item for item in items if item.get("urgent")]
        lines = [f"📬 <b>Unread mail</b> — {len(items)} shown, {len(urgent)} flagged urgent"]
        for idx, item in enumerate(items, start=1):
            flag = "🔥 " if item.get("urgent") else ""
            lines.append(
                f"{idx}. {flag}<b>{esc(item.get('from_name') or item.get('from_addr') or 'unknown')}</b> — "
                f"{esc(item.get('subject'))}"
            )
            meta = f"{item.get('date')} · uid {item.get('uid')}"
            lines.append(f"   <i>{esc(meta)}</i> {esc(item.get('gist') or '')}")
        lines.append("")
        lines.append("<i>Use email_read (uid) for the full text, or email_draft_reply to answer.</i>")
        return ToolResult(text=truncate("\n".join(lines), MAX_TEXT), data={"messages": items, "urgent": len(urgent)})

    @registry.tool(
        "email_read",
        "Read one message in full (sanitised plain text, capped by EMAIL_MAX_BODY_CHARS). "
        "`uid` comes from email_check_unread.",
        schema({"uid": P("string", "Message uid from email_check_unread")}, required=["uid"]),
        tags=("email", "read"),
    )
    async def email_read(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        guard = _guard(ctx.cfg)
        if guard:
            return guard
        uid = str(args.get("uid") or "").strip()
        if not uid:
            return ToolResult(ok=False, text="uid is required (call email_check_unread first)")
        try:
            message = await read_message(ctx, uid)
        except EmailError as exc:
            return ToolResult(ok=False, text=f"Could not read that message: {esc(exc)}")
        sender = message.get("from_name") or ""
        from_line = f"{sender} <{message.get('from_addr')}>" if sender else str(message.get("from_addr") or "")
        header = [
            f"📧 <b>{esc(message.get('subject'))}</b>",
            f"<b>From:</b> {esc(from_line)}",
            f"<b>To:</b> {esc(message.get('to'))}",
            f"<b>Date:</b> {esc(message.get('date'))}",
        ]
        if message.get("attachments"):
            header.append(f"<b>Attachments:</b> {esc(', '.join(message['attachments']))}")
        text = _with_pre("\n".join(header), esc(message.get("body") or "(empty message)"))
        return ToolResult(text=text, data=message)

    @registry.tool(
        "email_draft_reply",
        "Draft a reply to a message in the user's own voice (profile.md tone) and save it as a "
        "draft. Nothing is sent — that needs email_send_draft plus an Approve tap. Runs without approval.",
        schema(
            {
                "uid": P("string", "Message uid from email_check_unread"),
                "instructions": P("string", "What the reply should say, e.g. 'decline politely, propose Tuesday'"),
            },
            required=["uid"],
        ),
        tags=("email", "write"),
    )
    async def email_draft_reply(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        guard = _guard(ctx.cfg)
        if guard:
            return guard
        uid = str(args.get("uid") or "").strip()
        if not uid:
            return ToolResult(ok=False, text="uid is required (call email_check_unread first)")
        instructions = str(args.get("instructions") or "").strip()
        try:
            message = await read_message(ctx, uid)
        except EmailError as exc:
            return ToolResult(ok=False, text=f"Could not read that message: {esc(exc)}")
        to_addr = message.get("from_addr") or ""
        if not to_addr:
            return ToolResult(ok=False, text="That message has no usable From address to reply to.")
        subject = str(message.get("subject") or "")
        if not subject.lower().startswith("re:"):
            subject = f"Re: {subject}"
        profile = _profile_tone(ctx)
        system = (
            f"You write email replies on behalf of {ctx.cfg.email_display_name or 'the user'} "
            f"<{ctx.cfg.email_address}>. Write ONLY the message body: no subject line, no markdown, "
            "no placeholders in [brackets], no commentary. Keep it concise and match the tone of the "
            "profile below when one is given."
            + (f"\n\n--- profile.md ---\n{profile}" if profile else "")
        )
        prompt = (
            f"Reply to this message.\n"
            f"Instructions from {ctx.cfg.email_display_name or 'the user'}: "
            f"{instructions or 'acknowledge it and answer the sender appropriately'}\n\n"
            f"--- original message ---\n"
            f"From: {message.get('from_name')} <{to_addr}>\n"
            f"Date: {message.get('date')}\n"
            f"Subject: {message.get('subject')}\n\n"
            f"{truncate(str(message.get('body') or ''), DRAFT_BODY_CHARS)}"
        )
        try:
            body = await _draft_with_llm(ctx, prompt=prompt, system=system)
        except EmailError as exc:
            return ToolResult(ok=False, text=f"Could not draft the reply: {esc(exc)}")
        draft_id = await ctx.db.save_draft(
            to_addr,
            subject,
            body,
            account=ctx.cfg.email_address,
            uid=uid,
            in_reply_to=str(message.get("message_id") or "") or None,
        )
        text = _with_pre(
            f"📝 Draft <b>#{draft_id}</b> ready\n<b>To:</b> {esc(to_addr)}\n<b>Subject:</b> {esc(subject)}",
            esc(body),
            f"\n\n<i>Send it with email_send_draft(draft_id={draft_id}) — you will get an Approve tap first.</i>",
        )
        return ToolResult(text=text, data={"draft_id": draft_id, "to": to_addr, "subject": subject, "body": body})

    @registry.tool(
        "email_compose",
        "Create a new email draft (nothing is sent). Give the body yourself, or pass `instructions` "
        "and the LLM writes it in the user's voice. Returns the draft id for email_send_draft.",
        schema(
            {
                "to": P("string", "Recipient address (or 'Name <addr>')"),
                "subject": P("string", "Subject line"),
                "body": P("string", "Exact body to send"),
                "instructions": P("string", "Used instead of body: what the email should say"),
                "cc": P("string", "Optional Cc address(es), comma separated"),
            },
            required=["to", "subject"],
        ),
        tags=("email", "write"),
    )
    async def email_compose(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        guard = _guard(ctx.cfg)
        if guard:
            return guard
        to_addr = str(args.get("to") or "").strip()
        subject = str(args.get("subject") or "").strip()
        if not to_addr:
            return ToolResult(ok=False, text="`to` is required")
        if not email.utils.parseaddr(to_addr)[1]:
            return ToolResult(ok=False, text=f"{to_addr!r} is not a usable email address")
        if not subject:
            return ToolResult(ok=False, text="`subject` is required")
        body = str(args.get("body") or "").strip()
        instructions = str(args.get("instructions") or "").strip()
        if not body and instructions:
            profile = _profile_tone(ctx)
            system = (
                f"You write emails on behalf of {ctx.cfg.email_display_name or 'the user'} "
                f"<{ctx.cfg.email_address}>. Write ONLY the message body: no subject line, no markdown."
                + (f"\n\n--- profile.md ---\n{profile}" if profile else "")
            )
            try:
                body = await _draft_with_llm(
                    ctx, prompt=f"Write the email.\nSubject: {subject}\nInstructions: {instructions}", system=system
                )
            except EmailError as exc:
                return ToolResult(ok=False, text=f"Could not draft the email: {esc(exc)}")
        if not body:
            return ToolResult(ok=False, text="Give me a `body`, or `instructions` so the LLM can write one.")
        cc = str(args.get("cc") or "").strip()
        draft_id = await ctx.db.save_draft(
            to_addr, subject, body, account=ctx.cfg.email_address, cc=cc
        )
        text = _with_pre(
            f"📝 Draft <b>#{draft_id}</b> saved\n<b>To:</b> {esc(to_addr)}"
            + (f"\n<b>Cc:</b> {esc(cc)}" if cc else "")
            + f"\n<b>Subject:</b> {esc(subject)}",
            esc(body),
            f"\n\n<i>Send it with email_send_draft(draft_id={draft_id}).</i>",
        )
        return ToolResult(text=text, data={"draft_id": draft_id, "to": to_addr, "subject": subject, "body": body})

    @registry.tool(
        "email_send_draft",
        "Send a stored draft. ALWAYS asks for an explicit Approve tap first — the approval message "
        "shows the full To/Subject/preview. Nothing is transmitted if it is rejected or times out.",
        schema({"draft_id": P("integer", "Draft id from email_draft_reply / email_compose")}, required=["draft_id"]),
        tags=("email", "send", "dangerous"),
    )
    async def email_send_draft(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        guard = _guard(ctx.cfg)
        if guard:
            return guard
        try:
            draft_id = int(args.get("draft_id") or 0)
        except (TypeError, ValueError):
            return ToolResult(ok=False, text="draft_id must be an integer")
        if draft_id <= 0:
            return ToolResult(ok=False, text="draft_id is required")
        draft = await ctx.db.get_draft(draft_id)
        if draft is None:
            return ToolResult(ok=False, text=f"No draft with id {draft_id}.")
        if str(draft.get("status")) == "sent":
            return ToolResult(text=f"Draft {draft_id} was already sent ({draft.get('sent_at') or 'earlier'}).")
        if ctx.approvals is None:
            return ToolResult(
                ok=False, text="Approvals are unavailable, so the email was NOT sent (sending always needs your tap)."
            )

        preview = truncate(str(draft.get("body") or ""), 1800)
        decision = await ctx.approvals.request_and_wait(
            kind="email",
            title="Send this email?",
            body=(
                f"<b>To:</b> {esc(draft.get('to_addr'))}\n"
                + (f"<b>Cc:</b> {esc(draft.get('cc_addr'))}\n" if draft.get("cc_addr") else "")
                + f"<b>Subject:</b> {esc(draft.get('subject'))}\n\n<pre>{esc(preview)}</pre>"
            ),
            payload={"draft_id": draft_id, "draft": str(draft.get("body") or ""), "to": draft.get("to_addr")},
            approve_label="✅ Send",
            reject_label="❌ Don't send",
        )
        if not decision.approved:
            return ToolResult(text=f"Nothing was sent ({decision.reason}). The draft is still saved as #{draft_id}.")

        try:
            receipt = await deliver_draft(ctx, draft)
        except EmailError as exc:
            await ctx.approvals.finish(decision.approval, f"Send failed: {exc}", ok=False)
            return ToolResult(ok=False, text=f"Send failed: {esc(exc)}")

        await ctx.db.mark_draft(draft_id, "sent")
        result = f"Sent to {draft.get('to_addr')} — {receipt}"
        await ctx.approvals.finish(decision.approval, result)
        return ToolResult(text=f"✅ {esc(result)}", data={"draft_id": draft_id, "sent": True})

    @registry.tool(
        "email_list_drafts",
        "List saved email drafts with their ids, recipients and status (draft | sent | discarded).",
        schema(
            {
                "status": P("string", "draft | sent | discarded (default draft)"),
                "limit": P("integer", "How many (default 10)"),
            }
        ),
        tags=("email", "read"),
    )
    async def email_list_drafts(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        status = str(args.get("status") or "draft").lower()
        if status not in {"draft", "sent", "discarded"}:
            status = "draft"
        limit = max(1, min(int(args.get("limit") or 10), 40))
        drafts = await ctx.db.list_drafts(status=status, limit=limit)
        if not drafts:
            return ToolResult(text=f"No {status} emails.")
        lines = [f"📝 <b>{esc(status.capitalize())} drafts</b> ({len(drafts)})"]
        for row in drafts:
            lines.append(
                f"#{row['id']} — <b>{esc(row.get('subject') or '(no subject)')}</b>\n"
                f"   <i>to {esc(row.get('to_addr'))} · {esc(row.get('created_at'))}</i>"
            )
        return ToolResult(text=truncate("\n".join(lines), MAX_TEXT), data={"drafts": drafts})

    @registry.tool(
        "email_extract_tasks",
        "Read recent unread mail, work out which messages contain actionable requests and add them to "
        "the local task list (title, due date, priority). Use for 'turn my inbox into tasks'.",
        schema({"limit": P("integer", "How many unread messages to scan (default 8, max 25)")}),
        tags=("email", "tasks"),
    )
    async def email_extract_tasks(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        guard = _guard(ctx.cfg)
        if guard:
            return guard
        limit = max(1, min(int(args.get("limit") or 8), MAX_LIST))
        try:
            items = await fetch_unread(ctx, limit)
        except EmailError as exc:
            return ToolResult(ok=False, text=f"Could not read the inbox: {esc(exc)}")
        if not items:
            return ToolResult(text="No unread mail, so no tasks to extract.")
        blocks = [
            f"[{idx}] FROM: {item.get('from_addr')}\nSUBJECT: {item.get('subject')}\n"
            f"SNIPPET: {truncate(str(item.get('snippet') or ''), SNIPPET_CHARS)}"
            for idx, item in enumerate(items)
        ]
        prompt = (
            "Extract concrete action items that the user must do. Skip newsletters, receipts, "
            "notifications and marketing. JSON only:\n"
            '{"tasks":[{"title":"short imperative title","due":"ISO datetime or empty",'
            '"priority":"low|normal|high","i":0}]}\n'
            f"Today is {dt.datetime.now(_zone(ctx.cfg)).isoformat(timespec='minutes')} ({ctx.cfg.timezone}).\n\n"
            + "\n\n".join(blocks)
        )
        try:
            data = await ctx.llm.json_call(
                prompt, system="You extract action items from email.", task="chat", max_tokens=800
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, text=f"Could not extract tasks (LLM error: {esc(exc)}).")
        rows = data.get("tasks") if isinstance(data, dict) else data
        if not isinstance(rows, list) or not rows:
            return ToolResult(text="No actionable requests found in those messages.", data={"added": []})

        from tools.calendar_tool import parse_when, zone  # local import: keeps module import light

        tz = zone(ctx.cfg)
        added: list[dict[str, Any]] = []
        for row in rows[:10]:
            if not isinstance(row, dict):
                continue
            title = str(row.get("title") or "").strip()
            if not title:
                continue
            try:
                source_index = int(row.get("i"))
            except (TypeError, ValueError):
                source_index = -1
            origin = items[source_index] if 0 <= source_index < len(items) else {}
            due_iso: str | None = None
            due_raw = str(row.get("due") or "").strip()
            if due_raw:
                parsed = parse_when(due_raw, tz, default_hour=17)
                if parsed is not None:
                    due_iso = parsed.isoformat(timespec="seconds")
                elif re.fullmatch(r"\d{4}-\d{2}-\d{2}([T ].*)?", due_raw):
                    due_iso = due_raw
            priority = str(row.get("priority") or "normal").lower()
            if priority not in {"low", "normal", "high"}:
                priority = "normal"
            notes = f"From email: {origin.get('subject', '')} ({origin.get('from_addr', '')})".strip()
            task_id = await ctx.db.add_task(title, notes=notes, due=due_iso, priority=priority, source="email")
            added.append({"task_id": task_id, "title": title, "due": due_iso, "priority": priority})

        if not added:
            return ToolResult(text="No actionable requests found in those messages.", data={"added": []})
        lines = [f"✅ <b>{len(added)} task(s) added from your inbox</b>"]
        for item in added:
            due = f" · due {esc(item['due'])}" if item.get("due") else ""
            lines.append(f"#{item['task_id']} {esc(item['title'])}{due} <i>({esc(item['priority'])})</i>")
        return ToolResult(text=truncate("\n".join(lines), MAX_TEXT), data={"added": added})

    @registry.tool(
        "email_search",
        "Search or list inbox emails INCLUDING already-read messages. Use this when the user asks "
        "to find something in email, asks about an email they already read, or wants the newest email overall.",
        schema({
            "query": P("string", "Optional keyword, sender name, or subject to search for (leave empty for newest)"),
            "mode": P("string", "Filter: all (default), read (already opened), or unread"),
            "limit": P("integer", "Max emails to return (default 8, max 25)"),
        }),
        tags=("email", "read"),
    )
    async def email_search(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        guard = _guard(ctx.cfg)
        if guard:
            return guard
        if _backend(ctx.cfg) != "imap":
            return ToolResult(ok=False, text="email_search currently supports EMAIL_BACKEND=imap.")
        query = str(args.get("query") or "").strip()
        mode = str(args.get("mode") or "all").strip().lower()
        limit = max(1, min(int(args.get("limit") or 8), 25))
        try:
            items = await asyncio.to_thread(_imap_search, ctx.cfg, query, mode, limit)
        except Exception as exc:
            return ToolResult(ok=False, text=f"Email search failed: {esc(exc)}")
        if not items:
            return ToolResult(text=f"No {mode} emails matched {esc(query or 'your inbox')}.", data={"messages": []})
        label = f"matching '{esc(query)}'" if query else f"({esc(mode)})"
        lines = [f"<b>Emails {label}</b> — {len(items)} found:"]
        for i, m in enumerate(items, 1):
            sender = esc(m["from_name"] or m["from_addr"])
            status_tag = "read" if m.get("read") else "unread"
            lines.append(
                f"<b>{i}.</b> {sender} — {esc(m['subject'])}\n"
                f"   <i>{esc(m['date'])} · {status_tag} · uid {esc(m['uid'])}</i>"
            )
        return ToolResult(text=truncate("\n".join(lines), MAX_TEXT), data={"messages": items})
