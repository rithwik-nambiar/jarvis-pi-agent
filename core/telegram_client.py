"""
core/telegram_client.py -- a deliberately tiny Telegram Bot API client.

Why not python-telegram-bot?  On a Pi Zero 2 W with 512 MB RAM every import is
paid for in RSS, and this harness only needs: long polling, sendMessage,
sendDocument, editMessageText, callback queries and file download.  Plain httpx
covers all of that in ~10 MB of process memory instead of ~45 MB.

Everything here is a thin, typed wrapper around https://api.telegram.org/bot<token>/<method>
with 429/5xx retries, message chunking and HTML escaping helpers.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Sequence

import httpx

import config
from core.utils import chunk_text, esc, human_bytes, truncate

API_ROOT = "https://api.telegram.org"


class TelegramError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


@dataclass
class IncomingMessage:
    kind: str  # text | document | photo | audio | voice | video | command | other
    chat_id: int
    user_id: int
    message_id: int
    text: str = ""
    username: str = ""
    file_id: str = ""
    file_name: str = ""
    file_size: int = 0
    mime: str = ""
    caption: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class IncomingCallback:
    chat_id: int
    user_id: int
    data: str
    callback_id: str
    message_id: int
    raw: dict[str, Any] = field(default_factory=dict)


Update = IncomingMessage | IncomingCallback


def _form_value(value: Any) -> Any:
    """
    Normalise a Bot API parameter for form encoding.

    httpx stringifies nested containers with repr() (single quotes, no JSON), so
    reply_markup, allowed_updates and commands must be json.dumps'ed explicitly
    or Telegram answers "Bad Request: can't parse ... JSON".
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list, tuple)):
        import json

        return json.dumps(value, default=str)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (int, float)):
        return str(value)
    return value


def inline_keyboard(rows: Sequence[Sequence[tuple[str, str]]]) -> dict[str, Any]:
    """
    Build an inline keyboard from [(label, callback_data), ...] rows.

    Callback data is capped at 64 bytes by Telegram; we keep our ids short
    (ap:<12 hex>:approve) and truncate defensively.
    """
    return {
        "inline_keyboard": [
            [{"text": label, "callback_data": data[:64]} for label, data in row] for row in rows if row
        ]
    }


def _prettify_md_for_tg(text: str) -> str:
    """Convert stray Markdown tables, **bold**, and `code` into clean Telegram HTML."""
    import re
    if not text:
        return text
    if "|" in text and "---" in text:
        text = re.sub(r":\s*\|", ":\n\n|", text)
        text = re.sub(r"\|\s*\|\s*", "|\n|", text)
        text = re.sub(r"\|([A-Z])", r"|\n\n\1", text)

    out_lines: list[str] = []
    header_cols: list[str] = []
    in_table = False

    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("|") and line.endswith("|") and line.count("|") >= 3:
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(re.fullmatch(r"[:\- ]+", c or "-") for c in cells):
                in_table = True
                continue
            if not in_table and not header_cols:
                header_cols = cells
                continue
            if len(cells) >= 3 and re.fullmatch(r"\d+", cells[0]):
                num, first, second = cells[0], cells[1], cells[2]
                rest = " · ".join(c for c in cells[3:] if c)
                entry = f"<b>{num}.</b> {first} — {second}"
                if rest:
                    entry += f"\n   <i>{rest}</i>"
                out_lines.append(entry)
            else:
                out_lines.append("• " + " — ".join(c for c in cells if c))
        else:
            if in_table:
                in_table = False
                header_cols = []
                out_lines.append("")
            out_lines.append(raw)

    result = "\n".join(out_lines)
    result = re.sub(r"\*\*([^*\n]+)\*\*", r"<b>\1</b>", result)
    result = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", result)
    result = re.sub(r"\n{3,}", "\n\n", result).strip()
    return result


class TelegramClient:
    def __init__(self, token: str, cfg: config.Settings | None = None, logger: logging.Logger | None = None) -> None:
        self.cfg = cfg or config.SETTINGS
        self.token = token
        self.log = logger or logging.getLogger("telegram")
        self.base = f"{API_ROOT}/bot{token}"
        self.file_base = f"{API_ROOT}/file/bot{token}"
        self._client: httpx.AsyncClient | None = None
        self._send_lock = asyncio.Lock()
        self._last_send = 0.0
        self.me: dict[str, Any] = {}

    # ------------------------------------------------------------------ #
    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(60.0, connect=15.0, read=65.0),
                limits=httpx.Limits(max_connections=6, max_keepalive_connections=3),
                headers={"User-Agent": self.cfg.user_agent},
            )
        try:
            self.me = await self.api("getMe")
            self.log.info("Telegram bot @%s (id %s) ready", self.me.get("username"), self.me.get("id"))
        except TelegramError as exc:
            self.log.error("getMe failed: %s", exc)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    # ------------------------------------------------------------------ #
    async def api(self, method: str, *, files: dict[str, Any] | None = None, retries: int = 3, **params: Any) -> Any:
        """Call a Bot API method, unwrap result, retry on 429/5xx."""
        if self._client is None:
            await self.start()
        assert self._client is not None

        params = {k: _form_value(v) for k, v in params.items() if v is not None}
        last_exc: Exception | None = None

        for attempt in range(1, retries + 1):
            try:
                resp = await self._client.post(f"{self.base}/{method}", data=params or None, files=files)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = TelegramError(f"network error on {method}: {exc}")
                self.log.warning("%s network error (attempt %d/%d): %s", method, attempt, retries, exc)
                await asyncio.sleep(min(20, 2 ** attempt))
                continue

            if resp.status_code == 200:
                body = resp.json()
                if body.get("ok"):
                    return body.get("result")
                desc = body.get("description", "unknown error")
                # Ignore the classic "message is not modified" noise from edits.
                if "not modified" in desc:
                    return None
                raise TelegramError(f"{method}: {desc}")

            try:
                body = resp.json()
                desc = body.get("description", resp.text[:200])
                retry_after = (body.get("parameters") or {}).get("retry_after")
            except Exception:  # noqa: BLE001
                desc, retry_after = resp.text[:200], None

            if resp.status_code == 429:
                wait = float(retry_after or 3)
                self.log.warning("%s rate limited; sleeping %.1fs", method, wait)
                await asyncio.sleep(wait + 0.5)
                last_exc = TelegramError(f"{method}: rate limited", status=429, retry_after=wait)
                continue

            if resp.status_code in (500, 502, 503, 504):
                last_exc = TelegramError(f"{method}: HTTP {resp.status_code} {desc}", status=resp.status_code)
                await asyncio.sleep(min(20, 2 ** attempt))
                continue

            raise TelegramError(f"{method}: HTTP {resp.status_code} {desc}", status=resp.status_code)

        raise last_exc or TelegramError(f"{method} failed")

    # ------------------------------------------------------------------ #
    # Sending
    # ------------------------------------------------------------------ #
    async def _throttle(self) -> None:
        """Respect Bot API limits (~30 messages/second, 20/minute per group)."""
        async with self._send_lock:
            now = asyncio.get_running_loop().time()
            delta = now - self._last_send
            if delta < 0.06:
                await asyncio.sleep(0.06 - delta)
            self._last_send = asyncio.get_running_loop().time()

    async def send_message(
        self,
        chat_id: int,
        text: str,
        *,
        buttons: dict[str, Any] | None = None,
        parse_mode: str = "HTML",
        reply_to: int | None = None,
        silent: bool = False,
        chunk: bool = True,
    ) -> dict[str, Any] | None:
        """Send text, auto-splitting at ~3900 chars; buttons ride the last chunk."""
        if parse_mode == "HTML":
            text = _prettify_md_for_tg(text or "")
        pieces = chunk_text(text or "", self.cfg.telegram_chunk_chars) if chunk else [text or ""]
        if not pieces:
            pieces = [""]
        last: dict[str, Any] | None = None
        for i, piece in enumerate(pieces):
            await self._throttle()
            markup = buttons if i == len(pieces) - 1 else None
            try:
                last = await self.api(
                    "sendMessage",
                    chat_id=chat_id,
                    text=piece or "…",
                    parse_mode=parse_mode,
                    disable_web_page_preview=True,
                    disable_notification=silent,
                    reply_to_message_id=reply_to if i == 0 else None,
                    reply_markup=markup,
                )
            except TelegramError as exc:
                # Bad HTML in model output: resend as plain text rather than lose it.
                if "can't parse entities" in str(exc).lower() or "parse" in str(exc).lower():
                    self.log.warning("HTML parse failed; resending as plain text")
                    last = await self.api(
                        "sendMessage",
                        chat_id=chat_id,
                        text=piece or "…",
                        disable_web_page_preview=True,
                        reply_markup=markup,
                    )
                else:
                    raise
        return last

    async def edit_message(
        self,
        chat_id: int,
        message_id: int,
        text: str,
        *,
        buttons: dict[str, Any] | None = None,
        parse_mode: str = "HTML",
        keep_markup: bool = False,
    ) -> Any:
        params: dict[str, Any] = {
            "chat_id": chat_id,
            "message_id": message_id,
            "text": truncate(text, 4000),
            "parse_mode": parse_mode,
            "disable_web_page_preview": True,
        }
        if buttons is not None or keep_markup:
            params["reply_markup"] = buttons if buttons is not None else {"inline_keyboard": []}
        try:
            return await self.api("editMessageText", **params)
        except TelegramError as exc:
            if "can't parse entities" in str(exc).lower():
                params.pop("parse_mode", None)
                return await self.api("editMessageText", **params)
            self.log.warning("editMessageText failed: %s", exc)
            return None

    async def send_document(
        self,
        chat_id: int,
        path: Path,
        *,
        caption: str = "",
        filename: str | None = None,
        buttons: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Upload a file. Telegram caps bot uploads at 50 MB -> we pre-check."""
        path = Path(path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(str(path))
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > self.cfg.telegram_max_upload_mb:
            raise TelegramError(
                f"file is {size_mb:.1f} MB which exceeds Telegram's "
                f"{self.cfg.telegram_max_upload_mb} MB bot upload limit"
            )
        await self._throttle()
        with open(path, "rb") as fh:
            files = {"document": (filename or path.name, fh, "application/octet-stream")}
            data: dict[str, Any] = {"chat_id": chat_id}
            if caption:
                data["caption"] = truncate(caption, 1000)
                data["parse_mode"] = "HTML"
            if buttons:
                import json as _json

                data["reply_markup"] = _json.dumps(buttons)
            return await self.api("sendDocument", files=files, **data)

    async def send_photo(self, chat_id: int, path: Path, caption: str = "") -> Any:
        await self._throttle()
        with open(path, "rb") as fh:
            return await self.api(
                "sendPhoto",
                files={"photo": (Path(path).name, fh, "image/jpeg")},
                chat_id=chat_id,
                caption=truncate(caption, 1000),
            )

    async def send_chat_action(self, chat_id: int, action: str = "typing") -> None:
        try:
            await self.api("sendChatAction", chat_id=chat_id, action=action, retries=1)
        except TelegramError:
            pass  # purely cosmetic

    async def answer_callback(self, callback_id: str, text: str | None = None, alert: bool = False) -> None:
        try:
            await self.api("answerCallbackQuery", callback_query_id=callback_id, text=text, show_alert=alert, retries=2)
        except TelegramError as exc:
            self.log.debug("answerCallbackQuery failed: %s", exc)

    async def delete_message(self, chat_id: int, message_id: int) -> None:
        try:
            await self.api("deleteMessage", chat_id=chat_id, message_id=message_id, retries=1)
        except TelegramError:
            pass

    async def set_commands(self, commands: Sequence[tuple[str, str]]) -> None:
        try:
            await self.api(
                "setMyCommands",
                commands=[{"command": c, "description": d} for c, d in commands],
            )
        except TelegramError as exc:
            self.log.debug("setMyCommands failed: %s", exc)

    # ------------------------------------------------------------------ #
    # Files
    # ------------------------------------------------------------------ #
    async def get_file(self, file_id: str) -> dict[str, Any]:
        return await self.api("getFile", file_id=file_id)

    async def download_file(self, file_id: str, dest: Path, max_mb: int | None = None) -> Path:
        """Download a Telegram file to `dest`.  Enforces the 20 MB getFile cap."""
        info = await self.get_file(file_id)
        size = int(info.get("file_size") or 0)
        limit = (max_mb or self.cfg.telegram_download_max_mb) * 1024 * 1024
        if size and size > limit:
            raise TelegramError(
                f"file is {human_bytes(size)}; Telegram bots can only download up to {human_bytes(limit)}"
            )
        file_path = info.get("file_path")
        if not file_path:
            raise TelegramError("getFile returned no file_path")
        if self._client is None:
            await self.start()
        assert self._client is not None
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        async with self._client.stream("GET", f"{self.file_base}/{file_path}") as resp:
            if resp.status_code != 200:
                raise TelegramError(f"download failed: HTTP {resp.status_code}")
            with open(dest, "wb") as fh:
                async for block in resp.aiter_bytes(64 * 1024):
                    written += len(block)
                    if written > limit:
                        raise TelegramError("download exceeded size limit")
                    fh.write(block)
        self.log.info("downloaded %s (%s)", dest.name, human_bytes(written))
        return dest

    # ------------------------------------------------------------------ #
    # Long polling
    # ------------------------------------------------------------------ #
    def parse_update(self, update: dict[str, Any]) -> Update | None:
        if "callback_query" in update:
            cq = update["callback_query"]
            msg = cq.get("message") or {}
            return IncomingCallback(
                chat_id=(msg.get("chat") or {}).get("id", 0),
                user_id=(cq.get("from") or {}).get("id", 0),
                data=cq.get("data") or "",
                callback_id=cq.get("id") or "",
                message_id=msg.get("message_id", 0),
                raw=update,
            )
        msg = update.get("message") or update.get("edited_message")
        if not msg:
            return None
        chat_id = (msg.get("chat") or {}).get("id", 0)
        user_id = (msg.get("from") or {}).get("id", 0)
        base = IncomingMessage(
            kind="other",
            chat_id=chat_id,
            user_id=user_id,
            message_id=msg.get("message_id", 0),
            username=(msg.get("from") or {}).get("username", ""),
            caption=msg.get("caption") or "",
            raw=update,
        )
        if "text" in msg:
            base.text = msg["text"] or ""
            base.kind = "command" if base.text.startswith("/") else "text"
        elif "document" in msg:
            doc = msg["document"]
            base.kind = "document"
            base.file_id = doc.get("file_id", "")
            base.file_name = doc.get("file_name") or f"document-{base.message_id}"
            base.file_size = int(doc.get("file_size") or 0)
            base.mime = doc.get("mime_type") or ""
        elif "photo" in msg:
            best = msg["photo"][-1]
            base.kind = "photo"
            base.file_id = best.get("file_id", "")
            base.file_name = f"photo-{base.message_id}.jpg"
            base.file_size = int(best.get("file_size") or 0)
            base.mime = "image/jpeg"
        elif "voice" in msg or "audio" in msg:
            media = msg.get("voice") or msg.get("audio") or {}
            base.kind = "voice" if "voice" in msg else "audio"
            base.file_id = media.get("file_id", "")
            base.file_name = media.get("file_name") or f"{base.kind}-{base.message_id}.ogg"
            base.file_size = int(media.get("file_size") or 0)
            base.mime = media.get("mime_type") or "audio/ogg"
        elif "video" in msg:
            media = msg["video"]
            base.kind = "video"
            base.file_id = media.get("file_id", "")
            base.file_name = media.get("file_name") or f"video-{base.message_id}.mp4"
            base.file_size = int(media.get("file_size") or 0)
            base.mime = media.get("mime_type") or "video/mp4"
        return base

    async def poll_forever(
        self,
        handler: Callable[[Update], Awaitable[None]],
        *,
        offset_key: str = "telegram_offset",
        store: Any = None,
    ) -> None:
        """
        Long-poll getUpdates and feed normalized updates to `handler`.

        `offset_key`/`store` (a Database) persist the offset so a restart does
        not replay old messages.  Handler exceptions are logged, never fatal.
        """
        offset = 0
        if store is not None:
            try:
                offset = int(await store.kv_get(offset_key, 0) or 0)
            except Exception:  # noqa: BLE001
                offset = 0
        conflict_backoff = 1
        while True:
            try:
                updates = await self.api(
                    "getUpdates",
                    offset=offset,
                    timeout=30,
                    allowed_updates=["message", "edited_message", "callback_query"],
                    retries=3,
                )
            except TelegramError as exc:
                if exc.status == 409:
                    self.log.error("Telegram 409 Conflict: another instance is polling. Backing off %ds", conflict_backoff)
                    await asyncio.sleep(conflict_backoff)
                    conflict_backoff = min(60, conflict_backoff * 2)
                    continue
                self.log.warning("getUpdates failed: %s", exc)
                await asyncio.sleep(5)
                continue
            conflict_backoff = 1

            for update in updates or []:
                offset = max(offset, int(update.get("update_id", 0)) + 1)
                parsed = self.parse_update(update)
                if parsed is None:
                    continue
                try:
                    await handler(parsed)
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001 - one bad update must not kill the bot
                    self.log.exception("handler crashed for update %s", update.get("update_id"))

            if updates and store is not None:
                try:
                    await store.kv_set(offset_key, offset)
                except Exception:  # noqa: BLE001
                    pass


def escape(text: Any) -> str:
    """Re-exported so callers can `from core.telegram_client import escape`."""
    return esc(text)
