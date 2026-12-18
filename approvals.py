"""
approvals.py -- human-in-the-loop approve / reject / view-code buttons.

Two execution modes, both persisted in SQLite so a restart never silently drops
a pending decision:

  1. IN-TURN PAUSE (the common case)
     A tool calls `await approvals.request_and_wait(...)`.  The turn blocks (up
     to APPROVAL_TIMEOUT_SECONDS) on an asyncio Future.  Telegram buttons resolve
     the future, the tool continues, and the caller records the outcome.

  2. RESUME AFTER RESTART
     If the process restarted while an approval was pending, the callback has no
     in-memory Future to resolve.  Instead the ApprovalManager runs a *resume
     handler* registered for that kind (e.g. "email" -> send the stored draft,
     "plugin" -> install the staged file).  The buttons in the old Telegram
     message keep working across reboots.

Security: the Telegram user id on the callback is checked against
ALLOWED_TELEGRAM_ID both in main.py's middleware and again here -- approving is
a privileged action, so it is verified twice.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import config
from core.context import ToolContext
from core.telegram_client import IncomingCallback, TelegramError, inline_keyboard
from core.utils import esc, now_iso, truncate

APPROVE = "approve"
REJECT = "reject"
VIEW = "view"

ResumeHandler = Callable[[dict[str, Any]], Awaitable[str]]


@dataclass
class ApprovalDecision:
    approved: bool
    approval: dict[str, Any]
    reason: str = ""

    @property
    def payload(self) -> dict[str, Any]:
        return (self.approval or {}).get("payload") or {}


class ApprovalManager:
    def __init__(self, ctx: ToolContext, logger: logging.Logger | None = None) -> None:
        self.ctx = ctx
        self.cfg: config.Settings = ctx.cfg
        self.db = ctx.db
        self.tg = ctx.tg
        self.log = logger or logging.getLogger("approvals")
        self._waiters: dict[str, asyncio.Future[str]] = {}
        self._resume_handlers: dict[str, ResumeHandler] = {}
        self._expire_task: asyncio.Task[None] | None = None

    # ------------------------------------------------------------------ #
    # Registration
    # ------------------------------------------------------------------ #
    def register_resume_handler(self, kind: str, handler: ResumeHandler) -> None:
        """handler(approval_row) -> human readable result; used after restarts."""
        self._resume_handlers[kind] = handler

    # ------------------------------------------------------------------ #
    # Creating approvals
    # ------------------------------------------------------------------ #
    async def request(
        self,
        *,
        kind: str,
        title: str,
        body: str,
        payload: dict[str, Any],
        chat_id: int | None = None,
        approve_label: str = "✅ Approve",
        reject_label: str = "❌ Reject",
    ) -> dict[str, Any]:
        chat_id = int(chat_id or self.ctx.chat_id or self.cfg.allowed_telegram_id)
        approval_id = await self.db.create_approval(kind, title, body, payload, chat_id)
        buttons = inline_keyboard(
            [
                [(approve_label, f"ap:{approval_id}:{APPROVE}"), (reject_label, f"ap:{approval_id}:{REJECT}")],
                [("👀 View details", f"ap:{approval_id}:{VIEW}")],
            ]
        )
        text = f"<b>{esc(title)}</b>\n\n{body}\n\n<i>Approval id: {approval_id}</i>"
        try:
            sent = await self.tg.send_message(chat_id, text, buttons=buttons)
            message_id = (sent or {}).get("message_id")
            if message_id:
                await self.db.set_approval(approval_id, "pending", message_id=int(message_id))
        except TelegramError as exc:
            self.log.error("could not send approval request %s: %s", approval_id, exc)
            await self.db.set_approval(approval_id, "failed", result=f"telegram error: {exc}")
        row = await self.db.get_approval(approval_id)
        return row or {"id": approval_id, "status": "pending", "payload": payload}

    async def request_and_wait(
        self,
        *,
        kind: str,
        title: str,
        body: str,
        payload: dict[str, Any],
        chat_id: int | None = None,
        timeout: float | None = None,
        approve_label: str = "✅ Approve",
        reject_label: str = "❌ Reject",
    ) -> ApprovalDecision:
        row = await self.request(
            kind=kind,
            title=title,
            body=body,
            payload=payload,
            chat_id=chat_id,
            approve_label=approve_label,
            reject_label=reject_label,
        )
        approval_id = row["id"]
        if row.get("status") == "failed":
            return ApprovalDecision(False, row, reason="could not reach Telegram")

        future: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self._waiters[approval_id] = future
        wait_for = timeout if timeout is not None else float(self.cfg.approval_timeout_seconds)
        try:
            decision = await asyncio.wait_for(future, timeout=wait_for)
        except asyncio.TimeoutError:
            decision = "timeout"
        finally:
            self._waiters.pop(approval_id, None)

        fresh = await self.db.get_approval(approval_id) or row
        if decision == APPROVE:
            await self.db.set_approval(approval_id, "approved")
            return ApprovalDecision(True, fresh, reason="approved")
        if decision == REJECT:
            await self.db.set_approval(approval_id, "rejected")
            await self._edit(row, f"<b>{esc(title)}</b>\n\n❌ <b>Rejected.</b> Nothing was executed.")
            return ApprovalDecision(False, fresh, reason="rejected")

        await self.db.set_approval(approval_id, "expired")
        await self._edit(
            row,
            f"<b>{esc(title)}</b>\n\n⌛ <b>Expired</b> after {int(wait_for // 60)} min with no answer. Nothing was executed.",
        )
        return ApprovalDecision(False, fresh, reason="timeout")

    async def finish(self, approval: dict[str, Any], result: str, ok: bool = True) -> None:
        """Record the outcome and update the Telegram message."""
        approval_id = approval.get("id")
        if approval_id:
            await self.db.set_approval(approval_id, "done" if ok else "failed", result=truncate(result, 3000))
        title = esc(approval.get("title") or "Action")
        await self._edit(approval, f"<b>{title}</b>\n\n{'✅' if ok else '⚠️'} {esc(truncate(result, 2500))}")

    # ------------------------------------------------------------------ #
    # Telegram callbacks
    # ------------------------------------------------------------------ #
    async def handle_callback(self, cb: IncomingCallback) -> bool:
        """Handle ap:<id>:<action> callbacks. Returns True if it was ours."""
        if not cb.data.startswith("ap:"):
            return False
        try:
            _, approval_id, action = cb.data.split(":", 2)
        except ValueError:
            await self.tg.answer_callback(cb.callback_id, "Malformed approval", alert=True)
            return True

        if cb.user_id != self.cfg.allowed_telegram_id:
            self.log.warning("rejected approval tap from unauthorized user %s", cb.user_id)
            await self.tg.answer_callback(cb.callback_id, "Not authorized.", alert=True)
            return True

        row = await self.db.get_approval(approval_id)
        if row is None:
            await self.tg.answer_callback(cb.callback_id, "This approval no longer exists.", alert=True)
            return True

        if action == VIEW:
            payload = row.get("payload") or {}
            header = f"<b>Details — {esc(row.get('title'))}</b>"
            if payload.get("code"):
                await self._send_code(cb.chat_id, header, str(payload["code"]))
            else:
                detail = row.get("body") or ""
                if payload.get("draft"):
                    detail = f"{detail}\n\n{esc(payload['draft'])}"
                elif payload:
                    import json

                    detail = f"{detail}\n\n<pre>{esc(json.dumps(payload, indent=2, default=str)[:3500])}</pre>"
                await self.tg.send_message(cb.chat_id, f"{header}\n\n{truncate(detail, 3800)}")
            await self.tg.answer_callback(cb.callback_id, "Details sent above")
            return True

        if action not in (APPROVE, REJECT):
            await self.tg.answer_callback(cb.callback_id, "Unknown action", alert=True)
            return True

        if row.get("status") != "pending":
            await self.tg.answer_callback(cb.callback_id, f"Already {row.get('status')}.", alert=True)
            await self._edit(row, f"<b>{esc(row.get('title'))}</b>\n\n<i>Already {esc(row.get('status'))}.</i>")
            return True

        waiter = self._waiters.get(approval_id)
        if waiter is not None and not waiter.done():
            waiter.set_result(action)
            await self.tg.answer_callback(cb.callback_id, "Approved ✅" if action == APPROVE else "Rejected ❌")
            label = "✅ <b>Approved</b> — executing…" if action == APPROVE else "❌ <b>Rejected.</b> Nothing executed."
            await self._edit(row, f"<b>{esc(row.get('title'))}</b>\n\n{label}")
            return True

        # ---- no in-memory waiter: resume path after a restart ---------- #
        if action == REJECT:
            await self.db.set_approval(approval_id, "rejected")
            await self.tg.answer_callback(cb.callback_id, "Rejected")
            await self._edit(row, f"<b>{esc(row.get('title'))}</b>\n\n❌ <b>Rejected.</b> Nothing was executed.")
            return True

        handler = self._resume_handlers.get(row.get("kind", ""))
        if handler is None:
            await self.db.set_approval(approval_id, "failed", result="no resume handler after restart")
            await self.tg.answer_callback(cb.callback_id, "Cannot resume after restart", alert=True)
            await self._edit(
                row,
                f"<b>{esc(row.get('title'))}</b>\n\n⚠️ This approval was created before a restart and "
                f"cannot be resumed. Please ask me again.",
            )
            return True

        await self.db.set_approval(approval_id, "approved")
        await self.tg.answer_callback(cb.callback_id, "Approved ✅ resuming…")
        await self._edit(row, f"<b>{esc(row.get('title'))}</b>\n\n✅ <b>Approved</b> — resuming after restart…")
        try:
            result = await handler(row)
            await self.db.set_approval(approval_id, "done", result=truncate(result, 3000))
            await self._edit(row, f"<b>{esc(row.get('title'))}</b>\n\n✅ {esc(truncate(result, 2500))}")
        except Exception as exc:  # noqa: BLE001
            self.log.exception("resume handler failed for %s", approval_id)
            await self.db.set_approval(approval_id, "failed", result=str(exc))
            await self._edit(row, f"<b>{esc(row.get('title'))}</b>\n\n⚠️ Resume failed: {esc(exc)}")
        return True

    # ------------------------------------------------------------------ #
    # Housekeeping
    # ------------------------------------------------------------------ #
    async def start_expiry_loop(self) -> None:
        """Mark abandoned approvals expired so the DB doesn't grow forever."""

        async def _loop() -> None:
            while True:
                try:
                    await asyncio.sleep(600)
                    n = await self.db.expire_stale_approvals(self.cfg.approval_timeout_seconds * 4)
                    if n:
                        self.log.info("expired %d stale approvals", n)
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001
                    self.log.exception("approval expiry loop error")

        self._expire_task = asyncio.create_task(_loop(), name="approval-expiry")

    async def stop(self) -> None:
        if self._expire_task:
            self._expire_task.cancel()
            try:
                await self._expire_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._expire_task = None

    async def notify_pending_on_boot(self, chat_id: int) -> None:
        """Tell the user which decisions are still waiting (buttons still work)."""
        pending = await self.db.pending_approvals(chat_id)
        if not pending:
            return
        lines = [f"🔔 You have <b>{len(pending)}</b> pending approval(s) from before the restart:"]
        for row in pending[:10]:
            lines.append(f"• <b>{esc(row.get('title'))}</b> <i>({esc(row.get('kind'))} · {esc(row.get('created_at'))})</i>")
        lines.append("\nThe buttons in those messages still work.")
        await self.tg.send_message(chat_id, "\n".join(lines))

    async def _send_code(self, chat_id: int, header: str, code: str) -> None:
        """
        Send long source code as a series of self-contained <pre> chunks.

        Splitting raw text would leave unbalanced <pre> tags and Telegram would
        reject the message, so each chunk is wrapped and escaped independently.
        """
        limit = 3000
        lines = code.splitlines(keepends=True)
        chunks: list[str] = []
        current = ""
        for line in lines:
            while len(line) > limit:  # pathological single line
                chunks.append(current + line[:limit])
                line = line[limit:]
                current = ""
            if len(current) + len(line) > limit:
                chunks.append(current)
                current = ""
            current += line
        if current:
            chunks.append(current)

        await self.tg.send_message(chat_id, f"{header}\n<i>{len(lines)} lines, {len(chunks)} message(s)</i>")
        for chunk in chunks:
            await self.tg.send_message(chat_id, f"<pre>{esc(chunk)}</pre>", silent=True)

    async def _edit(self, row: dict[str, Any], text: str) -> None:
        message_id = row.get("message_id")
        chat_id = row.get("chat_id") or self.ctx.chat_id
        if not message_id:
            return
        try:
            await self.tg.edit_message(int(chat_id), int(message_id), text, buttons={"inline_keyboard": []})
        except Exception:  # noqa: BLE001 - stale message id is harmless
            pass

    @staticmethod
    def short_id() -> str:
        return f"{int(time.time() * 1000):x}"[-12:]