"""
orchestrator.py -- the multi-step agent loop.

One user message becomes at most MAX_STEPS tool calls (default 8), then a final
answer.  Model routing keeps cheap requests on the fast model and sends research
/ coding / planning to the stronger one.

Flow per turn:
    user text -> context (profile + memory + history + tools) -> NIM chat
        -> tool_calls? execute each -> append tool results -> chat again ...
        -> final assistant text -> Telegram

Guardrails:
  * hard step cap, duplicate-call detection, per-tool error isolation
  * approval gate for any tool flagged requires_approval (plus tools that gate
    internally, e.g. email_send_draft)
  * every tool output is truncated before it re-enters the context window
  * artifacts (reports, files) are uploaded to Telegram automatically
  * a background typing indicator so long turns feel alive
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from contextlib import nullcontext
from typing import Any

import config
import prompts
from approvals import ApprovalManager
from core.context import MemoryFacade, ToolContext
from core.db import Database
from core.llm import LLMClient, LLMError, LLMResponse, ToolCall, assistant_message, system_message, tool_message, user_message
from core.telegram_client import TelegramClient
from core.utils import esc, local_now, now_iso, sanitize_html, truncate
from plugin_manager import PluginManager
from tools.registry import ToolRegistry, ToolResult

RESEARCH_HINTS = re.compile(
    r"\b(research|deep dive|investigate|compare|analysis|analyse|report|sources?|cite|latest|news|"
    r"look up|find out|why does|how does|explain in detail|pros and cons)\b",
    re.IGNORECASE,
)
CODE_HINTS = re.compile(r"\b(code|script|plugin|program|function|debug|refactor|regex|sql)\b", re.IGNORECASE)
COMPLEX_HINTS = re.compile(
    r"\b(and then|step by step|plan|schedule|organi[sz]e|draft|reply|email|summari[sz]e|"
    r"every|remind|automate|whenever|from now on)\b",
    re.IGNORECASE,
)


class Orchestrator:
    def __init__(
        self,
        *,
        cfg: config.Settings,
        db: Database,
        llm: LLMClient,
        tg: TelegramClient,
        registry: ToolRegistry,
        approvals: ApprovalManager,
        plugins: PluginManager,
        logger: logging.Logger | None = None,
        mcp: Any = None,
        http: Any = None,
    ) -> None:
        self.cfg = cfg
        self.db = db
        self.llm = llm
        self.tg = tg
        self.registry = registry
        self.approvals = approvals
        self.plugins = plugins
        self.log = logger or logging.getLogger("orchestrator")
        self.mcp = mcp
        self.http = http
        self.memory = MemoryFacade(db)
        self._turn_lock = asyncio.Lock()

    # ------------------------------------------------------------------ #
    # Public entry point
    # ------------------------------------------------------------------ #
    async def handle_message(self, chat_id: int, text: str, *, sender_name: str = "") -> None:
        """Run one full turn for a user message and deliver the answer."""
        text = (text or "").strip()
        if not text:
            return
        await self.db.add_message(chat_id, "user", text, name=sender_name or None)
        typing = asyncio.create_task(self._typing_loop(chat_id))
        try:
            answer, tool_notes = await self._turn(chat_id, text, allow_tools=True)
            answer = (answer or "").strip()
            if not answer and tool_notes:
                answer = "Done:\n" + "\n".join(f"• {note}" for note in tool_notes[-6:])
            if not answer:
                answer = "I couldn't produce an answer for that. Try rephrasing, or ask me to check /status."
            await self.db.add_message(chat_id, "assistant", answer)
            await self.tg.send_message(chat_id, sanitize_html(answer))
        except asyncio.CancelledError:
            raise
        except LLMError as exc:
            self.log.error("LLM failure: %s", exc)
            await self.tg.send_message(
                chat_id,
                f"⚠️ The language model is unreachable right now (<code>{esc(truncate(str(exc), 300))}</code>). "
                f"Nothing was lost — try again in a moment.",
            )
        except Exception as exc:  # noqa: BLE001 - never let a turn kill the bot
            self.log.exception("turn failed")
            await self.tg.send_message(
                chat_id, f"⚠️ Something went wrong in that turn: <code>{esc(truncate(str(exc), 400))}</code>"
            )
        finally:
            typing.cancel()
            try:
                await typing
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            # Background housekeeping, never blocking the user.
            asyncio.create_task(self._safe_housekeeping(chat_id))

    async def run_agent(
        self,
        prompt: str,
        *,
        chat_id: int | None = None,
        task: str = "chat",
        allow_tools: bool = True,
        system_extra: str = "",
        deliver: bool = False,
    ) -> str:
        """
        Used by the worker and by plugins (`ctx.run_agent`).

        Returns the final text.  If deliver=True the answer is also sent to
        `chat_id` (defaults to the owner).
        """
        chat_id = int(chat_id or self.cfg.allowed_telegram_id)
        answer, _ = await self._turn(
            chat_id, prompt, allow_tools=allow_tools, task=task, system_extra=system_extra, use_lock=False
        )
        if deliver and answer:
            await self.tg.send_message(chat_id, sanitize_html(answer))
        return answer

    # ------------------------------------------------------------------ #
    # The loop
    # ------------------------------------------------------------------ #
    async def _turn(
        self,
        chat_id: int,
        text: str,
        *,
        allow_tools: bool = True,
        task: str | None = None,
        system_extra: str = "",
        use_lock: bool = True,
    ) -> tuple[str, list[str]]:
        # One user turn at a time keeps history coherent; background agent runs
        # (worker/plugins) are stateless and must not wait behind a pending
        # approval, so they opt out of the lock.
        async with (self._turn_lock if use_lock else nullcontext()):
            tool_ctx = self._tool_context(chat_id)
            messages = await self._build_messages(chat_id, text, system_extra=system_extra)
            tools = self.registry.schemas() if allow_tools else []
            model = self.llm.pick_model(task or self.route(text))
            max_steps = max(1, self.cfg.max_steps)
            tool_notes: list[str] = []
            seen_calls: dict[str, int] = {}

            for step in range(1, max_steps + 1):
                resp: LLMResponse = await self.llm.chat(
                    messages,
                    model=model if tools else self.cfg.model_fast,
                    tools=tools or None,
                    label="agent",
                )

                if not resp.tool_calls:
                    return resp.content.strip(), tool_notes

                messages.append(assistant_message(resp.content, resp.tool_calls))
                for call in resp.tool_calls:
                    signature = f"{call.name}:{sorted(call.arguments.items())!s}"
                    seen_calls[signature] = seen_calls.get(signature, 0) + 1
                    if seen_calls[signature] > 2:
                        result_text = "Skipped: you already called this tool with these exact arguments twice."
                        messages.append(tool_message(call.id, call.name, result_text))
                        continue

                    result, note = await self._execute(call, tool_ctx)
                    if note:
                        tool_notes.append(note)
                    content = result.to_tool_content()

                    # Deliver artifacts immediately so the user sees progress.
                    for artifact in result.artifacts:
                        try:
                            await self.tg.send_document(chat_id, artifact, caption=f"📄 {artifact.name}")
                        except Exception as exc:  # noqa: BLE001
                            self.log.warning("artifact upload failed: %s", exc)
                            content += f"\n(could not upload {artifact.name}: {exc})"
                    if result.reveal_to_user and result.text:
                        await self.tg.send_message(chat_id, sanitize_html(truncate(result.text, 3500)))
                    messages.append(tool_message(call.id, call.name, content))

                # Leave room for the model to answer after the last allowed tool.
                if step == max_steps:
                    messages.append(
                        system_message(
                            "Tool budget exhausted. Answer now with what you have, "
                            "and tell the user plainly if something is incomplete."
                        )
                    )
                    final = await self.llm.chat(messages, model=self.cfg.model_fast, tools=None, label="agent-final")
                    return final.content.strip(), tool_notes

            return "", tool_notes

    # ------------------------------------------------------------------ #
    async def _execute(self, call: ToolCall, tool_ctx: ToolContext) -> tuple[ToolResult, str]:
        tool = self.registry.get(call.name)
        if tool is None:
            return ToolResult(ok=False, text=f"Unknown tool '{call.name}'. Available: {', '.join(self.registry.names())}"), ""

        # Generic approval gate for tools that declare it.
        if tool.requires_approval:
            decision = await self.approvals.request_and_wait(
                kind="tool",
                title=f"Approve: {tool.name}",
                body=f"<pre>{esc(truncate(str(call.arguments), 2500))}</pre>",
                payload={"tool": tool.name, "args": call.arguments},
            )
            if not decision.approved:
                return ToolResult(ok=False, text=f"User did not approve this action ({decision.reason})."), ""

        started = time.monotonic()
        result = await self.registry.call(call.name, call.arguments, tool_ctx)
        elapsed = time.monotonic() - started
        self.log.info(
            "tool %s %s in %.1fs -> %s",
            call.name,
            "ok" if result.ok else "error",
            elapsed,
            truncate(result.text.replace("\n", " "), 160),
        )
        note = f"{call.name}: {truncate(result.text, 120)}" if result.ok else f"{call.name} failed: {truncate(result.text, 160)}"
        return result, note

    # ------------------------------------------------------------------ #
    # Context building
    # ------------------------------------------------------------------ #
    async def _build_messages(self, chat_id: int, text: str, *, system_extra: str = "") -> list[dict[str, Any]]:
        now = local_now()
        profile = ""
        try:
            profile = config.PROFILE_PATH.read_text(encoding="utf-8")
        except OSError:
            pass
        memories = await self.db.list_memory(limit=20)
        plugin_names = [p["name"] for p in self.plugins.list_loaded()]
        mcp_tools = [n for n in self.registry.names() if n.startswith("mcp_")]
        system = prompts.build_system_prompt(
            owner_id=self.cfg.allowed_telegram_id,
            now_str=now.strftime("%Y-%m-%d %H:%M"),
            weekday=now.strftime("%A"),
            profile=profile,
            memories=memories,
            plugin_names=plugin_names,
            capabilities=self.cfg.capabilities(),
            mcp_tools=mcp_tools,
        )
        if system_extra:
            system += "\n\n" + system_extra

        messages: list[dict[str, Any]] = [system_message(system)]

        summary = await self.db.latest_summary(chat_id)
        if summary:
            messages.append(system_message(f"<conversation_summary>\n{summary}\n</conversation_summary>"))

        history = await self.db.recent_messages(chat_id, limit=self.cfg.history_messages)
        # recent_messages includes the just-saved user text; drop it and append once.
        if history and history[-1]["role"] == "user" and history[-1]["content"] == text:
            history = history[:-1]

        budget = self.cfg.history_char_budget
        kept: list[dict[str, Any]] = []
        for item in reversed(history):
            content = item.get("content") or ""
            if budget - len(content) < 0:
                break
            budget -= len(content)
            kept.append(item)
        for item in reversed(kept):
            role = item["role"]
            if role in {"user", "assistant"}:
                messages.append({"role": role, "content": item["content"]})
        messages.append(user_message(text))
        return messages

    def _tool_context(self, chat_id: int) -> ToolContext:
        return ToolContext(
            chat_id=chat_id,
            cfg=self.cfg,
            db=self.db,
            tg=self.tg,
            llm=self.llm,
            logger=self.log,
            approvals=self.approvals,
            plugins=self.plugins,
            mcp=self.mcp,
            registry=self.registry,
            http=self.http,
            memory=self.memory,
            extra={"run_agent": self.run_agent},
        )

    def route(self, text: str) -> str:
        """Cheap heuristic routing: fast by default, smart when it matters."""
        if CODE_HINTS.search(text):
            return "code"
        if RESEARCH_HINTS.search(text) and len(text) > 15:
            return "research"
        if COMPLEX_HINTS.search(text) or len(text) > 280:
            return "reason"
        return "chat"

    # ------------------------------------------------------------------ #
    async def _typing_loop(self, chat_id: int) -> None:
        try:
            while True:
                await self.tg.send_chat_action(chat_id, "typing")
                await asyncio.sleep(4.5)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            pass

    async def _safe_housekeeping(self, chat_id: int) -> None:
        try:
            await self.maybe_summarize(chat_id)
        except Exception:  # noqa: BLE001
            self.log.debug("summarisation skipped", exc_info=True)

    # ------------------------------------------------------------------ #
    # History compression
    # ------------------------------------------------------------------ #
    async def maybe_summarize(self, chat_id: int, threshold: int = 50, keep: int = 20) -> bool:
        """Fold old turns into a summary so context never grows unbounded."""
        size = await self.db.history_size(chat_id)
        if size <= threshold:
            return False
        old = (await self.db.recent_messages(chat_id, limit=size - keep))[::-1]
        if not old:
            return False
        transcript = "\n".join(
            f"{m['role']}: {truncate(m.get('content') or '', 700)}" for m in old if m["role"] in {"user", "assistant"}
        )
        summary = await self.llm.text(
            f"{prompts.SUMMARIZE_PROMPT}\n\n<conversation>\n{truncate(transcript, 24000)}\n</conversation>",
            task="summary",
            temperature=0.2,
            max_tokens=400,
        )
        if summary:
            previous = await self.db.latest_summary(chat_id)
            merged = (previous + "\n" if previous else "") + summary
            await self.db.add_summary(chat_id, truncate(merged, 6000))
            await self.db.delete_old_messages(chat_id, keep=keep)
            self.log.info("summarised %d messages for chat %s", len(old), chat_id)
            return True
        return False