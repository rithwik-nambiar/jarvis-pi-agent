"""
core/llm.py -- NVIDIA NIM (build.nvidia.com) client.

NVIDIA's endpoint is OpenAI-compatible:

    POST https://integrate.api.nvidia.com/v1/chat/completions
    Authorization: Bearer $NVIDIA_API_KEY

We deliberately talk to it with plain httpx instead of the openai SDK: fewer
dependencies, lower RSS, and full control over timeouts / retries / streaming
off, which matters a lot on a 512 MB Pi Zero 2 W.

Model tiers (all overridable in .env):
    MODEL_FAST   meta/llama-3.1-8b-instruct           quick chat, triage, summaries
    MODEL_SMART  meta/llama-3.3-70b-instruct          deep research, planning
    MODEL_CODER  qwen/qwen2.5-coder-32b-instruct      plugins, code, JSON jobs

Anything that returns a 400 mentioning "tools" is retried once without tool
schemas, because a few NIM-hosted models reject function calling.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import httpx

import config
from core.utils import parse_json_blob, strip_code_fences, truncate


class LLMError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None, retryable: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""

    def as_message_part(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.raw_arguments or json.dumps(self.arguments)},
        }


@dataclass
class LLMResponse:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


class LLMClient:
    """Async chat-completions client with routing, retries and usage counters."""

    def __init__(self, cfg: config.Settings | None = None, logger: logging.Logger | None = None) -> None:
        self.cfg = cfg or config.SETTINGS
        self.log = logger or logging.getLogger("llm")
        self.base_url = self.cfg.nvidia_base_url.rstrip("/")
        self._client: httpx.AsyncClient | None = None
        self.usage_totals: dict[str, int] = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "failures": 0}

    # ------------------------------------------------------------------ #
    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                headers={
                    "Authorization": f"Bearer {self.cfg.nvidia_api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                timeout=httpx.Timeout(self.cfg.llm_timeout, connect=15.0),
                limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
                follow_redirects=True,
            )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> "LLMClient":
        await self.start()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    # ------------------------------------------------------------------ #
    # Model routing
    # ------------------------------------------------------------------ #
    def pick_model(self, task: str = "chat") -> str:
        task = (task or "chat").lower()
        if task in {"code", "plugin", "refactor", "json"}:
            return self.cfg.model_coder
        if task in {"research", "reason", "plan", "report", "deep"}:
            return self.cfg.model_smart
        if task in {"chat", "triage", "summary", "summarize", "fast", "classify"}:
            return self.cfg.model_fast
        return self.cfg.model_fast

    # ------------------------------------------------------------------ #
    # Core call
    # ------------------------------------------------------------------ #
    async def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        model: str | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        retries: int | None = None,
        label: str = "chat",
    ) -> LLMResponse:
        if self._client is None:
            await self.start()
        assert self._client is not None

        payload: dict[str, Any] = {
            "model": model or self.pick_model(label),
            "messages": list(messages),
            "temperature": self.cfg.llm_temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.cfg.llm_max_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = list(tools)
            payload["tool_choice"] = tool_choice

        attempts = retries if retries is not None else self.cfg.llm_max_retries
        request_timeout = timeout or self.cfg.llm_timeout
        last_error: Exception | None = None

        for attempt in range(1, attempts + 1):
            try:
                self.log.debug("LLM %s -> %s (%d msgs, %d tools)", label, payload["model"], len(payload["messages"]), len(tools or []))
                resp = await self._client.post("/chat/completions", json=payload, timeout=request_timeout)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = LLMError(f"network: {exc}", retryable=True)
                self.log.warning("LLM %s network error (attempt %d/%d): %s", label, attempt, attempts, exc)
                await self._sleep_backoff(attempt, attempts)
                continue

            if resp.status_code == 200:
                data = resp.json()
                parsed = self._parse_response(data, payload["model"])
                self._account_usage(parsed)
                return parsed

            body = truncate(resp.text, 500)
            # Some NIM models do not support function calling: retry without tools.
            if (
                resp.status_code == 400
                and tools
                and self.cfg.llm_disable_tools_on_error
                and "tool" in body.lower()
            ):
                self.log.warning("Model %s rejected tools; retrying without them", payload["model"])
                payload.pop("tools", None)
                payload.pop("tool_choice", None)
                tools = None
                continue

            retryable = resp.status_code in (408, 409, 425, 429, 500, 502, 503, 504) or resp.status_code >= 520
            last_error = LLMError(f"HTTP {resp.status_code}: {body}", status=resp.status_code, retryable=retryable)
            self.log.warning("LLM %s HTTP %s (attempt %d/%d): %s", label, resp.status_code, attempt, attempts, body)
            if not retryable:
                break
            await self._sleep_backoff(attempt, attempts, retry_after=resp.headers.get("retry-after"))

        self.usage_totals["failures"] += 1
        raise last_error or LLMError("LLM call failed")

    async def _sleep_backoff(self, attempt: int, attempts: int, retry_after: str | None = None) -> None:
        if attempt >= attempts:
            return
        delay = min(25.0, 2.0 * (2 ** (attempt - 1))) * (0.7 + random.random() * 0.6)
        if retry_after:
            try:
                delay = max(delay, float(retry_after))
            except ValueError:
                pass
        await asyncio.sleep(min(delay, 30.0))

    # ------------------------------------------------------------------ #
    def _parse_response(self, data: dict[str, Any], model: str) -> LLMResponse:
        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"no choices in response: {truncate(json.dumps(data), 400)}")
        choice = choices[0]
        message = choice.get("message") or {}

        content = message.get("content") or ""
        if isinstance(content, list):  # some providers return content parts
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""

        calls: list[ToolCall] = []
        for idx, call in enumerate(message.get("tool_calls") or []):
            fn = call.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            if isinstance(raw_args, dict):
                args = raw_args
                raw_args = json.dumps(raw_args)
            else:
                args = parse_json_blob(raw_args) or {}
            if not isinstance(args, dict):
                args = {"value": args}
            calls.append(
                ToolCall(
                    id=call.get("id") or f"call_{idx}",
                    name=fn.get("name") or "",
                    arguments=args,
                    raw_arguments=raw_args,
                )
            )

        usage = data.get("usage") or {}
        return LLMResponse(
            content=strip_code_fences(content) if not calls else content.strip(),
            reasoning=reasoning,
            tool_calls=calls,
            model=data.get("model") or model,
            usage={
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or 0),
            },
            finish_reason=choice.get("finish_reason") or "",
            raw=data,
        )

    def _account_usage(self, resp: LLMResponse) -> None:
        self.usage_totals["calls"] += 1
        self.usage_totals["prompt_tokens"] += resp.usage.get("prompt_tokens", 0)
        self.usage_totals["completion_tokens"] += resp.usage.get("completion_tokens", 0)
        self.log.debug(
            "LLM ok model=%s tokens=%s/%s",
            resp.model,
            resp.usage.get("prompt_tokens"),
            resp.usage.get("completion_tokens"),
        )

    # ------------------------------------------------------------------ #
    # Convenience wrappers
    # ------------------------------------------------------------------ #
    async def text(
        self,
        prompt: str,
        *,
        system: str | None = None,
        task: str = "chat",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = await self.chat(
            messages, model=self.pick_model(task), temperature=temperature, max_tokens=max_tokens, label=task
        )
        return resp.content

    async def json_call(
        self,
        prompt: str,
        *,
        system: str | None = None,
        task: str = "json",
        max_tokens: int | None = None,
        retries: int = 1,
    ) -> Any:
        """
        Ask for JSON and parse it leniently.  One repair attempt is made with an
        explicit "JSON only" reminder; returns None if both attempts fail.
        """
        sys_prompt = (system or "") + "\nReturn ONLY valid JSON. No prose, no markdown fences."
        attempt = 0
        last_text = ""
        while attempt <= retries:
            attempt += 1
            extra = "" if attempt == 1 else f"\n\nYour previous answer was not valid JSON:\n{truncate(last_text, 400)}\nReturn ONLY the JSON object."
            resp = await self.chat(
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": prompt + extra},
                ],
                model=self.pick_model(task),
                temperature=0.1,
                max_tokens=max_tokens or 1200,
                label=task,
            )
            last_text = resp.content
            parsed = parse_json_blob(resp.content)
            if parsed is not None:
                return parsed
        self.log.warning("json_call could not parse a JSON reply: %s", truncate(last_text, 200))
        return None

    def stats(self) -> dict[str, Any]:
        return {
            **self.usage_totals,
            "models": {
                "fast": self.cfg.model_fast,
                "smart": self.cfg.model_smart,
                "coder": self.cfg.model_coder,
            },
        }


# --------------------------------------------------------------------------- #
# Message helpers shared by the orchestrator
# --------------------------------------------------------------------------- #


def system_message(text: str) -> dict[str, str]:
    return {"role": "system", "content": text}


def user_message(text: str) -> dict[str, str]:
    return {"role": "user", "content": text}


def assistant_message(text: str, tool_calls: Iterable[ToolCall] | None = None) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": text or ""}
    if tool_calls:
        msg["tool_calls"] = [c.as_message_part() for c in tool_calls]
    return msg


def tool_message(tool_call_id: str, name: str, content: str) -> dict[str, str]:
    return {"role": "tool", "tool_call_id": tool_call_id, "name": name, "content": content}
