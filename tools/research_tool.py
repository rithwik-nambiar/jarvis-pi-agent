"""
tools/research_tool.py -- web search, page reading, RSS and multi-source research.

Provides:

  web_search(ctx, query, count)      Brave / Tavily / self-hosted SearXNG (plain httpx)
  fetch_page(ctx, url)               one page -> clean text (trafilatura, or a regex fallback)
  rss_fetch(ctx, url, limit)         RSS 2.0 / Atom via core.utils.rss_parse
  deep_research(ctx, question, ...)  plan -> search -> read -> synthesise -> save Markdown report
  hunt_opportunities(ctx, kind)      profile-driven proactive digest

Registered tools: web_search, fetch_url, deep_research, rss_digest, hunt_opportunities,
search_status.

Design notes for a 512 MB Raspberry Pi Zero 2 W:
  * httpx only (already a dependency); trafilatura is optional and imported lazily;
  * no requests / beautifulsoup / newspaper / playwright / selenium;
  * every network call has a timeout, at most one retry, and page fetches run at
    concurrency 2 so the little CPU is never stampeded;
  * page bodies are streamed and hard-capped at cfg.fetch_max_bytes, and texts are
    truncated before they are ever joined together;
  * nothing raises out of a tool handler: failures surface as
    ToolResult(ok=False, ...) or as an {"error": ...} dict.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import email.utils
import html as _html
import logging
import re
from collections.abc import AsyncIterator, Iterable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

import config
from core.context import ToolContext
from core.utils import (
    esc,
    gather_limited,
    html_to_text,
    local_now,
    read_text,
    retry_async,
    rss_parse,
    safe_path,
    slugify,
    truncate,
    write_text,
)
from tools.registry import P, ToolRegistry, ToolResult, schema

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

BRAVE_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"
TAVILY_ENDPOINT = "https://api.tavily.com/search"

PAGE_TEXT_LIMIT = 12_000       # chars of cleaned page text kept per page
SOURCE_TEXT_LIMIT = 2_500      # chars of each source fed to the synthesiser
EVIDENCE_TOTAL_LIMIT = 20_000  # total chars of evidence fed to the synthesiser
TOOL_TEXT_LIMIT = 3_500        # Telegram-visible deep_research summary length
FETCH_CONCURRENCY = 2          # politeness / RAM cap for page fetches
SEARCH_CONCURRENCY = 2
DIGEST_ITEM_LIMIT = 12

#: content types fetch_page is willing to read
TEXTUAL_MIME = ("text/html", "application/xhtml", "text/plain")

_LOG = logging.getLogger("tools.research")


# --------------------------------------------------------------------------- #
# HTTP plumbing
# --------------------------------------------------------------------------- #


def _log_of(ctx: ToolContext) -> logging.Logger:
    """ctx.logger when available, else a module logger (never raises)."""
    return getattr(ctx, "logger", None) or _LOG


def _ua(cfg: config.Settings) -> str:
    """Browser-ish User-Agent with the configured agent tag appended."""
    tag = (cfg.user_agent or "PiAgent/1.0 (+personal assistant)").strip()
    return (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
        f"Chrome/124.0.0.0 Safari/537.36 {tag}"
    )


def _headers(ctx: ToolContext, *, accept: str | None = None) -> dict[str, str]:
    cfg = ctx.cfg
    return {
        "User-Agent": _ua(cfg),
        "Accept": accept or "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.5",
        "Accept-Language": "en-US,en;q=0.9",
    }


def _client(ctx: ToolContext) -> httpx.AsyncClient:
    """
    Return a usable httpx.AsyncClient, preferring the shared one on the context.

    If a new client had to be created the *caller* owns it and must close it --
    use the :func:`_http` context manager instead of calling this directly.
    """
    shared = getattr(ctx, "http", None)
    if shared is not None:
        return shared
    cfg = ctx.cfg
    return httpx.AsyncClient(
        headers=_headers(ctx),
        timeout=httpx.Timeout(float(cfg.fetch_timeout or 25.0), connect=10.0),
        follow_redirects=True,
        limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
    )


@contextlib.asynccontextmanager
async def _http(ctx: ToolContext) -> AsyncIterator[httpx.AsyncClient]:
    """Yield a client; close it only when this module created it."""
    borrowed = getattr(ctx, "http", None) is not None
    client = _client(ctx)
    try:
        yield client
    finally:
        if not borrowed:
            with contextlib.suppress(Exception):
                await client.aclose()


# --------------------------------------------------------------------------- #
# small text helpers
# --------------------------------------------------------------------------- #

_TITLE_RE = re.compile(r"(?is)<title[^>]*>(.*?)</title>")
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"[ \t\r\f\v]+")
_NL_RE = re.compile(r"\n\s*\n\s*\n+")
_CHARSET_RE = re.compile(r"charset=['\"]?([\w\-]+)", re.I)


def _collapse_ws(text: str) -> str:
    """Collapse runs of whitespace, keep paragraph breaks."""
    text = _WS_RE.sub(" ", text or "")
    text = _NL_RE.sub("\n\n", text)
    return text.strip()


def _norm_url(url: str | None) -> str:
    """Trim an URL and drop its fragment (used for dedupe and display)."""
    value = (url or "").strip()
    if not value:
        return ""
    return value.split("#", 1)[0].rstrip()


def _host(url: str) -> str:
    try:
        return (urlsplit(url).netloc or "").lower().removeprefix("www.")
    except ValueError:
        return ""


def _link(url: str, label: str) -> str:
    """Telegram-HTML anchor with a properly quoted href."""
    safe_url = _html.escape(url or "", quote=True)
    return f'<a href="{safe_url}">{esc(label)}</a>'


def _int_arg(args: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    try:
        value = int(args.get(key) if args.get(key) is not None else default)
    except (TypeError, ValueError):
        value = default
    return max(lo, min(hi, value))


def _parse_feed_date(value: str) -> _dt.datetime | None:
    """RFC-822 (RSS) or ISO-8601 (Atom) -> aware datetime."""
    raw = (value or "").strip()
    if not raw:
        return None
    try:
        dt = email.utils.parsedate_to_datetime(raw)
    except (TypeError, ValueError, IndexError):
        dt = None
    if dt is None:
        try:
            dt = _dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=_dt.timezone.utc)


def _tldr(markdown: str, limit: int = 1400) -> str:
    """Pull the TL;DR section out of a generated report."""
    match = re.search(r"(?im)^[ \t]*#{1,3}[ \t]*TL;DR[ \t]*:?[ \t]*$", markdown or "")
    if not match:
        return ""
    rest = markdown[match.end() :]
    nxt = re.search(r"(?m)^[ \t]*#{1,3}[ \t]*\S", rest)
    section = rest[: nxt.start()] if nxt else rest
    return truncate(section.strip(), limit)


# --------------------------------------------------------------------------- #
# Search backends
# --------------------------------------------------------------------------- #


def _clean_snippet(value: Any, limit: int = 400) -> str:
    text = _html.unescape(_TAG_RE.sub(" ", str(value or "")))
    return truncate(_collapse_ws(text), limit)


def _rows_to_results(rows: Iterable[Any], count: int) -> list[dict[str, str]]:
    """Normalise a provider payload into [{title, url, snippet}]."""
    out: list[dict[str, str]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        url = _norm_url(str(row.get("url") or row.get("link") or ""))
        if not url:
            continue
        title = _clean_snippet(row.get("title"), 200) or _host(url) or url
        snippet = _clean_snippet(
            row.get("description") or row.get("content") or row.get("snippet") or row.get("summary"),
            400,
        )
        out.append({"title": title, "url": url, "snippet": snippet})
        if len(out) >= count:
            break
    return out


async def _brave_search(ctx: ToolContext, client: httpx.AsyncClient, query: str, count: int) -> list[dict[str, str]]:
    """Brave Search API (https://api.search.brave.com/res/v1/web/search)."""
    headers = _headers(ctx, accept="application/json")
    headers["X-Subscription-Token"] = ctx.cfg.brave_api_key
    resp = await client.get(
        BRAVE_ENDPOINT,
        params={"q": query, "count": count},
        headers=headers,
        timeout=float(ctx.cfg.fetch_timeout or 25.0),
        follow_redirects=True,
    )
    if resp.status_code >= 400:
        _log_of(ctx).warning("brave search HTTP %s for %r: %s", resp.status_code, query, truncate(resp.text, 200))
        return []
    data = resp.json()
    rows = (data.get("web") or {}).get("results") if isinstance(data, dict) else None
    return _rows_to_results(rows or [], count)


async def _tavily_search(ctx: ToolContext, client: httpx.AsyncClient, query: str, count: int) -> list[dict[str, str]]:
    """Tavily Search API (POST https://api.tavily.com/search)."""
    resp = await client.post(
        TAVILY_ENDPOINT,
        json={
            "api_key": ctx.cfg.tavily_api_key,
            "query": query,
            "max_results": count,
            "search_depth": "basic",
        },
        headers=_headers(ctx, accept="application/json"),
        timeout=float(ctx.cfg.fetch_timeout or 25.0),
    )
    if resp.status_code >= 400:
        _log_of(ctx).warning("tavily search HTTP %s for %r: %s", resp.status_code, query, truncate(resp.text, 200))
        return []
    data = resp.json()
    rows = data.get("results") if isinstance(data, dict) else None
    return _rows_to_results(rows or [], count)


async def _searxng_search(ctx: ToolContext, client: httpx.AsyncClient, query: str, count: int) -> list[dict[str, str]]:
    """Self-hosted SearXNG JSON API ({SEARXNG_URL}/search?format=json)."""
    base = (ctx.cfg.searxng_url or "").strip().rstrip("/")
    resp = await client.get(
        f"{base}/search",
        params={"q": query, "format": "json", "language": "en", "safesearch": 1},
        headers=_headers(ctx, accept="application/json"),
        timeout=float(ctx.cfg.fetch_timeout or 25.0),
        follow_redirects=True,
    )
    if resp.status_code >= 400:
        _log_of(ctx).warning("searxng HTTP %s for %r: %s", resp.status_code, query, truncate(resp.text, 200))
        return []
    data = resp.json()
    rows = data.get("results") if isinstance(data, dict) else None
    return _rows_to_results(rows or [], count)


async def web_search(ctx: ToolContext, query: str, count: int = 5) -> list[dict[str, str]]:
    """
    Query the configured search backend and return [{title, url, snippet}].

    Returns an empty list (never raises) when no provider/key is configured or
    when the backend fails; the reason is written to the agent log.
    """
    query = (query or "").strip()
    if not query:
        return []
    count = max(1, min(int(count or 5), 20))
    log = _log_of(ctx)
    provider = (getattr(ctx.cfg, "search_provider", "none") or "none").strip().lower()

    if provider == "none":
        log.warning("web_search: no SEARCH_PROVIDER configured; returning no results")
        return []
    if provider == "brave" and not ctx.cfg.brave_api_key:
        log.warning("web_search: SEARCH_PROVIDER=brave but BRAVE_API_KEY is empty")
        return []
    if provider == "tavily" and not ctx.cfg.tavily_api_key:
        log.warning("web_search: SEARCH_PROVIDER=tavily but TAVILY_API_KEY is empty")
        return []
    if provider == "searxng" and not (ctx.cfg.searxng_url or "").strip():
        log.warning("web_search: SEARCH_PROVIDER=searxng but SEARXNG_URL is empty")
        return []
    if provider not in {"brave", "tavily", "searxng"}:
        log.warning("web_search: unsupported SEARCH_PROVIDER=%r", provider)
        return []

    try:
        async with _http(ctx) as client:

            async def _once() -> list[dict[str, str]]:
                if provider == "brave":
                    return await _brave_search(ctx, client, query, count)
                if provider == "tavily":
                    return await _tavily_search(ctx, client, query, count)
                if provider == "searxng":
                    return await _searxng_search(ctx, client, query, count)
                return []

            return await retry_async(
                _once,
                attempts=2,
                base_delay=1.0,
                retry_on=(httpx.TransportError, httpx.TimeoutException),
                logger=log,
                label=f"search {query[:40]!r}",
            )
    except Exception as exc:  # noqa: BLE001 - search must never kill the turn
        log.warning("web_search(%r) failed: %s: %s", query, type(exc).__name__, exc)
        return []


# --------------------------------------------------------------------------- #
# Page reading
# --------------------------------------------------------------------------- #


def _extract_title(raw_html: str) -> str:
    match = _TITLE_RE.search(raw_html or "")
    if not match:
        return ""
    return truncate(_collapse_ws(_html.unescape(match.group(1))), 300)


def _extract_main(raw_html: str, url: str) -> str:
    """trafilatura main-content extraction; "" when unavailable or empty."""
    try:  # lazy: importing trafilatura costs RAM we only want to pay per fetch
        import trafilatura
    except Exception:  # noqa: BLE001 - optional dependency, any import error is fatal to it
        return ""
    try:
        extracted = trafilatura.extract(
            raw_html,
            url=url,
            include_comments=False,
            include_tables=True,
            favor_recall=True,
            output_format="txt",
        )
    except Exception as exc:  # noqa: BLE001
        _LOG.debug("trafilatura failed on %s: %s", url, exc)
        return ""
    return (extracted or "").strip()


async def _read_capped(resp: httpx.Response, cap: int) -> bytes:
    """Stream a response into memory, stopping hard at `cap` bytes."""
    chunks: list[bytes] = []
    total = 0
    async for chunk in resp.aiter_bytes():
        if not chunk:
            continue
        chunks.append(chunk)
        total += len(chunk)
        if total >= cap:
            break
    return b"".join(chunks)[:cap]


async def _fetch_once(ctx: ToolContext, client: httpx.AsyncClient, url: str, cap: int) -> dict[str, str]:
    """One attempt at downloading and cleaning a page."""
    out: dict[str, str] = {"url": url, "title": "", "text": "", "error": ""}
    timeout = float(ctx.cfg.fetch_timeout or 25.0)
    async with client.stream(
        "GET", url, headers=_headers(ctx), timeout=timeout, follow_redirects=True
    ) as resp:
        ctype = (resp.headers.get("content-type") or "").lower()
        if resp.status_code >= 400:
            out["error"] = f"HTTP {resp.status_code}"
            return out
        if "application/pdf" in ctype or url.lower().split("?", 1)[0].endswith(".pdf"):
            out["error"] = "PDF documents are not supported (convert to text first)"
            return out
        if ctype and not any(mime in ctype for mime in TEXTUAL_MIME):
            out["error"] = f"unsupported content-type: {ctype.split(';', 1)[0].strip()}"
            return out
        body = await _read_capped(resp, cap)

    charset_match = _CHARSET_RE.search(ctype)
    charset = charset_match.group(1) if charset_match else "utf-8"
    try:
        page = body.decode(charset, "replace")
    except (LookupError, UnicodeDecodeError):
        page = body.decode("utf-8", "replace")
    del body

    out["title"] = _extract_title(page)
    is_plain = "text/plain" in ctype or not re.search(r"(?is)<(html|body|div|p|article)\b", page[:4000])
    if is_plain:
        text = _collapse_ws(_html.unescape(page))
    else:
        text = _extract_main(page, url) or html_to_text(page)
        text = _collapse_ws(text)
    out["text"] = truncate(text, PAGE_TEXT_LIMIT)
    if not out["text"]:
        out["error"] = "no readable text extracted"
    return out


async def fetch_page(ctx: ToolContext, url: str) -> dict[str, str]:
    """
    Download one page and return {"url", "title", "text", "error"}.

    Follows redirects, only accepts text/html | xhtml | plain, caps the body at
    cfg.fetch_max_bytes, extracts the main content (trafilatura, with a
    dependency-free fallback), keeps the <title>, truncates to ~12k chars and
    reports PDFs as unsupported.  One retry, and it never raises.
    """
    url = (url or "").strip()
    result: dict[str, str] = {"url": url, "title": "", "text": "", "error": ""}
    if not url.lower().startswith(("http://", "https://")):
        result["error"] = "only http:// and https:// URLs are supported"
        return result

    cap = max(50_000, int(getattr(ctx.cfg, "fetch_max_bytes", 3_000_000) or 3_000_000))
    log = _log_of(ctx)
    try:
        async with _http(ctx) as client:

            async def _once() -> dict[str, str]:
                return await _fetch_once(ctx, client, url, cap)

            fetched = await retry_async(
                _once,
                attempts=2,
                base_delay=1.0,
                retry_on=(httpx.TransportError, httpx.TimeoutException),
                logger=log,
                label=f"fetch {url[:60]}",
            )
        return fetched if isinstance(fetched, dict) else result
    except Exception as exc:  # noqa: BLE001
        log.warning("fetch_page(%s) failed: %s: %s", url, type(exc).__name__, exc)
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result


# --------------------------------------------------------------------------- #
# RSS
# --------------------------------------------------------------------------- #


async def rss_fetch(ctx: ToolContext, url: str, limit: int = 10) -> list[dict[str, str]]:
    """
    Read an RSS 2.0 / Atom feed and return newest-first-ish items.

    Each item: {"title", "url", "link", "published", "summary", "source"}.
    Returns [] on any failure (never raises).
    """
    url = (url or "").strip()
    if not url.lower().startswith(("http://", "https://")):
        return []
    limit = max(1, min(int(limit or 10), 50))
    log = _log_of(ctx)
    cap = max(50_000, int(getattr(ctx.cfg, "fetch_max_bytes", 3_000_000) or 3_000_000))
    try:
        async with _http(ctx) as client:

            async def _once() -> str:
                resp = await client.get(
                    url,
                    headers=_headers(ctx, accept="application/rss+xml,application/atom+xml,application/xml,text/xml,*/*"),
                    timeout=float(ctx.cfg.fetch_timeout or 25.0),
                    follow_redirects=True,
                )
                resp.raise_for_status()
                return resp.text[:cap]

            xml = await retry_async(
                _once,
                attempts=2,
                base_delay=1.0,
                retry_on=(httpx.TransportError, httpx.TimeoutException),
                logger=log,
                label=f"rss {url[:60]}",
            )
    except Exception as exc:  # noqa: BLE001
        log.warning("rss_fetch(%s) failed: %s: %s", url, type(exc).__name__, exc)
        return []

    out: list[dict[str, str]] = []
    for item in rss_parse(xml, limit=limit):
        link = _norm_url(item.get("link"))
        out.append(
            {
                "title": truncate(_collapse_ws(item.get("title") or ""), 200) or link,
                "url": link,
                "link": link,
                "published": (item.get("published") or "").strip(),
                "summary": truncate(_collapse_ws(item.get("summary") or ""), 400),
                "source": _host(link) or _host(url),
            }
        )
    return out


def _sort_newest_first(items: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    """Newest first; undated items keep their relative order at the end."""

    def key(item: dict[str, str]) -> float:
        dt = _parse_feed_date(item.get("published") or "")
        return dt.timestamp() if dt else 0.0

    return sorted(items, key=key, reverse=True)


# --------------------------------------------------------------------------- #
# Deep research
# --------------------------------------------------------------------------- #

_PLANNER_SYSTEM = (
    "You are a research planner. You turn a research question into a handful of "
    "short, high-signal web search queries. You answer with JSON only."
)

_REPORT_SYSTEM = (
    "You are a rigorous research analyst writing for one busy person reading on a phone. "
    "Use ONLY the numbered sources provided; never invent facts, numbers, quotes or URLs. "
    "Write clean Markdown with exactly this structure:\n"
    "# <short descriptive title>\n"
    "## TL;DR\n"
    "- 3 to 5 bullets with the most important conclusions\n"
    "## Key findings\n"
    "Numbered findings in prose. After every factual claim put the source marker(s) it "
    "came from, e.g. [2] or [1][4].\n"
    "## Uncertainties\n"
    "What the sources disagree on, what is thin, old, or unverified, and what could not be answered.\n"
    "## Next steps\n"
    "2 to 4 concrete, actionable next steps for the reader.\n"
    "## Sources\n"
    "A numbered list, one line per source, copied verbatim in the form "
    "`[n] Title — https://exact-url`. Every URL must be exactly as given in the evidence.\n"
    "Rules: keep the whole report under 900 words; no code fences; no source that is not in "
    "the evidence; if the evidence is thin, say so plainly in Uncertainties instead of guessing."
)


async def _plan_subqueries(ctx: ToolContext, question: str, max_subqueries: int) -> tuple[list[str], str]:
    """Ask the LLM for 3-4 search angles; fall back to the raw question."""
    prompt = (
        f"Research question: {question}\n\n"
        f"Produce at most {max_subqueries} distinct web search queries (3-10 words each, "
        "concrete nouns, no quotes or operators) that together cover the question, plus one "
        "sentence describing what matters most.\n"
        'Answer with JSON only: {"subqueries": ["...", "..."], "focus": "..."}'
    )
    try:
        data = await ctx.llm.json_call(prompt, system=_PLANNER_SYSTEM, task="research", max_tokens=400)
    except Exception as exc:  # noqa: BLE001
        _log_of(ctx).warning("deep_research: planning failed (%s); using the raw question", exc)
        return [question], ""

    subqueries: list[str] = []
    focus = ""
    if isinstance(data, dict):
        raw = data.get("subqueries") or data.get("queries") or data.get("angles") or []
        if isinstance(raw, str):
            raw = [raw]
        if isinstance(raw, list):
            for item in raw:
                text = str(item).strip().strip('"')
                if text and text not in subqueries:
                    subqueries.append(text)
        focus = str(data.get("focus") or data.get("goal") or "").strip()
    subqueries = subqueries[:max_subqueries]
    return (subqueries or [question]), focus


def _collect_results(batches: Iterable[Any], limit: int) -> list[dict[str, str]]:
    """Flatten search batches, drop failures, dedupe URLs, keep the first `limit`."""
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for batch in batches:
        if isinstance(batch, BaseException) or not isinstance(batch, list):
            continue
        for row in batch:
            if not isinstance(row, dict):
                continue
            url = _norm_url(row.get("url"))
            if not url or url.lower() in seen:
                continue
            seen.add(url.lower())
            out.append(
                {
                    "title": str(row.get("title") or _host(url) or url),
                    "url": url,
                    "snippet": str(row.get("snippet") or ""),
                }
            )
            if len(out) >= limit:
                return out
    return out


def _evidence_block(sources: Sequence[dict[str, Any]]) -> str:
    """Numbered evidence, ~2500 chars each, ~20000 chars overall."""
    parts: list[str] = []
    total = 0
    for src in sources:
        body = (src.get("text") or src.get("snippet") or "(no content retrieved)").replace("\r", "")
        body = truncate(_collapse_ws(body), SOURCE_TEXT_LIMIT)
        block = f"[{src['n']}] {src['title']}\nURL: {src['url']}\n{body}"
        remaining = EVIDENCE_TOTAL_LIMIT - total
        if remaining < 200:
            break
        if len(block) > remaining:
            block = truncate(block, remaining)
        parts.append(block)
        total += len(block)
    return "\n\n---\n\n".join(parts)


def _fallback_report(
    question: str,
    sources: Sequence[dict[str, Any]],
    note: str,
    subqueries: Sequence[str],
) -> str:
    """Deterministic Markdown report used when synthesis is impossible."""
    lines = [f"# Research: {question}", "", "## TL;DR", f"- {note}", "", "## Key findings"]
    if sources:
        for src in sources:
            detail = truncate(_collapse_ws(src.get("snippet") or src.get("text") or "no content retrieved"), 300)
            lines.append(f"- [{src['n']}] **{src['title']}** — {detail}")
    else:
        lines.append("- No web sources could be retrieved, so nothing could be verified.")
    lines += [
        "",
        "## Uncertainties",
        note,
        "",
        "## Next steps",
        (
            "- Re-run the research once the network is reachable."
            if sources
            else "- Configure SEARCH_PROVIDER (brave/tavily/searxng) and re-run to get sourced findings."
        ),
        "",
        "## Sources",
    ]
    for src in sources:
        lines.append(f"[{src['n']}] {src['title']} — {src['url']}")
    if not sources:
        lines.append("(none)")
    if subqueries:
        lines += ["", "## Queries used"] + [f"- {q}" for q in subqueries]
    return "\n".join(lines)


def _ensure_source_urls(markdown: str, sources: Sequence[dict[str, Any]]) -> str:
    """Guarantee every source URL is literally present in the report."""
    missing = [s for s in sources if s["url"] not in (markdown or "")]
    if not missing:
        return markdown
    appendix = ["", "", "## Source URLs (verification)"]
    appendix += [f"[{s['n']}] {s['title']} — {s['url']}" for s in missing]
    return (markdown or "").rstrip() + "\n".join(appendix)


async def deep_research(
    ctx: ToolContext,
    question: str,
    max_sources: int | None = None,
    send_progress: bool = True,
) -> dict[str, Any]:
    """
    Plan -> search -> read -> synthesise -> save, for one research question.

    Returns {"question", "report_path", "markdown", "sources", "pages_ok", "subqueries"}.
    Never raises: LLM, network and filesystem failures all degrade gracefully.
    """
    question = (question or "").strip() or "Untitled research question"
    cfg = ctx.cfg
    log = _log_of(ctx)
    limit = int(max_sources or cfg.research_max_sources or 8)
    limit = max(1, min(limit, 20))
    max_sub = max(1, min(int(getattr(cfg, "research_max_subqueries", 4) or 4), 6))
    now = local_now(getattr(cfg, "timezone", None))

    # ---- a. plan ---------------------------------------------------------- #
    subqueries, focus = await _plan_subqueries(ctx, question, max_sub)
    if send_progress:
        await ctx.status(f"🔎 Researching {len(subqueries)} angles…")

    # ---- b. search -------------------------------------------------------- #
    batches = await gather_limited(
        [web_search(ctx, subq, count=4) for subq in subqueries],
        limit=SEARCH_CONCURRENCY,
    )
    candidates = _collect_results(batches, limit)

    # ---- c. read ---------------------------------------------------------- #
    if send_progress and candidates:
        await ctx.status(f"📄 Reading {len(candidates)} sources…")
    pages = await gather_limited(
        [fetch_page(ctx, cand["url"]) for cand in candidates],
        limit=FETCH_CONCURRENCY,
    )

    sources: list[dict[str, Any]] = []
    pages_ok = 0
    for index, (cand, page) in enumerate(zip(candidates, pages), start=1):
        page = page if isinstance(page, dict) else {}
        text = (page.get("text") or "").strip()
        error = str(page.get("error") or "")
        ok = bool(text) and not error
        if ok:
            pages_ok += 1
        sources.append(
            {
                "n": index,
                "title": (page.get("title") or cand.get("title") or "").strip() or cand["url"],
                "url": cand["url"],
                "snippet": cand.get("snippet") or "",
                "text": text,
                "error": error,
                "fetched": ok,
            }
        )

    # ---- d/e. synthesise -------------------------------------------------- #
    if not sources:
        note = (
            "No search results were returned. Either no search provider is configured "
            "(SEARCH_PROVIDER=none) or the search backend failed, so no sourced findings "
            "could be produced."
        )
        markdown = _fallback_report(question, sources, note, subqueries)
    else:
        thin = pages_ok < 2
        note = (
            f"Only {pages_ok} of {len(sources)} sources could be read in full; the findings below "
            "rely mostly on search-engine snippets."
            if thin
            else ""
        )
        user_prompt = [
            f"Research question: {question}",
            f"Focus requested by the planner: {focus}" if focus else "",
            f"Search angles used: {', '.join(subqueries)}",
            (
                "IMPORTANT: full page text could not be retrieved for most sources. Build the report "
                "from the snippets only, and state clearly in Uncertainties that it is snippet-based."
                if thin
                else ""
            ),
            "",
            "Numbered evidence (cite with the bracketed numbers):",
            "",
            _evidence_block(sources),
        ]
        markdown = ""
        try:
            resp = await ctx.llm.chat(
                [
                    {"role": "system", "content": _REPORT_SYSTEM},
                    {"role": "user", "content": "\n".join(part for part in user_prompt if part is not None)},
                ],
                model=ctx.llm.pick_model("research"),
                temperature=0.2,
                max_tokens=2500,
                label="research",
            )
            markdown = (resp.content or "").strip()
        except Exception as exc:  # noqa: BLE001
            log.warning("deep_research: synthesis failed: %s: %s", type(exc).__name__, exc)

        if not markdown:
            markdown = _fallback_report(
                question,
                sources,
                note or "The synthesis model was unavailable; this report is assembled from the raw sources.",
                subqueries,
            )
        else:
            if note:
                markdown = f"> {note}\n\n{markdown}"
            markdown = _ensure_source_urls(markdown, sources)

    # ---- f. save ---------------------------------------------------------- #
    report_path = ""
    filename = f"{slugify(question, 50)}-{now.strftime('%Y%m%d-%H%M')}.md"
    try:
        target = safe_path(filename, root=config.REPORTS_DIR)
        write_text(target, markdown)
        report_path = str(target)
    except Exception as exc:  # noqa: BLE001
        log.warning("deep_research: could not save report %s: %s", filename, exc)

    return {
        "question": question,
        "report_path": report_path,
        "markdown": markdown,
        "sources": [{"n": s["n"], "title": s["title"], "url": s["url"]} for s in sources],
        "pages_ok": pages_ok,
        "subqueries": subqueries,
    }


# --------------------------------------------------------------------------- #
# Proactive opportunity hunting
# --------------------------------------------------------------------------- #

_HUNT_TEMPLATES: dict[str, tuple[str, ...]] = {
    "jobs": (
        "{kw} remote job opening hiring",
        "{kw} hiring contract role remote",
        "{kw} job vacancy apply",
    ),
    "freelance": (
        "{kw} freelance project gig",
        "{kw} contract work freelance platform",
        "{kw} paid freelance opportunity",
    ),
    "news": (
        "{kw} latest news",
        "{kw} announcement update",
        "{kw} release funding round",
    ),
    "deadlines": (
        "{kw} grant application deadline",
        "{kw} call for papers deadline",
        "{kw} hackathon fellowship apply deadline",
    ),
    "mixed": (
        "{kw} remote job or contract opportunity",
        "{kw} freelance gig hiring",
        "{kw} grant fellowship application deadline",
        "{kw} latest news announcement",
    ),
}

_HUNT_FALLBACK_TERMS: dict[str, str] = {
    "jobs": "remote software jobs",
    "freelance": "freelance software projects",
    "news": "technology news",
    "deadlines": "grant fellowship deadline",
    "mixed": "remote opportunities freelance projects",
}

_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "these", "those", "are", "was", "were",
    "have", "has", "had", "not", "but", "all", "any", "can", "will", "would", "could", "should",
    "about", "into", "over", "more", "most", "also", "than", "then", "them", "they", "their",
    "there", "when", "where", "which", "while", "who", "why", "how", "what", "your", "you", "our",
    "out", "off", "one", "two", "three", "very", "just", "like", "want", "wants", "need", "needs",
    "use", "uses", "using", "used", "get", "gets", "make", "makes", "made", "work", "works",
    "working", "project", "projects", "experience", "years", "year", "skill", "skills", "goal",
    "goals", "interest", "interests", "profile", "summary", "name", "email", "phone", "location",
    "section", "notes", "note", "able", "well", "plus", "etc", "new", "good", "great", "strong",
    "looking", "look", "help", "helps", "want", "daily", "currently", "also", "build", "building",
    "thing", "things", "time", "times", "way", "ways", "day", "days", "week", "month", "team",
}

_FOCUS_MARKERS = ("goal", "skill", "interest", "learn", "looking for", "want", "target", "stack", "expert")


def _profile_keywords(text: str, limit: int = 12) -> list[str]:
    """Cheap keyword extraction: goal/skill lines weigh 3x, everything else 1x."""
    text = text or ""
    focus_lines = [
        line for line in text.splitlines() if any(marker in line.lower() for marker in _FOCUS_MARKERS)
    ]

    def tokens(blob: str) -> list[str]:
        out: list[str] = []
        for raw in re.findall(r"[a-zA-Z][a-zA-Z0-9+#.\-]{2,}", blob.lower()):
            word = raw.rstrip(".-")
            if len(word) > 2 and word not in _STOPWORDS and not word.isdigit():
                out.append(word)
        return out

    weights: dict[str, int] = {}
    for word in tokens(" ".join(focus_lines)):
        weights[word] = weights.get(word, 0) + 3
    for word in tokens(text):
        weights[word] = weights.get(word, 0) + 1
    ranked = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))
    return [word for word, _ in ranked[:limit]]


def _hunt_queries(keywords: Sequence[str], kind: str, count: int = 5) -> list[str]:
    """Build 3-5 targeted queries from the profile keywords and the hunt kind."""
    templates = _HUNT_TEMPLATES.get(kind) or _HUNT_TEMPLATES["mixed"]
    base = " ".join(list(keywords)[:3]).strip() or _HUNT_FALLBACK_TERMS.get(kind, "remote opportunities")
    queries: list[str] = [template.format(kw=base) for template in templates]
    for keyword in list(keywords)[:3]:
        queries.append(f"{keyword} remote opportunity 2026")
    deduped: list[str] = []
    for query in queries:
        if query not in deduped:
            deduped.append(query)
    return deduped[:count]


async def _match_reasons(
    ctx: ToolContext,
    items: Sequence[dict[str, str]],
    profile_excerpt: str,
    keywords: Sequence[str],
) -> dict[int, str]:
    """One LLM call mapping each item to a 'why it matches your profile' line."""
    if not items:
        return {}
    listing = "\n".join(
        f"{idx}. {item.get('title', '')}\n   URL: {item.get('url', '')}\n"
        f"   snippet: {truncate(_collapse_ws(item.get('snippet', '')), 200)}"
        for idx, item in enumerate(items, start=1)
    )
    prompt = (
        "A person's profile:\n"
        f"{truncate(profile_excerpt, 2500) or '(profile is empty)'}\n\n"
        f"Profile keywords: {', '.join(keywords) or '(none extracted)'}\n\n"
        "Candidate opportunities found on the web:\n"
        f"{listing}\n\n"
        "For EACH numbered candidate write one short sentence (max 25 words, second person) "
        "saying why it does or does not fit this profile. Be concrete and honest; if it is a "
        "poor fit, say so.\n"
        'Answer with JSON only: {"matches": [{"n": 1, "why": "..."}]}'
    )
    try:
        data = await ctx.llm.json_call(prompt, task="json", max_tokens=900)
    except Exception as exc:  # noqa: BLE001
        _log_of(ctx).warning("hunt_opportunities: match reasons failed (%s)", exc)
        data = None

    rows: Any = []
    if isinstance(data, dict):
        rows = data.get("matches") or data.get("results") or data.get("items") or []
        if isinstance(rows, dict):  # tolerate {"1": "why", ...}
            rows = [{"n": key, "why": value} for key, value in rows.items()]
    elif isinstance(data, list):
        rows = data

    reasons: dict[int, str] = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        try:
            number = int(row.get("n") or row.get("index") or row.get("id") or 0)
        except (TypeError, ValueError):
            continue
        why = str(row.get("why") or row.get("reason") or "").strip()
        if 1 <= number <= len(items) and why:
            reasons[number] = truncate(why, 240)
    return reasons


async def hunt_opportunities(ctx: ToolContext, kind: str = "mixed") -> dict[str, Any]:
    """
    Profile-driven proactive hunting: search for opportunities and explain the fit.

    Returns {"kind", "keywords", "items", "count", "report_path", "markdown",
    "profile_used"}.  With an empty profile it falls back to generic queries for
    the kind and still returns a usable digest; it never raises.
    """
    kind = (kind or "mixed").strip().lower()
    if kind not in _HUNT_TEMPLATES:
        kind = "mixed"
    log = _log_of(ctx)
    now = local_now(getattr(ctx.cfg, "timezone", None))

    profile = ""
    try:
        if config.PROFILE_PATH.exists():
            profile = read_text(config.PROFILE_PATH, max_bytes=200_000)
    except Exception as exc:  # noqa: BLE001
        log.warning("hunt_opportunities: could not read profile: %s", exc)
    keywords = _profile_keywords(profile)
    queries = _hunt_queries(keywords, kind)

    batches = await gather_limited(
        [web_search(ctx, query, count=5) for query in queries],
        limit=SEARCH_CONCURRENCY,
    )
    items = _collect_results(batches, DIGEST_ITEM_LIMIT)

    reasons = await _match_reasons(ctx, items, profile, keywords)
    for index, item in enumerate(items, start=1):
        item["source"] = _host(item.get("url", ""))
        item["why"] = reasons.get(index) or (
            f"Matches your profile keywords: {', '.join(list(keywords)[:4])}"
            if keywords
            else "Generic opportunity for this hunt kind."
        )

    stamp = now.strftime("%Y-%m-%d %H:%M")
    md: list[str] = [
        f"# Opportunity digest — {kind}",
        "",
        f"_Generated {stamp} · {len(items)} items · profile keywords: "
        f"{', '.join(keywords) if keywords else '(none — generic search)'}_",
        "",
    ]
    if not items:
        md += [
            "No opportunities were found. Either the search provider is not configured "
            "or the queries returned nothing this time.",
            "",
            "Queries tried:",
        ]
        md += [f"- {query}" for query in queries]
    for index, item in enumerate(items, start=1):
        md += [
            f"## {index}. {item['title']}",
            f"URL: {item['url']}",
            f"Source: {item.get('source') or _host(item['url'])}",
            "",
            f"{item.get('snippet') or '(no snippet)'}",
            "",
            f"Why it matches your profile: {item['why']}",
            "",
        ]
    markdown = "\n".join(md)

    report_path = ""
    filename = f"opportunities/{slugify('hunt-' + kind, 40)}-{now.strftime('%Y%m%d-%H%M')}.md"
    try:
        target = safe_path(filename, root=config.REPORTS_DIR)
        write_text(target, markdown)
        report_path = str(target)
    except Exception as exc:  # noqa: BLE001
        log.warning("hunt_opportunities: could not save digest: %s", exc)

    return {
        "kind": kind,
        "keywords": keywords,
        "items": items,
        "count": len(items),
        "report_path": report_path,
        "markdown": markdown,
        "profile_used": bool(profile.strip()),
    }


# --------------------------------------------------------------------------- #
# Telegram-facing formatting
# --------------------------------------------------------------------------- #


def _format_results(results: Sequence[dict[str, str]], heading: str) -> str:
    """Search rows as Telegram HTML, kept well under the tool-output budget."""
    if not results:
        return "No results."
    lines = [heading]
    total = len(heading)
    for index, row in enumerate(results, start=1):
        line = f"{index}. {_link(row['url'], truncate(row.get('title') or row['url'], 90))}\n   {esc(truncate(row.get('snippet') or '', 260))}"
        if total + len(line) > 6000:
            lines.append(f"… {len(results) - index + 1} more results omitted")
            break
        lines.append(line)
        total += len(line)
        if index >= 20:
            break
    return "\n".join(lines)


def _format_digest(result: dict[str, Any]) -> str:
    """Opportunity digest as Telegram HTML."""
    items = result.get("items") or []
    head = f"🎯 <b>Opportunity hunt — {esc(result.get('kind', 'mixed'))}</b>"
    if not result.get("profile_used"):
        head += "\n<i>No profile found; using generic queries for this kind.</i>"
    if not items:
        return head + "\n\nNo results found. Check search_status to see whether a provider is configured."
    lines = [head, ""]
    total = len(head)
    for index, item in enumerate(items, start=1):
        block = (
            f"<b>{index}.</b> {_link(item.get('url', ''), truncate(item.get('title') or '', 90))}\n"
            f"   {esc(truncate(item.get('snippet') or '', 200))}\n"
            f"   <i>→ {esc(truncate(item.get('why') or '', 200))}</i>"
        )
        if total + len(block) > TOOL_TEXT_LIMIT:
            lines.append(f"… {len(items) - index + 1} more items in the saved digest")
            break
        lines.append(block)
        total += len(block)
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Tool registration
# --------------------------------------------------------------------------- #


def register(registry: ToolRegistry) -> None:
    """Attach the research tools to the shared registry."""

    # ---------------------------- web search ---------------------------- #
    @registry.tool(
        "web_search",
        "Search the live web and get back ranked result titles, URLs and snippets. "
        "Use it for anything current or factual (news, prices, releases, docs, companies, people) "
        "or to find pages worth reading with fetch_url. Keep queries short and keyword-like. "
        "Returns nothing if no search provider is configured — call search_status to check. "
        "For multi-source analysis, use deep_research instead of many manual searches.",
        schema(
            {
                "query": P("string", "Search query; plain keywords work best, e.g. 'raspberry pi zero 2 w power draw'"),
                "count": P("integer", "How many results to return (1-20, default 5)"),
            },
            required=["query"],
        ),
        tags=("research", "web"),
    )
    async def web_search_tool(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        query = str(args.get("query") or "").strip()
        if not query:
            return ToolResult(ok=False, text="query is required")
        count = _int_arg(args, "count", 5, 1, 20)
        results = await web_search(ctx, query, count=count)
        if not results:
            return ToolResult(
                ok=False,
                text=(
                    f"No results for {query!r}. Either no search provider is configured "
                    "(SEARCH_PROVIDER=none / missing API key) or the backend returned nothing. "
                    "Run search_status to check."
                ),
                data={"query": query, "results": []},
            )
        return ToolResult(
            text=_format_results(results, f"🔎 <b>Results for</b> {esc(truncate(query, 120))}"),
            data={"query": query, "results": results},
        )

    # ---------------------------- fetch url ----------------------------- #
    @registry.tool(
        "fetch_url",
        "Download one web page and return its readable text (main article body, title and URL), "
        "with scripts, ads and navigation stripped. Use after web_search when a snippet is not "
        "enough, or when the user gives you a link to read or summarise. "
        "Only HTML/plain-text pages are supported: PDFs and binaries are reported as unsupported.",
        schema(
            {
                "url": P("string", "Absolute http(s) URL of the page to read"),
            },
            required=["url"],
        ),
        tags=("research", "web"),
    )
    async def fetch_url_tool(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        url = str(args.get("url") or "").strip()
        if not url:
            return ToolResult(ok=False, text="url is required")
        page = await fetch_page(ctx, url)
        if page.get("error") and not page.get("text"):
            return ToolResult(ok=False, text=f"Could not read {url}: {page['error']}", data=page)
        header = f"📄 <b>{esc(truncate(page.get('title') or url, 140))}</b>\n<code>{esc(page['url'])}</code>"
        if page.get("error"):
            header += f"\n<i>note: {esc(page['error'])}</i>"
        body = esc(truncate(page.get("text") or "", 6000))
        return ToolResult(text=f"{header}\n\n{body}", data=page)

    # ---------------------------- deep research ------------------------- #
    @registry.tool(
        "deep_research",
        "Run a full multi-source research job: plan search angles, search the web, read the best "
        "pages, then write a cited Markdown report (TL;DR, key findings with [n] citations, "
        "uncertainties, next steps, numbered source list) saved under reports/. "
        "Use for questions that need synthesis across sources ('explain/compare/what is the state of…', "
        "buying or hardware decisions, background on a topic). It takes a while and uses the smart "
        "model, so do not use it for a single lookup — that is web_search. The saved report path is "
        "returned and the report is shown to the user.",
        schema(
            {
                "question": P("string", "The research question in plain language"),
                "max_sources": P("integer", "How many pages to read (1-20, default from RESEARCH_MAX_SOURCES)"),
            },
            required=["question"],
        ),
        tags=("research", "web", "report"),
    )
    async def deep_research_tool(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        question = str(args.get("question") or "").strip()
        if not question:
            return ToolResult(ok=False, text="question is required")
        max_sources = args.get("max_sources")
        try:
            max_sources = int(max_sources) if max_sources is not None else None
        except (TypeError, ValueError):
            max_sources = None
        result = await deep_research(ctx, question, max_sources=max_sources, send_progress=True)

        markdown = result.get("markdown") or ""
        sources = result.get("sources") or []
        report_path = result.get("report_path") or ""
        head = f"🧠 <b>Research complete:</b> {esc(truncate(question, 160))}"
        tldr = _tldr(markdown) or "_(no TL;DR section was produced — see the saved report)_"
        parts = [head, "", tldr, "", "<b>Sources</b>"]
        parts += [
            f"{src['n']}. {_link(src['url'], truncate(src['title'], 80))}"
            for src in sources[:8]
        ]
        if not sources:
            parts.append("(none — no search provider configured or no results returned)")
        parts += [
            "",
            f"Read {result.get('pages_ok', 0)} of {len(sources)} sources fully.",
        ]
        if report_path:
            parts.append(f"Saved: <code>{esc(report_path)}</code>")
        text = "\n".join(parts)
        if len(text) > TOOL_TEXT_LIMIT:  # never truncate mid-tag
            text = "\n".join(
                [head, "", tldr, "", f"Saved: <code>{esc(report_path)}</code>" if report_path else ""]
            )
        artifacts = [Path(report_path)] if report_path else []
        return ToolResult(
            text=text,
            data=result,
            artifacts=artifacts,
            reveal_to_user=True,
        )

    # ---------------------------- rss digest ---------------------------- #
    @registry.tool(
        "rss_digest",
        "Fetch one or more RSS/Atom feeds and return the merged headlines, newest first, with links "
        "and timestamps. Use for 'what's new on <site/blog/channel>', for scheduled digests, or when "
        "the user pastes feed URLs. No API key needed.",
        schema(
            {
                "urls": P(
                    "string",
                    "One feed URL, or several separated by commas (a JSON array of strings also works)",
                ),
                "limit": P("integer", "Max headlines per feed (1-50, default 10)"),
            },
            required=["urls"],
        ),
        tags=("research", "feeds"),
    )
    async def rss_digest_tool(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raw = args.get("urls")
        if isinstance(raw, (list, tuple)):
            urls = [str(u).strip() for u in raw if str(u).strip()]
        else:
            urls = [piece.strip() for piece in str(raw or "").replace(";", ",").split(",") if piece.strip()]
        if not urls:
            return ToolResult(ok=False, text="urls is required (one or more feed URLs)")
        limit = _int_arg(args, "limit", 10, 1, 50)

        batches = await gather_limited([rss_fetch(ctx, url, limit=limit) for url in urls], limit=SEARCH_CONCURRENCY)
        items: list[dict[str, str]] = []
        failed: list[str] = []
        for url, batch in zip(urls, batches):
            if isinstance(batch, BaseException) or not batch:
                failed.append(url)
                continue
            items.extend(batch)
        items = _sort_newest_first(items)

        if not items:
            return ToolResult(
                ok=False,
                text="No headlines found. Failed feeds: " + (", ".join(failed) or "none") +
                " (a feed may be HTML-only, blocked, or unavailable).",
                data={"feeds": urls, "items": []},
            )

        lines = [f"📰 <b>Feed digest</b> — {len(items)} headlines from {len(urls) - len(failed)}/{len(urls)} feeds", ""]
        total = len(lines[0])
        for index, item in enumerate(items, start=1):
            stamp = (item.get("published") or "").strip()
            block = (
                f"{index}. {_link(item.get('url') or '', truncate(item.get('title') or '', 110))}"
                + (f"\n   <i>{esc(truncate(stamp, 40))}</i>" if stamp else "")
            )
            if total + len(block) > 6000:
                lines.append(f"… {len(items) - index + 1} more headlines omitted")
                break
            lines.append(block)
            total += len(block)
        if failed:
            lines += ["", f"<i>Feeds that failed: {esc(', '.join(failed))}</i>"]
        return ToolResult(text="\n".join(lines), data={"feeds": urls, "items": items})

    # ---------------------------- hunt ---------------------------------- #
    @registry.tool(
        "hunt_opportunities",
        "Proactively hunt for opportunities that fit the user's saved profile (memory/profile.md): "
        "job openings, freelance gigs, relevant news, or upcoming deadlines. Returns a digest where "
        "each hit has a one-line 'why it matches your profile', and saves it under reports/opportunities/. "
        "Use when the user asks for jobs/gigs/leads/opportunities, or from a scheduled 'hunt' job.",
        schema(
            {
                "kind": P(
                    "string",
                    "What to hunt for",
                    enum=["jobs", "freelance", "news", "deadlines", "mixed"],
                ),
            },
        ),
        tags=("research", "proactive"),
    )
    async def hunt_opportunities_tool(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        kind = str(args.get("kind") or "mixed").strip().lower()
        if kind not in _HUNT_TEMPLATES:
            kind = "mixed"
        result = await hunt_opportunities(ctx, kind)
        text = _format_digest(result)
        report_path = result.get("report_path") or ""
        if report_path:
            text += f"\n\nSaved digest: <code>{esc(report_path)}</code>"
        return ToolResult(
            text=text,
            data=result,
            artifacts=[Path(report_path)] if report_path else [],
            reveal_to_user=True,
        )

    # ---------------------------- search status ------------------------- #
    @registry.tool(
        "search_status",
        "Report how web search is configured: the active provider (brave/tavily/searxng/none), whether "
        "its API key or URL is present (the key itself is never shown), and whether the optional "
        "trafilatura page extractor is installed. Use when web_search or deep_research returns nothing.",
        schema(),
        tags=("research", "system"),
    )
    async def search_status(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        cfg = ctx.cfg
        provider = (getattr(cfg, "search_provider", "none") or "none").strip().lower()
        key_present = {
            "brave": bool(cfg.brave_api_key),
            "tavily": bool(cfg.tavily_api_key),
            "searxng": bool((cfg.searxng_url or "").strip()),
        }
        try:
            import trafilatura  # noqa: F401

            extractor = "trafilatura (installed)"
        except Exception:  # noqa: BLE001
            extractor = "regex fallback (trafilatura not installed)"
        endpoint = {
            "brave": BRAVE_ENDPOINT,
            "tavily": TAVILY_ENDPOINT,
            "searxng": (cfg.searxng_url or "").strip().rstrip("/") + "/search" if (cfg.searxng_url or "").strip() else "(not set)",
        }.get(provider, "(none)")

        lines = [
            "🔎 <b>Search status</b>",
            f"Provider: <b>{esc(provider)}</b>" + ("" if provider != "none" else " — web search is disabled"),
            f"Endpoint: <code>{esc(endpoint)}</code>",
            f"Brave key: {'set' if key_present['brave'] else 'missing'}",
            f"Tavily key: {'set' if key_present['tavily'] else 'missing'}",
            f"SearXNG URL: {'set' if key_present['searxng'] else 'missing'}",
            f"Page extractor: {esc(extractor)}",
            f"Depth limits: max {int(getattr(cfg, 'research_max_sources', 8) or 8)} sources, "
            f"{int(getattr(cfg, 'research_max_subqueries', 4) or 4)} subqueries, "
            f"fetch timeout {float(getattr(cfg, 'fetch_timeout', 25.0) or 25.0):.0f}s, "
            f"body cap {int(getattr(cfg, 'fetch_max_bytes', 3_000_000) or 3_000_000) // 1000} KB",
        ]
        if provider != "none" and not key_present.get(provider):
            lines.append("<i>The active provider has no API key/URL: web_search will return nothing.</i>")
        return ToolResult(
            text="\n".join(lines),
            data={
                "provider": provider,
                "endpoint": endpoint,
                "key_present": key_present,
                "extractor": extractor,
            },
        )
