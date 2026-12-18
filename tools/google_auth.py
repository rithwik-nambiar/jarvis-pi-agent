"""
tools/google_auth.py -- shared OAuth2 refresh-token access tokens for Google APIs.

Both tools/email_tool.py (Gmail REST) and tools/calendar_tool.py (Calendar v3)
need a short-lived bearer token minted from the long-lived GOOGLE_REFRESH_TOKEN
in config.  Keeping the minting code here means the two tool modules can share
one cached token and cannot import each other in a circle.

There is deliberately no google-api-python-client / googleapiclient dependency:
a single httpx POST plus a cached token is all this needs, which matters on a
512 MB Raspberry Pi Zero 2 W (the official SDK pulls in ~40 MB of libraries).

Nothing here ever raises for "Google is not configured" -- callers get None or a
GoogleError they can turn into a friendly ToolResult.
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx

import config
from core.context import ToolContext
from core.utils import truncate

TOKEN_URL = "https://oauth2.googleapis.com/token"
REFRESH_SKEW_SECONDS = 60.0  # refresh this long before the token really expires
DEFAULT_TIMEOUT = 25.0

LOG = logging.getLogger("google")

# refesh_token-derived key -> (access_token, monotonic expiry)
_TOKEN_CACHE: dict[str, tuple[str, float]] = {}
_LOCKS: dict[str, asyncio.Lock] = {}


class GoogleError(RuntimeError):
    """Anything the tool layer should report to the user as a Google failure."""


# --------------------------------------------------------------------------- #
# Config / cache helpers
# --------------------------------------------------------------------------- #


def google_configured(cfg: config.Settings) -> bool:
    """True when the OAuth refresh-token flow has every piece it needs."""
    return bool(cfg.google_client_id and cfg.google_client_secret and cfg.google_refresh_token)


def _cache_key(cfg: config.Settings) -> str:
    return f"{cfg.google_client_id}:{cfg.google_refresh_token[-16:]}"


def invalidate_token(cfg: config.Settings) -> None:
    """Drop the cached token (used after a 401 so the next call re-mints)."""
    _TOKEN_CACHE.pop(_cache_key(cfg), None)


def _lock_for(key: str) -> asyncio.Lock:
    lock = _LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _LOCKS[key] = lock
    return lock


# --------------------------------------------------------------------------- #
# HTTP client plumbing
# --------------------------------------------------------------------------- #


@asynccontextmanager
async def http_client(ctx: ToolContext, timeout: float = DEFAULT_TIMEOUT) -> AsyncIterator[httpx.AsyncClient]:
    """
    Yield the shared httpx client when the harness provided one, else a small
    concurrency-limited client for the lifetime of the call.
    """
    shared = getattr(ctx, "http", None)
    if shared is not None:
        yield shared
        return
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(timeout, connect=10.0),
        limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
        headers={"User-Agent": "PiAgent/1.0 (+personal assistant)"},
    ) as client:
        yield client


# --------------------------------------------------------------------------- #
# Token + generic request
# --------------------------------------------------------------------------- #


async def google_access_token(ctx: ToolContext) -> str | None:
    """
    Mint (or reuse) an access token from the stored refresh token.

    Returns None when Google is not configured at all; raises GoogleError when
    Google *is* configured but the refresh failed.
    """
    cfg = ctx.cfg
    if not google_configured(cfg):
        return None

    key = _cache_key(cfg)
    now = time.monotonic()
    cached = _TOKEN_CACHE.get(key)
    if cached and cached[1] > now + REFRESH_SKEW_SECONDS:
        return cached[0]

    async with _lock_for(key):
        # Another coroutine may have refreshed while we waited for the lock.
        cached = _TOKEN_CACHE.get(key)
        if cached and cached[1] > time.monotonic() + REFRESH_SKEW_SECONDS:
            return cached[0]

        payload = {
            "client_id": cfg.google_client_id,
            "client_secret": cfg.google_client_secret,
            "refresh_token": cfg.google_refresh_token,
            "grant_type": "refresh_token",
        }
        try:
            async with http_client(ctx, timeout=20.0) as client:
                resp = await client.post(TOKEN_URL, data=payload)
        except httpx.HTTPError as exc:
            raise GoogleError(f"could not reach Google's token endpoint: {exc}") from exc

        if resp.status_code >= 400:
            raise GoogleError(
                f"Google token refresh failed ({resp.status_code}): {truncate(resp.text, 200)}"
            )
        try:
            data = resp.json()
        except ValueError as exc:
            raise GoogleError("Google token endpoint returned a non-JSON reply") from exc

        token = str(data.get("access_token") or "")
        if not token:
            raise GoogleError("Google token refresh returned no access_token")
        expires_in = float(data.get("expires_in") or 3600)
        _TOKEN_CACHE[key] = (token, time.monotonic() + expires_in)
        LOG.info("google access token refreshed (expires in %.0fs)", expires_in)
        return token


async def google_request(
    ctx: ToolContext,
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    _retry: bool = True,
) -> tuple[int, Any]:
    """
    Authenticated Google REST call.

    Returns (status_code, parsed_body).  A 401 once triggers a token refresh and
    a single retry, which is the common failure after the Pi has been idle for
    over an hour.
    """
    token = await google_access_token(ctx)
    if token is None:
        raise GoogleError(
            "Google is not configured (set GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET and "
            "GOOGLE_REFRESH_TOKEN in .env)"
        )

    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    try:
        async with http_client(ctx, timeout=timeout) as client:
            resp = await client.request(method, url, params=params, json=json_body, headers=headers)
    except httpx.HTTPError as exc:
        raise GoogleError(f"{method} {_short_url(url)} failed: {exc}") from exc

    if resp.status_code == 401 and _retry:
        invalidate_token(ctx.cfg)
        return await google_request(
            ctx, method, url, params=params, json_body=json_body, timeout=timeout, _retry=False
        )

    try:
        body: Any = resp.json()
    except ValueError:
        body = truncate(resp.text, 500)
    return resp.status_code, body


def google_error_text(status: int, body: Any) -> str:
    """Compact human-readable Google error from an API response body."""
    detail = body
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            detail = err.get("message") or err.get("status") or body
        elif err:
            detail = err
    return f"HTTP {status}: {truncate(str(detail), 300)}"


def _short_url(url: str) -> str:
    return url.split("?", 1)[0].replace("https://www.googleapis.com/", "")
