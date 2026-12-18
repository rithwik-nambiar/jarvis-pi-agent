"""
tools/memory_tool.py -- long-term memory and the editable profile.

Two layers, deliberately different:

  * memory rows (SQLite, `memory` table) -- cheap, append-only, one line per
    fact, searched with LIKE (see core.db.search_memory).  Written by `remember`
    and read by `recall` / `list_memories`.
  * profile.md ($PI_AGENT_HOME/memory/profile.md) -- a small hand-editable
    markdown document with fixed `## Section` headings.  Preferences and
    projects land here as bullets so the model always sees them, and
    `update_profile` lets the user rewrite a whole section.

Both files live on the pen drive, so a microSD reflash never loses them.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any

import config
from core.context import ToolContext
from core.utils import esc, now_iso, safe_path, truncate, write_text
from tools.registry import P, ToolRegistry, ToolResult, schema

if TYPE_CHECKING:
    from core.db import Database

# The six canonical sections.  Order here == order in a freshly created file.
PROFILE_SECTIONS: tuple[str, ...] = (
    "About me",
    "Goals",
    "Projects",
    "Preferences",
    "People",
    "Standing instructions",
)

MEMORY_KINDS: tuple[str, ...] = ("fact", "preference", "project", "decision", "event")

# Kinds that also get a bullet in profile.md.
PROFILE_KIND_SECTIONS: dict[str, str] = {"preference": "Preferences", "project": "Projects"}

EMPTY_MARKER = "(nothing here yet)"


# --------------------------------------------------------------------------- #
# profile.md helpers
# --------------------------------------------------------------------------- #


def _profile_path() -> Path:
    """profile.md, re-validated through the sandbox helper."""
    return safe_path(config.PROFILE_PATH.name, root=config.MEMORY_DIR)


def profile_skeleton() -> str:
    """A fresh profile.md with every canonical section heading."""
    blocks = [
        "# Profile",
        "_Maintained by the agent and safe to edit by hand. Keep the `## Section` headings._",
    ]
    for section in PROFILE_SECTIONS:
        blocks.append(f"## {section}")
    return "\n\n".join(blocks).rstrip() + "\n"


def _split_profile(text: str) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """Split markdown into (preamble lines, [(heading, body lines), ...])."""
    preamble: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    heading: str | None = None
    body: list[str] = []
    for line in (text or "").splitlines():
        if line.startswith("## "):
            if heading is not None:
                sections.append((heading, body))
            heading = line[3:].strip()
            body = []
        elif heading is None:
            preamble.append(line)
        else:
            body.append(line)
    if heading is not None:
        sections.append((heading, body))
    return preamble, sections


def _compose_profile(preamble: list[str], sections: list[tuple[str, list[str]]]) -> str:
    blocks: list[str] = []
    head = "\n".join(preamble).strip()
    if head:
        blocks.append(head)
    for heading, body in sections:
        body_text = "\n".join(body).strip()
        blocks.append(f"## {heading}\n\n{body_text}".strip())
    return "\n\n".join(blocks).rstrip() + "\n"


def _section_body(text: str, section: str) -> str:
    """Current body of one section ('' when the section or file is empty)."""
    _, sections = _split_profile(text)
    wanted = section.strip().lower()
    for heading, body in sections:
        if heading.strip().lower() == wanted:
            return "\n".join(body).strip()
    return ""


def _set_section(text: str, section: str, body: str, mode: str) -> str:
    """
    Return `text` with `section` set to `body`.

    mode="replace" swaps the body, mode="append" adds it after what is there.
    Unknown sections are created at the end of the document.
    """
    preamble, sections = _split_profile(text)
    wanted = section.strip().lower()
    incoming = body.strip()
    out: list[tuple[str, list[str]]] = []
    found = False
    for heading, lines in sections:
        if heading.strip().lower() == wanted:
            found = True
            existing = "\n".join(lines).strip()
            if mode == "append" and existing:
                merged = f"{existing}\n{incoming}"
            else:
                merged = incoming
            out.append((heading, merged.splitlines()))
        else:
            out.append((heading, lines))
    if not found:
        out.append((section.strip(), incoming.splitlines()))
    return _compose_profile(preamble, out)


def append_profile_line(section: str, line: str) -> None:
    """
    Append one bullet to a profile section (used by `remember`).

    Best-effort and blocking: any OSError is swallowed so a profile write can
    never break the memory row that was just saved.  Call via
    asyncio.to_thread from async code.
    """
    bullet = str(line or "").strip()
    if not bullet:
        return
    try:
        target = _profile_path()
        current = target.read_text(encoding="utf-8") if target.exists() else profile_skeleton()
        write_text(target, _set_section(current, section, f"- {bullet}", "append"))
    except (OSError, ValueError):
        return


async def ensure_profile(db: "Database | None" = None) -> str:
    """Create profile.md (with the default skeleton) if missing; return its text."""
    target = _profile_path()
    try:
        if target.exists():
            current = target.read_text(encoding="utf-8")
            if current.strip():
                return current
    except OSError:
        pass

    text = profile_skeleton()
    try:
        write_text(target, text)
        if db is not None:
            await db.kv_set("profile_created_at", now_iso())
    except OSError:
        pass  # never lose a memory write over an unwritable profile
    return text


def read_profile_text() -> str:
    """Blocking read of profile.md, falling back to the skeleton."""
    try:
        target = _profile_path()
        if target.exists():
            text = target.read_text(encoding="utf-8")
            if text.strip():
                return text
    except OSError:
        pass
    return profile_skeleton()


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #


def _format_memories(rows: list[dict[str, Any]], *, limit_chars: int = 3400) -> str:
    lines: list[str] = []
    for row in rows:
        content = truncate(str(row.get("content") or ""), 400)
        tags = str(row.get("tags") or "").strip()
        lines.append(
            f"<b>#{esc(row.get('id'))}</b> <i>{esc(row.get('kind') or 'fact')}</i> · {esc(content)}"
        )
        meta = f"   <i>{esc(row.get('ts') or '')}</i>"
        if tags:
            meta += f" · 🏷 {esc(tags)}"
        lines.append(meta)
    return truncate("\n".join(lines), limit_chars)


# --------------------------------------------------------------------------- #
# Tool registration
# --------------------------------------------------------------------------- #


def register(registry: ToolRegistry) -> None:
    # ---------------------------- remember ------------------------------ #
    @registry.tool(
        "remember",
        "Store something durable about the user in long-term memory (facts, preferences, "
        "projects, decisions, events). Call this whenever they tell you something you should "
        "still know next week or after a restart — not for small talk. kind='preference' or "
        "'project' additionally appends a bullet to profile.md.",
        schema(
            {
                "content": P("string", "One self-contained sentence, e.g. 'Prefers short replies before 9am'"),
                "kind": P(
                    "string",
                    "fact | preference | project | decision | event",
                    enum=list(MEMORY_KINDS),
                ),
                "tags": P("string", "Optional comma-separated tags for later filtering, e.g. 'work,email'"),
            },
            required=["content"],
        ),
        tags=("memory",),
    )
    async def remember(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        content = str(args.get("content") or "").strip()
        if not content:
            return ToolResult(ok=False, text="content is required")
        kind = str(args.get("kind") or "fact").strip().lower()
        if kind not in MEMORY_KINDS:
            kind = "fact"
        tags = str(args.get("tags") or "").strip()

        try:
            mem_id = await ctx.db.remember(content=content, kind=kind, tags=tags, source="user")
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, text=f"Could not save that to memory: {esc(exc)}")

        profile_note = ""
        section = PROFILE_KIND_SECTIONS.get(kind)
        if section:
            try:
                await asyncio.to_thread(append_profile_line, section, content)
                profile_note = f" Added to the <b>{esc(section)}</b> section of the profile."
            except Exception as exc:  # noqa: BLE001 - memory row already saved
                profile_note = f" (profile.md was not updated: {esc(exc)})"

        return ToolResult(
            text=f"🧠 Remembered <b>#{mem_id}</b> as <i>{esc(kind)}</i>.{profile_note}",
            data={"id": mem_id, "kind": kind, "content": content, "tags": tags},
        )

    # ---------------------------- recall -------------------------------- #
    @registry.tool(
        "recall",
        "Search long-term memory for what is known about a person, project, place or preference. "
        "Use it before answering questions about the user's past, habits or earlier decisions.",
        schema(
            {
                "query": P("string", "Keyword or phrase, e.g. 'coffee' or 'birthday'"),
                "limit": P("integer", "Max entries (default 8, max 30)"),
            },
            required=["query"],
        ),
        tags=("memory",),
    )
    async def recall(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        query = str(args.get("query") or "").strip()
        if not query:
            return ToolResult(ok=False, text="query is required")
        try:
            limit = int(args.get("limit") or 8)
        except (TypeError, ValueError):
            limit = 8
        limit = max(1, min(30, limit))

        rows = await ctx.db.search_memory(query, limit=limit)
        if not rows:
            return ToolResult(
                text=f"Nothing in memory matches <b>{esc(query)}</b>. Try list_memories to see what is stored.",
                data={"query": query, "results": []},
            )
        header = f"🧠 <b>{len(rows)} memory entr{'y' if len(rows) == 1 else 'ies'} for “{esc(query)}”</b>"
        return ToolResult(text=f"{header}\n{_format_memories(rows)}", data={"query": query, "results": rows})

    # ---------------------------- list ---------------------------------- #
    @registry.tool(
        "list_memories",
        "List recently stored memories, newest first, optionally filtered to one kind "
        "(fact, preference, project, decision, event).",
        schema(
            {
                "kind": P("string", "Optional filter", enum=list(MEMORY_KINDS)),
                "limit": P("integer", "Max entries (default 20, max 100)"),
            }
        ),
        tags=("memory",),
    )
    async def list_memories(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        kind = str(args.get("kind") or "").strip().lower() or None
        if kind is not None and kind not in MEMORY_KINDS:
            return ToolResult(ok=False, text=f"kind must be one of: {', '.join(MEMORY_KINDS)}")
        try:
            limit = int(args.get("limit") or 20)
        except (TypeError, ValueError):
            limit = 20
        limit = max(1, min(100, limit))

        rows = await ctx.db.list_memory(kind=kind, limit=limit)
        if not rows:
            scope = f" of kind <b>{esc(kind)}</b>" if kind else ""
            return ToolResult(text=f"No memories stored{scope} yet.", data={"results": []})
        header = f"🧠 <b>{len(rows)} memor{'y' if len(rows) == 1 else 'ies'}</b>" + (f" · {esc(kind)}" if kind else "")
        return ToolResult(text=f"{header}\n{_format_memories(rows)}", data={"results": rows})

    # ---------------------------- forget -------------------------------- #
    @registry.tool(
        "forget",
        "Delete one memory entry by its numeric id (shown as #id by recall and list_memories). "
        "Use it when the user says something you stored is wrong or no longer true.",
        schema({"id": P("integer", "Memory id, e.g. 42")}, required=["id"]),
        tags=("memory",),
    )
    async def forget(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            mem_id = int(args.get("id"))
        except (TypeError, ValueError):
            return ToolResult(ok=False, text="id must be the numeric memory id, e.g. 42")
        removed = await ctx.db.forget(mem_id)
        if not removed:
            return ToolResult(ok=False, text=f"No memory entry with id {mem_id}.")
        return ToolResult(text=f"🗑 Forgot memory <b>#{mem_id}</b>.", data={"id": mem_id, "deleted": True})

    # ---------------------------- profile ------------------------------- #
    @registry.tool(
        "update_profile",
        "Edit one section of profile.md in place, keeping the other sections untouched. "
        "section must be one of: About me, Goals, Projects, Preferences, People, Standing "
        "instructions. mode='replace' swaps the section body, mode='append' (default) adds to it.",
        schema(
            {
                "section": P("string", "Which profile section to edit", enum=list(PROFILE_SECTIONS)),
                "content": P("string", "Markdown text; use '-' bullets for list-style sections"),
                "mode": P("string", "replace | append (default append)", enum=["replace", "append"]),
            },
            required=["section", "content"],
        ),
        tags=("memory", "profile"),
    )
    async def update_profile(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        section = str(args.get("section") or "").strip()
        content = str(args.get("content") or "").strip()
        mode = str(args.get("mode") or "append").strip().lower()
        if mode not in {"replace", "append"}:
            return ToolResult(ok=False, text="mode must be 'replace' or 'append'")
        if not content:
            return ToolResult(ok=False, text="content is required")

        canonical = next((s for s in PROFILE_SECTIONS if s.lower() == section.lower()), None)
        if canonical is None:
            return ToolResult(
                ok=False,
                text=f"Unknown section {esc(section)}. Use one of: {', '.join(PROFILE_SECTIONS)}",
            )

        await ensure_profile(ctx.db)
        current = await asyncio.to_thread(read_profile_text)
        updated = _set_section(current, canonical, content, mode)
        try:
            write_text(_profile_path(), updated)
        except OSError as exc:
            return ToolResult(ok=False, text=f"Could not write profile.md: {esc(exc)}")

        body = _section_body(updated, canonical) or EMPTY_MARKER
        verb = "replaced" if mode == "replace" else "updated"
        return ToolResult(
            text=(
                f"✅ Profile section <b>{esc(canonical)}</b> {verb}.\n\n"
                f"<pre>{esc(truncate(body, 1800))}</pre>"
            ),
            data={"section": canonical, "mode": mode, "body": body, "path": str(_profile_path())},
        )

    @registry.tool(
        "read_profile",
        "Read profile.md in full: who the user is, their goals, projects, preferences, people and "
        "standing instructions. Cheap to call and the best context for personal questions.",
        schema(),
        tags=("memory", "profile"),
    )
    async def read_profile(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        text = await ensure_profile(ctx.db)
        body = truncate(text, 3300)
        return ToolResult(
            text=f"<b>profile.md</b> <i>({esc(str(_profile_path()))})</i>\n<pre>{esc(body)}</pre>",
            data={"profile": text, "sections": list(PROFILE_SECTIONS), "path": str(_profile_path())},
        )
