"""
tools/files_tool.py -- file storage + knowledge base.

Everything the agent keeps lives under two sandboxed folders on the pen drive:

    files/   documents, notes and anything the agent produced
    inbox/   drop folder for files sent from Telegram

Files are indexed into SQLite (one row per path, plus an FTS5 row with the
extracted body) so the model can search contents, not just names.  There are no
embeddings and no vector database -- FTS5 + bm25 is what a Pi Zero 2 W can
afford, and it is more than enough for a personal archive.

Text extraction is deliberately shallow and lazy: pypdf / python-docx are
imported *inside* the extractor so importing this module stays cheap, and any
failure is recorded on the DB row instead of raising.

The handlers are registered by `register(registry)`; `save_upload`, `index_single`
and `reindex` are also imported directly by main.py (Telegram uploads, worker
housekeeping).
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import config
from core.context import ToolContext
from core.utils import (
    PathTraversalError,
    esc,
    file_sha1,
    guess_mime,
    human_bytes,
    is_probably_text,
    is_within,
    read_text,
    safe_path,
    slugify,
    truncate,
    unique_path,
    write_text,
)
from tools.registry import P, ToolRegistry, ToolResult, schema

if TYPE_CHECKING:  # runtime import is unnecessary and would cost RSS on the Pi
    from core.db import Database

# --------------------------------------------------------------------------- #
# Limits and constants
# --------------------------------------------------------------------------- #

MAX_TEXT_CHARS = 300_000  # per file, keeps the DB (and RAM) small
MAX_INDEX_BYTES = 25 * 1024 * 1024  # bigger than this is metadata-only
FUZZY_SCAN_CAP = 20_000  # max entries visited by a name scan
NOTES_SUBDIR = "notes"

# Plain-text formats we read verbatim.  Anything text/* also qualifies (see
# core.utils.is_probably_text).
PLAIN_SUFFIXES: frozenset[str] = frozenset(
    {
        ".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".tsv", ".json", ".jsonl",
        ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".env", ".py", ".js", ".ts",
        ".sh", ".sql", ".html", ".htm", ".xml", ".css", ".srt", ".vtt",
    }
)

FOLDERS: dict[str, Path] = {
    "files": config.FILES_DIR,
    "inbox": config.INBOX_DIR,
    "reports": config.REPORTS_DIR,
}

_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._\- ]+")
_WS = re.compile(r"\s+")


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def _int_arg(value: Any, default: int, low: int, high: int) -> int:
    """Clamp a model-supplied integer into a sane range."""
    try:
        out = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, out))


def _fmt_ts(mtime: float | int | None) -> str:
    if not mtime:
        return "?"
    try:
        return _dt.datetime.fromtimestamp(float(mtime)).strftime("%Y-%m-%d %H:%M")
    except (OSError, ValueError, OverflowError):
        return "?"


def _root_label(path: Path) -> str:
    """Which storage folder does this file live in?"""
    for name, root in FOLDERS.items():
        try:
            path.relative_to(root)
            return name
        except ValueError:
            continue
    return "other"


def _inside_storage(path: Path) -> bool:
    """True only for paths inside one of the configured storage roots."""
    return any(is_within(root, path) for root in config.ALLOWED_ROOTS)


def _sanitize_filename(filename: str) -> str:
    """
    Reduce an attacker-controlled Telegram filename to a safe basename.

    Drops directory components, hidden-file dots, exotic characters and
    oversize names; the result is re-validated by core.utils.safe_path().
    """
    raw = str(filename or "").replace("\\", "/").split("/")[-1].strip()
    name = _UNSAFE_NAME.sub("_", raw).strip(" .")
    if not name or name in {".", ".."}:
        name = "upload"
    if len(name) > 120:
        stem, dot, suffix = name.rpartition(".")
        if dot and 0 < len(suffix) <= 12:
            name = f"{stem[: 120 - len(suffix) - 1]}.{suffix}"
        else:
            name = name[:120]
    return name


def _snippet_html(raw: Any, width: int = 220) -> str:
    """FTS5 snippet ('<<' / '>>' markers) -> escaped Telegram HTML."""
    text = _WS.sub(" ", str(raw or "")).strip()
    if not text:
        return ""
    escaped = esc(truncate(text, width))
    return escaped.replace("&lt;&lt;", "<b>").replace("&gt;&gt;", "</b>")


# --------------------------------------------------------------------------- #
# Text extraction (lazy imports, never raises)
# --------------------------------------------------------------------------- #


def _read_plain(path: Path) -> tuple[str, str | None]:
    try:
        return read_text(path), None
    except OSError as exc:
        return "", f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001 - defensive: decoding oddities
        return "", f"{type(exc).__name__}: {exc}"



def _ocr_image(img_path: Path) -> str:
    import subprocess
    try:
        proc = subprocess.run(
            ["tesseract", str(img_path), "stdout", "--psm", "6"],
            capture_output=True,
            text=True,
            timeout=45,
        )
        return (proc.stdout or "").strip()
    except Exception:
        return ""


def _ocr_pdf(path: Path, max_pages: int = 3) -> str:
    import subprocess, tempfile
    with tempfile.TemporaryDirectory(prefix="pi_ocr_") as td:
        prefix = str(Path(td) / "page")
        try:
            subprocess.run(
                ["pdftoppm", "-png", "-r", "200", "-f", "1", "-l", str(max_pages), str(path), prefix],
                capture_output=True,
                timeout=60,
                check=False,
            )
        except Exception:
            return ""
        parts = []
        for img in sorted(Path(td).glob("page*.png")):
            t = _ocr_image(img)
            if t:
                parts.append(t)
        return "\n\n".join(parts)


def _extract_pdf(path: Path) -> tuple[str, str | None]:
    try:
        from pypdf import PdfReader  # heavy-ish: imported only when a PDF shows up
    except ImportError:
        return "", "pypdf is not installed (PDF text not indexed)"

    try:
        reader = PdfReader(str(path), strict=False)
        if getattr(reader, "is_encrypted", False):
            try:
                reader.decrypt("")
            except Exception:  # noqa: BLE001
                return "", "PDF is encrypted"
        chunks: list[str] = []
        chars = 0
        for page in reader.pages:
            try:
                page_text = page.extract_text() or ""
            except Exception:  # noqa: BLE001 - one broken page must not kill the file
                continue
            if page_text.strip():
                chunks.append(page_text)
                chars += len(page_text)
            if chars >= MAX_TEXT_CHARS:
                break
        extracted = "\n\n".join(chunks).strip()
        if len(extracted) < 30:
            ocr_text = _ocr_pdf(path, max_pages=3)
            if ocr_text:
                return ocr_text, None
        return extracted, None
    except Exception as exc:  # noqa: BLE001
        return "", f"{type(exc).__name__}: {exc}"


def _extract_docx(path: Path) -> tuple[str, str | None]:
    try:
        import docx  # python-docx
    except ImportError:
        return "", "python-docx is not installed (DOCX text not indexed)"

    try:
        document = docx.Document(str(path))
        parts = [p.text for p in document.paragraphs if p.text and p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
        return "\n".join(parts), None
    except Exception as exc:  # noqa: BLE001
        return "", f"{type(exc).__name__}: {exc}"


def _extract_text(path: Path, mime: str = "") -> tuple[str, str | None]:
    """
    Return (text, error).  Unknown/binary types yield ("", None): metadata is
    still indexed, the file simply has no searchable body.
    """
    try:
        priv_root = (config.FILES_DIR / "private").resolve()
        if path.resolve().is_relative_to(priv_root):
            return "", None
    except Exception:
        pass
    suffix = path.suffix.lower()
    if suffix in {".pdf"}:
        return _extract_pdf(path)
    if suffix in {".jpg", ".jpeg", ".png", ".webp"}:
        return _ocr_image(path), None
    if suffix in {".docx"}:
        return _extract_docx(path)
    if suffix in PLAIN_SUFFIXES or mime.startswith("text/") or is_probably_text(mime, path):
        return _read_plain(path)
    return "", None


# --------------------------------------------------------------------------- #
# Indexing
# --------------------------------------------------------------------------- #


async def index_single(ctx: ToolContext | None, path: Path, db: "Database | None" = None) -> dict[str, Any]:
    """
    Extract text from one file and upsert it into the DB index.

    Accepts either a ToolContext (`ctx.db`) or an explicit Database.  Never
    raises: extraction problems are stored in the row's `error` column and also
    returned in the result dict.
    """
    database = db if db is not None else (getattr(ctx, "db", None) if ctx is not None else None)
    target = Path(path)
    info: dict[str, Any] = {"ok": False, "path": str(target), "error": None}

    if database is None:
        info["error"] = "no database available"
        return info

    try:
        if not target.is_file():
            info["error"] = "not a file"
            return info
        st = target.stat()
    except OSError as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info

    mime = guess_mime(target)
    size = int(st.st_size)
    sha1 = ""
    if size <= MAX_INDEX_BYTES:
        try:
            sha1 = await asyncio.to_thread(file_sha1, target)
        except OSError:
            sha1 = ""

    try:
        body, error = await asyncio.to_thread(_extract_text, target, mime)
    except Exception as exc:  # noqa: BLE001 - to_thread must not blow up the turn
        body, error = "", f"{type(exc).__name__}: {exc}"
    if len(body) > MAX_TEXT_CHARS:
        body = body[:MAX_TEXT_CHARS]

    try:
        await database.upsert_file(
            path=str(target),
            name=target.name,
            root=_root_label(target),
            mime=mime,
            size=size,
            mtime=float(st.st_mtime),
            sha1=sha1,
            text=body,
            error=error,
        )
    except Exception as exc:  # noqa: BLE001 - DB trouble is reported, not raised
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info

    info.update(
        {
            "ok": True,
            "name": target.name,
            "root": _root_label(target),
            "mime": mime,
            "size": size,
            "mtime": float(st.st_mtime),
            "text_len": len(body),
            "error": error,
        }
    )
    return info


def _walk_indexable(roots: Sequence[Path]) -> list[tuple[Path, int, float]]:
    """Collect (path, size, mtime) for every file worth indexing (blocking)."""
    out: list[tuple[Path, int, float]] = []
    for root in roots:
        try:
            if not root.exists():
                continue
        except OSError:
            continue
        for path in root.rglob("*"):
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                rel = path.relative_to(root)
                if any(part.startswith(".") for part in rel.parts):
                    continue  # hidden files/dirs are never indexed
                st = path.stat()
            except (OSError, ValueError):
                continue
            if st.st_size > MAX_INDEX_BYTES:
                continue
            out.append((path, int(st.st_size), float(st.st_mtime)))
    return out


async def reindex(ctx: ToolContext, force: bool = False) -> dict[str, int]:
    """
    Incremental re-index of files/ and inbox/.

    Unchanged files (same size + mtime) are skipped unless `force` is set, and
    rows whose file disappeared are deleted.
    """
    database = getattr(ctx, "db", None)
    counts = {"added": 0, "updated": 0, "unchanged": 0, "removed": 0, "errors": 0}
    if database is None:
        counts["errors"] = 1
        return counts

    roots = (config.FILES_DIR, config.INBOX_DIR)
    entries = await asyncio.to_thread(_walk_indexable, roots)
    existing: set[str] = await database.all_indexed_paths()
    seen: set[str] = set()

    for path, size, mtime in entries:
        key = str(path)
        seen.add(key)
        try:
            row = await database.get_file_row(key)
        except Exception:  # noqa: BLE001
            row = None
        if (
            row is not None
            and not force
            and int(row.get("size") or 0) == size
            and abs(float(row.get("mtime") or 0.0) - mtime) < 1e-6
        ):
            counts["unchanged"] += 1
            continue

        result = await index_single(ctx, path)
        if result.get("error") and not result.get("ok"):
            counts["errors"] += 1
            continue
        if result.get("error"):
            counts["errors"] += 1  # metadata indexed, body failed (e.g. no pypdf)
        counts["updated" if row is not None else "added"] += 1

    for stale in existing - seen:
        try:
            await database.remove_file_row(stale)
            counts["removed"] += 1
        except Exception:  # noqa: BLE001
            counts["errors"] += 1
    return counts


# --------------------------------------------------------------------------- #
# Uploads (called directly by main.py for Telegram documents)
# --------------------------------------------------------------------------- #


def _dest_root(dest: str) -> Path:
    return config.INBOX_DIR if str(dest or "").strip().lower() in {"", "inbox"} else config.FILES_DIR


async def save_upload(ctx: ToolContext, file_id: str, filename: str, dest: str = "inbox") -> Path:
    """
    Download a Telegram file into inbox/ (or files/), then index it.

    Raises only on download failure (TelegramError / OSError) so the caller can
    tell the user; indexing problems are swallowed into the DB row.
    """
    if not file_id:
        raise ValueError("file_id is required")

    root = _dest_root(dest)
    target = safe_path(_sanitize_filename(filename), root=root)
    target = unique_path(target)
    target.parent.mkdir(parents=True, exist_ok=True)

    path = Path(await ctx.tg.download_file(file_id, target, max_mb=ctx.cfg.telegram_download_max_mb))
    try:
        await index_single(ctx, path)
    except Exception as exc:  # noqa: BLE001 - the file is saved either way
        ctx.logger.warning("indexing %s failed: %s", path, exc)
    return path


def _sanitize_category(raw: str) -> str:
    """Keep AI-chosen folder path safe inside FILES_DIR (lowercase, max 2 levels)."""
    parts = []
    for seg in (raw or "").replace("\\", "/").split("/"):
        clean = re.sub(r"[^a-z0-9_-]+", "_", seg.strip().lower()).strip("_-")
        if clean and clean not in {".", ".."}:
            parts.append(clean)
    return "/".join(parts[:2]) or "misc"


async def classify_and_file_upload(ctx: ToolContext, path: Path) -> dict[str, Any]:
    """
    Inspect a newly uploaded file in inbox/, ask the fast LLM what it is,
    move it into /mnt/pendrive/files/<category>/<clean_name>, re-index in FTS5,
    and save a concise memory fact so future questions find it immediately.
    Never raises: on error or unreadable binary files it leaves the file in inbox/.
    """
    src = Path(path)
    result: dict[str, Any] = {
        "path": src,
        "rel_path": src.name,
        "category": "inbox",
        "summary": "",
        "key_facts": "",
        "moved": False,
    }
    llm = getattr(ctx, "llm", None)
    if llm is None or not src.is_file():
        return result

    mime = guess_mime(src)
    try:
        body, _err = await asyncio.to_thread(_extract_text, src, mime)
    except Exception:  # noqa: BLE001
        body = ""

    snippet = (body or "").strip()[:3500]
    prompt = (
        f"Uploaded filename: {src.name}\n"
        f"MIME type: {mime}\n"
        f"Extracted text (may be empty if image/binary):\n{snippet or '(no selectable text)'}\n\n"
        "Classify this file for a personal USB drive organized into category subfolders under files/.\n"
        "Choose a short, reusable lowercase folder like: finance/fees, finance/bills, finance/receipts, "
        "college/notes, college/assignments, work/resumes, work/contracts, personal/ids, projects, or misc.\n"
        "Return a JSON object with keys:\n"
        '- "category": lowercase folder path (1 or 2 levels, e.g. "finance/fees")\n'
        '- "clean_stem": descriptive lowercase_snake_case filename WITHOUT extension\n'
        '- "summary": 1 concise sentence describing what this file is\n'
        '- "key_facts": important numbers, amounts, dates, or deadlines found (empty string if none)'
    )
    try:
        parsed = await llm.json_call(
            prompt,
            system="You organize personal files into clean folders and extract key facts accurately.",
            task="fast",
            max_tokens=350,
            retries=1,
        )
    except Exception as exc:  # noqa: BLE001
        ctx.logger.warning("auto-classify failed for %s: %s", src.name, exc)
        return result

    if not isinstance(parsed, dict):
        return result

    category = _sanitize_category(str(parsed.get("category") or "misc"))
    stem_raw = str(parsed.get("clean_stem") or src.stem)
    clean_stem = re.sub(r"[^a-z0-9_-]+", "_", stem_raw.strip().lower()).strip("_-") or src.stem
    summary = str(parsed.get("summary") or "").strip()[:300]
    raw_facts = parsed.get("key_facts") or ""
    if isinstance(raw_facts, list):
        key_facts = "; ".join(str(x).strip() for x in raw_facts if str(x).strip())[:400]
    else:
        key_facts = str(raw_facts).strip()[:400]

    new_name = _sanitize_filename(f"{clean_stem}{src.suffix.lower()}")
    try:
        dest_dir = safe_path(category, root=config.FILES_DIR)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = unique_path(safe_path(new_name, root=dest_dir))
        shutil.move(str(src), str(dest))
    except Exception as exc:  # noqa: BLE001
        ctx.logger.warning("auto-file move failed for %s: %s", src.name, exc)
        return result

    database = getattr(ctx, "db", None)
    if database is not None:
        try:
            database.remove_file_row(str(src))
        except Exception:  # noqa: BLE001
            pass

    try:
        await index_single(ctx, dest)
    except Exception as exc:  # noqa: BLE001
        ctx.logger.warning("re-index after auto-file failed for %s: %s", dest, exc)

    try:
        rel = str(dest.relative_to(config.FILES_DIR)).replace("\\", "/")
    except ValueError:
        rel = dest.name

    if database is not None and (summary or key_facts):
        note = f"File files/{rel}: {summary}"
        if key_facts:
            note += f" Key facts: {key_facts}"
        try:
            database.remember(note, kind="file_fact", tags=category, source=f"upload:{rel}")
        except Exception as exc:  # noqa: BLE001
            ctx.logger.warning("remembering file fact failed: %s", exc)

    result.update(
        {
            "path": dest,
            "rel_path": f"files/{rel}",
            "category": category,
            "summary": summary,
            "key_facts": key_facts,
            "moved": True,
        }
    )
    return result


# --------------------------------------------------------------------------- #
# Name / path resolution
# --------------------------------------------------------------------------- #


def _scan_by_name(query: str) -> Path | None:
    """Fuzzy filesystem lookup: exact basename first, then newest substring hit."""
    needle = (query or "").strip().lower()
    if not needle:
        return None
    exact: list[tuple[float, Path]] = []
    partial: list[tuple[float, Path]] = []
    scanned = 0
    for root in FOLDERS.values():
        try:
            if not root.exists():
                continue
        except OSError:
            continue
        for path in root.rglob("*"):
            scanned += 1
            if scanned > FUZZY_SCAN_CAP:
                break
            try:
                if not path.is_file():
                    continue
                st = path.stat()
            except OSError:
                continue
            lowered = path.name.lower()
            if lowered == needle:
                exact.append((st.st_mtime, path))
            elif needle in lowered:
                partial.append((st.st_mtime, path))
        if scanned > FUZZY_SCAN_CAP:
            break
    if exact:
        return max(exact)[1]
    if partial:
        return max(partial)[1]
    return None


def _best_row(rows: Sequence[dict[str, Any]], wanted_name: str) -> dict[str, Any] | None:
    """Prefer an exact name match, else the newest row (db returns mtime DESC)."""
    wanted = (wanted_name or "").lower()
    for row in rows:
        if str(row.get("name") or "").lower() == wanted:
            return row
    return rows[0] if rows else None


async def _resolve_target(raw: str, ctx: ToolContext) -> tuple[Path | None, str]:
    """
    Resolve user input to a stored file.  Returns (path, how) where `how` is one
    of path | index | scan | missing.  Every branch stays inside ALLOWED_ROOTS.
    """
    cleaned = str(raw or "").strip().strip('"').strip("'")
    if not cleaned:
        return None, "missing"
    basename = Path(cleaned.replace("\\", "/")).name or cleaned

    if any(sep in cleaned for sep in ("/", "\\")) or cleaned.startswith("~"):
        try:
            candidate = safe_path(cleaned, root=config.FILES_DIR, allow_roots=config.ALLOWED_ROOTS)
            if candidate.is_file():
                return candidate, "path"
        except (PathTraversalError, OSError, ValueError):
            pass  # fall through to a sandboxed name lookup

    try:
        rows = await ctx.db.file_by_name(basename, limit=20)
    except Exception:  # noqa: BLE001
        rows = []
    row = _best_row(rows, basename)
    if row is not None:
        indexed = Path(str(row.get("path") or ""))
        if indexed.is_file() and _inside_storage(indexed):
            return indexed, "index"

    found = await asyncio.to_thread(_scan_by_name, basename)
    if found is not None:
        return found, "scan"
    return None, "missing"


# --------------------------------------------------------------------------- #
# Tool handlers
# --------------------------------------------------------------------------- #


def register(registry: ToolRegistry) -> None:
    # ---------------------------- search -------------------------------- #
    @registry.tool(
        "search_files",
        "Full-text search across the stored files (files/, inbox/, reports/) and the notes the "
        "agent saved. Matches inside document text as well as file names. Returns the best hits "
        "with a snippet. Use this to answer 'what did I save about X' or to find a document "
        "whose name you have forgotten.",
        schema(
            {
                "query": P("string", "Words to look for, e.g. 'electricity bill' or 'passport scan'"),
                "limit": P("integer", "Max hits to return (default 8, max 25)"),
            },
            required=["query"],
        ),
        tags=("files", "memory"),
    )
    async def search_files(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        query = str(args.get("query") or "").strip()
        if not query:
            return ToolResult(ok=False, text="query is required")
        limit = _int_arg(args.get("limit"), 8, 1, 25)

        hits = await ctx.db.search_files(query, limit=limit)
        how = "content"
        if not hits:
            hits = await ctx.db.file_by_name(query, limit=limit)
            how = "name"
        if not hits:
            return ToolResult(
                text=(
                    f"No files match <b>{esc(query)}</b>.\n"
                    "They may never have been indexed — run <code>reindex_files</code> (or check "
                    "<code>index_stats</code>) if you expected something."
                ),
                data={"query": query, "hits": [], "source": how},
            )

        lines = [f"🔎 <b>{len(hits)} hit(s) for “{esc(query)}”</b>"]
        for row in hits:
            path = Path(str(row.get("path") or ""))
            size = int(row.get("size") or 0)
            mtime = float(row.get("mtime") or 0.0)
            lines.append("")
            lines.append(f"<b>{esc(row.get('name') or path.name)}</b> · {human_bytes(size)} · {_fmt_ts(mtime)}")
            lines.append(f"<code>{esc(path)}</code>")
            snippet = _snippet_html(row.get("snip"))
            if snippet:
                lines.append(f"<i>{snippet}</i>")
        return ToolResult(text=truncate("\n".join(lines), 3400), data={"query": query, "source": how, "hits": hits})

    # ---------------------------- send ---------------------------------- #
    @registry.tool(
        "send_file",
        "Send a stored file to this Telegram chat as a document. Accepts an absolute storage path "
        "or just a file name (searched in the index, then on disk). Files larger than the Telegram "
        "upload limit are never sent: the exact path and size are reported instead.",
        schema(
            {
                "path_or_name": P("string", "Absolute path under /mnt/pendrive, or a file name like 'report.pdf'"),
                "caption": P("string", "Optional caption shown with the document"),
            },
            required=["path_or_name"],
        ),
        tags=("files", "telegram"),
    )
    async def send_file(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raw = str(args.get("path_or_name") or "").strip()
        if not raw:
            return ToolResult(ok=False, text="path_or_name is required")
        caption = str(args.get("caption") or "")

        candidate, how = await _resolve_target(raw, ctx)
        if candidate is None:
            return ToolResult(
                ok=False,
                text=f"No stored file matches {esc(raw)}. Try search_files first to find the exact path.",
            )
        if not _inside_storage(candidate):
            return ToolResult(ok=False, text="Refused: that file is outside the agent's storage folders.")
        try:
            if not candidate.is_file():
                return ToolResult(ok=False, text=f"{esc(str(candidate))} is not a regular file.")
            size = candidate.stat().st_size
        except OSError as exc:
            return ToolResult(ok=False, text=f"Could not read {esc(str(candidate))}: {esc(exc)}")

        limit_mb = int(ctx.cfg.telegram_max_upload_mb)
        if size > limit_mb * 1024 * 1024:
            return ToolResult(
                ok=False,
                text=(
                    f"<b>{esc(candidate.name)}</b> is {human_bytes(size)}, which is over Telegram's "
                    f"{limit_mb} MB bot upload limit, so it cannot be sent here.\n"
                    f"Its exact path on the Pi is <code>{esc(str(candidate))}</code> "
                    f"({human_bytes(size)})."
                ),
                data={"path": str(candidate), "size": size, "too_large": True},
            )

        _priv_root = (config.FILES_DIR / "private").resolve()
        if candidate.resolve().is_relative_to(_priv_root):
            return ToolResult(ok=False, text="This file is in your locked private vault. Please run /files and enter your password to access it.")

        try:
            await ctx.tg.send_document(ctx.chat_id, candidate, caption=caption)
        except Exception as exc:  # noqa: BLE001 - Telegram/client errors are data
            return ToolResult(ok=False, text=f"Sending {esc(candidate.name)} failed: {esc(exc)}")

        matched = "" if how == "path" else f" (found by {how})"
        return ToolResult(
            text=f"Sent <b>{esc(candidate.name)}</b> ({human_bytes(size)}){matched}.",
            data={"path": str(candidate), "size": size},
        )

    # ---------------------------- list ---------------------------------- #
    @registry.tool(
        "list_files",
        "List the newest files in one storage folder (files = documents the agent keeps, "
        "inbox = files sent to the bot, reports = saved research reports), newest first.",
        schema(
            {
                "folder": P("string", "files | inbox | reports (default files)", enum=["files", "inbox", "reports"]),
                "limit": P("integer", "How many files to list (default 15, max 50)"),
            }
        ),
        tags=("files",),
    )
    async def list_files(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        folder = str(args.get("folder") or "files").strip().lower()
        if folder not in FOLDERS:
            return ToolResult(ok=False, text=f"folder must be one of: {', '.join(FOLDERS)}")
        limit = _int_arg(args.get("limit"), 15, 1, 50)
        root = FOLDERS[folder]
        entries = await asyncio.to_thread(_scan_tree, root, limit)

        if not entries:
            return ToolResult(text=f"<b>{esc(folder)}/</b> is empty ({esc(str(root))}).")
        lines = [f"📁 <b>{esc(folder)}/</b> — {len(entries)} newest of {esc(str(root))}"]
        for mtime, size, path in entries:
            try:
                rel = path.relative_to(root)
            except ValueError:
                rel = path
            lines.append(f"• <code>{esc(rel)}</code> · {human_bytes(size)} · {_fmt_ts(mtime)}")
        return ToolResult(text=truncate("\n".join(lines), 3400), data={"folder": folder, "files": [str(p) for _, _, p in entries]})

    # ---------------------------- read ---------------------------------- #
    @registry.tool(
        "read_file",
        "Read the text of a stored file (txt/md/csv/json/log/code/html directly, PDF via pypdf, "
        "DOCX via python-docx). Use after search_files to look at the actual content. Returns a "
        "preview capped by max_chars.",
        schema(
            {
                "path_or_name": P("string", "Absolute storage path or a file name"),
                "max_chars": P("integer", "How much text to return (default 6000, max 20000)"),
            },
            required=["path_or_name"],
        ),
        tags=("files",),
    )
    async def read_file(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raw = str(args.get("path_or_name") or "").strip()
        if not raw:
            return ToolResult(ok=False, text="path_or_name is required")
        max_chars = _int_arg(args.get("max_chars"), 6000, 200, 20000)

        target, how = await _resolve_target(raw, ctx)
        if target is None:
            return ToolResult(ok=False, text=f"No stored file matches {esc(raw)}.")
        if not _inside_storage(target):
            return ToolResult(ok=False, text="Refused: that file is outside the agent's storage folders.")

        mime = guess_mime(target)
        body, error = await asyncio.to_thread(_extract_text, target, mime)
        try:
            size = target.stat().st_size
        except OSError:
            size = 0

        if not body.strip():
            row = await ctx.db.get_file_row(str(target))
            stored = str((row or {}).get("text") or "")
            if stored:
                body, error = stored, (row or {}).get("error")
            else:
                reason = error or "no extractable text (binary or unsupported format)"
                return ToolResult(
                    ok=False,
                    text=f"<b>{esc(target.name)}</b> has no readable text ({esc(reason)}). Path: <code>{esc(str(target))}</code>",
                    data={"path": str(target), "mime": mime, "size": size},
                )

        preview = truncate(body, max_chars)
        note = f" · <i>{esc(error)}</i>" if error else ""
        header = (
            f"📄 <b>{esc(target.name)}</b> · {human_bytes(size)} · {esc(mime)} · found by {esc(how)}{note}\n"
            f"<i>{esc(str(target))}</i>"
        )
        return ToolResult(
            text=truncate(f"{header}\n\n<pre>{esc(preview)}</pre>", 3600),
            data={"path": str(target), "mime": mime, "size": size, "text": preview, "truncated": len(body) > len(preview)},
        )

    # ---------------------------- notes --------------------------------- #
    @registry.tool(
        "save_note",
        "Save a markdown note into files/notes/ and index it so it can be found later with "
        "search_files. Re-saving the same title overwrites that note. Use for anything the user "
        "asks you to write down or keep.",
        schema(
            {
                "title": P("string", "Short title; becomes the file name"),
                "content": P("string", "Markdown body of the note"),
            },
            required=["title", "content"],
        ),
        tags=("files", "memory"),
    )
    async def save_note(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        title = str(args.get("title") or "").strip()
        content = str(args.get("content") or "").strip()
        if not title:
            return ToolResult(ok=False, text="title is required")
        if not content:
            return ToolResult(ok=False, text="content is required")

        target = safe_path(f"{NOTES_SUBDIR}/{slugify(title)}.md", root=config.FILES_DIR)
        existed = target.exists()
        try:
            write_text(target, f"# {title}\n\n{content}\n")
        except OSError as exc:
            return ToolResult(ok=False, text=f"Could not write the note: {esc(exc)}")

        result = await index_single(ctx, target)
        warning = f" (indexing problem: {esc(result.get('error'))})" if result.get("error") else ""
        return ToolResult(
            text=(
                f"Note {'updated' if existed else 'saved'}: <b>{esc(title)}</b>\n"
                f"<code>{esc(str(target))}</code>{warning}"
            ),
            data={"path": str(target)},
        )

    # ---------------------------- delete -------------------------------- #
    @registry.tool(
        "delete_file",
        "Permanently delete a stored file. Always asks the user for approval first (with the exact "
        "path) and does nothing unless they approve. Never use it for a file you only meant to "
        "overwrite or move.",
        schema(
            {"path": P("string", "Absolute path of the file to delete, inside the storage folders")},
            required=["path"],
        ),
        requires_approval=True,
        tags=("files", "dangerous"),
    )
    async def delete_file(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raw = str(args.get("path") or "").strip()
        if not raw:
            return ToolResult(ok=False, text="path is required")
        try:
            target = safe_path(raw, allow_roots=config.ALLOWED_ROOTS, must_exist=True)
        except PathTraversalError as exc:
            return ToolResult(ok=False, text=f"Refused: {exc}")
        except (FileNotFoundError, OSError):
            return ToolResult(ok=False, text=f"No such file: {esc(raw)}")
        if target.is_dir():
            return ToolResult(ok=False, text=f"{esc(str(target))} is a folder; only files can be deleted.")
        if ctx.approvals is None:
            return ToolResult(ok=False, text="Approvals are unavailable right now, so nothing was deleted.")
        try:
            size = target.stat().st_size
        except OSError:
            size = 0

        decision = await ctx.approvals.request_and_wait(
            kind="file",
            title=f"Delete {target.name}?",
            body=(
                f"<code>{esc(str(target))}</code> ({human_bytes(size)}) will be removed from the pen "
                "drive and from the search index. This cannot be undone."
            ),
            payload={"path": str(target)},
        )
        if not decision.approved:
            return ToolResult(text=f"Not deleted ({esc(decision.reason)}).", data={"path": str(target)})

        try:
            target.unlink()
        except OSError as exc:
            return ToolResult(ok=False, text=f"Delete failed: {esc(exc)}")
        try:
            await ctx.db.remove_file_row(str(target))
        except Exception as exc:  # noqa: BLE001 - the file is gone; just report
            return ToolResult(
                ok=True,
                text=f"Deleted <code>{esc(str(target))}</code>, but the index row could not be removed: {esc(exc)}",
                data={"path": str(target)},
            )
        return ToolResult(
            text=f"Deleted <b>{esc(target.name)}</b> ({human_bytes(size)}) and removed it from the index.",
            data={"path": str(target)},
        )

    # ---------------------------- reindex ------------------------------- #
    @registry.tool(
        "reindex_files",
        "Rebuild the file search index for files/ and inbox/ (adds new files, refreshes changed "
        "ones, drops rows for deleted files). Slower with force=true because every file's text is "
        "extracted again. Run this when a file the user expects is missing from search_files.",
        schema({"force": P("boolean", "Re-extract text even for unchanged files (default false)")}),
        tags=("files", "maintenance"),
    )
    async def reindex_files(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        force = bool(args.get("force"))
        await ctx.status("🗂 Reindexing files…")
        try:
            counts = await reindex(ctx, force=force)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, text=f"Reindex failed: {esc(exc)}")
        return ToolResult(
            text=(
                "🗂 <b>Reindex complete</b>"
                + (" (forced)" if force else "")
                + f"\nAdded: {counts['added']} · updated: {counts['updated']} · "
                f"unchanged: {counts['unchanged']} · removed: {counts['removed']} · "
                f"errors: {counts['errors']}"
            ),
            data=counts,
        )

    # ---------------------------- stats --------------------------------- #
    @registry.tool(
        "index_stats",
        "Show how many files are indexed, how much extracted text is stored, and the size/file "
        "count of the files/, inbox/ and reports/ folders. Read-only.",
        schema(),
        tags=("files", "maintenance"),
    )
    async def index_stats(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        stats = await ctx.db.indexed_stats()
        lines = [
            "🗂 <b>File index</b>",
            f"Indexed files: <b>{stats.get('docs', 0)}</b> · stored text: {human_bytes(stats.get('chars', 0))} "
            f"· FTS5: {'on' if getattr(ctx.db, 'fts_enabled', False) else 'off (LIKE fallback)'}",
            "",
        ]
        data: dict[str, Any] = {"index": stats, "folders": {}}
        for label, root in FOLDERS.items():
            count, total = await asyncio.to_thread(_count_tree, root)
            data["folders"][label] = {"files": count, "bytes": total, "path": str(root)}
            lines.append(f"{esc(label)}: {count} file(s) · {human_bytes(total)} — <i>{esc(str(root))}</i>")
        return ToolResult(text="\n".join(lines), data=data)


# --------------------------------------------------------------------------- #
# Blocking filesystem helpers (always called via asyncio.to_thread)
# --------------------------------------------------------------------------- #


def _scan_tree(root: Path, limit: int) -> list[tuple[float, int, Path]]:
    """Newest `limit` non-hidden files under root, as (mtime, size, path)."""
    items: list[tuple[float, int, Path]] = []
    try:
        if not root.exists():
            return items
    except OSError:
        return items
    for path in root.rglob("*"):
        try:
            if path.is_symlink() or not path.is_file():
                continue
            if any(part.startswith(".") for part in path.relative_to(root).parts):
                continue
            st = path.stat()
        except (OSError, ValueError):
            continue
        items.append((float(st.st_mtime), int(st.st_size), path))
    items.sort(key=lambda item: item[0], reverse=True)
    return items[:limit]


def _count_tree(root: Path) -> tuple[int, int]:
    """(file count, total bytes) for a folder; (0, 0) when it does not exist."""
    count = 0
    total = 0
    try:
        if not root.exists():
            return 0, 0
    except OSError:
        return 0, 0
    for path in root.rglob("*"):
        try:
            if path.is_symlink() or not path.is_file():
                continue
            total += path.stat().st_size
            count += 1
        except (OSError, ValueError):
            continue
    return count, total
