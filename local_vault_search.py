"""100% local, offline, password-gated search over files/private/. Zero cloud AI calls."""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from pypdf import PdfReader

STOP_WORDS = {
    "what", "whats", "where", "when", "who", "which", "find", "search", "look",
    "show", "tell", "give", "send", "my", "the", "is", "are", "was", "in", "of",
    "for", "from", "to", "a", "an", "on", "me", "please", "file", "files", "number",
    "no", "num",
}

ALIASES = {
    "aadhar": {"aadhar", "aadhaar", "uidai"},
    "aadhaar": {"aadhaar", "aadhar", "uidai"},
    "license": {"license", "licence"},
    "licence": {"licence", "license"},
    "comedk": {"comedk", "rank"},
}


def _keywords(query: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9]+", (query or "").lower())
    base = [w for w in words if len(w) >= 3 and w not in STOP_WORDS] or words
    expanded: list[str] = []
    for w in base:
        for alt in ALIASES.get(w, {w}):
            if alt not in expanded:
                expanded.append(alt)
    return expanded


def _extract_pdftotext(path: Path) -> tuple[str, bool]:
    """Use poppler's pdftotext (matches copy-paste from PDF viewers). Returns (text, is_encrypted)."""
    try:
        proc = subprocess.run(
            ["pdftotext", "-layout", "-nopgbrk", str(path), "-"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        err = (proc.stderr or "").lower()
        if "incorrect password" in err or ("password" in err and proc.returncode != 0):
            return "", True
        return (proc.stdout or "").strip(), False
    except Exception:
        return "", False


def _extract_local(path: Path) -> tuple[str, str | None]:
    """Return (extracted_text, note_if_skipped)."""
    suf = path.suffix.lower()
    if suf in {".txt", ".md", ".csv", ".json", ".log"}:
        try:
            return path.read_text(encoding="utf-8", errors="ignore"), None
        except Exception:
            return "", None

    if suf == ".docx":
        try:
            import docx
            d = docx.Document(str(path))
            return "\n".join(p.text for p in d.paragraphs), None
        except Exception:
            return "", None

    if suf == ".pdf":
        txt, encrypted = _extract_pdftotext(path)
        if encrypted:
            return "", "encrypted PDF (needs PDF password)"
        if len(txt) >= 10:
            return txt, None

        try:
            r = PdfReader(str(path), strict=False)
            if getattr(r, "is_encrypted", False):
                try:
                    r.decrypt("")
                except Exception:
                    return "", "encrypted PDF (needs PDF password)"
            py_txt = "\n".join((p.extract_text() or "") for p in r.pages).strip()
            if len(py_txt) >= 10:
                return py_txt, None
        except Exception:
            pass

        with tempfile.TemporaryDirectory(prefix="vocr_") as td:
            prefix = str(Path(td) / "p")
            try:
                subprocess.run(
                    ["pdftoppm", "-png", "-r", "200", "-f", "1", "-l", "3", str(path), prefix],
                    capture_output=True, timeout=60, check=False,
                )
            except Exception:
                return "", None
            parts = []
            for img in sorted(Path(td).glob("p*.png")):
                try:
                    proc = subprocess.run(
                        ["tesseract", str(img), "stdout", "--psm", "6"],
                        capture_output=True, text=True, timeout=45,
                    )
                    if proc.stdout:
                        parts.append(proc.stdout)
                except Exception:
                    pass
            return "\n".join(parts).strip(), None

    if suf in {".jpg", ".jpeg", ".png", ".webp"}:
        try:
            proc = subprocess.run(
                ["tesseract", str(path), "stdout", "--psm", "6"],
                capture_output=True, text=True, timeout=45,
            )
            return (proc.stdout or "").strip(), None
        except Exception:
            return "", None

    return "", None


def search_private_locally(private_root: Path, query: str, max_hits: int = 5) -> list[dict]:
    """Search files/private/ strictly on-device. Returns list of {path, lines}."""
    if not private_root.exists():
        return []
    kws = _keywords(query)
    if not kws:
        return []

    files = [p for p in private_root.rglob("*") if p.is_file() and not p.name.startswith(".")]
    files.sort(key=lambda p: sum(1 for k in kws if k in p.name.lower()), reverse=True)

    hits: list[dict] = []
    for f in files:
        text, note = _extract_local(f)
        if note and any(k in f.name.lower() for k in kws):
            hits.append({"path": f, "lines": [f"Could not read text: {note}"]})
            continue
        if not text:
            continue
        lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines() if ln.strip()]
        matched_lines: list[str] = []
        for idx, ln in enumerate(lines):
            low = ln.lower()
            if any(k in low for k in kws):
                ctx_ln = ln
                if idx + 1 < len(lines) and len(ln) < 60:
                    ctx_ln = f"{ln}  |  {lines[idx + 1]}"
                if ctx_ln not in matched_lines:
                    matched_lines.append(ctx_ln[:240])
                if len(matched_lines) >= 5:
                    break
        if matched_lines:
            hits.append({"path": f, "lines": matched_lines})
            if len(hits) >= max_hits:
                break
    return hits
