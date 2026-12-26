"""Stage 6 Compiler & Self-Healing Loop: Markdown assembly, Typst rendering, subprocess compile, stderr repair, and graceful fallback."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.config import APP_NAME, Settings, WorkspacePaths, get_settings
from app.schemas.pipeline import DraftSection, Outline, ResearchNote
from app.schemas.profile import ProfessorProfile
from app.schemas.project import Project
from app.services.llm_client import LLMClientProtocol
from app.services.research import load_research_notes
from app.services.research import parse_bibtex_entries
from app.services.validators import (
    apply_hierarchical_heading_numbering,
    extract_citations_from_markdown,
    is_cross_ref_key,
    load_valid_bibtex_keys,
    normalize_vietnamese_heading_case,
)

logger = logging.getLogger(__name__)

MAX_COMPILE_RETRIES = 4
STDERR_TAIL_CHARS = 1500
DEFAULT_COMPILE_TIMEOUT_SECONDS = 30

CITATION_STYLE_MAP: dict[str, str] = {
    "APA 7th": "apa",
    "IEEE": "ieee",
    "Chicago": "chicago-author-date",
    "Harvard": "harvard-cite-them-right",
}

TYPST_INSTALL_INSTRUCTIONS = (
    "Typst CLI (`typst`) was not found on PATH. Kept `output/final_essay.md` and "
    "`output/final_essay.typ` intact. Install Typst to enable PDF compilation: "
    "`brew install typst` (macOS), `cargo install --locked typst-cli`, or download a "
    "prebuilt binary from https://github.com/typst/typst/releases."
)

_FENCE_LINE_RE = re.compile(r"^([ \t]*)(`{3,}|~{3,})([^\n]*)$")
_LIST_ITEM_RE = re.compile(r"^([ \t]*)(?:([-*+])|(\d+)[.)])[ \t]+(.*)$")
_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
_HR_RE = re.compile(r"^[ \t]*(?:---+|\*\*\*+|___+)[ \t]*$")
_STANDALONE_IMAGE_RE = re.compile(
    r"^[ \t]*!\[([^\]]*)\]\(\s*(?:<([^>\n]+)>|([^\s)\n]+))(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)[ \t]*$"
)
_BLOCKQUOTE_RE = re.compile(r"^[ \t]*>[ \t]?(.*)$")
_TABLE_SEP_RE = re.compile(
    r"^[ \t]*\|?[ \t]*:?-{3,}:?[ \t]*(?:\|[ \t]*:?-{3,}:?[ \t]*)+\|?[ \t]*$"
)
PANDOC_TYPST_FROM_FORMAT = "markdown+tex_math_dollars+fenced_divs+header_attributes"

_ABSTRACT_HEADING_RE = re.compile(
    r"^#{1,3}[ \t]+(?:tóm\s+tắt|abstract)(?:[ \t]+\{[^}\n]+\})?[ \t]*$",
    flags=re.IGNORECASE | re.UNICODE,
)
_KEYWORDS_LINE_RE = re.compile(
    r"^\s*[*_]{0,3}\s*(?P<label>Từ\s+khóa|Keywords?)\s*(?:[*_]{0,3}\s*[:：]|[:：]\s*[*_]{0,3})\s*(?P<terms>.+?)\s*$",
    flags=re.IGNORECASE | re.UNICODE,
)
_REF_HEADING_RE = re.compile(
    r"^#{1,3}[ \t]+(?:references|tài liệu tham khảo|bibliography|works cited)(?:[ \t]+\{[^}\n]+\})?[ \t]*$",
    flags=re.IGNORECASE,
)
_HEADING_ATTR_RE = re.compile(r"^(.*?)[ \t]*\{([^{}\n]+)\}[ \t]*$")
_ATTR_ID_RE = re.compile(r"(?:^|\s)#([A-Za-z0-9_-]+)")
_FENCED_DIV_OPEN_RE = re.compile(r"^[ \t]*:{3,}[ \t]*\{([^{}\n]+)\}[ \t]*$")
_FENCED_DIV_CLOSE_RE = re.compile(r"^[ \t]*:{3,}[ \t]*$")
_TYPST_IMAGE_PATH_RE = re.compile(r'(image\(\s*")(?:\./)?assets/')
_TYPST_CITE_CALL_RE = re.compile(
    r"#cite\(<([A-Za-z][A-Za-z0-9_:-]*)>(?:,\s*supplement:\s*\[([^\]]*)\])?\)"
)

_INLINE_TOKEN_RE = re.compile(
    r"(?P<code>`[^`\n]+`)"
    r"|(?P<link>(?<!!)\[[^\]\n]+\]\((?:https?://[^)\s]+|[^)\s]+)\))"
    r"|(?P<cite>(?<!!)\[[^\[\]\n]*@[A-Za-z][A-Za-z0-9_:-]*[^\[\]\n]*\])"
    r"|(?P<bolditalic>\*\*\*[^*\n]+?\*\*\*)"
    r"|(?P<bold>\*\*[^*\n]+?\*\*|__[^_\n]+?__)"
    r"|(?P<italic_star>(?<!\*)\*(?!\s)[^*\n]+?(?<!\s)\*(?!\*))"
    r"|(?P<italic_under>(?<!\w)_(?!\s)[^_\n]+?(?<!\s)_(?!\w))"
)
_CITE_PART_RE = re.compile(r"@([A-Za-z][A-Za-z0-9_:-]*)(?:,\s*(.+))?$")
_TYPST_FENCE_RE = re.compile(
    r"^\s*```(?:typst|typ)?\s*\n(.*?)\n\s*```\s*$",
    flags=re.IGNORECASE | re.DOTALL,
)

_TYPST_ESCAPE_TABLE = str.maketrans(
    {
        "\\": r"\\",
        "#": r"\#",
        "$": r"\$",
        "@": r"\@",
        "<": r"\<",
        ">": r"\>",
        "*": r"\*",
        "_": r"\_",
        "`": r"\`",
        "[": r"\[",
        "]": r"\]",
        "~": r"\~",
    }
)


class TypstFixPayload(BaseModel):
    """Structured output returned by `MODEL_FAST` when repairing Typst compilation errors."""

    fixed_typst_source: str = Field(min_length=1)
    fix_summary: str = Field(default="")


class CompileAttemptRecord(BaseModel):
    """Diagnostic trace for a single `typst compile` attempt in the self-healing loop."""

    attempt: int = Field(ge=0)
    returncode: int
    stderr_tail: str = ""
    fix_summary: str = ""


class CompilationResult(BaseModel):
    """Outcome of Stage 6 assembly, Typst rendering, and self-healing PDF + SVG compilation."""

    final_essay_md_path: str = ""
    final_essay_typ_path: str = ""
    final_essay_pdf_path: str = ""
    pdf_compiled: bool = False
    typst_available: bool = True
    attempts: int = Field(default=0, ge=0)
    retries_used: int = Field(default=0, ge=0)
    attempt_logs: list[CompileAttemptRecord] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error_message: str = ""
    preview_page_count: int = Field(default=0, ge=0)
    preview_version: str = ""
    compile_ms: int = Field(default=0, ge=0)
    preview_manifest: dict[str, Any] = Field(default_factory=dict)


TypstFixerFn = Callable[[str, str, int], Awaitable[TypstFixPayload | str]]


# ---------------------------------------------------------------------------
# 1. Markdown Formatting & Assembly (SPEC Section 3 Compliant)
# ---------------------------------------------------------------------------


def sync_output_assets(workspace: WorkspacePaths) -> Path:
    """Synchronize `workspace/assets/` into `workspace/output/assets/` so `output/final_essay.md` image links stay valid."""
    output_assets = workspace.output / "assets"
    output_assets.mkdir(parents=True, exist_ok=True)
    if workspace.assets.is_dir():
        shutil.copytree(workspace.assets, output_assets, dirs_exist_ok=True)
    return output_assets


def normalize_output_image_paths(markdown_text: str) -> str:
    """Normalize relative `../assets/...` and `./assets/...` links to canonical `assets/...` for `output/final_essay.md`."""
    normalized = re.sub(
        r"(!\[[^\]]*\]\(\s*<?)(?:\.\./|\./)+assets/",
        r"\1assets/",
        markdown_text,
    )
    normalized = re.sub(
        r'(<img\b[^>]*\bsrc\s*=\s*["\'])(?:\.\./|\./)+assets/',
        r"\1assets/",
        normalized,
        flags=re.IGNORECASE,
    )
    return normalized


def ensure_markdown_list_spacing(markdown_text: str) -> str:
    """Guarantee blank lines before and after Markdown lists, pipe tables, and `$$` display math blocks."""
    lines = markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[str] = []

    in_fence = False
    fence_char = ""
    fence_len = 0
    in_list = False
    in_table = False
    in_display_math = False
    n = len(lines)

    idx = 0
    while idx < n:
        line = lines[idx]
        fence_match = _FENCE_LINE_RE.match(line)
        if fence_match:
            marker = fence_match.group(2)
            if not in_fence:
                if (in_list or in_table) and out and out[-1].strip():
                    out.append("")
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                in_list = False
                in_table = False
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0
            out.append(line)
            idx += 1
            continue

        if in_fence:
            out.append(line)
            idx += 1
            continue

        stripped = line.strip()

        # Display math blocks (`$$ ... $$` single-line or multi-line)
        if not in_display_math and stripped.startswith("$$"):
            if out and out[-1].strip() and not _FENCED_DIV_OPEN_RE.match(out[-1]):
                out.append("")
            in_list = False
            in_table = False
            out.append(line)
            if len(stripped) >= 4 and stripped.endswith("$$"):
                if idx + 1 < n and lines[idx + 1].strip() and not _FENCED_DIV_CLOSE_RE.match(lines[idx + 1]):
                    out.append("")
            else:
                in_display_math = True
            idx += 1
            continue

        if in_display_math:
            out.append(line)
            if stripped.endswith("$$"):
                in_display_math = False
                if idx + 1 < n and lines[idx + 1].strip() and not _FENCED_DIV_CLOSE_RE.match(lines[idx + 1]):
                    out.append("")
            idx += 1
            continue

        if not stripped:
            in_list = False
            in_table = False
            out.append("")
            idx += 1
            continue

        # Pipe tables
        if in_table:
            if "|" in line:
                out.append(line)
                idx += 1
                continue
            in_table = False
            if out and out[-1].strip() and not _FENCED_DIV_CLOSE_RE.match(line):
                out.append("")

        if "|" in line and idx + 1 < n and _TABLE_SEP_RE.match(lines[idx + 1]):
            if out and out[-1].strip() and not _FENCED_DIV_OPEN_RE.match(out[-1]):
                out.append("")
            in_list = False
            in_table = True
            out.append(line)
            out.append(lines[idx + 1])
            idx += 2
            continue

        # Lists
        if _LIST_ITEM_RE.match(line):
            if not in_list and out and out[-1].strip() and not _FENCED_DIV_OPEN_RE.match(out[-1]):
                out.append("")
            in_list = True
            out.append(line)
            idx += 1
            continue

        if in_list and (line.startswith("  ") or line.startswith("\t")):
            out.append(line)
            idx += 1
            continue

        if in_list:
            in_list = False
            if out and out[-1].strip() and not _FENCED_DIV_CLOSE_RE.match(line):
                out.append("")

        out.append(line)
        idx += 1

    result = "\n".join(out)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip() + "\n"


def extract_abstract_block(markdown_text: str) -> tuple[str, str, str, str]:
    """Extract an unnumbered top-level `## Tóm tắt` / `## Abstract` block + `Từ khóa:`/`Keywords:` line.

    Returns `(abstract_title, abstract_body, keywords_text, remaining_markdown)`.
    If no leading Abstract section exists, returns `("", "", "", markdown_text)`.
    """
    if not markdown_text or not markdown_text.strip():
        return "", "", "", markdown_text

    lines = markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    n = len(lines)
    in_fence = False
    fence_char = ""
    fence_len = 0

    abs_start = -1
    abs_title = ""
    for idx, line in enumerate(lines):
        fence_match = _FENCE_LINE_RE.match(line)
        if fence_match:
            marker = fence_match.group(2)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0
            continue
        if in_fence:
            continue

        stripped = line.strip()
        h_match = _HEADING_RE.match(stripped)
        if not h_match:
            continue
        level = len(h_match.group(1))
        if level == 1:
            continue
        if _ABSTRACT_HEADING_RE.match(stripped):
            abs_start = idx
            raw_h = _HEADING_ATTR_RE.sub(r"\1", h_match.group(2).strip()).strip()
            abs_title = raw_h
            break
        # Encountered a non-abstract section first -> no leading abstract block
        return "", "", "", markdown_text

    if abs_start < 0:
        return "", "", "", markdown_text

    abs_end = n
    in_fence = False
    for idx in range(abs_start + 1, n):
        line = lines[idx]
        fence_match = _FENCE_LINE_RE.match(line)
        if fence_match:
            marker = fence_match.group(2)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0
            continue
        if in_fence:
            continue
        h_match = _HEADING_RE.match(line.strip())
        if h_match and len(h_match.group(1)) <= 2:
            abs_end = idx
            break

    block_lines = lines[abs_start + 1 : abs_end]
    body_lines: list[str] = []
    keywords_text = ""
    for b_line in block_lines:
        bs = b_line.strip()
        if not bs or _HR_RE.match(bs):
            continue
        kw_match = _KEYWORDS_LINE_RE.match(bs)
        if kw_match:
            raw_terms = kw_match.group("terms").strip()
            # Strip wrapping emphasis markers if the entire keywords line was italicized
            raw_terms = raw_terms.strip("*_").strip()
            keywords_text = raw_terms
            continue
        body_lines.append(bs)

    abstract_body = " ".join(body_lines).strip()
    remaining_lines = [*lines[:abs_start], *lines[abs_end:]]
    remaining_md = re.sub(r"\n{3,}", "\n\n", "\n".join(remaining_lines)).strip() + "\n"
    return abs_title, abstract_body, keywords_text, remaining_md


def _render_typst_abstract_block(
    *,
    abstract_title: str,
    abstract_body: str,
    keywords_text: str,
    is_vi: bool,
    valid_bib_keys: set[str] | None = None,
) -> str:
    """Render an academic indented 10.5pt Abstract & italicized Keywords block with a thin bottom divider."""
    if not abstract_body.strip():
        return ""
    heading_label = abstract_title.strip() or ("Tóm tắt" if is_vi else "Abstract")
    kw_label = "Từ khóa:" if is_vi else "Keywords:"
    body_typst = convert_inline_markdown_to_typst(
        " ".join(abstract_body.split()),
        valid_bib_keys=valid_bib_keys,
    )
    kw_block = ""
    if keywords_text.strip():
        kw_typst = convert_inline_markdown_to_typst(
            keywords_text.strip(),
            valid_bib_keys=valid_bib_keys,
        )
        kw_block = (
            "\n  #v(0.4em)\n"
            f'  #text(style: "italic")[*{escape_typst_text(kw_label)}* {kw_typst}]'
        )
    return (
        "#block(\n"
        "  width: 100%,\n"
        "  inset: (x: 1.4em, y: 0.65em),\n"
        "  above: 0.2em,\n"
        "  below: 0.9em,\n"
        ")[\n"
        "  #set text(size: 10.5pt)\n"
        "  #set par(justify: true, leading: 0.68em)\n"
        "  #align(center)[#text(\n"
        '    font: ("Fira Sans", "DejaVu Sans", "DejaVu Serif"),\n'
        "    size: 10.5pt,\n"
        '    weight: "bold",\n'
        '    fill: rgb("#0f172a"),\n'
        f"  )[{escape_typst_text(heading_label)}]]\n"
        "  #v(0.35em)\n"
        f"  {body_typst}{kw_block}\n"
        "]\n"
        '#line(length: 100%, stroke: 0.5pt + rgb("#cbd5e1"))\n'
        "#v(0.8em)\n\n"
    )


def _normalize_section_headings(section_md: str, fallback_title: str) -> str:
    """Ensure every section starts with `##` (not duplicate H1 `#`) and keeps clean hierarchy."""
    lines = section_md.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    in_fence = False
    fence_char = ""
    fence_len = 0
    has_heading = False
    normalized_lines: list[str] = []

    for line in lines:
        fence_match = _FENCE_LINE_RE.match(line)
        if fence_match:
            marker = fence_match.group(2)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0
            normalized_lines.append(line)
            continue

        if not in_fence:
            heading_match = _HEADING_RE.match(line)
            if heading_match:
                has_heading = True
                hashes, text = heading_match.group(1), heading_match.group(2).strip()
                if len(hashes) == 1:
                    normalized_lines.append(
                        normalize_vietnamese_heading_case(f"## {text}")
                    )
                    continue
                normalized_lines.append(normalize_vietnamese_heading_case(line))
                continue
        normalized_lines.append(line)

    body = "\n".join(normalized_lines).strip()
    if not has_heading and fallback_title.strip():
        clean_fallback = normalize_vietnamese_heading_case(fallback_title.strip())
        return f"## {clean_fallback}\n\n{body}".strip()
    return body


def _format_markdown_reference_item(
    *,
    cite_key: str,
    authors: str,
    year: str,
    title: str,
    venue: str = "",
    doi: str = "",
    url: str = "",
    citation_style: str = "APA 7th",
    index_num: int = 1,
) -> str:
    clean_authors = authors.strip() or "Unknown"
    clean_year = year.strip() or "n.d."
    clean_title = title.strip().strip("{}") or cite_key
    clean_venue = venue.strip().strip("{}")
    doi_part = f" https://doi.org/{doi}" if (doi and not doi.startswith("http")) else (f" {doi}" if doi else "")
    url_part = f" {url}" if (url and not doi) else ""

    if citation_style.strip().upper() == "IEEE":
        venue_seg = f" *{clean_venue}*," if clean_venue else ""
        return f'- [{index_num}] {clean_authors}, "{clean_title},"{venue_seg} {clean_year}.{doi_part}{url_part}'

    venue_seg = f" *{clean_venue}*." if clean_venue else ""
    if clean_venue:
        return f"- {clean_authors} ({clean_year}). {clean_title}.{venue_seg}{doi_part}{url_part}"
    return f"- {clean_authors} ({clean_year}). *{clean_title}*.{doi_part}{url_part}"


def assemble_markdown_essay(
    *,
    project: Project,
    outline: Outline,
    drafts: Sequence[DraftSection],
    research_notes: Sequence[ResearchNote],
    workspace: WorkspacePaths,
    profile: ProfessorProfile | None = None,
) -> Path:
    """Assemble section drafts and verified references (external + local BibTeX) into `output/final_essay.md`."""
    workspace.output.mkdir(parents=True, exist_ok=True)
    sync_output_assets(workspace)
    essay_title = normalize_vietnamese_heading_case(outline.title.strip())
    parts: list[str] = [f"# {essay_title}"]

    cited_keys_ordered: list[str] = []
    seen_cited: set[str] = set()

    # Order drafts so unnumbered Abstract always appears right after the Title, followed by numbered chapters
    role_by_id = {
        sec.id: getattr(sec, "section_role", "analysis")
        for sec in (outline.sections or [])
    }
    abstract_drafts: list[DraftSection] = []
    body_drafts: list[DraftSection] = []
    for draft in drafts:
        role = role_by_id.get(draft.section_id)
        is_abs = role == "abstract" or bool(
            re.match(r"^(?:tóm\s+tắt|abstract)\s*$", (draft.title or "").strip(), re.IGNORECASE)
        )
        if is_abs:
            abstract_drafts.append(draft)
        else:
            body_drafts.append(draft)

    for draft in [*abstract_drafts, *body_drafts]:
        raw_body = draft.content_md.strip()
        if not raw_body:
            continue
        section_body = _normalize_section_headings(raw_body, draft.title)
        section_body = normalize_output_image_paths(section_body)
        section_body = ensure_markdown_list_spacing(section_body).strip()
        parts.append(section_body)

        bib_keys, _ = extract_citations_from_markdown(section_body)
        for key in bib_keys:
            if key not in seen_cited:
                seen_cited.add(key)
                cited_keys_ordered.append(key)

    notes_by_key = {note.cite_key: note for note in research_notes}
    bib_by_key: dict[str, dict[str, Any]] = {}
    if workspace.references_bib.is_file():
        try:
            for entry in parse_bibtex_entries(
                workspace.references_bib.read_text(encoding="utf-8")
            ):
                ck = str(entry.get("cite_key", "")).strip()
                if ck:
                    bib_by_key[ck] = entry
        except Exception as exc:
            logger.warning("Failed parsing references.bib during assembly: %s", exc)

    citation_style = "APA 7th"
    if profile is not None and profile.citation_style:
        citation_style = profile.citation_style
    elif workspace.professor_profile_json.is_file():
        try:
            loaded_profile = ProfessorProfile.model_validate_json(
                workspace.professor_profile_json.read_text(encoding="utf-8")
            )
            citation_style = loaded_profile.citation_style
        except Exception:
            pass

    ref_heading = (
        "## Tài liệu tham khảo" if project.language == "vi" else "## References"
    )
    if cited_keys_ordered:
        keys_to_render = cited_keys_ordered
    else:
        keys_to_render = list(notes_by_key.keys())
        for ck in bib_by_key:
            if ck not in notes_by_key:
                keys_to_render.append(ck)

    ref_records: list[dict[str, str]] = []
    for key in keys_to_render:
        note = notes_by_key.get(key)
        bib_entry = bib_by_key.get(key)
        bib_fields = (
            bib_entry.get("fields", {})
            if isinstance(bib_entry, dict) and isinstance(bib_entry.get("fields"), dict)
            else {}
        )
        if note is not None:
            authors = ", ".join(note.authors) if note.authors else str(bib_fields.get("author", "") or "Unknown")
            year = str(note.year) if note.year else str(bib_fields.get("year", "") or "n.d.")
            title = note.title or str(bib_fields.get("title", "") or key)
            venue = str(
                bib_fields.get("journal")
                or bib_fields.get("booktitle")
                or bib_fields.get("publisher")
                or ""
            )
            doi = note.doi or str(bib_fields.get("doi", "") or "")
            url = note.url or str(bib_fields.get("url", "") or "")
        elif bib_entry is not None:
            raw_auth = str(bib_fields.get("author", "") or "Unknown").strip()
            authors = raw_auth.replace(" and ", ", ")
            year = str(bib_fields.get("year", "") or "n.d.").strip()
            title = str(bib_fields.get("title", "") or key).strip("{}")
            venue = str(
                bib_fields.get("journal")
                or bib_fields.get("booktitle")
                or bib_fields.get("publisher")
                or bib_fields.get("howpublished")
                or ""
            ).strip("{}")
            doi = str(bib_fields.get("doi", "") or "").strip()
            url = str(bib_fields.get("url", "") or "").strip()
        else:
            continue
        ref_records.append(
            {
                "cite_key": key,
                "authors": authors,
                "year": year,
                "title": title,
                "venue": venue,
                "doi": doi,
                "url": url,
            }
        )

    if citation_style.strip().upper() != "IEEE":
        ref_records.sort(key=lambda r: (r["authors"].lower(), r["year"], r["title"].lower()))

    ref_lines = [
        _format_markdown_reference_item(
            cite_key=rec["cite_key"],
            authors=rec["authors"],
            year=rec["year"],
            title=rec["title"],
            venue=rec["venue"],
            doi=rec["doi"],
            url=rec["url"],
            citation_style=citation_style,
            index_num=idx,
        )
        for idx, rec in enumerate(ref_records, start=1)
    ]

    if ref_lines:
        parts.append(f"{ref_heading}\n\n" + "\n".join(ref_lines))

    assembled = ensure_markdown_list_spacing("\n\n".join(parts))
    assembled = apply_hierarchical_heading_numbering(assembled)
    workspace.final_essay_md.write_text(assembled, encoding="utf-8")
    return workspace.final_essay_md


# ---------------------------------------------------------------------------
# 2. Markdown -> Typst Converter & Template Renderer
# ---------------------------------------------------------------------------


def escape_typst_string(value: str) -> str:
    """Escape a Python string for safe interpolation inside Typst double quotes `"..."`."""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def escape_typst_text(text: str) -> str:
    """Escape plain prose characters that have special meaning in Typst markup mode."""
    return text.translate(_TYPST_ESCAPE_TABLE)


def _format_typst_citation_group(
    bracket_group: str,
    valid_bib_keys: set[str] | None,
) -> str:
    """Convert Markdown citation brackets like `[@Key1; @Key2]` or `[@Key, p. 4]` into Typst `#cite(...)`."""
    inner = bracket_group[1:-1].strip()
    segments = [seg.strip() for seg in inner.split(";") if seg.strip()]
    rendered_parts: list[str] = []

    for segment in segments:
        match = _CITE_PART_RE.match(segment)
        if not match:
            rendered_parts.append(escape_typst_text(f"[{segment}]"))
            continue

        cite_key = match.group(1)
        if is_cross_ref_key(cite_key):
            rendered_parts.append(f"@{cite_key}")
            continue
        supplement = (match.group(2) or "").strip()
        is_valid = valid_bib_keys is None or cite_key in valid_bib_keys
        if is_valid:
            if supplement:
                supp_typst = escape_typst_text(supplement)
                rendered_parts.append(
                    f"#cite(<{cite_key}>, supplement: [{supp_typst}])"
                )
            else:
                rendered_parts.append(f"#cite(<{cite_key}>)")
        else:
            fallback = f"[{cite_key}, {supplement}]" if supplement else f"[{cite_key}]"
            rendered_parts.append(escape_typst_text(fallback))

    return " ".join(rendered_parts)


def _format_typst_inline_code(code_token: str) -> str:
    """Render Markdown inline code spans safely in Typst."""
    inner = code_token[1:-1]
    if "`" not in inner:
        return f"`{inner}`"
    return f'#raw("{escape_typst_string(inner)}")'


def convert_inline_markdown_to_typst(
    text: str,
    *,
    valid_bib_keys: set[str] | None = None,
) -> str:
    """Convert inline Markdown (bold, italic, code, links, citations) into safe Typst markup."""
    if not text:
        return ""

    result: list[str] = []
    cursor = 0

    for match in _INLINE_TOKEN_RE.finditer(text):
        start, end = match.span()
        if start > cursor:
            result.append(escape_typst_text(text[cursor:start]))

        kind = match.lastgroup
        token = match.group(0)

        if kind == "code":
            result.append(_format_typst_inline_code(token))
        elif kind == "link":
            split_idx = token.find("](")
            label = token[1:split_idx]
            url = token[split_idx + 2 : -1].strip()
            rendered_label = convert_inline_markdown_to_typst(
                label, valid_bib_keys=valid_bib_keys
            )
            result.append(f'#link("{escape_typst_string(url)}")[{rendered_label}]')
        elif kind == "cite":
            result.append(_format_typst_citation_group(token, valid_bib_keys))
        elif kind == "bolditalic":
            inner = convert_inline_markdown_to_typst(
                token[3:-3], valid_bib_keys=valid_bib_keys
            )
            result.append(f"*_{inner}_*")
        elif kind == "bold":
            inner = convert_inline_markdown_to_typst(
                token[2:-2], valid_bib_keys=valid_bib_keys
            )
            result.append(f"*{inner}*")
        elif kind in {"italic_star", "italic_under"}:
            inner = convert_inline_markdown_to_typst(
                token[1:-1], valid_bib_keys=valid_bib_keys
            )
            result.append(f"_{inner}_")
        else:
            result.append(escape_typst_text(token))

        cursor = end

    if cursor < len(text):
        result.append(escape_typst_text(text[cursor:]))

    rendered = "".join(result)
    # Prevent accidental Typst heading/list triggers at the beginning of a plain paragraph line.
    if rendered.startswith(("= ", "- ", "+ ", "/ ")):
        rendered = "\\" + rendered
    return rendered


def _normalize_typst_image_path(raw_path: str) -> str:
    """Ensure relative image references resolve cleanly from `output/final_essay.typ`."""
    cleaned = raw_path.strip()
    if cleaned.startswith("./assets/"):
        return "../" + cleaned[2:]
    if cleaned.startswith("assets/"):
        return "../" + cleaned
    return cleaned


def _split_markdown_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _parse_table_alignments(sep_line: str) -> list[str]:
    alignments: list[str] = []
    for cell in _split_markdown_table_row(sep_line):
        c = cell.strip()
        if c.startswith(":") and c.endswith(":"):
            alignments.append("center")
        elif c.endswith(":"):
            alignments.append("right")
        else:
            alignments.append("left")
    return alignments


def _render_typst_table(
    header_line: str,
    sep_line: str,
    body_lines: Sequence[str],
    *,
    valid_bib_keys: set[str] | None,
) -> str:
    headers = _split_markdown_table_row(header_line)
    col_count = max(1, len(headers))
    alignments = _parse_table_alignments(sep_line)
    while len(alignments) < col_count:
        alignments.append("left")
    alignments = alignments[:col_count]

    header_cells = ", ".join(
        f"[*{convert_inline_markdown_to_typst(cell, valid_bib_keys=valid_bib_keys)}*]"
        for cell in headers
    )
    rows_rendered: list[str] = []
    for row_line in body_lines:
        cells = _split_markdown_table_row(row_line)
        while len(cells) < col_count:
            cells.append("")
        rendered_cells = ", ".join(
            f"[{convert_inline_markdown_to_typst(cell, valid_bib_keys=valid_bib_keys)}]"
            for cell in cells[:col_count]
        )
        rows_rendered.append(f"  {rendered_cells},")

    align_tuple = ", ".join(alignments)
    lines = [
        "#table(",
        f"  columns: {col_count},",
        f"  align: ({align_tuple}),",
        '  stroke: 0.5pt + rgb("#cbd5e1"),',
        "  inset: 6pt,",
        f"  table.header({header_cells}),",
        *rows_rendered,
        ")",
    ]
    return "\n".join(lines)


def _preprocess_markdown_for_pandoc_typst(
    markdown_text: str,
    *,
    strip_top_title: bool,
    strip_references_section: bool,
) -> tuple[str, bool]:
    """Strip optional top H1 and trailing References section before Pandoc -> Typst conversion."""
    lines = markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    saw_top_h1 = False
    skipping_refs = False

    for line in lines:
        fence_match = _FENCE_LINE_RE.match(line)
        if fence_match:
            marker = fence_match.group(2)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0
            if not skipping_refs:
                out.append(line)
            continue

        if in_fence:
            if not skipping_refs:
                out.append(line)
            continue

        stripped = line.strip()
        if strip_references_section and _REF_HEADING_RE.match(stripped):
            skipping_refs = True
            continue

        if skipping_refs:
            heading_check = _HEADING_RE.match(stripped)
            if heading_check and len(heading_check.group(1)) <= 2:
                skipping_refs = False
            else:
                continue

        heading_match = _HEADING_RE.match(stripped)
        if heading_match and len(heading_match.group(1)) == 1 and not saw_top_h1:
            saw_top_h1 = True
            if strip_top_title:
                continue

        out.append(line)

    return "\n".join(out).strip() + "\n", saw_top_h1


def _postprocess_pandoc_typst(
    typst_body: str,
    *,
    valid_bib_keys: set[str] | None,
) -> str:
    """Normalize image paths to `../assets/...` and guard unknown citations in Pandoc Typst output."""
    processed = _TYPST_IMAGE_PATH_RE.sub(r"\1../assets/", typst_body)

    if valid_bib_keys is not None:
        def _guard_cite(match: re.Match[str]) -> str:
            key = match.group(1)
            supp = (match.group(2) or "").strip()
            if key in valid_bib_keys:
                return match.group(0)
            fallback = f"[{key}, {supp}]" if supp else f"[{key}]"
            return escape_typst_text(fallback)

        processed = _TYPST_CITE_CALL_RE.sub(_guard_cite, processed)

    return processed.strip() + "\n"


def _markdown_to_typst_via_pandoc(
    markdown_text: str,
    *,
    valid_bib_keys: set[str] | None,
    strip_top_title: bool,
    strip_references_section: bool,
    language: str,
    settings: Settings | None,
    timeout_seconds: int = DEFAULT_COMPILE_TIMEOUT_SECONDS,
) -> str | None:
    """Convert Markdown -> Typst via Pandoc with `tex_math_dollars+fenced_divs+header_attributes` + Lua filter."""
    pandoc_bin = shutil.which("pandoc")
    if not pandoc_bin:
        return None

    cfg = settings or get_settings()
    lua_filter = cfg.theorems_lua_filter_path
    cleaned_md, saw_top_h1 = _preprocess_markdown_for_pandoc_typst(
        markdown_text,
        strip_top_title=strip_top_title,
        strip_references_section=strip_references_section,
    )
    if not cleaned_md.strip():
        return "\n"

    with tempfile.TemporaryDirectory(prefix="scholaragent_pandoc_typst_") as tmp_dir:
        src_path = Path(tmp_dir) / "source.md"
        src_path.write_text(cleaned_md, encoding="utf-8")
        cmd = [
            pandoc_bin,
            str(src_path),
            f"--from={PANDOC_TYPST_FROM_FORMAT}",
            "--to=typst",
            "--wrap=none",
            "-M",
            f"lang={language}",
        ]
        if saw_top_h1:
            cmd.append("--shift-heading-level-by=-1")
        if lua_filter.is_file():
            cmd.append(f"--lua-filter={lua_filter}")

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            logger.warning("Pandoc Markdown->Typst conversion timed out; using Python fallback.")
            return None

    if proc.returncode != 0:
        logger.warning(
            "Pandoc Markdown->Typst failed (rc=%d): %s",
            proc.returncode,
            (proc.stderr or "")[:300],
        )
        return None

    return _postprocess_pandoc_typst(proc.stdout, valid_bib_keys=valid_bib_keys)


def markdown_to_typst(
    markdown_text: str,
    *,
    valid_bib_keys: set[str] | None = None,
    strip_top_title: bool = True,
    strip_references_section: bool = True,
    language: str = "vi",
    settings: Settings | None = None,
    force_fallback: bool = False,
) -> str:
    """Convert structured academic Markdown into clean, UTF-8 safe Typst body markup.

    Prioritizes Pandoc (`markdown+tex_math_dollars+fenced_divs+header_attributes` + Lua filter)
    when installed for clean LaTeX math, theorem blocks, and `{#sec-...}` labels, with a
    pure-Python fallback when Pandoc is unavailable.
    """
    if not force_fallback:
        pandoc_out = _markdown_to_typst_via_pandoc(
            markdown_text,
            valid_bib_keys=valid_bib_keys,
            strip_top_title=strip_top_title,
            strip_references_section=strip_references_section,
            language=language,
            settings=settings,
        )
        if pandoc_out is not None:
            return pandoc_out

    return _markdown_to_typst_fallback(
        markdown_text,
        valid_bib_keys=valid_bib_keys,
        strip_top_title=strip_top_title,
        strip_references_section=strip_references_section,
        language=language,
    )


def _markdown_to_typst_fallback(
    markdown_text: str,
    *,
    valid_bib_keys: set[str] | None = None,
    strip_top_title: bool = True,
    strip_references_section: bool = True,
    language: str = "vi",
) -> str:
    """Pure-Python fallback Markdown -> Typst converter (used when Pandoc is unavailable)."""
    lines = markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[str] = []
    n = len(lines)
    i = 0
    saw_top_h1 = False
    skipping_references = False

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Skip trailing Markdown References section when Typst `#bibliography(...)` handles it.
        if strip_references_section and _REF_HEADING_RE.match(stripped):
            skipping_references = True
            i += 1
            continue

        if skipping_references:
            heading_check = _HEADING_RE.match(stripped)
            if heading_check and len(heading_check.group(1)) <= 2:
                skipping_references = False
            else:
                i += 1
                continue

        # Fenced code block (forbid inline Mermaid blocks per SPEC Section 3)
        fence_match = _FENCE_LINE_RE.match(line)
        if fence_match:
            marker = fence_match.group(2)
            fence_char = marker[0]
            fence_len = len(marker)
            lang = (
                fence_match.group(3).strip().split()[0].lower()
                if fence_match.group(3).strip()
                else ""
            )
            code_lines: list[str] = []
            i += 1
            while i < n:
                close_match = _FENCE_LINE_RE.match(lines[i])
                if (
                    close_match
                    and close_match.group(2)[0] == fence_char
                    and len(close_match.group(2)) >= fence_len
                    and not close_match.group(3).strip()
                ):
                    i += 1
                    break
                code_lines.append(lines[i])
                i += 1

            if lang == "mermaid":
                blocks.append("// [Omitted forbidden inline Mermaid block]")
            else:
                raw_body = "\n".join(code_lines)
                fence_ticks = "`" * max(3, raw_body.count("```") + 3)
                blocks.append(f"{fence_ticks}{lang}\n{raw_body}\n{fence_ticks}")
            continue

        # Headings
        heading_match = _HEADING_RE.match(stripped)
        if heading_match:
            hashes = heading_match.group(1)
            heading_text = heading_match.group(2).strip()
            level = len(hashes)
            if strip_top_title and level == 1 and not saw_top_h1:
                saw_top_h1 = True
                i += 1
                continue
            typst_level = max(
                1, min(6, level - 1 if saw_top_h1 and level > 1 else level)
            )
            heading_label = ""
            attr_match = _HEADING_ATTR_RE.match(heading_text)
            if attr_match:
                heading_text = attr_match.group(1).strip()
                id_match = _ATTR_ID_RE.search(attr_match.group(2))
                if id_match:
                    heading_label = f" <{id_match.group(1)}>"
            rendered_heading = convert_inline_markdown_to_typst(
                heading_text, valid_bib_keys=valid_bib_keys
            )
            blocks.append(f"{'=' * typst_level} {rendered_heading}{heading_label}")
            i += 1
            continue

        # Horizontal rule
        if _HR_RE.match(stripped):
            blocks.append('#line(length: 100%, stroke: 0.6pt + rgb("#cbd5e1"))')
            i += 1
            continue

        # Standalone figure / image
        img_match = _STANDALONE_IMAGE_RE.match(line)
        if img_match:
            alt_text = (img_match.group(1) or "").strip()
            raw_path = (img_match.group(2) or img_match.group(3) or "").strip()
            typst_img_path = _normalize_typst_image_path(raw_path)
            escaped_path = escape_typst_string(typst_img_path)
            if alt_text:
                caption_markup = convert_inline_markdown_to_typst(
                    alt_text, valid_bib_keys=valid_bib_keys
                )
                blocks.append(
                    "#figure(\n"
                    f'  image("{escaped_path}", width: 80%),\n'
                    f"  caption: [{caption_markup}],\n"
                    ")"
                )
            else:
                blocks.append(f'#figure(\n  image("{escaped_path}", width: 80%),\n)')
            i += 1
            continue

        # Markdown pipe table
        if "|" in line and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1]):
            header_line = line
            sep_line = lines[i + 1]
            i += 2
            body_rows: list[str] = []
            while i < n and lines[i].strip() and "|" in lines[i]:
                body_rows.append(lines[i])
                i += 1
            blocks.append(
                _render_typst_table(
                    header_line,
                    sep_line,
                    body_rows,
                    valid_bib_keys=valid_bib_keys,
                )
            )
            continue

        # Blockquote
        quote_match = _BLOCKQUOTE_RE.match(line)
        if quote_match:
            quote_lines: list[str] = []
            while i < n:
                qm = _BLOCKQUOTE_RE.match(lines[i])
                if not qm:
                    break
                quote_lines.append(qm.group(1).strip())
                i += 1
            quote_text = " ".join(part for part in quote_lines if part)
            rendered_quote = convert_inline_markdown_to_typst(
                quote_text, valid_bib_keys=valid_bib_keys
            )
            blocks.append(f"#quote(block: true)[{rendered_quote}]")
            continue

        # Lists (unordered or ordered)
        list_match = _LIST_ITEM_RE.match(line)
        if list_match:
            list_lines: list[str] = []
            while i < n:
                cur = lines[i]
                if not cur.strip():
                    break
                lm = _LIST_ITEM_RE.match(cur)
                if lm:
                    indent = lm.group(1).replace("\t", "  ")
                    bullet = lm.group(2)
                    item_text = lm.group(4).strip()
                    prefix = "-" if bullet is not None else "+"
                    rendered_item = convert_inline_markdown_to_typst(
                        item_text, valid_bib_keys=valid_bib_keys
                    )
                    list_lines.append(f"{indent}{prefix} {rendered_item}")
                    i += 1
                elif cur.startswith("  ") or cur.startswith("\t"):
                    cont_text = convert_inline_markdown_to_typst(
                        cur.strip(), valid_bib_keys=valid_bib_keys
                    )
                    list_lines.append(f"  {cont_text}")
                    i += 1
                else:
                    break
            blocks.append("\n".join(list_lines))
            continue

        # Standard paragraph
        para_lines: list[str] = []
        while i < n:
            cur = lines[i]
            cur_stripped = cur.strip()
            if (
                not cur_stripped
                or _FENCE_LINE_RE.match(cur)
                or _HEADING_RE.match(cur_stripped)
                or _HR_RE.match(cur_stripped)
                or _STANDALONE_IMAGE_RE.match(cur)
                or _BLOCKQUOTE_RE.match(cur)
                or _LIST_ITEM_RE.match(cur)
                or ("|" in cur and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1]))
            ):
                break
            para_lines.append(cur_stripped)
            i += 1

        paragraph_text = " ".join(para_lines)
        blocks.append(
            convert_inline_markdown_to_typst(
                paragraph_text, valid_bib_keys=valid_bib_keys
            )
        )

    return "\n\n".join(block for block in blocks if block.strip()).strip() + "\n"


def render_typst_document(
    *,
    project: Project,
    outline: Outline,
    profile: ProfessorProfile,
    workspace: WorkspacePaths,
    markdown_text: str | None = None,
    template_path: Path | None = None,
    valid_bib_keys: set[str] | None = None,
    settings: Settings | None = None,
) -> Path:
    """Render `output/final_essay.typ` from `templates/essay_template.typ` and assembled Markdown."""
    cfg = settings or get_settings()
    tpl_path = template_path or (cfg.templates_dir / "essay_template.typ")
    if not tpl_path.is_file():
        raise FileNotFoundError(f"Typst template not found at '{tpl_path}'.")

    workspace.output.mkdir(parents=True, exist_ok=True)
    if not workspace.references_bib.exists():
        workspace.references_bib.write_text("", encoding="utf-8")

    source_md = apply_hierarchical_heading_numbering(
        markdown_text
        if markdown_text is not None
        else workspace.final_essay_md.read_text(encoding="utf-8")
    )
    bib_keys = (
        set(valid_bib_keys)
        if valid_bib_keys is not None
        else load_valid_bibtex_keys(workspace.references_bib)
    )

    is_vi = project.language == "vi"
    abs_title, abs_body, abs_keywords, body_source_md = extract_abstract_block(source_md)
    abstract_typst_block = _render_typst_abstract_block(
        abstract_title=abs_title,
        abstract_body=abs_body,
        keywords_text=abs_keywords,
        is_vi=is_vi,
        valid_bib_keys=bib_keys,
    )

    body_typst = markdown_to_typst(
        body_source_md,
        valid_bib_keys=bib_keys,
        strip_top_title=True,
        strip_references_section=True,
        language=project.language,
        settings=cfg,
    )

    title_text = normalize_vietnamese_heading_case((outline.title or project.title).strip())

    bib_style = CITATION_STYLE_MAP.get(profile.citation_style, "apa")
    bib_title = "Tài liệu tham khảo" if is_vi else "References"
    figure_supplement = "Hình" if is_vi else "Figure"
    author_name = APP_NAME

    template_text = tpl_path.read_text(encoding="utf-8")
    replacements = {
        "{{TITLE}}": escape_typst_string(title_text),
        "{{AUTHOR}}": escape_typst_string(author_name),
        "{{HEADER_TITLE}}": escape_typst_text(title_text),
        "{{DISPLAY_TITLE}}": escape_typst_text(title_text),
        "{{ABSTRACT_BLOCK}}": abstract_typst_block,
        "{{SUBTITLE_BLOCK}}": "",
        "{{META_LINE}}": "",
        "{{LANG}}": "vi" if is_vi else "en",
        "{{FIGURE_SUPPLEMENT}}": escape_typst_text(figure_supplement),
        "{{BODY}}": body_typst.rstrip(),
        "{{BIBLIOGRAPHY_TITLE}}": escape_typst_string(bib_title),
        "{{BIBLIOGRAPHY_STYLE}}": escape_typst_string(bib_style),
    }

    rendered = template_text
    for placeholder, value in replacements.items():
        rendered = rendered.replace(placeholder, value)

    workspace.final_essay_typ.write_text(rendered, encoding="utf-8")
    return workspace.final_essay_typ


# ---------------------------------------------------------------------------
# 3. Typst Subprocess Compile, LLM Fixer (`MODEL_FAST`), and Self-Healing Loop
# ---------------------------------------------------------------------------


def find_typst_binary(typst_bin: str = "typst") -> str | None:
    """Locate the `typst` CLI executable on PATH or at an explicit path."""
    if not typst_bin or not typst_bin.strip():
        return None
    candidate = typst_bin.strip()
    if os.sep in candidate or (os.altsep and os.altsep in candidate):
        path = Path(candidate)
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
        return None
    return shutil.which(candidate)


def _strip_typst_code_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    match = _TYPST_FENCE_RE.match(cleaned)
    if match:
        return match.group(1).strip() + "\n"
    return cleaned + ("\n" if not cleaned.endswith("\n") else "")


PREVIEW_PAGE_FILENAME_RE = re.compile(r"^page-(\d+)\.svg$")
_TYPST_VERSION_RE = re.compile(r"typst\s+(\d+)\.(\d+)", flags=re.IGNORECASE)
_TYPST_ZERO_PAD_SUPPORT_CACHE: dict[str, bool] = {}


def _typst_supports_zero_pad_template(resolved_bin: str) -> bool:
    """Return True if the Typst CLI binary supports `{0p}` multi-page SVG templates (Typst >= 0.12)."""
    cached = _TYPST_ZERO_PAD_SUPPORT_CACHE.get(resolved_bin)
    if cached is not None:
        return cached
    try:
        proc = subprocess.run(
            [resolved_bin, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
        m = _TYPST_VERSION_RE.search(proc.stdout or proc.stderr or "")
        if m:
            major, minor = int(m.group(1)), int(m.group(2))
            supported = (major, minor) >= (0, 12)
            _TYPST_ZERO_PAD_SUPPORT_CACHE[resolved_bin] = supported
            return supported
    except Exception:
        pass
    _TYPST_ZERO_PAD_SUPPORT_CACHE[resolved_bin] = True
    return True


def clear_preview_svgs(preview_dir: Path) -> None:
    """Create `preview_dir` and delete all stale `page-*.svg` files before recompiling."""
    preview_dir.mkdir(parents=True, exist_ok=True)
    for stale in preview_dir.glob("page-*.svg"):
        try:
            stale.unlink()
        except OSError:
            pass
    for tmp_stale in preview_dir.glob(".tmp-page-*.svg"):
        try:
            tmp_stale.unlink()
        except OSError:
            pass


def list_preview_svg_files(preview_dir: Path) -> list[Path]:
    """Return valid `page-NN.svg` files in `preview_dir` sorted by numeric page order."""
    if not preview_dir.is_dir():
        return []
    matched: list[tuple[int, Path]] = []
    for candidate in preview_dir.iterdir():
        if not candidate.is_file():
            continue
        m = PREVIEW_PAGE_FILENAME_RE.match(candidate.name)
        if m:
            matched.append((int(m.group(1)), candidate))
    matched.sort(key=lambda item: item[0])
    return [path for _, path in matched]


def _normalize_preview_svg_filenames(preview_dir: Path) -> list[Path]:
    """Normalize generated SVG page files into consistent zero-padded `page-01.svg`, `page-02.svg`, ... names."""
    if not preview_dir.is_dir():
        return []

    raw_items: list[tuple[int, Path]] = []
    literal_zero_pad = preview_dir / "page-{0p}.svg"
    if literal_zero_pad.is_file():
        raw_items.append((1, literal_zero_pad))
    literal_n = preview_dir / "page-{n}.svg"
    if literal_n.is_file():
        raw_items.append((1, literal_n))

    for candidate in preview_dir.iterdir():
        if not candidate.is_file():
            continue
        m = PREVIEW_PAGE_FILENAME_RE.match(candidate.name)
        if m:
            raw_items.append((int(m.group(1)), candidate))

    if not raw_items:
        return []

    raw_items.sort(key=lambda item: item[0])
    pad_width = max(2, len(str(len(raw_items))))
    desired: list[tuple[Path, Path]] = []
    needs_rename = False
    for idx, (_, src_path) in enumerate(raw_items, start=1):
        dst_path = preview_dir / f"page-{idx:0{pad_width}d}.svg"
        desired.append((src_path, dst_path))
        if src_path.name != dst_path.name:
            needs_rename = True

    if not needs_rename:
        return [dst for _, dst in desired]

    staged: list[tuple[Path, Path]] = []
    for idx, (src_path, dst_path) in enumerate(desired, start=1):
        tmp_path = preview_dir / f".tmp-page-{idx:04d}.svg"
        src_path.rename(tmp_path)
        staged.append((tmp_path, dst_path))

    final_paths: list[Path] = []
    for tmp_path, dst_path in staged:
        tmp_path.rename(dst_path)
        final_paths.append(dst_path)
    return final_paths


def run_typst_compile(
    typst_path: Path,
    pdf_path: Path,
    *,
    root_dir: Path,
    typst_bin: str = "typst",
    timeout_seconds: int = DEFAULT_COMPILE_TIMEOUT_SECONDS,
) -> subprocess.CompletedProcess[str]:
    """Invoke `typst compile --root <root_dir> <typst_path> <pdf_path>` via `subprocess.run`."""
    resolved_bin = find_typst_binary(typst_bin)
    if resolved_bin is None:
        raise FileNotFoundError(f"Typst CLI binary '{typst_bin}' not found.")

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        resolved_bin,
        "compile",
        "--root",
        str(root_dir.resolve()),
        str(typst_path.resolve()),
        str(pdf_path.resolve()),
    ]
    return subprocess.run(
        cmd,
        cwd=str(root_dir.resolve()),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_seconds,
        check=False,
    )


def run_typst_compile_svg(
    typst_path: Path,
    preview_dir: Path,
    *,
    root_dir: Path,
    typst_bin: str = "typst",
    timeout_seconds: int = DEFAULT_COMPILE_TIMEOUT_SECONDS,
) -> tuple[subprocess.CompletedProcess[str], list[Path]]:
    """Clear old `page-*.svg` files and compile multi-page SVG preview pages via Typst CLI."""
    resolved_bin = find_typst_binary(typst_bin)
    if resolved_bin is None:
        raise FileNotFoundError(f"Typst CLI binary '{typst_bin}' not found.")

    clear_preview_svgs(preview_dir)

    primary_pattern = (
        "page-{0p}.svg"
        if _typst_supports_zero_pad_template(resolved_bin)
        else "page-{n}.svg"
    )
    cmd = [
        resolved_bin,
        "compile",
        "--root",
        str(root_dir.resolve()),
        str(typst_path.resolve()),
        str((preview_dir / primary_pattern).resolve()),
        "--format",
        "svg",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(root_dir.resolve()),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_seconds,
        check=False,
    )

    if (
        proc.returncode != 0
        and primary_pattern == "page-{0p}.svg"
        and "{n}" in (proc.stderr or "")
    ):
        _TYPST_ZERO_PAD_SUPPORT_CACHE[resolved_bin] = False
        clear_preview_svgs(preview_dir)
        fallback_cmd = [
            resolved_bin,
            "compile",
            "--root",
            str(root_dir.resolve()),
            str(typst_path.resolve()),
            str((preview_dir / "page-{n}.svg").resolve()),
            "--format",
            "svg",
        ]
        proc = subprocess.run(
            fallback_cmd,
            cwd=str(root_dir.resolve()),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )

    if proc.returncode != 0:
        return proc, []

    page_files = _normalize_preview_svg_filenames(preview_dir)
    return proc, page_files


def write_preview_manifest(
    preview_dir: Path,
    *,
    page_files: Sequence[Path],
    project_id: str = "",
    version: str | None = None,
    compile_ms: int = 0,
    has_pdf: bool = True,
) -> dict[str, Any]:
    """Persist `output/preview/manifest.json` and return normalized preview manifest metadata."""
    preview_dir.mkdir(parents=True, exist_ok=True)
    ver = str(version or int(time.time() * 1000))
    page_names = [p.name for p in page_files]
    if project_id:
        pages = [
            f"/api/projects/{project_id}/preview/pages/{name}?v={ver}"
            for name in page_names
        ]
        pdf_url = f"/api/projects/{project_id}/export/pdf?v={ver}" if has_pdf else ""
    else:
        pages = [f"preview/{name}?v={ver}" for name in page_names]
        pdf_url = ""

    manifest_disk = {
        "page_count": len(page_names),
        "version": ver,
        "page_files": page_names,
        "pages": pages,
        "pdf_url": pdf_url,
        "compile_ms": max(0, int(compile_ms)),
    }
    try:
        (preview_dir / "manifest.json").write_text(
            json.dumps(manifest_disk, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError as exc:
        logger.warning("Unable to write preview manifest.json: %s", exc)

    return {
        "page_count": len(page_names),
        "version": ver,
        "pages": pages,
        "pdf_url": pdf_url,
        "compile_ms": max(0, int(compile_ms)),
    }


def compile_typst_pdf_and_svg_sync(
    typst_path: Path,
    pdf_path: Path,
    preview_dir: Path,
    *,
    root_dir: Path,
    project_id: str = "",
    typst_bin: str = "typst",
    timeout_seconds: int = DEFAULT_COMPILE_TIMEOUT_SECONDS,
) -> tuple[subprocess.CompletedProcess[str], subprocess.CompletedProcess[str], dict[str, Any]]:
    """Compile PDF and multi-page SVG preview concurrently using two worker threads."""
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        pdf_future = pool.submit(
            run_typst_compile,
            typst_path,
            pdf_path,
            root_dir=root_dir,
            typst_bin=typst_bin,
            timeout_seconds=timeout_seconds,
        )
        svg_future = pool.submit(
            run_typst_compile_svg,
            typst_path,
            preview_dir,
            root_dir=root_dir,
            typst_bin=typst_bin,
            timeout_seconds=timeout_seconds,
        )
        pdf_proc = pdf_future.result()
        svg_proc, page_files = svg_future.result()

    compile_ms = int(round((time.perf_counter() - t0) * 1000))
    has_pdf = bool(pdf_proc.returncode == 0 and pdf_path.is_file() and pdf_path.stat().st_size > 0)
    manifest = write_preview_manifest(
        preview_dir,
        page_files=page_files if svg_proc.returncode == 0 else [],
        project_id=project_id,
        compile_ms=compile_ms,
        has_pdf=has_pdf,
    )
    return pdf_proc, svg_proc, manifest


def build_or_ensure_preview_manifest(
    workspace: WorkspacePaths,
    *,
    project_id: str,
    typst_bin: str = "typst",
    force_recompile: bool = False,
) -> dict[str, Any]:
    """Return the Typst SVG preview manifest, lazily compiling SVGs if `.typ` exists but SVGs are missing or stale."""
    preview_dir = workspace.preview_dir
    has_pdf = workspace.final_essay_pdf.is_file()
    existing_pages = list_preview_svg_files(preview_dir)

    manifest_data: dict[str, Any] = {}
    manifest_file = workspace.preview_manifest_json
    if manifest_file.is_file():
        try:
            loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                manifest_data = loaded
        except Exception:
            manifest_data = {}

    typ_exists = workspace.final_essay_typ.is_file()
    svg_stale = False
    if typ_exists and existing_pages:
        try:
            typ_mtime = workspace.final_essay_typ.stat().st_mtime
            latest_svg_mtime = max(p.stat().st_mtime for p in existing_pages)
            svg_stale = typ_mtime > latest_svg_mtime + 0.05
        except OSError:
            svg_stale = False

    if typ_exists and (force_recompile or not existing_pages or svg_stale):
        resolved_bin = find_typst_binary(typst_bin)
        if resolved_bin is not None:
            t0 = time.perf_counter()
            try:
                svg_proc, page_files = run_typst_compile_svg(
                    workspace.final_essay_typ,
                    preview_dir,
                    root_dir=workspace.root,
                    typst_bin=resolved_bin,
                )
                compile_ms = int(round((time.perf_counter() - t0) * 1000))
                if svg_proc.returncode == 0 and page_files:
                    return write_preview_manifest(
                        preview_dir,
                        page_files=page_files,
                        project_id=project_id,
                        compile_ms=compile_ms,
                        has_pdf=has_pdf,
                    )
            except Exception as exc:
                logger.warning("On-demand Typst SVG preview render failed: %s", exc)
            existing_pages = list_preview_svg_files(preview_dir)

    if existing_pages:
        ver = str(manifest_data.get("version") or "").strip()
        if not ver:
            try:
                ver = str(int(max(p.stat().st_mtime for p in existing_pages) * 1000))
            except OSError:
                ver = str(int(time.time() * 1000))
        compile_ms = int(manifest_data.get("compile_ms") or 0)
        return {
            "page_count": len(existing_pages),
            "version": ver,
            "pages": [
                f"/api/projects/{project_id}/preview/pages/{p.name}?v={ver}"
                for p in existing_pages
            ],
            "pdf_url": f"/api/projects/{project_id}/export/pdf?v={ver}" if has_pdf else "",
            "compile_ms": max(0, compile_ms),
        }

    ver = str(int(time.time() * 1000))
    return {
        "page_count": 0,
        "version": ver,
        "pages": [],
        "pdf_url": f"/api/projects/{project_id}/export/pdf?v={ver}" if has_pdf else "",
        "compile_ms": 0,
    }


async def fix_typst_with_llm(
    llm: LLMClientProtocol,
    typst_source: str,
    stderr_tail: str,
    *,
    attempt: int,
    language: str = "vi",
) -> TypstFixPayload:
    """Use `MODEL_FAST` to repair Typst compilation errors based on the tail of `stderr`."""
    system_instruction = (
        "You are an expert Typst compiler troubleshooter. Fix ONLY syntax, escaping, "
        "delimiter, citation, or markup errors reported in `stderr` so `typst compile` "
        "succeeds with exit code 0. Preserve all academic prose (including Vietnamese "
        "UTF-8 diacritics), headings, `#figure(image(...))` paths, and "
        '`#bibliography("../references.bib", ...)` intact. Do not wrap the output in '
        "Markdown code fences."
    )
    prompt = (
        f"Typst self-healing repair attempt #{attempt} (document language: {language}).\n\n"
        f"### Compiler stderr (last {STDERR_TAIL_CHARS} chars)\n"
        f"```\n{stderr_tail}\n```\n\n"
        "### Current `final_essay.typ` source\n"
        f"```typst\n{typst_source}\n```\n\n"
        "Return JSON matching `TypstFixPayload(fixed_typst_source=..., fix_summary=...)` "
        "containing the complete repaired `.typ` file."
    )
    payload = await llm.generate_structured(
        contents=prompt,
        response_schema=TypstFixPayload,
        tier="fast",
        system_instruction=system_instruction,
        temperature=0.0,
    )
    return TypstFixPayload(
        fixed_typst_source=_strip_typst_code_fences(payload.fixed_typst_source),
        fix_summary=payload.fix_summary.strip(),
    )


async def compile_typst_with_self_healing(
    *,
    typst_path: Path,
    pdf_path: Path,
    root_dir: Path,
    llm: LLMClientProtocol | None = None,
    typst_fixer: TypstFixerFn | None = None,
    max_retries: int = MAX_COMPILE_RETRIES,
    typst_bin: str = "typst",
    timeout_seconds: int = DEFAULT_COMPILE_TIMEOUT_SECONDS,
    language: str = "vi",
    final_essay_md_path: Path | None = None,
    preview_dir: Path | None = None,
    project_id: str = "",
) -> CompilationResult:
    """Compile a `.typ` file to PDF + multi-page SVG preview with up to `max_retries` stderr-driven self-healing repairs."""
    md_path_str = str(final_essay_md_path) if final_essay_md_path is not None else ""
    typ_path_str = str(typst_path)
    effective_preview_dir = preview_dir or (pdf_path.parent / "preview")
    retries_limit = max(0, max_retries)

    if not typst_path.is_file():
        return CompilationResult(
            final_essay_md_path=md_path_str,
            final_essay_typ_path=typ_path_str,
            final_essay_pdf_path="",
            pdf_compiled=False,
            typst_available=find_typst_binary(typst_bin) is not None,
            warnings=[f"Typst source file not found at '{typst_path}'."],
            error_message=f"Typst source file not found at '{typst_path}'.",
        )

    # Graceful fallback when `typst` binary is absent on the host machine.
    resolved_bin = find_typst_binary(typst_bin)
    if resolved_bin is None:
        logger.warning(
            "Typst CLI binary '%s' not found; using Markdown/Typst fallback.", typst_bin
        )
        return CompilationResult(
            final_essay_md_path=md_path_str,
            final_essay_typ_path=typ_path_str,
            final_essay_pdf_path="",
            pdf_compiled=False,
            typst_available=False,
            attempts=0,
            retries_used=0,
            warnings=[TYPST_INSTALL_INSTRUCTIONS],
        )

    attempt_logs: list[CompileAttemptRecord] = []
    warnings: list[str] = []
    last_stderr = ""

    for retry_idx in range(retries_limit + 1):
        t0 = time.perf_counter()
        svg_pages: list[Path] = []
        svg_returncode = -1
        try:
            pdf_res, svg_res = await asyncio.gather(
                asyncio.to_thread(
                    run_typst_compile,
                    typst_path,
                    pdf_path,
                    root_dir=root_dir,
                    typst_bin=resolved_bin,
                    timeout_seconds=timeout_seconds,
                ),
                asyncio.to_thread(
                    run_typst_compile_svg,
                    typst_path,
                    effective_preview_dir,
                    root_dir=root_dir,
                    typst_bin=resolved_bin,
                    timeout_seconds=timeout_seconds,
                ),
            )
            returncode = pdf_res.returncode
            raw_err = pdf_res.stderr or pdf_res.stdout or ""
            svg_proc, svg_pages = svg_res
            svg_returncode = svg_proc.returncode
        except subprocess.TimeoutExpired as exc:
            returncode = -1
            raw_err = (
                f"Typst compilation timed out after {timeout_seconds}s: "
                f"{exc.stderr or ''}"
            )
        compile_ms = int(round((time.perf_counter() - t0) * 1000))

        if returncode == 0 and pdf_path.is_file() and pdf_path.stat().st_size > 0:
            attempt_logs.append(
                CompileAttemptRecord(
                    attempt=retry_idx,
                    returncode=0,
                    stderr_tail="",
                )
            )
            manifest = write_preview_manifest(
                effective_preview_dir,
                page_files=svg_pages if svg_returncode == 0 else [],
                project_id=project_id,
                compile_ms=compile_ms,
                has_pdf=True,
            )
            return CompilationResult(
                final_essay_md_path=md_path_str,
                final_essay_typ_path=typ_path_str,
                final_essay_pdf_path=str(pdf_path),
                pdf_compiled=True,
                typst_available=True,
                attempts=retry_idx + 1,
                retries_used=retry_idx,
                attempt_logs=attempt_logs,
                warnings=warnings,
                preview_page_count=manifest["page_count"],
                preview_version=manifest["version"],
                compile_ms=compile_ms,
                preview_manifest=manifest,
            )

        stderr_tail = (raw_err or "Typst compilation failed with no stderr output.")[
            -STDERR_TAIL_CHARS:
        ].strip()
        last_stderr = stderr_tail

        if retry_idx >= retries_limit:
            attempt_logs.append(
                CompileAttemptRecord(
                    attempt=retry_idx,
                    returncode=returncode,
                    stderr_tail=stderr_tail,
                )
            )
            warn_msg = (
                f"Typst PDF compilation failed after {retries_limit} self-healing "
                f"retry(ies). Kept `output/final_essay.md` and `output/final_essay.typ`. "
                f"Last stderr: {stderr_tail[:300]}"
            )
            warnings.append(warn_msg)
            return CompilationResult(
                final_essay_md_path=md_path_str,
                final_essay_typ_path=typ_path_str,
                final_essay_pdf_path="",
                pdf_compiled=False,
                typst_available=True,
                attempts=retry_idx + 1,
                retries_used=retry_idx,
                attempt_logs=attempt_logs,
                warnings=warnings,
                error_message=stderr_tail,
            )

        if typst_fixer is None and llm is None:
            attempt_logs.append(
                CompileAttemptRecord(
                    attempt=retry_idx,
                    returncode=returncode,
                    stderr_tail=stderr_tail,
                )
            )
            warnings.append(
                "Typst compilation failed and no Fixer LLM client was configured for self-healing."
            )
            return CompilationResult(
                final_essay_md_path=md_path_str,
                final_essay_typ_path=typ_path_str,
                final_essay_pdf_path="",
                pdf_compiled=False,
                typst_available=True,
                attempts=retry_idx + 1,
                retries_used=retry_idx,
                attempt_logs=attempt_logs,
                warnings=warnings,
                error_message=stderr_tail,
            )

        current_source = typst_path.read_text(encoding="utf-8")
        next_retry_num = retry_idx + 1
        try:
            if typst_fixer is not None:
                fixer_out = await typst_fixer(
                    current_source, stderr_tail, next_retry_num
                )
                if isinstance(fixer_out, TypstFixPayload):
                    patched_source = _strip_typst_code_fences(
                        fixer_out.fixed_typst_source
                    )
                    fix_summary = fixer_out.fix_summary.strip()
                else:
                    patched_source = _strip_typst_code_fences(str(fixer_out))
                    fix_summary = f"Applied custom Typst fix #{next_retry_num}."
            else:
                assert llm is not None
                fix_payload = await fix_typst_with_llm(
                    llm,
                    current_source,
                    stderr_tail,
                    attempt=next_retry_num,
                    language=language,
                )
                patched_source = fix_payload.fixed_typst_source
                fix_summary = (
                    fix_payload.fix_summary
                    or f"MODEL_FAST patched Typst syntax (retry {next_retry_num})."
                )
        except Exception as exc:
            attempt_logs.append(
                CompileAttemptRecord(
                    attempt=retry_idx,
                    returncode=returncode,
                    stderr_tail=stderr_tail,
                )
            )
            warn_msg = (
                f"Typst self-healing Fixer failed on retry {next_retry_num}: {exc}"
            )
            warnings.append(warn_msg)
            return CompilationResult(
                final_essay_md_path=md_path_str,
                final_essay_typ_path=typ_path_str,
                final_essay_pdf_path="",
                pdf_compiled=False,
                typst_available=True,
                attempts=retry_idx + 1,
                retries_used=retry_idx,
                attempt_logs=attempt_logs,
                warnings=warnings,
                error_message=last_stderr,
            )

        if not patched_source.strip():
            attempt_logs.append(
                CompileAttemptRecord(
                    attempt=retry_idx,
                    returncode=returncode,
                    stderr_tail=stderr_tail,
                )
            )
            warnings.append(
                f"Typst Fixer returned empty source on retry {next_retry_num}; aborting compile."
            )
            return CompilationResult(
                final_essay_md_path=md_path_str,
                final_essay_typ_path=typ_path_str,
                final_essay_pdf_path="",
                pdf_compiled=False,
                typst_available=True,
                attempts=retry_idx + 1,
                retries_used=retry_idx,
                attempt_logs=attempt_logs,
                warnings=warnings,
                error_message=last_stderr,
            )

        attempt_logs.append(
            CompileAttemptRecord(
                attempt=retry_idx,
                returncode=returncode,
                stderr_tail=stderr_tail,
                fix_summary=fix_summary,
            )
        )
        typst_path.write_text(patched_source, encoding="utf-8")

    return CompilationResult(
        final_essay_md_path=md_path_str,
        final_essay_typ_path=typ_path_str,
        final_essay_pdf_path="",
        pdf_compiled=False,
        typst_available=True,
        attempts=len(attempt_logs),
        retries_used=max(0, len(attempt_logs) - 1),
        attempt_logs=attempt_logs,
        warnings=warnings,
        error_message=last_stderr,
    )


# ---------------------------------------------------------------------------
# 4. High-Level Stage 6 Essay Compiler Facade
# ---------------------------------------------------------------------------


class EssayCompiler:
    """Stage 6 compiler orchestrating Markdown assembly, Typst rendering, and self-healing PDF build."""

    def __init__(
        self,
        *,
        llm: LLMClientProtocol | None = None,
        settings: Settings | None = None,
        template_path: Path | None = None,
        typst_bin: str = "typst",
        max_retries: int = MAX_COMPILE_RETRIES,
        timeout_seconds: int = DEFAULT_COMPILE_TIMEOUT_SECONDS,
        typst_fixer: TypstFixerFn | None = None,
    ) -> None:
        self.llm = llm
        self.settings = settings or get_settings()
        self.template_path = template_path
        self.typst_bin = typst_bin
        self.max_retries = max(0, max_retries)
        self.timeout_seconds = max(1, timeout_seconds)
        self.typst_fixer = typst_fixer

    async def compile_essay(
        self,
        *,
        project: Project,
        outline: Outline,
        profile: ProfessorProfile,
        workspace: WorkspacePaths,
        drafts: Sequence[DraftSection],
        research_notes: Sequence[ResearchNote] | None = None,
    ) -> CompilationResult:
        """Assemble `final_essay.md`, render `final_essay.typ`, and self-heal compile `final_essay.pdf`."""
        notes = (
            list(research_notes)
            if research_notes is not None
            else load_research_notes(workspace.research_notes_json)
        )
        final_md_path = assemble_markdown_essay(
            project=project,
            outline=outline,
            drafts=drafts,
            research_notes=notes,
            workspace=workspace,
            profile=profile,
        )
        final_typ_path = render_typst_document(
            project=project,
            outline=outline,
            profile=profile,
            workspace=workspace,
            template_path=self.template_path,
            settings=self.settings,
        )
        return await compile_typst_with_self_healing(
            typst_path=final_typ_path,
            pdf_path=workspace.final_essay_pdf,
            root_dir=workspace.root,
            llm=self.llm,
            typst_fixer=self.typst_fixer,
            max_retries=self.max_retries,
            typst_bin=self.typst_bin,
            timeout_seconds=self.timeout_seconds,
            language=project.language,
            final_essay_md_path=final_md_path,
            preview_dir=workspace.preview_dir,
            project_id=project.id,
        )


async def compile_project_essay(
    *,
    project: Project,
    outline: Outline,
    profile: ProfessorProfile,
    workspace: WorkspacePaths,
    drafts: Sequence[DraftSection],
    research_notes: Sequence[ResearchNote] | None = None,
    llm: LLMClientProtocol | None = None,
    settings: Settings | None = None,
    template_path: Path | None = None,
    typst_bin: str = "typst",
    max_retries: int = MAX_COMPILE_RETRIES,
    timeout_seconds: int = DEFAULT_COMPILE_TIMEOUT_SECONDS,
    typst_fixer: TypstFixerFn | None = None,
) -> CompilationResult:
    """Convenience functional entry point for Stage 6 compilation."""
    compiler = EssayCompiler(
        llm=llm,
        settings=settings,
        template_path=template_path,
        typst_bin=typst_bin,
        max_retries=max_retries,
        timeout_seconds=timeout_seconds,
        typst_fixer=typst_fixer,
    )
    return await compiler.compile_essay(
        project=project,
        outline=outline,
        profile=profile,
        workspace=workspace,
        drafts=drafts,
        research_notes=research_notes,
    )
