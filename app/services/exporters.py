"""Stage 6 Multi-Format Exporters (Single Source of Truth: `output/final_essay.md`, `references.bib`, `assets/`).

Provides:
- `export_latex`: Academic LaTeX (`.tex`) + Overleaf-ready `.zip` bundle via Pandoc (with pure-Python fallback)
  and optional safe `xelatex` compilation.
- `export_docx`: Academic Word (`.docx`) via Pandoc + citeproc + reference style doc (with `python-docx` fallback).
- `ensure_academic_reference_docx`: Auto-generates `templates/academic_reference.docx` if not present.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from pydantic import BaseModel, Field

from app.config import APP_NAME, Settings, WorkspacePaths, get_settings
from app.schemas.profile import ProfessorProfile
from app.schemas.project import Project
from app.services.compiler import extract_abstract_block
from app.services.research import parse_bibtex_entries
from app.services.validators import (
    apply_hierarchical_heading_numbering,
    is_cross_ref_key,
    load_valid_bibtex_keys,
    normalize_vietnamese_heading_case,
)

logger = logging.getLogger(__name__)

DEFAULT_EXPORT_TIMEOUT_SECONDS = 45

BIBLATEX_STYLE_MAP: dict[str, str] = {
    "APA 7th": "apa",
    "IEEE": "ieee",
    "Chicago": "authoryear",
    "Harvard": "authoryear",
}

CSL_FILENAME_MAP: dict[str, str] = {
    "APA 7th": "apa.csl",
    "IEEE": "ieee.csl",
    "Chicago": "chicago-author-date.csl",
    "Harvard": "harvard-cite-them-right.csl",
}

XELATEX_INSTALL_INSTRUCTIONS = (
    "XeLaTeX (`xelatex`) was not found on PATH. Kept `output/final_essay.tex` and "
    "`output/latex_overleaf_bundle.zip` intact. Upload the `.zip` directly to Overleaf "
    "or install TeX Live (`texlive-xetex`, `biber`) for local PDF compilation."
)

PANDOC_FALLBACK_NOTICE = (
    "Pandoc (`pandoc`) was not found on PATH; used built-in Python fallback converter."
)

_FENCE_LINE_RE = re.compile(r"^([ \t]*)(`{3,}|~{3,})([^\n]*)$")
_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
_LIST_ITEM_RE = re.compile(r"^([ \t]*)(?:([-*+])|(\d+)[.)])[ \t]+(.*)$")
_HR_RE = re.compile(r"^[ \t]*(?:---+|\*\*\*+|___+)[ \t]*$")
_BLOCKQUOTE_RE = re.compile(r"^[ \t]*>[ \t]?(.*)$")
_STANDALONE_IMAGE_RE = re.compile(
    r'^[ \t]*!\[([^\]]*)\]\(\s*(?:<([^>\n]+)>|([^\s)\n]+))(?:\s+(?:"[^"]*"|\'[^\']*\'))?\s*\)(?:\s*\{([^{}\n]*)\})?[ \t]*$'
)
_TABLE_SEP_RE = re.compile(
    r"^[ \t]*\|?[ \t]*:?-{3,}:?[ \t]*(?:\|[ \t]*:?-{3,}:?[ \t]*)+\|?[ \t]*$"
)
PANDOC_MARKDOWN_FROM_FORMAT = "markdown+tex_math_dollars+fenced_divs+header_attributes"

_REF_HEADING_RE = re.compile(
    r"^#{1,3}[ \t]+(?:references|tài liệu tham khảo|bibliography|works cited)(?:[ \t]+\{[^}\n]+\})?[ \t]*$",
    flags=re.IGNORECASE,
)
_HEADING_ATTR_RE = re.compile(r"^(.*?)[ \t]*\{([^{}\n]+)\}[ \t]*$")
_ATTR_ID_RE = re.compile(r"(?:^|\s)#([A-Za-z0-9_-]+)")
_ATTR_CLASS_RE = re.compile(r"(?:^|\s)\.([A-Za-z0-9_-]+)")
_ATTR_TITLE_RE = re.compile(r'(?:title|name)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')')
_FENCED_DIV_OPEN_RE = re.compile(r"^[ \t]*:{3,}[ \t]*\{([^{}\n]+)\}[ \t]*$")
_FENCED_DIV_CLOSE_RE = re.compile(r"^[ \t]*:{3,}[ \t]*$")
_THEOREM_ENV_NAMES = frozenset({"theorem", "lemma", "definition", "corollary", "proof"})

_INLINE_LATEX_RE = re.compile(
    r"(?P<display_math>\$\$[\s\S]+?\$\$)"
    r"|(?P<inline_math>(?<!\\)\$(?!\s)[^$\n]+?(?<!\s)(?<!\\)\$)"
    r"|(?P<code>`[^`\n]+`)"
    r"|(?P<link>(?<!!)\[[^\]\n]+\]\((?:https?://[^)\s]+|[^)\s]+)\))"
    r"|(?P<cite>(?<!!)\[[^\[\]\n]*@[A-Za-z][A-Za-z0-9_.:-]*[^\[\]\n]*\])"
    r"|(?P<xref>(?<![A-Za-z0-9._%+-])@(?:sec|fig|tbl|thm)-[a-z0-9]+(?:-[a-z0-9]+)*)"
    r"|(?P<bolditalic>\*\*\*[^*\n]+?\*\*\*)"
    r"|(?P<bold>\*\*[^*\n]+?\*\*|__[^_\n]+?__)"
    r"|(?P<italic_star>(?<!\*)\*(?!\s)[^*\n]+?(?<!\s)\*(?!\*))"
    r"|(?P<italic_under>(?<!\w)_(?!\s)[^_\n]+?(?<!\s)_(?!\w))"
)

_INLINE_DOCX_RE = re.compile(
    r"(?P<code>`[^`\n]+`)"
    r"|(?P<link>(?<!!)\[[^\]\n]+\]\((?:https?://[^)\s]+|[^)\s]+)\))"
    r"|(?P<cite>(?<!!)\[[^\[\]\n]*@[A-Za-z][A-Za-z0-9_.:-]*[^\[\]\n]*\])"
    r"|(?P<bolditalic>\*\*\*[^*\n]+?\*\*\*)"
    r"|(?P<bold>\*\*[^*\n]+?\*\*|__[^_\n]+?__)"
    r"|(?P<italic_star>(?<!\*)\*(?!\s)[^*\n]+?(?<!\s)\*(?!\*))"
    r"|(?P<italic_under>(?<!\w)_(?!\s)[^_\n]+?(?<!\s)_(?!\w))"
)

_CITE_PART_RE = re.compile(r"@([A-Za-z][A-Za-z0-9_.:-]*)(?:,\s*(.+))?$")

_LATEX_ESCAPE_MAP = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_LATEX_ESCAPE_RE = re.compile("|".join(re.escape(k) for k in _LATEX_ESCAPE_MAP.keys()))


class LatexExportResult(BaseModel):
    """Result summary returned by `export_latex`."""

    tex_path: str
    bundle_zip_path: str
    pdf_path: str = ""
    engine: Literal["pandoc", "python_fallback"]
    pandoc_available: bool = True
    xelatex_available: bool = False
    pdf_compiled: bool = False
    assets_bundled: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class DocxExportResult(BaseModel):
    """Result summary returned by `export_docx`."""

    docx_path: str
    reference_doc_path: str
    csl_path: str = ""
    engine: Literal["pandoc", "python_docx_fallback"]
    pandoc_available: bool = True
    images_embedded: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Shared Single-Source-of-Truth Helpers
# ---------------------------------------------------------------------------


def _load_profile(
    workspace: WorkspacePaths,
    profile: ProfessorProfile | None,
) -> ProfessorProfile:
    if profile is not None:
        return profile
    if workspace.professor_profile_json.is_file():
        try:
            raw = workspace.professor_profile_json.read_text(encoding="utf-8").strip()
            if raw:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    if parsed.get("enforce_academic_markdown_skill") is None:
                        parsed["enforce_academic_markdown_skill"] = True
                    return ProfessorProfile.model_validate(parsed)
                return ProfessorProfile.model_validate_json(raw)
        except Exception:
            logger.warning(
                "Could not parse %s; falling back to default ProfessorProfile.",
                workspace.professor_profile_json,
            )
    return ProfessorProfile()


def _load_source_markdown(
    workspace: WorkspacePaths,
    markdown_text: str | None = None,
) -> str:
    if markdown_text is not None:
        return markdown_text
    if not workspace.final_essay_md.is_file():
        raise FileNotFoundError(
            f"Final Markdown essay not found at '{workspace.final_essay_md}'."
        )
    return workspace.final_essay_md.read_text(encoding="utf-8")


def normalize_markdown_asset_paths_to_root(markdown_text: str) -> str:
    """Normalize `../assets/` and `./assets/` image paths to `assets/` for bundle root usage."""
    normalized = re.sub(
        r"(!\[[^\]]*\]\(\s*<?)(?:\.\./|\./)?assets/",
        r"\1assets/",
        markdown_text,
    )
    normalized = re.sub(
        r'(<img\b[^>]*\bsrc\s*=\s*["\'])(?:\.\./|\./)?assets/',
        r"\1assets/",
        normalized,
        flags=re.IGNORECASE,
    )
    return normalized


def normalize_latex_asset_paths(tex_text: str) -> str:
    """Normalize `../assets/` and `./assets/` inside LaTeX image commands to `assets/`."""
    return re.sub(
        r"(\\includegraphics(?:\[[^\]]*\])?\{)(?:\.\./|\./)+assets/",
        r"\1assets/",
        tex_text,
    )


def _extract_title_and_preprocess_markdown(
    markdown_text: str,
    *,
    fallback_title: str,
    strip_top_h1: bool = True,
    strip_references_section: bool = True,
) -> tuple[str, str]:
    """Return `(extracted_title, cleaned_markdown)` without top H1 or trailing manual References."""
    lines = markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    extracted_title = fallback_title.strip() or "Academic Essay"
    out_lines: list[str] = []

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
                out_lines.append(line)
            continue

        if in_fence:
            if not skipping_refs:
                out_lines.append(line)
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
            extracted_title = heading_match.group(2).strip() or extracted_title
            if strip_top_h1:
                continue

        out_lines.append(line)

    cleaned = "\n".join(out_lines).strip() + "\n"
    return extracted_title, cleaned


def _split_markdown_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _resolve_csl_file(citation_style: str, settings: Settings) -> Path | None:
    """Locate an optional `.csl` style file under `templates/csl/` matching `citation_style`."""
    if not settings.csl_dir.is_dir():
        return None
    mapped = CSL_FILENAME_MAP.get(citation_style)
    if mapped:
        candidate = settings.csl_dir / mapped
        if candidate.is_file():
            return candidate
    slug_name = re.sub(r"[^a-z0-9]+", "-", citation_style.lower()).strip("-") + ".csl"
    candidate = settings.csl_dir / slug_name
    if candidate.is_file():
        return candidate
    return None


def _resolve_asset_on_disk(raw_path: str, workspace: WorkspacePaths) -> Path | None:
    """Resolve an image path from `final_essay.md` (`../assets/...` or `assets/...`) on disk."""
    cleaned = raw_path.strip().strip("<>")
    if not cleaned:
        return None
    candidates: list[Path] = []
    if cleaned.startswith("../"):
        candidates.append((workspace.output / cleaned).resolve())
        candidates.append((workspace.root / cleaned.removeprefix("../")).resolve())
    elif cleaned.startswith("./"):
        sub = cleaned.removeprefix("./")
        candidates.append((workspace.root / sub).resolve())
        candidates.append((workspace.output / sub).resolve())
    else:
        candidates.append((workspace.root / cleaned).resolve())
        candidates.append((workspace.output / cleaned).resolve())
        if not cleaned.startswith("assets/"):
            candidates.append((workspace.assets / cleaned).resolve())

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _normalize_asset_relpath(raw_path: str) -> str:
    """Normalize any `../assets/...` or `./assets/...` link into `assets/...`."""
    cleaned = raw_path.strip().strip("<>")
    while cleaned.startswith("../"):
        cleaned = cleaned[3:]
    if cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


# ---------------------------------------------------------------------------
# 1. LaTeX Conversion (Python Fallback & Template Rendering) + Overleaf ZIP
# ---------------------------------------------------------------------------


def escape_latex_text(text: str) -> str:
    """Escape LaTeX special characters in plain prose while keeping UTF-8 Vietnamese intact."""
    if not text:
        return ""
    return _LATEX_ESCAPE_RE.sub(lambda m: _LATEX_ESCAPE_MAP[m.group(0)], text)


def _format_latex_citation_group(
    bracket_group: str,
    valid_bib_keys: set[str] | None,
) -> str:
    """Convert `[@key]`, `[@k1; @k2]`, or `[@key, p. 4]` into BibLaTeX `\\cite{...}` commands."""
    inner = bracket_group[1:-1].strip()
    segments = [seg.strip() for seg in inner.split(";") if seg.strip()]

    # Single or multi-key citations without supplements -> \cite{k1,k2}
    parsed_items: list[tuple[str, str]] = []
    unmatched_parts: list[str] = []

    for seg in segments:
        match = _CITE_PART_RE.match(seg)
        if not match:
            unmatched_parts.append(seg)
            continue
        key = match.group(1)
        if is_cross_ref_key(key):
            unmatched_parts.append(f"__XREF__:{key}")
            continue
        supplement = (match.group(2) or "").strip()
        if valid_bib_keys is None or key in valid_bib_keys or not valid_bib_keys:
            parsed_items.append((key, supplement))
        else:
            unmatched_parts.append(f"{key}, {supplement}" if supplement else key)

    parts: list[str] = []
    if parsed_items:
        if all(not supp for _, supp in parsed_items):
            keys_csv = ",".join(k for k, _ in parsed_items)
            parts.append(f"\\cite{{{keys_csv}}}")
        else:
            for key, supp in parsed_items:
                if supp:
                    parts.append(f"\\cite[{escape_latex_text(supp)}]{{{key}}}")
                else:
                    parts.append(f"\\cite{{{key}}}")

    if unmatched_parts:
        xref_refs = [u.split(":", 1)[1] for u in unmatched_parts if u.startswith("__XREF__:")]
        plain_unmatched = [u for u in unmatched_parts if not u.startswith("__XREF__:")]
        if xref_refs:
            parts.insert(0, ", ".join(f"\\ref{{{r}}}" for r in xref_refs))
        if plain_unmatched:
            parts.append(escape_latex_text("[" + "; ".join(plain_unmatched) + "]"))

    return " ".join(parts)


def convert_inline_markdown_to_latex(
    text: str,
    *,
    valid_bib_keys: set[str] | None = None,
) -> str:
    """Convert inline Markdown (bold, italic, code, links, math, citations) to LaTeX."""
    if not text:
        return ""

    out: list[str] = []
    cursor = 0
    for match in _INLINE_LATEX_RE.finditer(text):
        start, end = match.span()
        if start > cursor:
            out.append(escape_latex_text(text[cursor:start]))

        kind = match.lastgroup
        token = match.group(0)

        if kind in {"display_math", "inline_math"}:
            out.append(token)
        elif kind == "code":
            out.append(f"\\texttt{{{escape_latex_text(token[1:-1])}}}")
        elif kind == "link":
            idx = token.find("](")
            label = convert_inline_markdown_to_latex(
                token[1:idx], valid_bib_keys=valid_bib_keys
            )
            url = token[idx + 2 : -1].strip().replace("%", r"\%").replace("#", r"\#")
            out.append(f"\\href{{{url}}}{{{label}}}")
        elif kind == "cite":
            out.append(_format_latex_citation_group(token, valid_bib_keys))
        elif kind == "xref":
            out.append(f"\\ref{{{token[1:]}}}")
        elif kind == "bolditalic":
            inner = convert_inline_markdown_to_latex(
                token[3:-3], valid_bib_keys=valid_bib_keys
            )
            out.append(f"\\textbf{{\\textit{{{inner}}}}}")
        elif kind == "bold":
            inner = convert_inline_markdown_to_latex(
                token[2:-2], valid_bib_keys=valid_bib_keys
            )
            out.append(f"\\textbf{{{inner}}}")
        elif kind in {"italic_star", "italic_under"}:
            inner = convert_inline_markdown_to_latex(
                token[1:-1], valid_bib_keys=valid_bib_keys
            )
            out.append(f"\\textit{{{inner}}}")
        else:
            out.append(escape_latex_text(token))
        cursor = end

    if cursor < len(text):
        out.append(escape_latex_text(text[cursor:]))

    return "".join(out)


def _render_latex_table(
    header_line: str,
    sep_line: str,
    body_lines: Sequence[str],
    *,
    valid_bib_keys: set[str] | None,
) -> str:
    headers = _split_markdown_table_row(header_line)
    col_count = max(1, len(headers))
    aligns: list[str] = []
    for cell in _split_markdown_table_row(sep_line):
        c = cell.strip()
        if c.startswith(":") and c.endswith(":"):
            aligns.append("c")
        elif c.endswith(":"):
            aligns.append("r")
        else:
            aligns.append("l")
    while len(aligns) < col_count:
        aligns.append("l")
    col_spec = "".join(aligns[:col_count])

    header_row = " & ".join(
        f"\\textbf{{{convert_inline_markdown_to_latex(h, valid_bib_keys=valid_bib_keys)}}}"
        for h in headers
    )
    rendered_rows: list[str] = []
    for row_line in body_lines:
        cells = _split_markdown_table_row(row_line)
        while len(cells) < col_count:
            cells.append("")
        rendered_rows.append(
            " & ".join(
                convert_inline_markdown_to_latex(c, valid_bib_keys=valid_bib_keys)
                for c in cells[:col_count]
            )
            + r" \\"
        )

    return "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            f"\\begin{{tabular}}{{{col_spec}}}",
            r"\toprule",
            header_row + r" \\",
            r"\midrule",
            *rendered_rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )


def markdown_to_latex_fallback(
    markdown_text: str,
    *,
    valid_bib_keys: set[str] | None = None,
) -> str:
    """Pure-Python fallback Markdown -> LaTeX body converter (when `pandoc` is unavailable)."""
    lines = markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[str] = []
    n = len(lines)
    i = 0

    heading_cmds = {
        1: "section",
        2: "section",
        3: "subsection",
        4: "subsubsection",
        5: "paragraph",
        6: "subparagraph",
    }

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        # Fenced code block
        fence_match = _FENCE_LINE_RE.match(line)
        if fence_match:
            marker = fence_match.group(2)
            fence_char = marker[0]
            fence_len = len(marker)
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
            blocks.append(
                "\\begin{verbatim}\n" + "\n".join(code_lines) + "\n\\end{verbatim}"
            )
            continue

        # Multi-line display math $$ ... $$
        if stripped == "$$":
            math_lines: list[str] = []
            i += 1
            while i < n and lines[i].strip() != "$$":
                math_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            blocks.append("\\[\n" + "\n".join(math_lines) + "\n\\]")
            continue

        # Fenced theorem/proof divs (`::: {.theorem #thm-... title="..."}`)
        div_match = _FENCED_DIV_OPEN_RE.match(line)
        if div_match:
            attr_body = div_match.group(1)
            classes = [c.lower() for c in _ATTR_CLASS_RE.findall(attr_body)]
            env_name = next((c for c in classes if c in _THEOREM_ENV_NAMES), None)
            id_match = _ATTR_ID_RE.search(attr_body)
            title_match = _ATTR_TITLE_RE.search(attr_body)
            div_id = id_match.group(1) if id_match else ""
            div_title = (title_match.group(1) or title_match.group(2) or "").strip() if title_match else ""
            i += 1
            inner_lines: list[str] = []
            depth = 1
            while i < n and depth > 0:
                if _FENCED_DIV_OPEN_RE.match(lines[i]):
                    depth += 1
                    inner_lines.append(lines[i])
                elif _FENCED_DIV_CLOSE_RE.match(lines[i]):
                    depth -= 1
                    if depth > 0:
                        inner_lines.append(lines[i])
                else:
                    inner_lines.append(lines[i])
                i += 1
            inner_tex = markdown_to_latex_fallback(
                "\n".join(inner_lines),
                valid_bib_keys=valid_bib_keys,
            ).strip()
            if env_name:
                open_cmd = f"\\begin{{{env_name}}}"
                if div_title:
                    open_cmd += f"[{escape_latex_text(div_title)}]"
                if div_id:
                    open_cmd += f"\\label{{{div_id}}}"
                blocks.append(f"{open_cmd}\n{inner_tex}\n\\end{{{env_name}}}")
            elif inner_tex:
                blocks.append(inner_tex)
            continue

        # Headings (with optional `{#sec-...}` Pandoc header attribute)
        heading_match = _HEADING_RE.match(stripped)
        if heading_match:
            level = len(heading_match.group(1))
            cmd = heading_cmds.get(level, "subparagraph")
            raw_heading = heading_match.group(2).strip()
            label_tex = ""
            attr_match = _HEADING_ATTR_RE.match(raw_heading)
            if attr_match:
                raw_heading = attr_match.group(1).strip()
                id_match = _ATTR_ID_RE.search(attr_match.group(2))
                if id_match:
                    label_tex = f"\\label{{{id_match.group(1)}}}"
            title_tex = convert_inline_markdown_to_latex(
                raw_heading,
                valid_bib_keys=valid_bib_keys,
            )
            blocks.append(f"\\{cmd}{{{title_tex}}}{label_tex}")
            i += 1
            continue

        # Horizontal rule
        if _HR_RE.match(stripped):
            blocks.append(r"\par\noindent\rule{\textwidth}{0.4pt}\par")
            i += 1
            continue

        # Standalone image -> figure environment
        img_match = _STANDALONE_IMAGE_RE.match(line)
        if img_match:
            alt_text = (img_match.group(1) or "").strip()
            raw_path = (img_match.group(2) or img_match.group(3) or "").strip()
            norm_path = _normalize_asset_relpath(raw_path)
            fig_lines = [
                r"\begin{figure}[htbp]",
                r"\centering",
                f"\\includegraphics[width=0.82\\textwidth]{{{norm_path}}}",
            ]
            if alt_text:
                caption_tex = convert_inline_markdown_to_latex(
                    alt_text, valid_bib_keys=valid_bib_keys
                )
                fig_lines.append(f"\\caption{{{caption_tex}}}")
            fig_lines.append(r"\end{figure}")
            blocks.append("\n".join(fig_lines))
            i += 1
            continue

        # Pipe table
        if "|" in line and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1]):
            header_line = line
            sep_line = lines[i + 1]
            i += 2
            body_rows: list[str] = []
            while i < n and lines[i].strip() and "|" in lines[i]:
                body_rows.append(lines[i])
                i += 1
            blocks.append(
                _render_latex_table(
                    header_line,
                    sep_line,
                    body_rows,
                    valid_bib_keys=valid_bib_keys,
                )
            )
            continue

        # Blockquote
        bq_match = _BLOCKQUOTE_RE.match(line)
        if bq_match:
            bq_lines: list[str] = []
            while i < n:
                m = _BLOCKQUOTE_RE.match(lines[i])
                if not m:
                    break
                bq_lines.append(m.group(1).strip())
                i += 1
            bq_tex = convert_inline_markdown_to_latex(
                " ".join(p for p in bq_lines if p),
                valid_bib_keys=valid_bib_keys,
            )
            blocks.append(f"\\begin{{quote}}\n{bq_tex}\n\\end{{quote}}")
            continue

        # Lists (unordered or ordered)
        list_match = _LIST_ITEM_RE.match(line)
        if list_match:
            is_ordered = list_match.group(3) is not None
            env = "enumerate" if is_ordered else "itemize"
            items: list[str] = []
            while i < n:
                cur = lines[i]
                if not cur.strip():
                    break
                lm = _LIST_ITEM_RE.match(cur)
                if lm and (lm.group(3) is not None) == is_ordered:
                    item_tex = convert_inline_markdown_to_latex(
                        lm.group(4).strip(),
                        valid_bib_keys=valid_bib_keys,
                    )
                    items.append(f"  \\item {item_tex}")
                    i += 1
                elif cur.startswith(("  ", "\t")) and items:
                    cont = convert_inline_markdown_to_latex(
                        cur.strip(),
                        valid_bib_keys=valid_bib_keys,
                    )
                    items[-1] += " " + cont
                    i += 1
                else:
                    break
            blocks.append(
                f"\\begin{{{env}}}\n" + "\n".join(items) + f"\n\\end{{{env}}}"
            )
            continue

        # Standard paragraph
        para_lines: list[str] = []
        while i < n:
            cur = lines[i]
            cs = cur.strip()
            if (
                not cs
                or cs == "$$"
                or _FENCE_LINE_RE.match(cur)
                or _FENCED_DIV_OPEN_RE.match(cur)
                or _FENCED_DIV_CLOSE_RE.match(cur)
                or _HEADING_RE.match(cs)
                or _HR_RE.match(cs)
                or _STANDALONE_IMAGE_RE.match(cur)
                or _BLOCKQUOTE_RE.match(cur)
                or _LIST_ITEM_RE.match(cur)
                or ("|" in cur and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1]))
            ):
                break
            para_lines.append(cs)
            i += 1

        para_tex = convert_inline_markdown_to_latex(
            " ".join(para_lines),
            valid_bib_keys=valid_bib_keys,
        )
        blocks.append(para_tex)

    return "\n\n".join(b for b in blocks if b.strip()).strip() + "\n"


def _render_pandoc_template_in_python(
    template_text: str,
    variables: dict[str, str | bool],
) -> str:
    """Minimal Pandoc-compatible `$if(var)$...$else$...$endif$` and `$var$` renderer for Python fallback."""
    if_re = re.compile(
        r"\$if\(([A-Za-z0-9_]+)\)\$(.*?)(?:\$else\$(.*?))?\$endif\$",
        flags=re.DOTALL,
    )

    rendered = template_text
    # Iteratively resolve innermost conditionals first
    for _ in range(8):
        prev = rendered

        def _replace_if(match: re.Match[str]) -> str:
            key = match.group(1)
            then_part = match.group(2)
            else_part = match.group(3) or ""
            val = variables.get(key)
            is_truthy = (
                bool(val) if isinstance(val, bool) else bool(str(val or "").strip())
            )
            return then_part if is_truthy else else_part

        rendered = if_re.sub(_replace_if, rendered)
        if rendered == prev:
            break

    for key, val in variables.items():
        if isinstance(val, bool):
            continue
        rendered = rendered.replace(f"${key}$", val)

    return rendered


def _package_overleaf_zip(
    *,
    tex_content: str,
    workspace: WorkspacePaths,
) -> tuple[Path, list[str]]:
    """Create `output/latex_overleaf_bundle.zip` with `main.tex`, `references.bib`, and `assets/`."""
    workspace.output.mkdir(parents=True, exist_ok=True)
    zip_path = workspace.latex_overleaf_zip
    bundled_assets: list[str] = []

    bib_content = (
        workspace.references_bib.read_text(encoding="utf-8")
        if workspace.references_bib.is_file()
        else ""
    )

    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("main.tex", tex_content.encode("utf-8"))
        zf.writestr("references.bib", bib_content.encode("utf-8"))

        if workspace.assets.is_dir():
            for file_path in sorted(workspace.assets.rglob("*")):
                if file_path.is_file():
                    rel = file_path.relative_to(workspace.assets).as_posix()
                    arcname = f"assets/{rel}"
                    zf.write(file_path, arcname=arcname)
                    bundled_assets.append(arcname)

    return zip_path, bundled_assets


def _try_compile_xelatex(
    *,
    tex_content: str,
    workspace: WorkspacePaths,
    timeout_seconds: int = DEFAULT_EXPORT_TIMEOUT_SECONDS,
) -> tuple[bool, str, list[str]]:
    """Optionally test-compile `main.tex` using `xelatex` (+ `biber` if available) in an isolated temp dir."""
    warnings: list[str] = []
    xelatex_bin = shutil.which("xelatex")
    if not xelatex_bin:
        warnings.append(XELATEX_INSTALL_INSTRUCTIONS)
        return False, "", warnings

    biber_bin = shutil.which("biber")
    with tempfile.TemporaryDirectory(prefix="scholaragent_xelatex_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        (tmp_dir / "main.tex").write_text(tex_content, encoding="utf-8")
        if workspace.references_bib.is_file():
            shutil.copy2(workspace.references_bib, tmp_dir / "references.bib")
        else:
            (tmp_dir / "references.bib").write_text("", encoding="utf-8")

        if workspace.assets.is_dir():
            shutil.copytree(workspace.assets, tmp_dir / "assets", dirs_exist_ok=True)

        cmd = [
            xelatex_bin,
            "-interaction=nonstopmode",
            "-halt-on-error",
            "main.tex",
        ]
        try:
            proc1 = subprocess.run(
                cmd,
                cwd=str(tmp_dir),
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            warnings.append(
                f"XeLaTeX compilation timed out after {timeout_seconds}s; kept `.tex` and Overleaf `.zip` intact."
            )
            return False, "", warnings

        if proc1.returncode != 0:
            tail = ((proc1.stderr or "") + "\n" + (proc1.stdout or "")).strip()[-1000:]
            warnings.append(
                "XeLaTeX test compile failed (kept `.tex` and Overleaf `.zip` intact): "
                f"{tail}"
            )
            return False, "", warnings

        if biber_bin and (tmp_dir / "main.bcf").is_file():
            try:
                subprocess.run(
                    [biber_bin, "main"],
                    cwd=str(tmp_dir),
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    check=False,
                )
                subprocess.run(
                    cmd,
                    cwd=str(tmp_dir),
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                warnings.append("Biber/XeLaTeX second pass timed out.")

        built_pdf = tmp_dir / "main.pdf"
        if built_pdf.is_file() and built_pdf.stat().st_size > 0:
            shutil.copy2(built_pdf, workspace.final_essay_latex_pdf)
            return True, str(workspace.final_essay_latex_pdf), warnings

        warnings.append("XeLaTeX exited without producing a PDF file.")
        return False, "", warnings


def export_latex(
    *,
    project: Project,
    workspace: WorkspacePaths,
    profile: ProfessorProfile | None = None,
    markdown_text: str | None = None,
    template_path: Path | None = None,
    settings: Settings | None = None,
    compile_pdf: bool = False,
    force_fallback: bool = False,
    timeout_seconds: int = DEFAULT_EXPORT_TIMEOUT_SECONDS,
) -> LatexExportResult:
    """Export `output/final_essay.md` + `references.bib` + `assets/` to LaTeX `.tex` and Overleaf `.zip`."""
    cfg = settings or get_settings()
    tpl_path = template_path or (cfg.templates_dir / "essay_template.tex")
    if not tpl_path.is_file():
        raise FileNotFoundError(f"LaTeX template not found at '{tpl_path}'.")

    workspace.output.mkdir(parents=True, exist_ok=True)
    active_profile = _load_profile(workspace, profile)
    raw_md = apply_hierarchical_heading_numbering(
        _load_source_markdown(workspace, markdown_text)
    )
    bib_keys = load_valid_bibtex_keys(workspace.references_bib)
    has_bib = bool(bib_keys) or (
        workspace.references_bib.is_file()
        and bool(workspace.references_bib.read_text(encoding="utf-8").strip())
    )

    title_text, body_md = _extract_title_and_preprocess_markdown(
        raw_md,
        fallback_title=project.title,
        strip_top_h1=True,
        strip_references_section=has_bib,
    )
    body_md = normalize_markdown_asset_paths_to_root(body_md)

    is_vi = project.language == "vi"
    abs_title_raw, abs_body_raw, abs_keywords_raw, body_md = extract_abstract_block(body_md)
    abs_title_tex = escape_latex_text(
        abs_title_raw or ("Tóm tắt" if is_vi else "Abstract")
    )
    abs_body_tex = (
        convert_inline_markdown_to_latex(abs_body_raw, valid_bib_keys=bib_keys)
        if abs_body_raw
        else ""
    )
    abs_keywords_tex = (
        convert_inline_markdown_to_latex(abs_keywords_raw, valid_bib_keys=bib_keys)
        if abs_keywords_raw
        else ""
    )
    keywords_label_tex = "Từ khóa:" if is_vi else "Keywords:"

    bib_style = BIBLATEX_STYLE_MAP.get(active_profile.citation_style, "authoryear")
    bib_title = "Tài liệu tham khảo" if is_vi else "References"

    warnings: list[str] = []
    pandoc_bin = None if force_fallback else shutil.which("pandoc")
    pandoc_available = bool(shutil.which("pandoc"))
    engine: Literal["pandoc", "python_fallback"] = "python_fallback"
    tex_content = ""

    if pandoc_bin:
        with tempfile.TemporaryDirectory(prefix="scholaragent_pandoc_tex_") as tmp_dir:
            src_md_path = Path(tmp_dir) / "source.md"
            src_md_path.write_text(body_md, encoding="utf-8")

            lua_filter = cfg.theorems_lua_filter_path
            cmd = [
                pandoc_bin,
                str(src_md_path),
                f"--from={PANDOC_MARKDOWN_FROM_FORMAT}",
                "--to=latex",
                "--biblatex",
                "--standalone",
                "--shift-heading-level-by=-1",
                f"--template={tpl_path}",
                "-M",
                f"title={title_text}",
                "-M",
                f"header_title={title_text}",
                "-M",
                f"author={APP_NAME}",
                "-M",
                f"lang={'vi' if is_vi else 'en'}",
                "-M",
                f"bibtitle={bib_title}",
                "-V",
                "bibfile=references.bib",
                "-V",
                f"biblatex_style={bib_style}",
                "-o",
                str(workspace.final_essay_tex),
            ]
            if abs_body_tex:
                cmd.extend(
                    [
                        "-V",
                        f"abstract_title={abs_title_tex}",
                        "-V",
                        f"abstract_body={abs_body_tex}",
                        "-V",
                        f"keywords_label={keywords_label_tex}",
                    ]
                )
                if abs_keywords_tex:
                    cmd.extend(["-V", f"keywords={abs_keywords_tex}"])
            if lua_filter.is_file():
                cmd.append(f"--lua-filter={lua_filter}")
            if is_vi:
                cmd.extend(["-V", "is_vi=true"])
            if has_bib:
                cmd.extend(["-V", "has_bibliography=true"])

            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(workspace.root),
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    check=False,
                )
                if proc.returncode == 0 and workspace.final_essay_tex.is_file():
                    tex_content = workspace.final_essay_tex.read_text(encoding="utf-8")
                    tex_content = normalize_latex_asset_paths(tex_content)
                    workspace.final_essay_tex.write_text(tex_content, encoding="utf-8")
                    engine = "pandoc"
                else:
                    err_tail = (proc.stderr or proc.stdout or "").strip()[-800:]
                    warnings.append(
                        f"Pandoc LaTeX export failed (falling back to Python converter): {err_tail}"
                    )
            except subprocess.TimeoutExpired:
                warnings.append(
                    f"Pandoc LaTeX export timed out after {timeout_seconds}s; falling back to Python converter."
                )
    else:
        if not force_fallback:
            warnings.append(PANDOC_FALLBACK_NOTICE)

    if engine != "pandoc":
        body_tex = markdown_to_latex_fallback(body_md, valid_bib_keys=bib_keys)
        template_text = tpl_path.read_text(encoding="utf-8")
        tex_content = _render_pandoc_template_in_python(
            template_text,
            {
                "is_vi": is_vi,
                "biblatex_style": bib_style,
                "bibfile": "references.bib",
                "header_title": escape_latex_text(title_text),
                "title": escape_latex_text(title_text),
                "abstract_title": abs_title_tex,
                "abstract_body": abs_body_tex,
                "keywords": abs_keywords_tex,
                "keywords_label": keywords_label_tex,
                "subtitle": "",
                "author": APP_NAME,
                "date": "",
                "body": body_tex.rstrip(),
                "has_bibliography": has_bib,
                "bibtitle": escape_latex_text(bib_title),
            },
        )
        tex_content = normalize_latex_asset_paths(tex_content)
        workspace.final_essay_tex.write_text(tex_content, encoding="utf-8")

    zip_path, bundled_assets = _package_overleaf_zip(
        tex_content=tex_content,
        workspace=workspace,
    )

    xelatex_available = bool(shutil.which("xelatex"))
    pdf_compiled = False
    pdf_path = ""
    if compile_pdf:
        pdf_compiled, pdf_path, compile_warnings = _try_compile_xelatex(
            tex_content=tex_content,
            workspace=workspace,
            timeout_seconds=timeout_seconds,
        )
        warnings.extend(compile_warnings)

    return LatexExportResult(
        tex_path=str(workspace.final_essay_tex),
        bundle_zip_path=str(zip_path),
        pdf_path=pdf_path,
        engine=engine,
        pandoc_available=pandoc_available,
        xelatex_available=xelatex_available,
        pdf_compiled=pdf_compiled,
        assets_bundled=bundled_assets,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 2. Academic Reference DOCX Generator & Word (.docx) Exporter
# ---------------------------------------------------------------------------


def _set_style_font(
    style: object,
    font_name: str,
    size_pt: float,
    *,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor | None = None,
) -> None:
    font = style.font  # type: ignore[attr-defined]
    font.name = font_name
    font.size = Pt(size_pt)
    font.bold = bold
    font.italic = italic
    if color is not None:
        font.color.rgb = color
    r_pr = style.element.get_or_add_rPr()  # type: ignore[attr-defined]
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        r_fonts.set(qn(attr), font_name)


def ensure_academic_reference_docx(
    reference_doc_path: Path | None = None,
    *,
    settings: Settings | None = None,
    overwrite: bool = False,
) -> Path:
    """Ensure `templates/academic_reference.docx` exists with standard A4 academic styling."""
    cfg = settings or get_settings()
    target = reference_doc_path or (cfg.templates_dir / "academic_reference.docx")
    if target.is_file() and not overwrite:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()

    # Standard A4 page setup (210mm x 297mm) with 2.5cm margins
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)

    body_font = "Times New Roman"
    dark_navy = RGBColor(0x0F, 0x17, 0x2A)
    body_ink = RGBColor(0x1E, 0x29, 0x3B)
    muted_gray = RGBColor(0x47, 0x55, 0x69)

    normal = doc.styles["Normal"]
    _set_style_font(normal, body_font, 12.0, color=body_ink)
    normal.paragraph_format.line_spacing = 1.25
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)

    if "Title" in doc.styles:
        title_style = doc.styles["Title"]
        _set_style_font(title_style, body_font, 18.0, bold=True, color=dark_navy)
        title_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        title_style.paragraph_format.space_before = Pt(0)
        title_style.paragraph_format.space_after = Pt(10)

    if "Subtitle" in doc.styles:
        sub_style = doc.styles["Subtitle"]
        _set_style_font(sub_style, body_font, 12.0, italic=True, color=muted_gray)
        sub_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        sub_style.paragraph_format.space_after = Pt(12)

    heading_specs = [
        ("Heading 1", 15.0, True, False, dark_navy, 14, 6),
        ("Heading 2", 13.5, True, False, dark_navy, 12, 5),
        ("Heading 3", 12.5, True, False, body_ink, 10, 4),
        ("Heading 4", 12.0, True, True, body_ink, 8, 3),
    ]
    for name, size_pt, bold, italic, color, before_pt, after_pt in heading_specs:
        if name in doc.styles:
            st = doc.styles[name]
            _set_style_font(
                st, body_font, size_pt, bold=bold, italic=italic, color=color
            )
            st.paragraph_format.space_before = Pt(before_pt)
            st.paragraph_format.space_after = Pt(after_pt)
            st.paragraph_format.keep_with_next = True

    for list_style_name in ("List Bullet", "List Number"):
        if list_style_name in doc.styles:
            ls = doc.styles[list_style_name]
            _set_style_font(ls, body_font, 12.0, color=body_ink)
            ls.paragraph_format.line_spacing = 1.2
            ls.paragraph_format.space_after = Pt(3)

    if "Quote" in doc.styles:
        q_style = doc.styles["Quote"]
        _set_style_font(q_style, body_font, 11.5, italic=True, color=muted_gray)
        q_style.paragraph_format.left_indent = Cm(1.0)
        q_style.paragraph_format.space_before = Pt(4)
        q_style.paragraph_format.space_after = Pt(6)

    if "Caption" in doc.styles:
        c_style = doc.styles["Caption"]
        _set_style_font(c_style, body_font, 10.0, italic=True, color=muted_gray)
        c_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c_style.paragraph_format.space_before = Pt(3)
        c_style.paragraph_format.space_after = Pt(10)

    doc.save(str(target))
    return target


def _set_cell_shading(cell: object, hex_color: str) -> None:
    """Apply subtle background shading to a `python-docx` table cell."""
    tc_pr = cell._tc.get_or_add_tcPr()  # type: ignore[attr-defined]
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def _set_cell_margins(cell: object, top: int = 80, bottom: int = 80, left: int = 120, right: int = 120) -> None:
    """Apply clean inner cell padding (in dxa/twips) to a `python-docx` table cell."""
    tc_pr = cell._tc.get_or_add_tcPr()  # type: ignore[attr-defined]
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def _parse_table_alignments(sep_line: str, col_count: int) -> list[WD_ALIGN_PARAGRAPH]:
    aligns: list[WD_ALIGN_PARAGRAPH] = []
    for cell in _split_markdown_table_row(sep_line):
        c = cell.strip()
        if c.startswith(":") and c.endswith(":"):
            aligns.append(WD_ALIGN_PARAGRAPH.CENTER)
        elif c.endswith(":"):
            aligns.append(WD_ALIGN_PARAGRAPH.RIGHT)
        else:
            aligns.append(WD_ALIGN_PARAGRAPH.LEFT)
    while len(aligns) < col_count:
        aligns.append(WD_ALIGN_PARAGRAPH.LEFT)
    return aligns[:col_count]


def _extract_short_author_label(author_name: str, fallback: str) -> str:
    """Extract short in-text citation author label (surname for people, full name for organizations)."""
    cleaned = " ".join(author_name.strip().split())
    if not cleaned:
        return fallback
    if "," in cleaned:
        return cleaned.split(",", 1)[0].strip() or fallback
    tokens = cleaned.split()
    if len(tokens) == 1:
        return tokens[0]
    inst_words = {
        "bank", "fund", "ministry", "department", "organization", "institute",
        "university", "association", "committee", "bureau", "agency", "group",
        "world", "united", "nations", "bộ", "tổng", "cục", "viện", "ngân",
        "hàng", "nhà", "xuất", "bản", "đại", "học", "trung", "tâm", "ủy", "ban",
    }
    if any(t.lower().strip(".,:") in inst_words for t in tokens):
        return cleaned
    return tokens[-1]


def format_inline_citation_text(
    bracket_group: str,
    bib_entries_by_key: dict[str, dict[str, object]],
    *,
    citation_style: str = "APA 7th",
    ieee_index_map: dict[str, int] | None = None,
) -> str:
    """Format `[@Key]`, `[@Key, tr. 18]`, or `[@Key1; @Key2]` cleanly for APA 7th, Harvard, Chicago, or IEEE."""
    inner = bracket_group[1:-1].strip()
    segments = [seg.strip() for seg in inner.split(";") if seg.strip()]
    rendered: list[str] = []
    style_norm = citation_style.strip().lower()
    is_ieee = style_norm == "ieee"
    is_harvard = style_norm == "harvard"
    is_chicago = style_norm == "chicago"

    for seg in segments:
        match = _CITE_PART_RE.match(seg)
        if not match:
            rendered.append(seg)
            continue
        key = match.group(1)
        if is_cross_ref_key(key):
            rendered.append(key)
            continue
        supp = (match.group(2) or "").strip()

        if is_ieee and ieee_index_map is not None and key in ieee_index_map:
            num = ieee_index_map[key]
            rendered.append(f"{num}, {supp}" if supp else str(num))
            continue

        entry = bib_entries_by_key.get(key)
        if entry:
            fields = entry.get("fields") if isinstance(entry.get("fields"), dict) else entry
            if isinstance(fields, dict):
                raw_author = str(fields.get("author", "") or "").strip()
                year = str(fields.get("year", "") or "n.d.").strip()
                sep_year = " " if is_chicago else ", "
                if raw_author:
                    authors = [
                        a.strip()
                        for a in re.split(r"\s+and\s+|\s*&\s*|;", raw_author)
                        if a.strip()
                    ]
                    first_last = _extract_short_author_label(authors[0], key) if authors else key
                    conj = " and " if (is_harvard or is_chicago) else " & "
                    if len(authors) == 2:
                        second_last = _extract_short_author_label(authors[1], key)
                        label = f"{first_last}{conj}{second_last}{sep_year}{year}"
                    elif len(authors) > 2:
                        label = f"{first_last} et al.{sep_year}{year}"
                    else:
                        label = f"{first_last}{sep_year}{year}"
                else:
                    label = f"{key}{sep_year}{year}"
                if supp:
                    label = f"{label}, {supp}"
                rendered.append(label)
                continue
        rendered.append(f"{key}, {supp}" if supp else key)

    if is_ieee:
        return "[" + ", ".join(rendered) + "]"
    return "(" + "; ".join(rendered) + ")"


_format_inline_citation_text = format_inline_citation_text


def _add_inline_runs_to_paragraph(
    paragraph: object,
    text: str,
    bib_entries_by_key: dict[str, dict[str, object]],
    *,
    citation_style: str = "APA 7th",
    ieee_index_map: dict[str, int] | None = None,
    force_bold: bool = False,
) -> None:
    """Parse inline Markdown tokens and append styled runs to a `python-docx` paragraph."""
    cursor = 0
    for match in _INLINE_DOCX_RE.finditer(text):
        start, end = match.span()
        if start > cursor:
            r = paragraph.add_run(text[cursor:start])  # type: ignore[attr-defined]
            if force_bold:
                r.bold = True

        kind = match.lastgroup
        token = match.group(0)
        if kind == "code":
            run = paragraph.add_run(token[1:-1])  # type: ignore[attr-defined]
            run.font.name = "DejaVu Sans Mono"
            run.font.size = Pt(10.5)
            if force_bold:
                run.bold = True
        elif kind == "link":
            idx = token.find("](")
            label = token[1:idx]
            url = token[idx + 2 : -1].strip()
            run = paragraph.add_run(f"{label} ({url})")  # type: ignore[attr-defined]
            run.underline = True
            if force_bold:
                run.bold = True
        elif kind == "cite":
            formatted = _format_inline_citation_text(
                token,
                bib_entries_by_key,
                citation_style=citation_style,
                ieee_index_map=ieee_index_map,
            )
            run = paragraph.add_run(formatted)  # type: ignore[attr-defined]
            if force_bold:
                run.bold = True
        elif kind == "bolditalic":
            run = paragraph.add_run(token[3:-3])  # type: ignore[attr-defined]
            run.bold = True
            run.italic = True
        elif kind == "bold":
            run = paragraph.add_run(token[2:-2])  # type: ignore[attr-defined]
            run.bold = True
        elif kind in {"italic_star", "italic_under"}:
            run = paragraph.add_run(token[1:-1])  # type: ignore[attr-defined]
            run.italic = True
            if force_bold:
                run.bold = True
        else:
            run = paragraph.add_run(token)  # type: ignore[attr-defined]
            if force_bold:
                run.bold = True
        cursor = end

    if cursor < len(text):
        r = paragraph.add_run(text[cursor:])  # type: ignore[attr-defined]
        if force_bold:
            r.bold = True


def _add_formatted_reference_paragraph(
    doc: Document,
    entry: dict[str, object],
    *,
    citation_style: str = "APA 7th",
    index_num: int | None = None,
) -> None:
    """Append a cleanly styled APA 7th, Harvard, Chicago, or IEEE reference entry."""
    fields = entry.get("fields", {})
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.8)
    p.paragraph_format.first_line_indent = Cm(-0.8)
    p.paragraph_format.space_after = Pt(4)

    if not isinstance(fields, dict):
        p.add_run(f"[{entry.get('cite_key', 'Ref')}]")
        return

    raw_authors = str(fields.get("author", "") or "Unknown").strip()
    author_list = [a.strip() for a in raw_authors.split(" and ") if a.strip()]
    if len(author_list) > 1:
        joiner = " & " if citation_style == "APA 7th" else " and "
        authors = ", ".join(author_list[:-1]) + joiner + author_list[-1]
    else:
        authors = raw_authors or "Unknown"

    year = str(fields.get("year", "") or "n.d.").strip()
    title = str(fields.get("title", "") or "Untitled").strip("{}")
    venue = str(fields.get("journal") or fields.get("booktitle") or fields.get("publisher") or "").strip("{}")
    volume = str(fields.get("volume") or "").strip()
    pages = str(fields.get("pages") or "").strip()
    doi = str(fields.get("doi") or "").strip()
    url = str(fields.get("url") or "").strip()

    if citation_style.strip().upper() == "IEEE":
        prefix = f"[{index_num}] " if index_num is not None else ""
        p.add_run(f'{prefix}{authors}, "{title}," ')
        if venue:
            vr = p.add_run(venue)
            vr.italic = True
            p.add_run(", ")
        if volume:
            p.add_run(f"vol. {volume}, ")
        if pages:
            p.add_run(f"pp. {pages}, ")
        p.add_run(f"{year}.")
    else:
        # APA 7th / Harvard / Chicago author-year
        p.add_run(f"{authors} ({year}). {title}. ")
        if venue:
            vr = p.add_run(venue)
            vr.italic = True
            if volume:
                p.add_run(f", {volume}")
            if pages:
                p.add_run(f", {pages}")
            p.add_run(".")

    if doi:
        clean_doi = doi if doi.startswith("http") else f"https://doi.org/{doi}"
        p.add_run(f" {clean_doi}")
    elif url:
        p.add_run(f" {url}")


def _format_bibtex_reference_line(entry: dict[str, object]) -> str:
    fields = entry.get("fields", {})
    if not isinstance(fields, dict):
        return f"[{entry.get('cite_key', 'Ref')}]"
    authors = str(fields.get("author", "") or "Unknown").replace(" and ", ", ")
    year = str(fields.get("year", "") or "n.d.")
    title = str(fields.get("title", "") or "Untitled").strip("{}")
    venue = str(fields.get("journal") or fields.get("booktitle") or "").strip("{}")
    doi = str(fields.get("doi") or "").strip()
    url = str(fields.get("url") or "").strip()

    parts = [f"{authors} ({year}). {title}."]
    if venue:
        parts.append(f"{venue}.")
    if doi:
        parts.append(f"DOI: {doi}.")
    elif url:
        parts.append(url)
    return " ".join(parts)


def _set_paragraph_bottom_border(paragraph: object, *, color_hex: str = "CBD5E1", size: str = "4") -> None:
    """Add a subtle thin bottom border to a `python-docx` paragraph (divider under Abstract block)."""
    p_pr = paragraph._p.get_or_add_pPr()  # type: ignore[attr-defined]
    p_bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), "6")
    bottom.set(qn("w:color"), color_hex)
    p_bdr.append(bottom)
    p_pr.append(p_bdr)


def _format_docx_abstract_paragraphs(
    *,
    make_para_fn: object,
    abstract_title: str,
    abstract_body: str,
    keywords_text: str,
    is_vi: bool,
) -> None:
    """Render an indented 10.5pt academic Abstract & italicized Keywords block with a subtle bottom divider."""
    if not abstract_body.strip():
        return
    heading_label = abstract_title.strip() or ("Tóm tắt" if is_vi else "Abstract")
    kw_label = "Từ khóa:" if is_vi else "Keywords:"

    title_p = make_para_fn()  # type: ignore[operator]
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_p.paragraph_format.left_indent = Cm(1.0)
    title_p.paragraph_format.right_indent = Cm(1.0)
    title_p.paragraph_format.space_before = Pt(6)
    title_p.paragraph_format.space_after = Pt(4)
    title_p.paragraph_format.keep_with_next = True
    title_r = title_p.add_run(heading_label)
    title_r.bold = True
    title_r.font.size = Pt(10.5)

    body_p = make_para_fn()  # type: ignore[operator]
    body_p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    body_p.paragraph_format.left_indent = Cm(1.0)
    body_p.paragraph_format.right_indent = Cm(1.0)
    body_p.paragraph_format.line_spacing = 1.15
    body_p.paragraph_format.space_before = Pt(0)
    body_p.paragraph_format.space_after = Pt(4 if keywords_text.strip() else 10)
    body_r = body_p.add_run(" ".join(abstract_body.split()))
    body_r.font.size = Pt(10.5)

    last_p = body_p
    if keywords_text.strip():
        kw_p = make_para_fn()  # type: ignore[operator]
        kw_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        kw_p.paragraph_format.left_indent = Cm(1.0)
        kw_p.paragraph_format.right_indent = Cm(1.0)
        kw_p.paragraph_format.space_before = Pt(0)
        kw_p.paragraph_format.space_after = Pt(10)
        lbl_r = kw_p.add_run(f"{kw_label} ")
        lbl_r.bold = True
        lbl_r.italic = True
        lbl_r.font.size = Pt(10.5)
        terms_r = kw_p.add_run(keywords_text.strip())
        terms_r.italic = True
        terms_r.font.size = Pt(10.5)
        last_p = kw_p

    _set_paragraph_bottom_border(last_p)


def _insert_docx_abstract_after_title(
    docx_path: Path,
    *,
    abstract_title: str,
    abstract_body: str,
    keywords_text: str,
    is_vi: bool,
) -> None:
    """Insert a styled indented Abstract & Keywords block between the Title and Heading 1 (`1. ...`)."""
    if not abstract_body.strip() or not docx_path.is_file():
        return
    doc = Document(str(docx_path))
    anchor = None
    for idx, para in enumerate(doc.paragraphs):
        style_name = (para.style.name if para.style else "") or ""
        if style_name == "Heading 1":
            anchor = para
            break
        if idx > 0 and style_name != "Title" and para.text.strip():
            anchor = para
            break

    if anchor is not None:
        _format_docx_abstract_paragraphs(
            make_para_fn=lambda: anchor.insert_paragraph_before(),
            abstract_title=abstract_title,
            abstract_body=abstract_body,
            keywords_text=keywords_text,
            is_vi=is_vi,
        )
    else:
        _format_docx_abstract_paragraphs(
            make_para_fn=lambda: doc.add_paragraph(),
            abstract_title=abstract_title,
            abstract_body=abstract_body,
            keywords_text=keywords_text,
            is_vi=is_vi,
        )
    doc.save(str(docx_path))


def _export_docx_python_fallback(
    *,
    project: Project,
    workspace: WorkspacePaths,
    raw_md: str,
    reference_doc_path: Path,
    citation_style: str = "APA 7th",
) -> tuple[Path, int, list[str]]:
    """Build `output/final_essay.docx` directly via `python-docx` when Pandoc is unavailable."""
    warnings: list[str] = []
    doc = Document(str(reference_doc_path))
    doc.core_properties.author = APP_NAME
    doc.core_properties.title = project.title

    # Remove empty starter paragraphs if any
    for para in list(doc.paragraphs):
        if not para.text.strip():
            p_elem = para._element
            p_elem.getparent().remove(p_elem)

    bib_text = (
        workspace.references_bib.read_text(encoding="utf-8")
        if workspace.references_bib.is_file()
        else ""
    )
    parsed_bib = parse_bibtex_entries(bib_text)
    bib_by_key: dict[str, dict[str, object]] = {
        str(entry["cite_key"]): entry for entry in parsed_bib
    }
    ieee_index_map: dict[str, int] = {
        str(entry["cite_key"]): idx for idx, entry in enumerate(parsed_bib, start=1)
    }

    is_vi = project.language == "vi"
    abs_title, abs_body, abs_keywords, md_for_body = extract_abstract_block(raw_md)
    abstract_rendered = False

    lines = md_for_body.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    n = len(lines)
    i = 0
    saw_references_heading = False
    embedded_images = 0

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        # Fenced code block
        fence_match = _FENCE_LINE_RE.match(line)
        if fence_match:
            marker = fence_match.group(2)
            fence_char = marker[0]
            fence_len = len(marker)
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
            p = doc.add_paragraph()
            run = p.add_run("\n".join(code_lines))
            run.font.name = "DejaVu Sans Mono"
            run.font.size = Pt(9.5)
            continue

        # Headings
        heading_match = _HEADING_RE.match(stripped)
        if heading_match:
            if _REF_HEADING_RE.match(stripped):
                saw_references_heading = True
            level = min(4, len(heading_match.group(1)))
            heading_text = _HEADING_ATTR_RE.sub(r"\1", heading_match.group(2).strip()).strip()
            if level == 1:
                doc.add_heading(heading_text, level=0)
                if abs_body and not abstract_rendered:
                    _format_docx_abstract_paragraphs(
                        make_para_fn=lambda: doc.add_paragraph(),
                        abstract_title=abs_title,
                        abstract_body=abs_body,
                        keywords_text=abs_keywords,
                        is_vi=is_vi,
                    )
                    abstract_rendered = True
            else:
                if abs_body and not abstract_rendered:
                    _format_docx_abstract_paragraphs(
                        make_para_fn=lambda: doc.add_paragraph(),
                        abstract_title=abs_title,
                        abstract_body=abs_body,
                        keywords_text=abs_keywords,
                        is_vi=is_vi,
                    )
                    abstract_rendered = True
                doc.add_heading(heading_text, level=level - 1)
            i += 1
            continue

        # Horizontal rule
        if _HR_RE.match(stripped):
            i += 1
            continue

        # Standalone image
        img_match = _STANDALONE_IMAGE_RE.match(line)
        if img_match:
            alt_text = (img_match.group(1) or "").strip()
            raw_path = (img_match.group(2) or img_match.group(3) or "").strip()
            disk_path = _resolve_asset_on_disk(raw_path, workspace)
            if disk_path is not None:
                try:
                    img_para = doc.add_paragraph()
                    img_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    run = img_para.add_run()
                    run.add_picture(str(disk_path), width=Inches(5.4))
                    embedded_images += 1
                    if alt_text:
                        cap_style = "Caption" if "Caption" in doc.styles else None
                        cap_para = doc.add_paragraph(style=cap_style)
                        cap_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        cap_run = cap_para.add_run(alt_text)
                        cap_run.italic = True
                except Exception as exc:
                    warnings.append(f"Could not embed image '{raw_path}': {exc}")
            else:
                warnings.append(f"Image asset not found on disk: '{raw_path}'.")
            i += 1
            continue

        # Markdown pipe table
        if "|" in line and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1]):
            headers = _split_markdown_table_row(line)
            col_count = max(1, len(headers))
            col_aligns = _parse_table_alignments(lines[i + 1], col_count)
            i += 2
            body_rows: list[list[str]] = []
            while i < n and lines[i].strip() and "|" in lines[i]:
                cells = _split_markdown_table_row(lines[i])
                while len(cells) < col_count:
                    cells.append("")
                body_rows.append(cells[:col_count])
                i += 1

            table = doc.add_table(rows=1 + len(body_rows), cols=col_count)
            table.style = "Table Grid" if "Table Grid" in doc.styles else table.style
            for c_idx, h_text in enumerate(headers):
                cell = table.rows[0].cells[c_idx]
                _set_cell_shading(cell, "F1F5F9")
                _set_cell_margins(cell)
                cell_p = cell.paragraphs[0]
                cell_p.alignment = col_aligns[c_idx]
                cell_p.paragraph_format.space_before = Pt(2)
                cell_p.paragraph_format.space_after = Pt(2)
                _add_inline_runs_to_paragraph(
                    cell_p,
                    h_text,
                    bib_by_key,
                    citation_style=citation_style,
                    ieee_index_map=ieee_index_map,
                    force_bold=True,
                )
            for r_idx, row_cells in enumerate(body_rows, start=1):
                for c_idx, cell_text in enumerate(row_cells):
                    cell = table.rows[r_idx].cells[c_idx]
                    if r_idx % 2 == 0:
                        _set_cell_shading(cell, "F8FAFC")
                    _set_cell_margins(cell)
                    cell_p = cell.paragraphs[0]
                    cell_p.alignment = col_aligns[c_idx]
                    cell_p.paragraph_format.space_before = Pt(2)
                    cell_p.paragraph_format.space_after = Pt(2)
                    _add_inline_runs_to_paragraph(
                        cell_p,
                        cell_text,
                        bib_by_key,
                        citation_style=citation_style,
                        ieee_index_map=ieee_index_map,
                    )
            spacer = doc.add_paragraph()
            spacer.paragraph_format.space_before = Pt(0)
            spacer.paragraph_format.space_after = Pt(4)
            continue

        # Blockquote
        bq_match = _BLOCKQUOTE_RE.match(line)
        if bq_match:
            bq_lines: list[str] = []
            while i < n:
                m = _BLOCKQUOTE_RE.match(lines[i])
                if not m:
                    break
                bq_lines.append(m.group(1).strip())
                i += 1
            q_style = "Quote" if "Quote" in doc.styles else None
            q_para = doc.add_paragraph(style=q_style)
            _add_inline_runs_to_paragraph(
                q_para,
                " ".join(p for p in bq_lines if p),
                bib_by_key,
                citation_style=citation_style,
                ieee_index_map=ieee_index_map,
            )
            continue

        # Lists
        list_match = _LIST_ITEM_RE.match(line)
        if list_match:
            while i < n:
                cur = lines[i]
                if not cur.strip():
                    break
                lm = _LIST_ITEM_RE.match(cur)
                if not lm:
                    break
                is_ordered = lm.group(3) is not None
                style_name = "List Number" if is_ordered else "List Bullet"
                p = doc.add_paragraph(
                    style=style_name if style_name in doc.styles else None
                )
                _add_inline_runs_to_paragraph(
                    p,
                    lm.group(4).strip(),
                    bib_by_key,
                    citation_style=citation_style,
                    ieee_index_map=ieee_index_map,
                )
                i += 1
            continue

        # Standard paragraph (strip trailing Pandoc table/caption `{#tbl-...}` attributes)
        para_lines: list[str] = []
        while i < n:
            cur = lines[i]
            cs = cur.strip()
            if (
                not cs
                or _FENCE_LINE_RE.match(cur)
                or _HEADING_RE.match(cs)
                or _HR_RE.match(cs)
                or _STANDALONE_IMAGE_RE.match(cur)
                or _BLOCKQUOTE_RE.match(cur)
                or _LIST_ITEM_RE.match(cur)
                or ("|" in cur and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1]))
            ):
                break
            para_lines.append(cs)
            i += 1

        joined_para = " ".join(para_lines)
        joined_para = re.sub(r"\s*\{#(?:tbl|fig|sec|thm)-[a-z0-9-]+[^}]*\}", "", joined_para).strip()
        p = doc.add_paragraph()
        _add_inline_runs_to_paragraph(
            p,
            joined_para,
            bib_by_key,
            citation_style=citation_style,
            ieee_index_map=ieee_index_map,
        )

    # Append References section from references.bib if not already present in Markdown
    if not saw_references_heading and parsed_bib:
        ref_heading = "Tài liệu tham khảo" if project.language == "vi" else "References"
        doc.add_heading(ref_heading, level=1)
        ordered_refs = (
            parsed_bib
            if citation_style.strip().upper() == "IEEE"
            else sorted(
                parsed_bib,
                key=lambda e: str((e.get("fields") or {}).get("author", "") or e.get("cite_key", "")).lower(),
            )
        )
        for idx_num, entry in enumerate(ordered_refs, start=1):
            _add_formatted_reference_paragraph(
                doc,
                entry,
                citation_style=citation_style,
                index_num=idx_num,
            )

    workspace.output.mkdir(parents=True, exist_ok=True)
    doc.save(str(workspace.final_essay_docx))
    return workspace.final_essay_docx, embedded_images, warnings


def export_docx(
    *,
    project: Project,
    workspace: WorkspacePaths,
    profile: ProfessorProfile | None = None,
    markdown_text: str | None = None,
    reference_doc_path: Path | None = None,
    settings: Settings | None = None,
    force_fallback: bool = False,
    timeout_seconds: int = DEFAULT_EXPORT_TIMEOUT_SECONDS,
) -> DocxExportResult:
    """Export `output/final_essay.md` + `references.bib` + `assets/` to Word `.docx`."""
    cfg = settings or get_settings()
    ref_doc = ensure_academic_reference_docx(reference_doc_path, settings=cfg)
    workspace.output.mkdir(parents=True, exist_ok=True)

    active_profile = _load_profile(workspace, profile)
    raw_md = apply_hierarchical_heading_numbering(
        _load_source_markdown(workspace, markdown_text)
    )
    has_bib = workspace.references_bib.is_file() and bool(
        workspace.references_bib.read_text(encoding="utf-8").strip()
    )
    csl_file = _resolve_csl_file(active_profile.citation_style, cfg)

    warnings: list[str] = []
    pandoc_bin = None if force_fallback else shutil.which("pandoc")
    pandoc_available = bool(shutil.which("pandoc"))
    engine: Literal["pandoc", "python_docx_fallback"] = "python_docx_fallback"
    images_embedded = 0

    if pandoc_bin:
        use_pandoc_citeproc = bool(has_bib and csl_file is not None)
        title_text, body_md = _extract_title_and_preprocess_markdown(
            raw_md,
            fallback_title=project.title,
            strip_top_h1=True,
            strip_references_section=use_pandoc_citeproc,
        )
        body_md = normalize_markdown_asset_paths_to_root(body_md)
        docx_abs_title, docx_abs_body, docx_abs_keywords, body_md = extract_abstract_block(body_md)
        ref_section_title = (
            "Tài liệu tham khảo" if project.language == "vi" else "References"
        )

        # When no explicit `.csl` file is installed locally, Pandoc's built-in citeproc
        # defaults to Chicago author-date `(Author Year)` regardless of `ProfessorProfile.citation_style`.
        # Pre-format inline citations deterministically so APA 7th `(Mankiw, 2021, tr. 18)`,
        # Harvard, Chicago, and IEEE `[1, tr. 18]` always render with exact style fidelity.
        if has_bib and not use_pandoc_citeproc:
            parsed_bib = parse_bibtex_entries(
                workspace.references_bib.read_text(encoding="utf-8")
            )
            bib_by_key = {
                str(entry.get("cite_key", "")): entry
                for entry in parsed_bib
                if entry.get("cite_key")
            }
            ieee_index_map = {
                str(entry.get("cite_key", "")): idx
                for idx, entry in enumerate(parsed_bib, start=1)
                if entry.get("cite_key")
            }

            def _preformat_cite(m: re.Match[str]) -> str:
                return format_inline_citation_text(
                    m.group(0),
                    bib_by_key,
                    citation_style=active_profile.citation_style,
                    ieee_index_map=ieee_index_map,
                )

            body_md = re.sub(r"\[@[^\]\n]+\]", _preformat_cite, body_md)
            has_ref_heading = bool(
                re.search(
                    r"^#{1,3}\s+(?:Tài\s+liệu\s+tham\s+khảo|References|Bibliography)\s*$",
                    body_md,
                    flags=re.IGNORECASE | re.MULTILINE,
                )
            )
            if not has_ref_heading and parsed_bib:
                ordered_refs = (
                    parsed_bib
                    if active_profile.citation_style.strip().upper() == "IEEE"
                    else sorted(
                        parsed_bib,
                        key=lambda e: str(
                            (e.get("fields") or {}).get("author", "")
                            or e.get("cite_key", "")
                        ).lower(),
                    )
                )
                ref_lines = ["", f"## {ref_section_title}", ""]
                for idx_num, entry in enumerate(ordered_refs, start=1):
                    fields = entry.get("fields") or {}
                    author = str(fields.get("author", "") or "Unknown Author").strip()
                    year = str(fields.get("year", "") or "n.d.").strip()
                    title = str(fields.get("title", "") or entry.get("cite_key", "")).strip()
                    venue = str(
                        fields.get("journal")
                        or fields.get("booktitle")
                        or fields.get("publisher")
                        or ""
                    ).strip()
                    if active_profile.citation_style.strip().upper() == "IEEE":
                        line = f"[{idx_num}] {author}, *{title}*, {venue}, {year}." if venue else f"[{idx_num}] {author}, *{title}*, {year}."
                    else:
                        line = f"{author} ({year}). *{title}*. {venue}." if venue else f"{author} ({year}). *{title}*."
                    ref_lines.append(line)
                body_md = body_md.rstrip() + "\n" + "\n".join(ref_lines) + "\n"

        with tempfile.TemporaryDirectory(prefix="scholaragent_pandoc_docx_") as tmp_dir:
            src_md_path = Path(tmp_dir) / "source.md"
            src_md_path.write_text(body_md, encoding="utf-8")

            resource_path = os.pathsep.join(
                [
                    str(workspace.root.resolve()),
                    str(workspace.output.resolve()),
                    str(workspace.assets.resolve()),
                ]
            )
            lua_filter = cfg.theorems_lua_filter_path
            cmd = [
                pandoc_bin,
                str(src_md_path),
                f"--from={PANDOC_MARKDOWN_FROM_FORMAT}",
                "--shift-heading-level-by=-1",
                f"--reference-doc={ref_doc}",
                f"--resource-path={resource_path}",
                "-M",
                f"title={title_text}",
                "-M",
                f"lang={project.language}",
                "-M",
                f"reference-section-title={ref_section_title}",
                "-o",
                str(workspace.final_essay_docx),
            ]
            if lua_filter.is_file():
                cmd.append(f"--lua-filter={lua_filter}")
            if use_pandoc_citeproc:
                cmd.extend(
                    [
                        "--citeproc",
                        f"--bibliography={workspace.references_bib}",
                        f"--csl={csl_file}",
                    ]
                )

            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(workspace.root),
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    check=False,
                )
                if proc.returncode == 0 and workspace.final_essay_docx.is_file():
                    engine = "pandoc"
                    if docx_abs_body:
                        try:
                            _insert_docx_abstract_after_title(
                                workspace.final_essay_docx,
                                abstract_title=docx_abs_title,
                                abstract_body=docx_abs_body,
                                keywords_text=docx_abs_keywords,
                                is_vi=(project.language == "vi"),
                            )
                        except Exception as exc:
                            warnings.append(
                                f"Could not style DOCX Abstract block after Pandoc export: {exc}"
                            )
                    try:
                        parsed_doc = Document(str(workspace.final_essay_docx))
                        images_embedded = len(parsed_doc.inline_shapes)
                    except Exception:
                        images_embedded = 0
                else:
                    err_tail = (proc.stderr or proc.stdout or "").strip()[-800:]
                    warnings.append(
                        f"Pandoc DOCX export failed (falling back to python-docx): {err_tail}"
                    )
            except subprocess.TimeoutExpired:
                warnings.append(
                    f"Pandoc DOCX export timed out after {timeout_seconds}s; falling back to python-docx."
                )
    else:
        if not force_fallback:
            warnings.append(PANDOC_FALLBACK_NOTICE)

    if engine != "pandoc":
        _, images_embedded, fb_warnings = _export_docx_python_fallback(
            project=project,
            workspace=workspace,
            raw_md=raw_md,
            reference_doc_path=ref_doc,
            citation_style=active_profile.citation_style,
        )
        warnings.extend(fb_warnings)

    return DocxExportResult(
        docx_path=str(workspace.final_essay_docx),
        reference_doc_path=str(ref_doc),
        csl_path=str(csl_file) if csl_file is not None else "",
        engine=engine,
        pandoc_available=pandoc_available,
        images_embedded=images_embedded,
        warnings=warnings,
    )
