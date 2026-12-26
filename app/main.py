"""FastAPI entry point for FinEco Agent: 3-Column Dark Slate Web UI, REST API, and SSE streaming."""

from __future__ import annotations

import asyncio
import hmac
import html
import io
import json
import logging
import mimetypes
import re
import shutil
import time
import urllib.parse
import zipfile
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import (
    BackgroundTasks,
    Body,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from app.agents.critic import DEFAULT_MIN_RUBRIC_SCORE, load_critic_logs
from app.agents.outliner import load_outline, save_outline
from app.agents.planner import load_execution_plan
from app.agents.quant_analyst import load_quant_results
from app.agents.researcher import load_stage3_checkpoint
from app.agents.writer import (
    count_words,
    load_draft_section,
    sanitize_humanizer_tells,
    save_draft_section,
)
from app.config import (
    APP_NAME,
    DomainMode,
    Settings,
    WorkspacePaths,
    get_settings,
    get_workspace_paths,
    init_project_workspace,
    load_authoring_skill,
    load_domain_skill,
    load_economics_skill,
    load_humanizer_skill,
    normalize_model_name,
)
from app.database import Database
from app.pipeline.orchestrator import (
    MAX_REVISION_ITERATIONS,
    OutlineValidationError,
    PipelineError,
    PipelineExportResult,
    PipelineOrchestrator,
    PipelineStateError,
    ProjectNotFoundError,
    load_or_init_professor_profile,
)
from app.schemas.pipeline import (
    ChunkSearchResult,
    CriticReport,
    DraftSection,
    Outline,
    OutlineSection,
)
from app.schemas.profile import ProfessorProfile, ProfessorProfilePreset, default_builtin_profile_presets
from app.schemas.project import (
    AssetCatalog,
    FileItem,
    IngestionResult,
    Project,
    ProjectCreate,
    ProjectUpdate,
    SourceMetadata,
    StageStatus,
)
from app.services.compiler import (
    PREVIEW_PAGE_FILENAME_RE,
    TYPST_INSTALL_INSTRUCTIONS,
    assemble_markdown_essay,
    build_or_ensure_preview_manifest,
    compile_typst_pdf_and_svg_sync,
    find_typst_binary,
    render_typst_document,
    run_typst_compile,
)
from app.services.exporters import (
    ensure_academic_reference_docx,
    export_docx,
    export_latex,
    format_inline_citation_text,
)
from app.services.google_docs import (
    DOCX_MIME_TYPE,
    GoogleAuthError,
    GoogleCredentialsMissingError,
    GoogleDocsService,
    GoogleNotConnectedError,
)
from app.services.ingestion import (
    extract_source_metadata_for_file,
    extract_source_metadata_sync,
    generate_source_cite_key,
    ingest_project,
    load_extracted_tables,
    load_source_metadata,
    load_tabular_summaries,
    save_source_metadata,
    upsert_source_bibtex,
)
from app.services.llm_client import (
    LLMClient,
    LLMConfigurationError,
    call_llm_text,
    enrich_model_metadata,
    strip_think_tags,
)
from app.services.memory_manager import MemoryManager
from app.services.research import (
    load_research_notes,
    parse_bibtex_entries,
    save_research_notes,
)
from app.services.supabase_sync import SupabaseStorageClient, SupabaseStorageSync
from app.services.skill_manager import (
    AutoSkillExtractor,
    SkillManager,
    extract_skill_from_edit,
)
from app.services.trace import summarize_project_observability
from app.services.validators import (
    apply_hierarchical_heading_numbering,
    count_prose_words,
    extract_citations_from_markdown,
    extract_image_paths_from_markdown,
    load_valid_bibtex_keys,
    load_valid_local_citations,
    normalize_vietnamese_heading_case,
    resolve_workspace_asset_path,
    strip_english_parenthetical_glosses,
    validate_outline,
)
from app.services.verifier import ProgrammaticVerifier
from app.services.visual_agent import (
    load_asset_catalog,
    replace_project_figure,
    save_asset_catalog,
    upload_custom_figure,
)

logger = logging.getLogger(__name__)

FileKind = Literal["pdf", "pptx", "md", "txt", "xlsx", "csv", "other"]
ExportFormat = Literal["pdf", "md", "bib", "zip", "tex", "latex_zip", "docx"]
SUPPORTED_EXPORT_FORMATS = {"pdf", "md", "bib", "zip", "tex", "latex_zip", "docx"}
SSE_HEARTBEAT_INTERVAL_SECONDS = 10.0

_BIBTEX_ENTRY_START_RE = re.compile(r"@([A-Za-z]+)\s*\{\s*([^,\s{}]+)\s*,")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_LIST_UNORDERED_RE = re.compile(r"^\s*[-*+]\s+(.+)$")
_LIST_ORDERED_RE = re.compile(r"^\s*\d+[.)]\s+(.+)$")
_IMAGE_LINE_RE = re.compile(
    r"^\s*!\[([^\]]*)\]\(([^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\)(?:\s*\{[^{}\n]*\})?\s*$"
)
_TABLE_SEP_RE = re.compile(
    r"^[ \t]*\|?[ \t]*:?-{3,}:?[ \t]*(?:\|[ \t]*:?-{3,}:?[ \t]*)+\|?[ \t]*$"
)
_PANDOC_ATTR_SUFFIX_RE = re.compile(r"\s*\{[^{}\n]+\}\s*$")
_BLOCKQUOTE_RE = re.compile(r"^\s*>\s?(.*)$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_INLINE_MD_RE = re.compile(
    r"(?P<code>`[^`\n]+`)"
    r"|(?P<img_inline>!\[[^\]]*\]\([^)\s]+\))"
    r"|(?P<link>\[[^\]\n]+\]\(https?://[^)\s]+\))"
    r"|(?P<cite>\[[^\[\]\n]*@[A-Za-z][A-Za-z0-9_:-]*[^\[\]\n]*\])"
    r"|(?P<local_cite>\[(?:[^,\[\]]+?,\s*)?(?:(?:Slide|Page|Section|Table)\s+\d+(?:\s*[-–]\s*\d+)?|Sheet\s+['\"]?[^'\"\]]+['\"]?)\])"
    r"|(?P<bold>\*\*[^*\n]+?\*\*)"
    r"|(?P<italic>(?<!\*)\*(?!\s)[^*\n]+?(?<!\s)\*(?!\*))",
    flags=re.IGNORECASE,
)


class RunPipelineRequest(BaseModel):
    """Optional payload for `POST /api/projects/{id}/run`."""

    force_restart: bool = False


class SourceMetadataUpdateRequest(BaseModel):
    """Payload for `PUT /api/projects/{id}/sources/{filename}/metadata`."""

    authors: str = ""
    year: str = ""
    title: str = ""
    publisher_or_journal: str = ""
    source_type: Literal["book", "article", "report", "inbook", "inproceedings", "misc"] = "book"
    cite_key: str | None = None


class DraftUpdateRequest(BaseModel):
    """Payload for `PUT /api/projects/{id}/drafts/{section_id}`."""

    content_md: str


class EditorSaveSectionRequest(BaseModel):
    """Payload for `POST /api/projects/{id}/editor/save-section`."""

    section_id: str
    markdown_content: str


class EditorRefineSelectionRequest(BaseModel):
    """Payload for `POST /api/projects/{id}/editor/refine-selection`."""

    section_id: str = ""
    selected_text: str
    instruction: str


class EditorNormalizeTextRequest(BaseModel):
    """Payload for `POST /api/projects/{id}/editor/normalize-text`."""

    markdown_content: str


class ApproveOutlineRequest(BaseModel):
    """Optional payload for `POST /api/projects/{id}/approve-outline`."""

    outline: Outline | None = None
    force_redraft: bool = False


class AssignFigureRequest(BaseModel):
    """Payload for `POST /api/projects/{id}/outline/assign-figure`."""

    section_id: str
    figure_path: str
    action: Literal["add", "remove"] = "add"


class GoogleDocsExportRequest(BaseModel):
    """Optional payload for `POST /api/projects/{id}/export/google-docs`."""

    create_new: bool = False


class ModelSettingsUpdateRequest(BaseModel):
    """Payload for `PUT /api/settings/models` (supports 9Router Hermes + Gemini Data/Code routing)."""

    model_fast: str | None = None
    model_smart: str | None = None
    model_fallbacks: list[str] | str | None = None
    model_data_code: str | None = None
    model_prose_writer: str | None = None
    prose_writer_base_url: str | None = None
    prose_writer_api_key: str | None = None
    nine_router_base_url: str | None = None
    nine_router_api_key: str | None = None
    hermes_prose_model: str | None = None
    use_9router_for_prose: bool | None = None


class ApprovalDecisionRequest(BaseModel):
    """Payload for `POST /api/projects/{id}/approvals/{approval_id}`."""

    decision: Literal["approved", "rejected"]
    note: str = ""


class MemoryWriteRequest(BaseModel):
    """Payload for `POST /api/projects/{id}/memory`."""

    memory_key: str
    content: str
    scope: Literal["session", "long_term"] = "session"
    category: str = "convention"
    source_ref: str = ""
    reason: str = ""


class ApiKeySettingsUpdateRequest(BaseModel):
    """Payload for `POST /api/settings/api-keys`."""

    gemini_api_keys: str | list[str] | None = None
    openai_compat_base_url: str | None = None
    openai_compat_api_key: str | None = None
    openai_compat_model: str | None = None
    prose_writer_base_url: str | None = None
    prose_writer_api_key: str | None = None
    nine_router_base_url: str | None = None
    nine_router_api_key: str | None = None
    hermes_prose_model: str | None = None
    use_9router_for_prose: bool | None = None


def _detect_file_type(filename: str) -> FileKind:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return "pdf"
    if ext == ".pptx":
        return "pptx"
    if ext == ".md":
        return "md"
    if ext == ".txt":
        return "txt"
    if ext == ".xlsx":
        return "xlsx"
    if ext == ".csv":
        return "csv"
    return "other"


def _sanitize_upload_filename(raw_name: str | None) -> str:
    """Strip directory traversal components from an uploaded filename."""
    clean_name = Path(raw_name or "").name.strip()
    if not clean_name or clean_name in {".", ".."}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename.",
        )
    return clean_name


_EDITOR_CITE_BRACKET_RE = re.compile(
    r"\[[^\[\]\n]*@[A-Za-z][A-Za-z0-9_:-]*[^\[\]\n]*\]"
)
_EDITOR_FIRST_KEY_RE = re.compile(r"@([A-Za-z][A-Za-z0-9_:-]*)")
_EDITOR_PROTECTED_INLINE_RE = re.compile(
    r"`[^`\n]+`|\$\$[^$\n]+\$\$|(?<!\$)\$(?!\$)[^\n$]+?(?<!\$)\$(?!\$)|!\[[^\]]*\]\([^)]+\)|\[[^\[\]\n]*@[A-Za-z][A-Za-z0-9_:-]*[^\[\]\n]*\]"
)


def _split_overused_semicolons(line: str) -> str:
    """Split prose lines with overused semicolon chains (>= 2 `;` outside citations/code/math) into clean sentences."""
    if ";" not in line:
        return line

    placeholders: dict[str, str] = {}

    def _stash(match: re.Match[str]) -> str:
        token = f"__EPROTECT{len(placeholders)}__"
        placeholders[token] = match.group(0)
        return token

    protected = _EDITOR_PROTECTED_INLINE_RE.sub(_stash, line)
    if protected.count(";") < 2:
        return line

    def _cap_after_split(match: re.Match[str]) -> str:
        first_ch = match.group(1)
        return f". {first_ch.upper()}"

    split_text = re.sub(r"\s*;\s+([^\W\d_])", _cap_after_split, protected, flags=re.UNICODE)
    split_text = re.sub(r"\s*;\s+", ". ", split_text)

    for token, original in placeholders.items():
        split_text = split_text.replace(token, original)
    return split_text


def _normalize_editor_markdown(markdown_text: str, *, language: str = "vi") -> str:
    """1-click deterministic text cleanup: Sentence case headings (preserving proper nouns/acronyms),
    strip redundant English parenthetical glosses (when Vietnamese), split overused semicolon chains,
    replace em/en dashes with ` - ` / `-`, and clean AI clichés."""
    if not markdown_text or not markdown_text.strip():
        return markdown_text

    cleaned = sanitize_humanizer_tells(markdown_text)
    if (language or "vi").strip().lower() == "vi":
        cleaned = strip_english_parenthetical_glosses(cleaned, language=language)
    lines = cleaned.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[str] = []
    in_fence = False
    in_display_math = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        if stripped == "$$":
            in_display_math = not in_display_math
            out.append(line)
            continue
        if in_display_math:
            out.append(line)
            continue
        if (
            not stripped
            or stripped.startswith("#")
            or stripped.startswith("![")
            or stripped.startswith(":::")
            or ("|" in line and stripped.startswith("|"))
        ):
            out.append(line)
            continue
        out.append(_split_overused_semicolons(line))

    return "\n".join(out)


def _enforce_preserved_citations(
    original_text: str,
    revised_text: str,
) -> tuple[str, list[str]]:
    """Guarantee that every `[@CiteKey, ...]` citation token in `original_text` survives verbatim in `revised_text`."""
    orig_tokens: list[str] = []
    for tok in _EDITOR_CITE_BRACKET_RE.findall(original_text or ""):
        if tok not in orig_tokens:
            orig_tokens.append(tok)

    if not orig_tokens:
        return revised_text, []

    result = revised_text
    missing: list[str] = []
    for tok in orig_tokens:
        if tok in result:
            continue
        # Check if LLM kept the bare key `[@Key]` but stripped page locator like `, tr. 18`
        key_match = _EDITOR_FIRST_KEY_RE.search(tok)
        upgraded = False
        if key_match:
            cite_key = key_match.group(1)
            bare_re = re.compile(rf"\[[^\[\]\n]*@{re.escape(cite_key)}\b[^\[\]\n]*\]")
            if bare_re.search(result):
                result = bare_re.sub(lambda _m, t=tok: t, result, count=1)
                upgraded = True
        if not upgraded and tok not in result:
            missing.append(tok)

    if missing:
        appendix = " ".join(missing)
        m_end = re.search(r"([.!?…])(\s*)$", result)
        if m_end:
            insert_pos = m_end.start(1)
            result = f"{result[:insert_pos].rstrip()} {appendix}{m_end.group(1)}{m_end.group(2)}"
        else:
            result = f"{result.rstrip()} {appendix}"

    return result, orig_tokens


def _resolve_safe_asset_path(workspace: WorkspacePaths, subpath: str) -> Path:
    """Resolve `subpath` strictly within `workspace.assets`, rejecting path traversal."""
    cleaned = subpath.strip().lstrip("/")
    if not cleaned or ".." in Path(cleaned).parts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid asset path.",
        )
    assets_root = workspace.assets.resolve()
    candidate = (workspace.assets / cleaned).resolve()
    try:
        candidate.relative_to(assets_root)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Asset path escapes workspace assets directory.",
        ) from exc
    return candidate


def _extract_bibtex_blocks(bib_text: str) -> list[dict[str, Any]]:
    """Extract raw BibTeX entry blocks with exact spans and parsed fields."""
    blocks: list[dict[str, Any]] = []
    parsed_map = {entry["cite_key"]: entry for entry in parse_bibtex_entries(bib_text)}
    pos = 0
    length = len(bib_text)

    while pos < length:
        match = _BIBTEX_ENTRY_START_RE.search(bib_text, pos)
        if not match:
            break
        entry_type = match.group(1).lower()
        cite_key = match.group(2).strip()
        if entry_type in {"comment", "preamble", "string"}:
            pos = match.end()
            continue

        open_brace = bib_text.find("{", match.start())
        depth = 0
        idx = open_brace
        end_brace = length - 1
        while idx < length:
            ch = bib_text[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_brace = idx
                    break
            idx += 1

        raw_entry = bib_text[match.start() : end_brace + 1].strip()
        parsed = parsed_map.get(cite_key, {})
        blocks.append(
            {
                "cite_key": cite_key,
                "entry_type": entry_type,
                "fields": parsed.get("fields", {}),
                "doi": parsed.get("doi"),
                "raw": raw_entry,
                "start": match.start(),
                "end": end_brace + 1,
            }
        )
        pos = end_brace + 1

    return blocks


def _delete_bibtex_entry(workspace: WorkspacePaths, cite_key: str) -> bool:
    """Remove a single BibTeX entry from `references.bib` and matching note from `research_notes.json`."""
    target_key = cite_key.strip().lstrip("@")
    removed = False

    if workspace.references_bib.is_file():
        bib_text = workspace.references_bib.read_text(encoding="utf-8")
        blocks = _extract_bibtex_blocks(bib_text)
        kept = [b["raw"] for b in blocks if b["cite_key"] != target_key]
        if len(kept) != len(blocks):
            removed = True
            new_bib = ("\n\n".join(kept).strip() + "\n") if kept else ""
            workspace.references_bib.write_text(new_bib, encoding="utf-8")

    notes = load_research_notes(workspace.research_notes_json)
    filtered_notes = [n for n in notes if n.cite_key != target_key]
    if len(filtered_notes) != len(notes):
        removed = True
        save_research_notes(workspace.research_notes_json, filtered_notes)

    return removed


def _rewrite_asset_url(raw_path: str, project_id: str) -> str:
    """Convert workspace-relative asset links (`../assets/...`, `assets/...`) into API URLs."""
    cleaned = raw_path.strip()
    for prefix in ("../assets/", "./assets/", "assets/"):
        if cleaned.startswith(prefix):
            sub = cleaned[len(prefix) :].lstrip("/")
            return f"/api/projects/{project_id}/assets/{sub}"
    return cleaned


def _split_preview_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _parse_preview_table_aligns(sep_line: str, col_count: int) -> list[str]:
    aligns: list[str] = []
    for cell in _split_preview_table_row(sep_line):
        c = cell.strip()
        if c.startswith(":") and c.endswith(":"):
            aligns.append("text-center")
        elif c.endswith(":"):
            aligns.append("text-right")
        else:
            aligns.append("text-left")
    while len(aligns) < col_count:
        aligns.append("text-left")
    return aligns[:col_count]


def _render_inline_markdown_html(
    text: str,
    project_id: str,
    *,
    bib_entries_by_key: dict[str, dict[str, object]] | None = None,
    citation_style: str = "APA 7th",
    ieee_index_map: dict[str, int] | None = None,
) -> str:
    """Safely render inline Markdown elements (bold, italic, code, formatted citations, links) for A4 Document View."""
    out: list[str] = []
    cursor = 0
    for match in _INLINE_MD_RE.finditer(text):
        start, end = match.span()
        if start > cursor:
            out.append(html.escape(text[cursor:start]))
        kind = match.lastgroup
        token = match.group(0)
        if kind == "code":
            out.append(
                f'<code class="px-1 py-0.5 rounded bg-slate-100 text-slate-800 border border-slate-200 font-mono text-[11px]">{html.escape(token[1:-1])}</code>'
            )
        elif kind == "img_inline":
            m = _IMAGE_LINE_RE.match(token)
            if m:
                alt = html.escape(m.group(1).strip())
                src = html.escape(_rewrite_asset_url(m.group(2).strip(), project_id))
                out.append(
                    f'<img src="{src}" alt="{alt}" class="rounded border border-slate-200 max-h-64 my-2 mx-auto" />'
                )
            else:
                out.append(html.escape(token))
        elif kind == "link":
            idx = token.find("](")
            label = html.escape(token[1:idx])
            url = html.escape(token[idx + 2 : -1])
            out.append(
                f'<a href="{url}" target="_blank" rel="noopener noreferrer" class="text-blue-700 underline hover:text-blue-900">{label}</a>'
            )
        elif kind == "cite":
            display_cite = (
                format_inline_citation_text(
                    token,
                    bib_entries_by_key,
                    citation_style=citation_style,
                    ieee_index_map=ieee_index_map,
                )
                if bib_entries_by_key
                else token
            )
            out.append(
                f'<span class="a4-cite-pill inline-flex items-center px-1.5 py-0.5 mx-0.5 rounded bg-blue-50 border border-blue-200 text-blue-800 font-sans text-[11px] font-medium" title="{html.escape(token)}">{html.escape(display_cite)}</span>'
            )
        elif kind == "local_cite":
            out.append(
                f'<span class="a4-cite-pill inline-flex items-center px-1.5 py-0.5 mx-0.5 rounded bg-blue-50 border border-blue-200 text-blue-800 font-sans text-[11px] font-medium">{html.escape(token)}</span>'
            )
        elif kind == "bold":
            out.append(
                f'<strong class="font-bold text-slate-900">{html.escape(token[2:-2])}</strong>'
            )
        elif kind == "italic":
            out.append(
                f'<em class="italic text-slate-800">{html.escape(token[1:-1])}</em>'
            )
        else:
            out.append(html.escape(token))
        cursor = end

    if cursor < len(text):
        out.append(html.escape(text[cursor:]))
    return "".join(out)


def _render_markdown_preview_html(
    markdown_text: str,
    project_id: str,
    *,
    bib_entries_by_key: dict[str, dict[str, object]] | None = None,
    citation_style: str = "APA 7th",
    ieee_index_map: dict[str, int] | None = None,
) -> str:
    """Convert essay Markdown into a crisp white A4 Document View HTML sheet with styled tables and figures."""
    if not markdown_text.strip():
        return (
            '<div class="flex flex-col items-center justify-center h-full min-h-[300px] text-center px-6 py-12 text-slate-400">'
            '<div class="w-12 h-12 rounded-xl bg-slate-800/80 border border-slate-700 flex items-center justify-center mb-3 text-teal-400">'
            '<svg class="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">'
            '<path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.75" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />'
            "</svg></div>"
            '<p class="text-sm font-medium text-slate-300">No essay preview yet</p>'
            '<p class="text-xs text-slate-500 mt-1 max-w-xs">Run the pipeline and approve the outline to preview the formatted A4 document here.</p>'
            "</div>"
        )

    numbered_markdown = apply_hierarchical_heading_numbering(markdown_text)
    lines = numbered_markdown.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    html_parts: list[str] = [
        '<div class="a4-paper-wrapper py-3 px-2 sm:px-4">',
        '<article class="a4-paper-sheet bg-white text-slate-900 shadow-2xl border border-slate-200 rounded-sm mx-auto px-7 sm:px-10 py-8 sm:py-10 space-y-3.5 text-[13.5px] leading-[1.7] font-serif">',
    ]
    i = 0
    n = len(lines)
    in_references = False

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        # Skip raw fenced div markers (`::: {.theorem ...}` / `:::`) gracefully
        if stripped.startswith(":::"):
            i += 1
            continue

        fence = _FENCE_RE.match(line)
        if fence:
            marker = fence.group(1)
            code_lines: list[str] = []
            i += 1
            while i < n:
                if lines[i].strip().startswith(marker):
                    i += 1
                    break
                code_lines.append(lines[i])
                i += 1
            html_parts.append(
                f'<pre class="p-3 rounded bg-slate-50 border border-slate-200 overflow-x-auto font-mono text-xs text-slate-800"><code>{html.escape(chr(10).join(code_lines))}</code></pre>'
            )
            continue

        heading = _HEADING_RE.match(stripped)
        if heading:
            level = min(6, len(heading.group(1)))
            clean_heading = _PANDOC_ATTR_SUFFIX_RE.sub("", heading.group(2)).strip()
            lower_h = clean_heading.lower()
            if level <= 2 and any(
                k in lower_h
                for k in ("tài liệu tham khảo", "references", "bibliography", "works cited")
            ):
                in_references = True
            elif level <= 2:
                in_references = False
            text = _render_inline_markdown_html(clean_heading, project_id, bib_entries_by_key=bib_entries_by_key, citation_style=citation_style, ieee_index_map=ieee_index_map)
            size_map = {
                1: "text-[20px] font-bold text-slate-950 text-center border-b-2 border-slate-800 pb-3 mb-2 leading-snug",
                2: "text-[16px] font-bold text-slate-900 border-b border-slate-200 pb-1 pt-3 leading-snug",
                3: "text-[14.5px] font-bold text-slate-900 pt-2 leading-snug",
                4: "text-[13.5px] font-semibold italic text-slate-800 pt-1",
                5: "text-[12.5px] font-semibold uppercase tracking-wide text-slate-700",
                6: "text-[12px] font-medium text-slate-600",
            }
            html_parts.append(f'<h{level} class="{size_map[level]}">{text}</h{level}>')
            i += 1
            continue

        # Markdown pipe table -> Styled Academic Table
        if "|" in line and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1]):
            headers = _split_preview_table_row(line)
            col_count = max(1, len(headers))
            aligns = _parse_preview_table_aligns(lines[i + 1], col_count)
            i += 2
            body_rows: list[list[str]] = []
            while i < n and lines[i].strip() and "|" in lines[i]:
                cells = _split_preview_table_row(lines[i])
                while len(cells) < col_count:
                    cells.append("")
                body_rows.append(cells[:col_count])
                i += 1

            th_html = "".join(
                f'<th class="px-3 py-2 border-y-2 border-slate-800 bg-slate-100 font-semibold text-slate-900 text-xs {aligns[c_idx]}">'
                f"{_render_inline_markdown_html(h_text, project_id, bib_entries_by_key=bib_entries_by_key, citation_style=citation_style, ieee_index_map=ieee_index_map)}</th>"
                for c_idx, h_text in enumerate(headers)
            )
            tr_html_list: list[str] = []
            for r_idx, row_cells in enumerate(body_rows):
                bg_cls = "bg-slate-50/70" if r_idx % 2 == 1 else "bg-white"
                tds = "".join(
                    f'<td class="px-3 py-1.5 border-b border-slate-200 text-slate-800 text-xs {aligns[c_idx]}">'
                    f"{_render_inline_markdown_html(c_text, project_id, bib_entries_by_key=bib_entries_by_key, citation_style=citation_style, ieee_index_map=ieee_index_map)}</td>"
                    for c_idx, c_text in enumerate(row_cells)
                )
                tr_html_list.append(f'<tr class="{bg_cls}">{tds}</tr>')

            html_parts.append(
                '<div class="my-4 overflow-x-auto">'
                '<table class="w-full border-collapse font-sans border-b-2 border-slate-800">'
                f"<thead><tr>{th_html}</tr></thead>"
                f"<tbody>{''.join(tr_html_list)}</tbody>"
                "</table></div>"
            )
            continue

        img_match = _IMAGE_LINE_RE.match(line)
        if img_match:
            alt = img_match.group(1).strip()
            src = _rewrite_asset_url(img_match.group(2).strip(), project_id)
            caption_html = (
                f'<figcaption class="text-xs italic text-slate-600 mt-2 text-center font-serif">{html.escape(alt)}</figcaption>'
                if alt
                else ""
            )
            html_parts.append(
                '<figure class="my-4 p-3 rounded bg-slate-50/80 border border-slate-200">'
                f'<img src="{html.escape(src)}" alt="{html.escape(alt)}" class="mx-auto max-h-80 rounded object-contain bg-white" />'
                f"{caption_html}</figure>"
            )
            i += 1
            continue

        bq_match = _BLOCKQUOTE_RE.match(line)
        if bq_match:
            bq_lines: list[str] = []
            while i < n and _BLOCKQUOTE_RE.match(lines[i]):
                bq_lines.append(_BLOCKQUOTE_RE.match(lines[i]).group(1).strip())  # type: ignore[union-attr]
                i += 1
            rendered_bq = _render_inline_markdown_html(" ".join(bq_lines), project_id, bib_entries_by_key=bib_entries_by_key, citation_style=citation_style, ieee_index_map=ieee_index_map)
            html_parts.append(
                f'<blockquote class="border-l-4 border-slate-400 pl-4 py-1.5 my-3 italic text-slate-700 bg-slate-50">{rendered_bq}</blockquote>'
            )
            continue

        if _LIST_UNORDERED_RE.match(line):
            items: list[str] = []
            while i < n and _LIST_UNORDERED_RE.match(lines[i]):
                m = _LIST_UNORDERED_RE.match(lines[i])
                assert m is not None
                items.append(
                    f"<li>{_render_inline_markdown_html(m.group(1), project_id, bib_entries_by_key=bib_entries_by_key, citation_style=citation_style, ieee_index_map=ieee_index_map)}</li>"
                )
                i += 1
            ref_cls = " pl-6 space-y-1.5 text-[12.5px] text-slate-800" if in_references else " list-disc pl-6 space-y-1 text-slate-800"
            html_parts.append(f'<ul class="{ref_cls.strip()}">{"".join(items)}</ul>')
            continue

        if _LIST_ORDERED_RE.match(line):
            items = []
            while i < n and _LIST_ORDERED_RE.match(lines[i]):
                m = _LIST_ORDERED_RE.match(lines[i])
                assert m is not None
                items.append(
                    f"<li>{_render_inline_markdown_html(m.group(1), project_id, bib_entries_by_key=bib_entries_by_key, citation_style=citation_style, ieee_index_map=ieee_index_map)}</li>"
                )
                i += 1
            html_parts.append(
                f'<ol class="list-decimal pl-6 space-y-1 text-slate-800">{"".join(items)}</ol>'
            )
            continue

        para_lines: list[str] = []
        while i < n:
            cur = lines[i]
            cs = cur.strip()
            if (
                not cs
                or cs.startswith(":::")
                or _FENCE_RE.match(cur)
                or _HEADING_RE.match(cs)
                or _IMAGE_LINE_RE.match(cur)
                or _BLOCKQUOTE_RE.match(cur)
                or _LIST_UNORDERED_RE.match(cur)
                or _LIST_ORDERED_RE.match(cur)
                or ("|" in cur and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1]))
            ):
                break
            para_lines.append(cs)
            i += 1

        joined_para = " ".join(para_lines)
        joined_para = re.sub(r"\s*\{#(?:tbl|fig|sec|thm)-[a-z0-9-]+[^}]*\}", "", joined_para).strip()
        p_cls = (
            "pl-6 -indent-6 text-[12.5px] text-slate-800 leading-relaxed"
            if in_references
            else "text-slate-800 text-justify"
        )
        html_parts.append(
            f'<p class="{p_cls}">{_render_inline_markdown_html(joined_para, project_id, bib_entries_by_key=bib_entries_by_key, citation_style=citation_style, ieee_index_map=ieee_index_map)}</p>'
        )

    html_parts.append("</article></div>")
    return "".join(html_parts)


def _build_project_zip_bytes(workspace: WorkspacePaths) -> bytes:
    """Assemble a clean downloadable `.zip` bundle containing deliverables, citations, assets, drafts, and state."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        root_files = [
            (workspace.final_essay_md, "output/final_essay.md"),
            (workspace.final_essay_typ, "output/final_essay.typ"),
            (workspace.final_essay_pdf, "output/final_essay.pdf"),
            (workspace.final_essay_tex, "output/final_essay.tex"),
            (workspace.final_essay_docx, "output/final_essay.docx"),
            (workspace.references_bib, "references.bib"),
        ]
        for disk_path, arcname in root_files:
            if disk_path.is_file():
                zf.write(disk_path, arcname=arcname)

        for folder, prefix in (
            (workspace.assets, "assets"),
            (workspace.drafts, "drafts"),
            (workspace.state, "state"),
        ):
            if not folder.is_dir():
                continue
            for file_path in sorted(folder.rglob("*")):
                if file_path.is_file():
                    rel = file_path.relative_to(folder).as_posix()
                    zf.write(file_path, arcname=f"{prefix}/{rel}")

    return buf.getvalue()


def _collect_project_state_snapshot(
    *,
    project: Project,
    workspace: WorkspacePaths,
    db: Database,
    is_running: bool,
    runs_dir: Path | None = None,
) -> dict[str, Any]:
    """Build a complete resumable UI state snapshot from SQLite + `workspaces/<slug>/`."""
    profile = load_or_init_professor_profile(workspace)
    outline = load_outline(workspace)
    execution_plan = load_execution_plan(workspace)
    research_notes = load_research_notes(workspace.research_notes_json)
    critic_logs = load_critic_logs(workspace)
    asset_catalog = load_asset_catalog(workspace, project_id=project.id)

    # Filter out catalog entries whose files were removed from disk
    existing_assets = [
        asset
        for asset in asset_catalog.assets
        if (workspace.root / asset.relative_path).is_file()
    ]
    asset_catalog = AssetCatalog(project_id=project.id, assets=existing_assets)

    bib_text = (
        workspace.references_bib.read_text(encoding="utf-8")
        if workspace.references_bib.is_file()
        else ""
    )
    bibtex_entries = [
        {
            "cite_key": b["cite_key"],
            "entry_type": b["entry_type"],
            "fields": b["fields"],
            "doi": b["doi"],
            "raw": b["raw"],
        }
        for b in _extract_bibtex_blocks(bib_text)
    ]

    latest_report_by_section: dict[str, CriticReport] = {}
    for report in critic_logs:
        prev = latest_report_by_section.get(report.section_id)
        if prev is None or report.iteration >= prev.iteration:
            latest_report_by_section[report.section_id] = report

    # Assemble per-section cards from outline + drafts/sec_*.md
    drafts_payload: list[dict[str, Any]] = []
    seen_section_ids: set[str] = set()
    if outline is not None:
        for sec in outline.sections:
            seen_section_ids.add(sec.id)
            content_md = load_draft_section(workspace, sec.id) or ""
            bib_keys, local_refs = (
                extract_citations_from_markdown(content_md) if content_md else ([], [])
            )
            figs = extract_image_paths_from_markdown(content_md) if content_md else []
            latest_rep = latest_report_by_section.get(sec.id)
            if latest_rep is not None:
                sec_status = (
                    "approved"
                    if (
                        latest_rep.deterministic_passed
                        and latest_rep.rubric_score >= DEFAULT_MIN_RUBRIC_SCORE
                    )
                    else (
                        "failed"
                        if latest_rep.iteration >= MAX_REVISION_ITERATIONS
                        else "revising"
                    )
                )
            elif content_md:
                sec_status = "drafting"
            else:
                sec_status = "pending"

            drafts_payload.append(
                {
                    "section_id": sec.id,
                    "title": sec.title,
                    "target_words": sec.target_words,
                    "content_md": content_md,
                    "word_count": count_words(content_md) if content_md else 0,
                    "cite_keys_used": [*bib_keys, *local_refs]
                    if content_md
                    else list(sec.assigned_cite_keys),
                    "figures_used": figs if content_md else list(sec.assigned_figures),
                    "iteration": latest_rep.iteration if latest_rep else 0,
                    "rubric_score": latest_rep.rubric_score if latest_rep else None,
                    "deterministic_passed": (
                        latest_rep.deterministic_passed if latest_rep else None
                    ),
                    "style_passed": latest_rep.style_passed if latest_rep else None,
                    "status": sec_status,
                }
            )

    if workspace.drafts.is_dir():
        for draft_file in sorted(workspace.drafts.glob("*.md")):
            sec_id = draft_file.stem
            if sec_id in seen_section_ids:
                continue
            content_md = draft_file.read_text(encoding="utf-8").strip()
            bib_keys, local_refs = extract_citations_from_markdown(content_md)
            figs = extract_image_paths_from_markdown(content_md)
            latest_rep = latest_report_by_section.get(sec_id)
            drafts_payload.append(
                {
                    "section_id": sec_id,
                    "title": sec_id,
                    "target_words": 0,
                    "content_md": content_md,
                    "word_count": count_words(content_md),
                    "cite_keys_used": [*bib_keys, *local_refs],
                    "figures_used": figs,
                    "iteration": latest_rep.iteration if latest_rep else 1,
                    "rubric_score": latest_rep.rubric_score if latest_rep else None,
                    "deterministic_passed": (
                        latest_rep.deterministic_passed if latest_rep else None
                    ),
                    "style_passed": latest_rep.style_passed if latest_rep else None,
                    "status": "approved"
                    if latest_rep and latest_rep.deterministic_passed
                    else "drafting",
                }
            )

    # Preview Markdown (final essay if assembled, else joined drafts)
    if workspace.final_essay_md.is_file():
        preview_markdown = apply_hierarchical_heading_numbering(
            workspace.final_essay_md.read_text(encoding="utf-8")
        )
    else:
        non_empty_drafts = [d["content_md"] for d in drafts_payload if d["content_md"]]
        preview_markdown = apply_hierarchical_heading_numbering(
            "\n\n".join(non_empty_drafts)
        )

    # Compute Critic Audit Summary Bar metrics
    valid_bib_keys = load_valid_bibtex_keys(workspace.references_bib)
    valid_local_refs = load_valid_local_citations(db, project.id)
    citations_verified = 0
    citations_total = 0

    if preview_markdown.strip():
        used_bib, used_local = extract_citations_from_markdown(preview_markdown)
        citations_total = len(used_bib) + len(used_local)
        for key in used_bib:
            if key in valid_bib_keys:
                citations_verified += 1
        for ref in used_local:
            norm = re.sub(r"\s+", " ", ref.strip()).lower()
            loc_only = norm.split(",", 1)[-1].strip()
            if norm in valid_local_refs or loc_only in valid_local_refs:
                citations_verified += 1
    elif outline is not None:
        assigned = {
            k.strip().lstrip("@")
            for sec in outline.sections
            for k in sec.assigned_cite_keys
            if k.strip()
        }
        citations_total = len(assigned)
        for key in assigned:
            norm = re.sub(r"\s+", " ", key.strip()).lower()
            loc_only = norm.split(",", 1)[-1].strip()
            if (
                key in valid_bib_keys
                or norm in valid_local_refs
                or loc_only in valid_local_refs
            ):
                citations_verified += 1
    elif bibtex_entries:
        citations_total = len(bibtex_entries)
        citations_verified = len(bibtex_entries)

    latest_reports = list(latest_report_by_section.values())
    rubric_match: int | None = (
        round(sum(r.rubric_score for r in latest_reports) / len(latest_reports))
        if latest_reports
        else None
    )
    style_passed: bool | None = (
        all(r.deterministic_passed and r.style_passed for r in latest_reports)
        if latest_reports
        else None
    )

    events = db.list_stage_events(project_id=project.id, after_id=0, limit=300)
    typst_available = bool(shutil.which("typst"))
    pending_approvals = db.list_approval_gates(project.id, status_filter="pending")
    effective_runs_dir = runs_dir or get_settings().resolved_runs_dir
    observability = summarize_project_observability(
        runs_dir=effective_runs_dir,
        project_id=project.id,
        pending_approvals_count=len(pending_approvals),
    )

    stage3_ckpt = load_stage3_checkpoint(workspace)
    preview_manifest = build_or_ensure_preview_manifest(
        workspace,
        project_id=project.id,
    )
    return {
        "project": project.model_dump(mode="json"),
        "profile": profile.model_dump(mode="json"),
        "outline": outline.model_dump(mode="json") if outline is not None else None,
        "execution_plan": (
            execution_plan.model_dump(mode="json")
            if execution_plan is not None
            else None
        ),
        "stage3_checkpoint": (
            {
                "processed_candidates": stage3_ckpt.processed_candidates,
                "total_candidates": stage3_ckpt.total_candidates,
                "completed": stage3_ckpt.completed,
                "updated_at": stage3_ckpt.updated_at,
            }
            if stage3_ckpt is not None
            else None
        ),
        "research_notes": [n.model_dump(mode="json") for n in research_notes],
        "bibtex_entries": bibtex_entries,
        "asset_catalog": asset_catalog.model_dump(mode="json"),
        "tabular_summaries": load_tabular_summaries(workspace),
        "extracted_tables": load_extracted_tables(workspace),
        "quant_results": (
            qr.model_dump(mode="json")
            if (qr := load_quant_results(workspace)) is not None
            else None
        ),
        "source_metadata": {
            fname: meta.model_dump(mode="json")
            for fname, meta in load_source_metadata(workspace).items()
        },
        "drafts": drafts_payload,
        "critic_logs": [r.model_dump(mode="json") for r in critic_logs],
        "events": events,
        "preview_markdown": preview_markdown,
        "preview": preview_manifest,
        "exports": {
            "pdf": workspace.final_essay_pdf.is_file(),
            "md": workspace.final_essay_md.is_file(),
            "bib": workspace.references_bib.is_file()
            and bool(workspace.references_bib.read_text(encoding="utf-8").strip()),
            "typ": workspace.final_essay_typ.is_file(),
            "tex": workspace.final_essay_tex.is_file(),
            "latex_zip": workspace.latex_overleaf_zip.is_file(),
            "docx": workspace.final_essay_docx.is_file(),
        },
        "typst_available": typst_available,
        "typst_install_instructions": TYPST_INSTALL_INSTRUCTIONS,
        "pandoc_available": bool(shutil.which("pandoc")),
        "xelatex_available": bool(shutil.which("xelatex")),
        "running": is_running,
        "audit_summary": {
            "citations_verified": citations_verified,
            "citations_total": citations_total,
            "rubric_match": rubric_match,
            "style_passed": style_passed,
        },
        "observability": observability,
        "pending_approvals": pending_approvals,
    }


def create_app(
    settings: Settings | None = None,
    db: Database | None = None,
    orchestrator: PipelineOrchestrator | None = None,
    google_docs_service: GoogleDocsService | None = None,
    llm_client: LLMClient | None = None,
    nine_router_http_client: Any | None = None,
    storage_sync: SupabaseStorageSync | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    cfg = settings or get_settings()
    database = db or Database(cfg.resolved_database_path)
    if storage_sync is not None:
        active_storage_sync = storage_sync
    elif cfg.has_supabase_sync_config:
        supa_client = SupabaseStorageClient(
            supabase_url=cfg.resolved_supabase_url,
            service_role_key=cfg.supabase_service_role_key,
            bucket=cfg.supabase_bucket,
        )
        active_storage_sync = SupabaseStorageSync(
            db_path=cfg.resolved_database_path,
            workspaces_dir=cfg.resolved_workspaces_dir,
            client=supa_client,
            prefix=cfg.supabase_prefix,
            db_key_name=cfg.supabase_db_key,
            workspace_folder=cfg.supabase_workspace_folder,
            sync_interval_sec=cfg.supabase_sync_interval_sec,
        )
    else:
        active_storage_sync = SupabaseStorageSync(
            db_path=cfg.resolved_database_path,
            workspaces_dir=cfg.resolved_workspaces_dir,
            client=None,
            prefix=cfg.supabase_prefix,
            db_key_name=cfg.supabase_db_key,
            workspace_folder=cfg.supabase_workspace_folder,
            sync_interval_sec=cfg.supabase_sync_interval_sec,
        )
    active_orchestrator = orchestrator or PipelineOrchestrator(
        db=database,
        settings=cfg,
        llm=llm_client,
        workspaces_dir=cfg.resolved_workspaces_dir,
    )
    if llm_client is not None:
        model_discovery_client: Any = llm_client
    elif hasattr(active_orchestrator.llm, "list_available_models"):
        model_discovery_client = active_orchestrator.llm
    else:
        model_discovery_client = LLMClient(settings=cfg)
    active_google_docs = google_docs_service or GoogleDocsService(settings=cfg)
    running_tasks: dict[str, asyncio.Task[Any]] = {}

    def _sync_runtime_model_settings(
        *,
        model_fast: str | None = None,
        model_smart: str | None = None,
        model_fallbacks: str | Sequence[str] | None = None,
        model_data_code: str | None = None,
        model_prose_writer: str | None = None,
        prose_writer_base_url: str | None = None,
        prose_writer_api_key: str | None = None,
        nine_router_base_url: str | None = None,
        nine_router_api_key: str | None = None,
        hermes_prose_model: str | None = None,
        use_9router_for_prose: bool | str | None = None,
    ) -> dict[str, Any]:
        snapshot = cfg.apply_model_overrides(
            model_fast=model_fast,
            model_smart=model_smart,
            model_fallbacks=model_fallbacks,
            model_data_code=model_data_code,
            model_prose_writer=model_prose_writer,
            prose_writer_base_url=prose_writer_base_url,
            prose_writer_api_key=prose_writer_api_key,
            nine_router_base_url=nine_router_base_url,
            nine_router_api_key=nine_router_api_key,
            hermes_prose_model=hermes_prose_model,
            use_9router_for_prose=use_9router_for_prose,
        )
        seen_ids = {id(cfg)}
        for candidate_settings in (
            getattr(active_orchestrator, "settings", None),
            getattr(active_orchestrator.llm, "settings", None),
            getattr(model_discovery_client, "settings", None),
        ):
            if (
                isinstance(candidate_settings, Settings)
                and id(candidate_settings) not in seen_ids
            ):
                candidate_settings.apply_model_overrides(
                    model_fast=model_fast,
                    model_smart=model_smart,
                    model_fallbacks=model_fallbacks,
                    model_data_code=model_data_code,
                    model_prose_writer=model_prose_writer,
                    prose_writer_base_url=prose_writer_base_url,
                    prose_writer_api_key=prose_writer_api_key,
                    nine_router_base_url=nine_router_base_url,
                    nine_router_api_key=nine_router_api_key,
                    hermes_prose_model=hermes_prose_model,
                    use_9router_for_prose=use_9router_for_prose,
                )
                seen_ids.add(id(candidate_settings))
        return snapshot

    def _sync_runtime_api_key_settings(
        *,
        gemini_api_keys: str | Sequence[str] | None = None,
        openai_compat_base_url: str | None = None,
        openai_compat_api_key: str | None = None,
        openai_compat_model: str | None = None,
        prose_writer_base_url: str | None = None,
        prose_writer_api_key: str | None = None,
        nine_router_base_url: str | None = None,
        nine_router_api_key: str | None = None,
        hermes_prose_model: str | None = None,
        use_9router_for_prose: bool | str | None = None,
        override_empty: bool = False,
    ) -> dict[str, Any]:
        cfg.apply_api_key_overrides(
            gemini_api_keys=gemini_api_keys,
            openai_compat_base_url=openai_compat_base_url,
            openai_compat_api_key=openai_compat_api_key,
            openai_compat_model=openai_compat_model,
            prose_writer_base_url=prose_writer_base_url,
            prose_writer_api_key=prose_writer_api_key,
            nine_router_base_url=nine_router_base_url,
            nine_router_api_key=nine_router_api_key,
            hermes_prose_model=hermes_prose_model,
            use_9router_for_prose=use_9router_for_prose,
            override_empty=override_empty,
        )
        seen_ids = {id(cfg)}
        for candidate_settings in (
            getattr(active_orchestrator, "settings", None),
            getattr(active_orchestrator.llm, "settings", None),
            getattr(model_discovery_client, "settings", None),
        ):
            if (
                isinstance(candidate_settings, Settings)
                and id(candidate_settings) not in seen_ids
            ):
                candidate_settings.apply_api_key_overrides(
                    gemini_api_keys=gemini_api_keys,
                    openai_compat_base_url=openai_compat_base_url,
                    openai_compat_api_key=openai_compat_api_key,
                    openai_compat_model=openai_compat_model,
                    prose_writer_base_url=prose_writer_base_url,
                    prose_writer_api_key=prose_writer_api_key,
                    nine_router_base_url=nine_router_base_url,
                    nine_router_api_key=nine_router_api_key,
                    hermes_prose_model=hermes_prose_model,
                    use_9router_for_prose=use_9router_for_prose,
                    override_empty=override_empty,
                )
                seen_ids.add(id(candidate_settings))
        for client_obj in (active_orchestrator.llm, model_discovery_client):
            reset_fn = getattr(client_obj, "reset_api_key_state", None)
            if callable(reset_fn):
                reset_fn()
        return cfg.get_api_key_status_dict(
            sqlite_overrides=database.get_api_key_settings()
        )

    def _hydrate_persisted_settings() -> None:
        database.init_db()
        persisted_models = database.get_model_overrides()
        if persisted_models:
            _sync_runtime_model_settings(
                model_fast=persisted_models.get("model_fast"),
                model_smart=persisted_models.get("model_smart"),
                model_fallbacks=persisted_models.get("model_fallbacks"),
                model_data_code=persisted_models.get("model_data_code"),
                model_prose_writer=persisted_models.get("model_prose_writer"),
                prose_writer_base_url=persisted_models.get("prose_writer_base_url"),
                nine_router_base_url=persisted_models.get("nine_router_base_url"),
                nine_router_api_key=persisted_models.get("nine_router_api_key"),
                hermes_prose_model=persisted_models.get("hermes_prose_model"),
                use_9router_for_prose=persisted_models.get("use_9router_for_prose"),
            )
        persisted_api_keys = database.get_api_key_settings()
        if persisted_api_keys:
            _sync_runtime_api_key_settings(
                gemini_api_keys=persisted_api_keys.get("gemini_api_keys"),
                openai_compat_base_url=persisted_api_keys.get("openai_compat_base_url"),
                openai_compat_api_key=persisted_api_keys.get("openai_compat_api_key"),
                openai_compat_model=persisted_api_keys.get("openai_compat_model"),
                prose_writer_base_url=persisted_api_keys.get("prose_writer_base_url"),
                prose_writer_api_key=persisted_api_keys.get("prose_writer_api_key"),
                nine_router_base_url=persisted_api_keys.get("nine_router_base_url"),
                nine_router_api_key=persisted_api_keys.get("nine_router_api_key"),
                hermes_prose_model=persisted_api_keys.get("hermes_prose_model"),
                use_9router_for_prose=persisted_api_keys.get("use_9router_for_prose"),
                override_empty=False,
            )

    # Hydrate SQLite settings immediately so priority (SQLite -> .env) works even before ASGI lifespan starts.
    try:
        _hydrate_persisted_settings()
    except Exception as exc:
        logger.warning("Could not eagerly hydrate persisted SQLite settings: %s", exc)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        cfg.resolved_workspaces_dir.mkdir(parents=True, exist_ok=True)
        if active_storage_sync.enabled:
            await asyncio.to_thread(active_storage_sync.restore_all_sync)
        _hydrate_persisted_settings()
        try:
            recovered = database.reconcile_workspaces(cfg.resolved_workspaces_dir)
            if recovered:
                logger.info(
                    "Recovered %d existing workspace project(s) into SQLite: %s",
                    len(recovered),
                    [p.slug for p in recovered],
                )
        except Exception as exc:
            logger.warning("Could not reconcile existing workspaces: %s", exc)
        try:
            ensure_academic_reference_docx(settings=cfg)
        except Exception as exc:
            logger.warning("Could not pre-generate academic_reference.docx: %s", exc)
        if active_storage_sync.enabled:
            active_storage_sync.start_periodic_sync()
        try:
            yield
        finally:
            pending = [t for t in running_tasks.values() if not t.done()]
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            running_tasks.clear()
            if active_storage_sync.enabled:
                await active_storage_sync.stop_and_flush()

    application = FastAPI(
        title=APP_NAME,
        version="1.0.0",
        description="Multi-Agent Finance, Banking, Economics & Business research report platform with Multi-LLM routing, coordinate PDF tables, econometric Python execution, and Bull-vs-Bear debate.",
        lifespan=lifespan,
    )

    application.state.settings = cfg
    application.state.db = database
    application.state.orchestrator = active_orchestrator
    application.state.llm_client = model_discovery_client
    application.state.google_docs_service = active_google_docs
    application.state.running_tasks = running_tasks
    application.state.storage_sync = active_storage_sync

    @application.middleware("http")
    async def owner_access_key_middleware(request: Request, call_next: Any) -> Response:
        expected_key = cfg.resolved_app_access_key
        if (
            not expected_key
            or request.method == "OPTIONS"
            or not request.url.path.startswith("/api/")
            or request.url.path == "/api/auth/google/callback"
        ):
            return await call_next(request)

        provided = ""
        auth_header = request.headers.get("authorization", "").strip()
        if auth_header.lower().startswith("bearer "):
            provided = auth_header[7:].strip()
        if not provided:
            provided = request.headers.get("x-access-key", "").strip()
        if not provided:
            provided = request.query_params.get("access_key", "").strip()

        if not provided or not hmac.compare_digest(provided, expected_key):
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Owner access key required."},
            )
        return await call_next(request)

    @application.middleware("http")
    async def storage_post_write_sync_middleware(request: Request, call_next: Any) -> Response:
        response = await call_next(request)
        if (
            active_storage_sync.enabled
            and request.method in {"POST", "PUT", "PATCH", "DELETE"}
            and request.url.path.startswith("/api/")
            and request.url.path != "/api/storage/sync"
            and response.status_code < 400
        ):
            active_storage_sync.schedule_sync(delay_sec=2.0)
        return response

    # Register CORSMiddleware LAST so it wraps auth & sync middlewares (ensuring CORS headers even on 401).
    cors_origins = cfg.resolved_cors_origins
    if cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=["Content-Disposition"],
        )

    cfg.static_dir.mkdir(parents=True, exist_ok=True)
    application.mount(
        "/static", StaticFiles(directory=str(cfg.static_dir)), name="static"
    )
    templates = Jinja2Templates(directory=str(cfg.templates_dir))

    def _rebuild_essay_artifacts_sync(
        project: Project,
        workspace: WorkspacePaths,
    ) -> dict[str, Any]:
        """Deterministically re-assemble `final_essay.md`, `.typ`, `.pdf` (if typst available), and `.docx` with 0 LLM calls."""
        outline = load_outline(workspace)
        profile = load_or_init_professor_profile(workspace)
        research_notes = load_research_notes(workspace.research_notes_json)

        drafts: list[DraftSection] = []
        if outline is not None:
            for sec in outline.sections:
                md_text = load_draft_section(workspace, sec.id)
                if md_text:
                    drafts.append(
                        DraftSection(
                            section_id=sec.id,
                            title=sec.title,
                            content_md=md_text,
                            word_count=count_words(md_text),
                        )
                    )
        if not drafts and workspace.drafts.is_dir():
            fallback_sections: list[OutlineSection] = []
            for draft_file in sorted(workspace.drafts.glob("*.md")):
                sec_id = draft_file.stem
                md_text = draft_file.read_text(encoding="utf-8").strip()
                if not md_text:
                    continue
                first_h = next(
                    (
                        ln.lstrip("#").strip()
                        for ln in md_text.splitlines()
                        if ln.lstrip().startswith("#")
                    ),
                    sec_id,
                )
                fallback_sections.append(
                    OutlineSection(id=sec_id, title=first_h, target_words=max(100, count_words(md_text)))
                )
                drafts.append(
                    DraftSection(
                        section_id=sec_id,
                        title=first_h,
                        content_md=md_text,
                        word_count=count_words(md_text),
                    )
                )
            if outline is None and fallback_sections:
                outline = Outline(title=project.title, sections=fallback_sections)

        rebuilt: dict[str, Any] = {
            "md": False,
            "typ": False,
            "pdf": False,
            "svg": False,
            "docx": False,
            "preview": None,
            "warnings": [],
        }
        if not drafts or outline is None:
            return rebuilt

        assemble_markdown_essay(
            project=project,
            outline=outline,
            drafts=drafts,
            research_notes=research_notes,
            workspace=workspace,
            profile=profile,
        )
        rebuilt["md"] = workspace.final_essay_md.is_file()

        try:
            render_typst_document(
                project=project,
                outline=outline,
                profile=profile,
                workspace=workspace,
                settings=cfg,
            )
            rebuilt["typ"] = workspace.final_essay_typ.is_file()
            if rebuilt["typ"] and find_typst_binary() is not None:
                pdf_proc, svg_proc, manifest = compile_typst_pdf_and_svg_sync(
                    workspace.final_essay_typ,
                    workspace.final_essay_pdf,
                    workspace.preview_dir,
                    root_dir=workspace.root,
                    project_id=project.id,
                )
                rebuilt["pdf"] = bool(
                    pdf_proc.returncode == 0 and workspace.final_essay_pdf.is_file()
                )
                rebuilt["svg"] = bool(
                    svg_proc.returncode == 0 and manifest.get("page_count", 0) > 0
                )
                rebuilt["preview"] = manifest
        except Exception as exc:
            logger.warning("Zero-LLM Typst rebuild skipped for %s: %s", project.id, exc)
            rebuilt["warnings"].append(f"Typst rebuild warning: {exc}")

        try:
            export_docx(
                project=project,
                workspace=workspace,
                profile=profile,
                settings=cfg,
            )
            rebuilt["docx"] = workspace.final_essay_docx.is_file()
        except Exception as exc:
            logger.warning("Zero-LLM DOCX rebuild skipped for %s: %s", project.id, exc)
            rebuilt["warnings"].append(f"DOCX rebuild warning: {exc}")

        return rebuilt

    def _require_project(project_id: str) -> tuple[Project, WorkspacePaths]:
        project = database.get_project(project_id)
        if project is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Project not found.",
            )
        workspace = init_project_workspace(
            project.slug,
            workspaces_dir=cfg.resolved_workspaces_dir,
        )
        return project, workspace

    def _is_project_running(project_id: str) -> bool:
        task = running_tasks.get(project_id)
        return task is not None and not task.done()

    def _spawn_pipeline_task(
        project_id: str,
        coro: Any,
    ) -> asyncio.Task[Any]:
        if _is_project_running(project_id):
            coro.close()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Pipeline is already running for this project.",
            )

        async def _runner() -> Any:
            try:
                return await coro
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception(
                    "Background pipeline task failed for project %s: %s",
                    project_id,
                    exc,
                )
                try:
                    current_proj = database.get_project(project_id)
                    if (
                        current_proj is not None
                        and current_proj.stage != StageStatus.FAILED
                    ):
                        failed_at = current_proj.stage
                        database.update_project_stage(
                            project_id,
                            StageStatus.FAILED,
                            failed_stage=failed_at,
                        )
                        err_msg = (
                            f"Pipeline paused unexpectedly at {failed_at.value} due to error: {exc}. "
                            'Click "Resume" in the header to continue from the latest checkpoint.'
                        )
                        active_orchestrator.event_bus.publish(
                            project_id,
                            "log_message",
                            {
                                "message": err_msg,
                                "level": "error",
                                "stage": failed_at.value,
                            },
                        )
                        active_orchestrator.event_bus.publish(
                            project_id,
                            "error",
                            {
                                "stage": StageStatus.FAILED.value,
                                "failed_stage": failed_at.value,
                                "message": str(exc),
                                "status_message": err_msg,
                            },
                        )
                except Exception:
                    logger.exception(
                        "Failed ensuring FAILED state cleanup for project %s.",
                        project_id,
                    )
                return None
            finally:
                current = running_tasks.get(project_id)
                if current is asyncio.current_task():
                    running_tasks.pop(project_id, None)
                if active_storage_sync.enabled:
                    active_storage_sync.schedule_sync(delay_sec=0.5)

        task = asyncio.create_task(_runner(), name=f"pipeline-{project_id}")
        running_tasks[project_id] = task
        return task

    # ------------------------------------------------------------------
    # Web UI & Health Routes
    # ------------------------------------------------------------------

    @application.get("/", response_class=HTMLResponse)
    async def serve_index(request: Request) -> HTMLResponse:
        model_cfg = cfg.get_model_config_dict()
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "app_title": APP_NAME,
                "model_fast": model_cfg["model_fast"],
                "model_smart": model_cfg["model_smart"],
                "model_fallbacks": model_cfg["model_fallbacks"],
                "model_fallbacks_csv": model_cfg["model_fallbacks_csv"],
                "model_data_code": model_cfg["model_data_code"],
                "model_prose_writer": model_cfg["model_prose_writer"],
                "prose_writer_base_url": model_cfg["prose_writer_base_url"],
                "prose_writer_api_key_configured": model_cfg["prose_writer_api_key_configured"],
                "prose_writer_active_provider": model_cfg["prose_writer_active_provider"],
                "nine_router_base_url": model_cfg["nine_router_base_url"],
                "nine_router_api_key": model_cfg["nine_router_api_key"],
                "hermes_prose_model": model_cfg["hermes_prose_model"],
                "use_9router_for_prose": model_cfg["use_9router_for_prose"],
                "typst_available": find_typst_binary() is not None,
            },
        )

    @application.get("/health")
    def health_check() -> dict[str, Any]:
        auth_required = cfg.is_owner_auth_enabled
        payload: dict[str, Any] = {
            "status": "ok",
            "app": APP_NAME,
            "version": "1.0.0",
            "phase": "5",
            "auth_required": auth_required,
            "typst_available": find_typst_binary() is not None,
            "pandoc_available": bool(shutil.which("pandoc")),
            "xelatex_available": bool(shutil.which("xelatex")),
            "storage_sync": (
                {"enabled": active_storage_sync.enabled, "provider": "supabase"}
                if auth_required
                else active_storage_sync.status_dict()
            ),
        }
        if not auth_required:
            payload["model_config"] = cfg.get_model_config_dict()
        return payload

    @application.get("/api/auth/verify")
    def verify_owner_access() -> dict[str, Any]:
        """Verify owner access key (protected by `owner_access_key_middleware`) and return runtime metadata."""
        return {
            "authenticated": True,
            "auth_required": cfg.is_owner_auth_enabled,
            "app": APP_NAME,
            "version": "1.0.0",
            "typst_available": find_typst_binary() is not None,
            "pandoc_available": bool(shutil.which("pandoc")),
            "xelatex_available": bool(shutil.which("xelatex")),
            "model_config": cfg.get_model_config_dict(),
            "storage_sync": active_storage_sync.status_dict(),
        }

    @application.post("/api/storage/sync")
    async def trigger_storage_sync() -> dict[str, Any]:
        """Trigger an immediate Supabase Storage sync of `fineco_agent.db` and `workspace/`."""
        if not active_storage_sync.enabled:
            return {
                "synced": False,
                "reason": "supabase_disabled",
                "status": active_storage_sync.status_dict(),
            }
        result = await asyncio.to_thread(active_storage_sync.sync_all_sync)
        return {**result, "status": active_storage_sync.status_dict()}

    # ------------------------------------------------------------------
    # Dynamic Gemini Model Discovery & Runtime Model Settings
    # ------------------------------------------------------------------

    @application.get("/api/models")
    async def list_gemini_models(
        refresh: bool = Query(default=False),
    ) -> dict[str, Any]:
        active_cfg = cfg.get_model_config_dict()
        try:
            discovered = await model_discovery_client.list_available_models(
                force_refresh=refresh
            )
            return {
                "models": discovered["models"],
                "model_details": discovered["model_details"],
                "cached": discovered["cached"],
                "cache_ttl_seconds": discovered["cache_ttl_seconds"],
                "verified_usable": discovered.get("verified_usable", False),
                "excluded_models": discovered.get("excluded_models", []),
                **active_cfg,
                "active": active_cfg,
                "error": None,
            }
        except LLMConfigurationError as exc:
            logger.warning("Unable to list Gemini models (configuration): %s", exc)
            return {
                "models": [],
                "model_details": [],
                "cached": False,
                "cache_ttl_seconds": int(
                    getattr(model_discovery_client, "model_list_cache_ttl_seconds", 600)
                ),
                **active_cfg,
                "active": active_cfg,
                "error": str(exc),
            }
        except Exception as exc:
            logger.warning("Unable to list Gemini models from API: %s", exc)
            return {
                "models": [],
                "model_details": [],
                "cached": False,
                "cache_ttl_seconds": int(
                    getattr(model_discovery_client, "model_list_cache_ttl_seconds", 600)
                ),
                **active_cfg,
                "active": active_cfg,
                "error": f"Failed to fetch models from Gemini API: {exc}",
            }

    @application.get("/api/models/9router")
    async def list_nine_router_models(
        base_url: str | None = Query(default=None),
        api_key: str | None = Query(default=None),
    ) -> dict[str, Any]:
        """Fetch active OpenAI-compatible models from 9Router (`GET {nine_router_base_url}/models`, timeout 5s), prioritizing Hermes models."""
        resolved_base_url = (
            base_url.strip().rstrip("/")
            if base_url and base_url.strip()
            else cfg.resolved_nine_router_base_url
        )
        resolved_api_key = (
            api_key.strip()
            if api_key and api_key.strip()
            else cfg.resolved_nine_router_api_key
        )
        endpoint = (
            resolved_base_url
            if resolved_base_url.endswith("/models")
            else f"{resolved_base_url}/models"
        )
        headers = {"Authorization": f"Bearer {resolved_api_key}"}

        try:
            if nine_router_http_client is not None:
                resp = await asyncio.wait_for(
                    nine_router_http_client.get(endpoint, headers=headers),
                    timeout=5.0,
                )
            else:
                async with httpx.AsyncClient(timeout=5.0) as http_client:
                    resp = await http_client.get(endpoint, headers=headers)

            if resp.status_code >= 400:
                return {
                    "connected": False,
                    "base_url": resolved_base_url,
                    "models": [],
                    "model_details": [],
                    "hermes_models": [],
                    "active_model": cfg.resolved_hermes_prose_model,
                    "use_9router_for_prose": bool(cfg.use_9router_for_prose),
                    "error": f"9Router returned HTTP {resp.status_code}: {resp.text[:240]}",
                }

            payload = resp.json()
            raw_entries: list[Any] = []
            if isinstance(payload, dict):
                if isinstance(payload.get("data"), list):
                    raw_entries = payload["data"]
                elif isinstance(payload.get("models"), list):
                    raw_entries = payload["models"]
            elif isinstance(payload, list):
                raw_entries = payload

            seen: set[str] = set()
            details: list[dict[str, Any]] = []
            for entry in raw_entries:
                if isinstance(entry, str):
                    mid = entry.strip()
                    owned_by = ""
                    raw_display = None
                    raw_desc = None
                    raw_ctx = None
                elif isinstance(entry, dict):
                    mid = str(entry.get("id") or entry.get("name") or "").strip()
                    owned_by = str(
                        entry.get("owned_by")
                        or entry.get("provider")
                        or entry.get("vendor")
                        or ""
                    ).strip()
                    raw_display = entry.get("display_name") or entry.get("displayName")
                    if not raw_display and entry.get("name") and str(entry.get("name")).strip().lower() != mid.lower():
                        raw_display = entry.get("name")
                    raw_desc = entry.get("description")
                    raw_ctx = (
                        entry.get("context_length")
                        or entry.get("context_window")
                        or entry.get("input_token_limit")
                        or entry.get("inputTokenLimit")
                        or entry.get("max_context_length")
                    )
                else:
                    continue
                if not mid or mid in seen:
                    continue
                seen.add(mid)
                enriched = enrich_model_metadata(
                    mid,
                    display_name=str(raw_display) if raw_display else None,
                    api_description=str(raw_desc) if raw_desc else None,
                    context_length=raw_ctx,
                    owned_by=owned_by,
                )
                enriched["owned_by"] = owned_by
                enriched["is_hermes"] = "hermes" in mid.lower()
                details.append(enriched)

            # Prioritize models containing `hermes` at the top while keeping deterministic order.
            details.sort(key=lambda item: (0 if item["is_hermes"] else 1, item["id"].lower()))
            model_ids = [item["id"] for item in details]
            hermes_ids = [item["id"] for item in details if item["is_hermes"]]
            return {
                "connected": True,
                "base_url": resolved_base_url,
                "models": model_ids,
                "model_details": details,
                "hermes_models": hermes_ids,
                "active_model": cfg.resolved_hermes_prose_model,
                "use_9router_for_prose": bool(cfg.use_9router_for_prose),
                "error": None,
            }
        except Exception as exc:
            logger.warning("Unable to fetch models from 9Router (%s): %s", endpoint, exc)
            return {
                "connected": False,
                "base_url": resolved_base_url,
                "models": [],
                "model_details": [],
                "hermes_models": [],
                "active_model": cfg.resolved_hermes_prose_model,
                "use_9router_for_prose": bool(cfg.use_9router_for_prose),
                "error": f"Unable to connect to 9Router ({resolved_base_url}): {exc}",
            }

    @application.put("/api/settings/models")
    def update_model_settings(payload: ModelSettingsUpdateRequest) -> dict[str, Any]:
        if payload.model_fast is not None and not normalize_model_name(
            payload.model_fast
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="model_fast must not be empty.",
            )
        if payload.model_smart is not None and not normalize_model_name(
            payload.model_smart
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="model_smart must not be empty.",
            )
        if payload.model_data_code is not None and not normalize_model_name(
            payload.model_data_code
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="model_data_code must not be empty.",
            )

        database.save_model_overrides(
            model_fast=payload.model_fast,
            model_smart=payload.model_smart,
            model_fallbacks=payload.model_fallbacks,
            model_data_code=payload.model_data_code,
            model_prose_writer=payload.model_prose_writer,
            prose_writer_base_url=payload.prose_writer_base_url,
            nine_router_base_url=payload.nine_router_base_url,
            nine_router_api_key=payload.nine_router_api_key,
            hermes_prose_model=payload.hermes_prose_model,
            use_9router_for_prose=payload.use_9router_for_prose,
        )
        if (
            payload.prose_writer_api_key is not None
            or payload.prose_writer_base_url is not None
            or payload.nine_router_base_url is not None
            or payload.nine_router_api_key is not None
            or payload.hermes_prose_model is not None
            or payload.use_9router_for_prose is not None
        ):
            database.save_api_key_settings(
                prose_writer_base_url=payload.prose_writer_base_url,
                prose_writer_api_key=payload.prose_writer_api_key,
                nine_router_base_url=payload.nine_router_base_url,
                nine_router_api_key=payload.nine_router_api_key,
                hermes_prose_model=payload.hermes_prose_model,
                use_9router_for_prose=payload.use_9router_for_prose,
            )
        updated = _sync_runtime_model_settings(
            model_fast=payload.model_fast,
            model_smart=payload.model_smart,
            model_fallbacks=payload.model_fallbacks,
            model_data_code=payload.model_data_code,
            model_prose_writer=payload.model_prose_writer,
            prose_writer_base_url=payload.prose_writer_base_url,
            prose_writer_api_key=payload.prose_writer_api_key,
            nine_router_base_url=payload.nine_router_base_url,
            nine_router_api_key=payload.nine_router_api_key,
            hermes_prose_model=payload.hermes_prose_model,
            use_9router_for_prose=payload.use_9router_for_prose,
        )
        return {
            "status": "updated",
            **updated,
        }

    @application.get("/api/settings/status")
    def get_api_key_settings_status() -> dict[str, Any]:
        """Return whether API keys are configured (SQLite priority, `.env` fallback) along with 9Router Hermes config."""
        return cfg.get_api_key_status_dict(
            sqlite_overrides=database.get_api_key_settings()
        )

    @application.post("/api/settings/api-keys")
    def save_api_key_settings_endpoint(
        payload: ApiKeySettingsUpdateRequest,
    ) -> dict[str, Any]:
        """Persist Gemini, 9Router Hermes, and/or OpenAI-compatible settings into SQLite `app_settings` and refresh runtime immediately."""
        database.save_api_key_settings(
            gemini_api_keys=payload.gemini_api_keys,
            openai_compat_base_url=payload.openai_compat_base_url,
            openai_compat_api_key=payload.openai_compat_api_key,
            openai_compat_model=payload.openai_compat_model,
            prose_writer_base_url=payload.prose_writer_base_url,
            prose_writer_api_key=payload.prose_writer_api_key,
            nine_router_base_url=payload.nine_router_base_url,
            nine_router_api_key=payload.nine_router_api_key,
            hermes_prose_model=payload.hermes_prose_model,
            use_9router_for_prose=payload.use_9router_for_prose,
        )
        status_snapshot = _sync_runtime_api_key_settings(
            gemini_api_keys=payload.gemini_api_keys,
            openai_compat_base_url=payload.openai_compat_base_url,
            openai_compat_api_key=payload.openai_compat_api_key,
            openai_compat_model=payload.openai_compat_model,
            prose_writer_base_url=payload.prose_writer_base_url,
            prose_writer_api_key=payload.prose_writer_api_key,
            nine_router_base_url=payload.nine_router_base_url,
            nine_router_api_key=payload.nine_router_api_key,
            hermes_prose_model=payload.hermes_prose_model,
            use_9router_for_prose=payload.use_9router_for_prose,
            override_empty=False,
        )
        return {
            "status": "saved",
            **status_snapshot,
        }

    # ------------------------------------------------------------------
    # Google Docs Local OAuth 2.0 Routes
    # ------------------------------------------------------------------

    @application.get("/api/auth/google/status")
    def google_auth_status() -> dict[str, Any]:
        return active_google_docs.get_status().model_dump(mode="json")

    @application.get("/api/auth/google/connect")
    def google_auth_connect(request: Request) -> Response:
        redirect_uri = active_google_docs.default_redirect_uri
        try:
            auth_url, _state = active_google_docs.create_authorization_url(
                redirect_uri=redirect_uri
            )
        except GoogleCredentialsMissingError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except GoogleAuthError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            ) from exc
        return RedirectResponse(url=auth_url, status_code=status.HTTP_302_FOUND)

    @application.get("/api/auth/google/callback")
    def google_auth_callback(
        code: str | None = Query(default=None),
        state: str | None = Query(default=None),
        error: str | None = Query(default=None),
    ) -> RedirectResponse:
        if error:
            msg = urllib.parse.quote(error)
            return RedirectResponse(
                url=f"/?google_auth=error&message={msg}",
                status_code=status.HTTP_302_FOUND,
            )
        if not code:
            msg = urllib.parse.quote("Missing OAuth authorization code.")
            return RedirectResponse(
                url=f"/?google_auth=error&message={msg}",
                status_code=status.HTTP_302_FOUND,
            )
        try:
            active_google_docs.handle_oauth_callback(code=code, state=state)
        except Exception as exc:
            logger.exception("Google OAuth callback failed: %s", exc)
            msg = urllib.parse.quote(str(exc))
            return RedirectResponse(
                url=f"/?google_auth=error&message={msg}",
                status_code=status.HTTP_302_FOUND,
            )
        return RedirectResponse(
            url="/?google_auth=connected",
            status_code=status.HTTP_302_FOUND,
        )

    @application.post("/api/auth/google/disconnect")
    def google_auth_disconnect() -> dict[str, Any]:
        removed = active_google_docs.disconnect()
        return {"status": "disconnected", "removed": removed}

    # ------------------------------------------------------------------
    # Projects CRUD & Hydrated Workspace State
    # ------------------------------------------------------------------

    def _persist_project_meta(workspace: WorkspacePaths, project: Project) -> None:
        """Persist self-contained project metadata inside `state/project_meta.json` for portable recovery."""
        try:
            workspace.state.mkdir(parents=True, exist_ok=True)
            meta_payload = {
                "id": project.id,
                "slug": project.slug,
                "title": project.title,
                "topic": project.topic,
                "initial_prompt": project.initial_prompt,
                "target_word_count": project.target_word_count,
                "language": project.language,
                "custom_instructions": project.custom_instructions,
                "strict_local_only": bool(project.strict_local_only),
                "stage": project.stage.value,
            }
            (workspace.state / "project_meta.json").write_text(
                json.dumps(meta_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    @application.get("/api/projects", response_model=list[Project])
    def list_projects() -> list[Project]:
        try:
            database.reconcile_workspaces(cfg.resolved_workspaces_dir)
        except Exception as exc:
            logger.warning("Workspace reconciliation skipped: %s", exc)
        return database.list_projects()

    @application.post(
        "/api/projects",
        response_model=Project,
        status_code=status.HTTP_201_CREATED,
    )
    def create_project(payload: ProjectCreate) -> Project:
        project = database.create_project(payload)
        workspace = init_project_workspace(
            project.slug,
            workspaces_dir=cfg.resolved_workspaces_dir,
        )
        default_profile = ProfessorProfile()
        workspace.professor_profile_json.write_text(
            default_profile.model_dump_json(indent=2),
            encoding="utf-8",
        )
        _persist_project_meta(workspace, project)
        return project

    @application.get("/api/projects/{project_id}", response_model=Project)
    def get_project(project_id: str) -> Project:
        project, _ = _require_project(project_id)
        return project

    @application.patch("/api/projects/{project_id}", response_model=Project)
    @application.put("/api/projects/{project_id}", response_model=Project)
    def update_project(project_id: str, payload: ProjectUpdate) -> Project:
        _, workspace = _require_project(project_id)
        updated = database.update_project(
            project_id,
            title=payload.title,
            topic=payload.topic,
            initial_prompt=payload.initial_prompt,
            target_word_count=payload.target_word_count,
            language=payload.language,
            custom_instructions=payload.custom_instructions,
            strict_local_only=payload.strict_local_only,
        )
        if updated is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Project not found.",
            )
        _persist_project_meta(workspace, updated)
        return updated

    @application.delete("/api/projects/{project_id}")
    def delete_project(project_id: str) -> dict[str, str]:
        project = database.get_project(project_id)
        if project is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Project not found.",
            )
        task = running_tasks.pop(project_id, None)
        if task is not None and not task.done():
            task.cancel()

        workspace = get_workspace_paths(
            project.slug,
            workspaces_dir=cfg.resolved_workspaces_dir,
        )
        database.delete_project(project_id)
        if workspace.root.exists():
            shutil.rmtree(workspace.root, ignore_errors=True)
        return {"status": "deleted", "project_id": project_id}

    @application.get("/api/projects/{project_id}/state")
    def get_project_state(project_id: str) -> dict[str, Any]:
        project, workspace = _require_project(project_id)
        return _collect_project_state_snapshot(
            project=project,
            workspace=workspace,
            db=database,
            is_running=_is_project_running(project_id),
            runs_dir=cfg.resolved_runs_dir,
        )

    # ------------------------------------------------------------------
    # Project Source Files, Ingestion & FTS5 Search
    # ------------------------------------------------------------------

    @application.post(
        "/api/projects/{project_id}/files",
        response_model=list[FileItem],
        status_code=status.HTTP_201_CREATED,
    )
    async def upload_project_files(
        project_id: str,
        files: list[UploadFile] = File(...),
    ) -> list[FileItem]:
        _project, workspace = _require_project(project_id)
        uploaded: list[FileItem] = []
        existing_meta_map = load_source_metadata(workspace)

        # Allow at most 1 MODEL_FAST call per newly uploaded file ONLY when metadata lacks author/year/title
        # and an LLM key is configured (tests using mock LLMs or offline workspaces fall back cleanly).
        api_status = cfg.get_api_key_status_dict(
            sqlite_overrides=database.get_api_key_settings()
        )
        metadata_llm = (
            active_orchestrator.llm
            if (llm_client is not None or api_status.get("configured"))
            else None
        )

        for upload in files:
            safe_name = _sanitize_upload_filename(upload.filename)
            content = await upload.read()
            target_path = workspace.inputs / safe_name
            target_path.write_bytes(content)

            item = FileItem(
                filename=safe_name,
                file_type=_detect_file_type(safe_name),
                size_bytes=len(content),
                relative_path=f"inputs/{safe_name}",
            )
            database.add_project_file(project_id, item)
            uploaded.append(item)

            try:
                await extract_source_metadata_for_file(
                    target_path,
                    workspace,
                    llm=metadata_llm,
                    existing=existing_meta_map.get(safe_name),
                    allow_llm=metadata_llm is not None,
                )
            except Exception as exc:
                logger.warning(
                    "Bibliographic metadata extraction failed for %s: %s", safe_name, exc
                )

        return uploaded

    @application.get(
        "/api/projects/{project_id}/sources/{filename}/metadata",
        response_model=SourceMetadata,
    )
    def get_source_metadata(project_id: str, filename: str) -> SourceMetadata:
        _project, workspace = _require_project(project_id)
        safe_name = _sanitize_upload_filename(filename)
        all_meta = load_source_metadata(workspace)
        existing = all_meta.get(safe_name)
        if existing is not None:
            return existing
        file_path = workspace.inputs / safe_name
        if not file_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Source file '{safe_name}' not found.",
            )
        return extract_source_metadata_sync(file_path, workspace)

    @application.put(
        "/api/projects/{project_id}/sources/{filename}/metadata",
        response_model=SourceMetadata,
    )
    def update_source_metadata(
        project_id: str,
        filename: str,
        payload: SourceMetadataUpdateRequest,
    ) -> SourceMetadata:
        project, workspace = _require_project(project_id)
        safe_name = _sanitize_upload_filename(filename)
        all_meta = load_source_metadata(workspace)
        existing = all_meta.get(safe_name)
        file_path = workspace.inputs / safe_name
        if existing is None and not file_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Source file '{safe_name}' not found.",
            )

        existing_keys: set[str] = set()
        if workspace.references_bib.is_file():
            for entry in parse_bibtex_entries(
                workspace.references_bib.read_text(encoding="utf-8")
            ):
                ck = str(entry.get("cite_key", "")).strip()
                if ck:
                    existing_keys.add(ck)
        if existing and existing.cite_key in existing_keys:
            existing_keys.discard(existing.cite_key)

        clean_authors = " ".join(payload.authors.split()).strip() or (
            existing.authors if existing else "Unknown Author"
        )
        clean_year = " ".join(payload.year.split()).strip()
        clean_title = " ".join(payload.title.split()).strip() or (
            existing.title if existing else Path(safe_name).stem
        )
        clean_pub = " ".join(payload.publisher_or_journal.split()).strip()

        requested_key = (
            re.sub(r"[^A-Za-z0-9_:-]+", "", payload.cite_key.strip())
            if payload.cite_key
            else ""
        )
        if requested_key and requested_key not in existing_keys:
            cite_key = requested_key
        elif existing and existing.cite_key and existing.authors == clean_authors and existing.year == clean_year:
            cite_key = existing.cite_key
        else:
            cite_key = generate_source_cite_key(
                authors=clean_authors,
                year=clean_year,
                title=clean_title,
                filename=safe_name,
                existing_keys=existing_keys,
            )

        updated = SourceMetadata(
            filename=safe_name,
            cite_key=cite_key,
            authors=clean_authors,
            year=clean_year,
            title=clean_title,
            publisher_or_journal=clean_pub,
            source_type=payload.source_type,
            llm_extracted=existing.llm_extracted if existing else False,
        )
        old_key = existing.cite_key if existing and existing.cite_key != cite_key else None
        all_meta[safe_name] = updated
        save_source_metadata(workspace, all_meta)
        upsert_source_bibtex(workspace, updated, old_cite_key=old_key)

        # If cite_key changed and drafts exist, update references in drafts & outline automatically
        if old_key and old_key != cite_key:
            key_re = re.compile(rf"@{re.escape(old_key)}\b")
            if workspace.drafts.is_dir():
                for df in workspace.drafts.glob("*.md"):
                    old_md = df.read_text(encoding="utf-8")
                    new_md = key_re.sub(f"@{cite_key}", old_md)
                    if new_md != old_md:
                        df.write_text(new_md, encoding="utf-8")
            outline_obj = load_outline(workspace)
            if outline_obj is not None:
                changed_o = False
                for sec in outline_obj.sections:
                    if old_key in sec.assigned_cite_keys:
                        sec.assigned_cite_keys = [
                            cite_key if k == old_key else k for k in sec.assigned_cite_keys
                        ]
                        changed_o = True
                if changed_o:
                    save_outline(workspace, outline_obj)

        if workspace.final_essay_md.is_file():
            _rebuild_essay_artifacts_sync(project, workspace)

        return updated

    @application.post("/api/projects/{project_id}/figures/replace")
    async def replace_project_figure_endpoint(
        project_id: str,
        old_figure_path: str = Form(...),
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        """Replace an existing project figure with a manually edited image and re-export immediately (0 LLM calls)."""
        project, workspace = _require_project(project_id)
        image_bytes = await file.read()
        try:
            replace_info = replace_project_figure(
                workspace,
                project_id=project.id,
                old_figure_path=old_figure_path,
                new_filename=file.filename or "custom_figure.png",
                new_bytes=image_bytes,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        rebuilt = _rebuild_essay_artifacts_sync(project, workspace)
        return {
            "status": "replaced",
            **replace_info,
            "rebuilt": rebuilt,
        }

    @application.put("/api/projects/{project_id}/drafts/{section_id}")
    def update_project_draft_section(
        project_id: str,
        section_id: str,
        payload: DraftUpdateRequest,
    ) -> dict[str, Any]:
        """Save user-edited Markdown for a section and recompile final essay artifacts immediately (0 LLM calls)."""
        project, workspace = _require_project(project_id)
        clean_sec_id = re.sub(r"[^A-Za-z0-9_-]+", "", section_id.strip())
        if not clean_sec_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid section_id.",
            )
        content_md = payload.content_md.strip()
        if not content_md:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Draft content_md cannot be empty.",
            )

        previous_md = load_draft_section(workspace, clean_sec_id) or ""
        save_draft_section(workspace, clean_sec_id, content_md)
        rebuilt = _rebuild_essay_artifacts_sync(project, workspace)
        bib_keys, local_refs = extract_citations_from_markdown(content_md)
        figures = extract_image_paths_from_markdown(content_md)

        learned_skill_draft: dict[str, Any] | None = None
        try:
            extractor = AutoSkillExtractor(skills_dir=cfg.resolved_skills_dir)
            extracted = extractor.extract_from_edit(
                section_id=clean_sec_id,
                original_md=previous_md,
                edited_md=content_md,
                project_title=project.title,
            )
            if extracted is not None:
                learned_skill_draft = {
                    "name": extracted.name,
                    "status": extracted.status,
                    "path": extracted.path,
                }
        except Exception as exc:
            logger.debug("AutoSkillExtractor skipped for %s/%s: %s", project_id, clean_sec_id, exc)

        return {
            "status": "saved",
            "section_id": clean_sec_id,
            "content_md": content_md,
            "word_count": count_words(content_md),
            "cite_keys_used": [*bib_keys, *local_refs],
            "figures_used": figures,
            "rebuilt": rebuilt,
            "learned_skill_draft": learned_skill_draft,
        }

    # ------------------------------------------------------------------
    # Fullscreen Split Editor APIs (Phase 18)
    # ------------------------------------------------------------------

    @application.get("/api/projects/{project_id}/editor-state")
    def get_project_editor_state(project_id: str) -> dict[str, Any]:
        """Return all sections, BibTeX citations, and visual figures for the fullscreen Split Editor."""
        project, workspace = _require_project(project_id)
        outline = load_outline(workspace)
        profile = load_or_init_professor_profile(workspace)
        critic_logs = load_critic_logs(workspace)

        latest_report_by_section: dict[str, CriticReport] = {}
        for report in critic_logs:
            prev = latest_report_by_section.get(report.section_id)
            if prev is None or report.iteration >= prev.iteration:
                latest_report_by_section[report.section_id] = report

        sections_payload: list[dict[str, Any]] = []
        seen_section_ids: set[str] = set()

        if outline is not None:
            for sec in outline.sections:
                seen_section_ids.add(sec.id)
                md_text = load_draft_section(workspace, sec.id) or ""
                bib_keys, local_refs = (
                    extract_citations_from_markdown(md_text) if md_text else ([], [])
                )
                figs = extract_image_paths_from_markdown(md_text) if md_text else []
                actual_words = count_prose_words(md_text) if md_text else 0
                latest_rep = latest_report_by_section.get(sec.id)
                if latest_rep is not None:
                    sec_status = (
                        "approved"
                        if (
                            latest_rep.deterministic_passed
                            and latest_rep.rubric_score >= DEFAULT_MIN_RUBRIC_SCORE
                        )
                        else (
                            "failed"
                            if latest_rep.iteration >= MAX_REVISION_ITERATIONS
                            else "revising"
                        )
                    )
                elif md_text:
                    sec_status = "drafting"
                else:
                    sec_status = "pending"

                sections_payload.append(
                    {
                        "section_id": sec.id,
                        "title": sec.title,
                        "markdown_content": md_text,
                        "target_words": sec.target_words,
                        "actual_words": actual_words,
                        "status": sec_status,
                        "cite_keys_used": [*bib_keys, *local_refs]
                        if md_text
                        else list(sec.assigned_cite_keys),
                        "figures_used": figs if md_text else list(sec.assigned_figures),
                    }
                )

        if workspace.drafts.is_dir():
            for draft_file in sorted(workspace.drafts.glob("*.md")):
                sec_id = draft_file.stem
                if sec_id in seen_section_ids:
                    continue
                md_text = draft_file.read_text(encoding="utf-8").strip()
                first_h = next(
                    (
                        ln.lstrip("#").strip()
                        for ln in md_text.splitlines()
                        if ln.lstrip().startswith("#")
                    ),
                    sec_id,
                )
                bib_keys, local_refs = (
                    extract_citations_from_markdown(md_text) if md_text else ([], [])
                )
                figs = extract_image_paths_from_markdown(md_text) if md_text else []
                sections_payload.append(
                    {
                        "section_id": sec_id,
                        "title": first_h,
                        "markdown_content": md_text,
                        "target_words": 0,
                        "actual_words": count_prose_words(md_text) if md_text else 0,
                        "status": "drafting" if md_text else "pending",
                        "cite_keys_used": [*bib_keys, *local_refs],
                        "figures_used": figs,
                    }
                )

        bib_text = (
            workspace.references_bib.read_text(encoding="utf-8")
            if workspace.references_bib.is_file()
            else ""
        )
        citations_payload: list[dict[str, Any]] = []
        for block in _extract_bibtex_blocks(bib_text):
            fields = block.get("fields") or {}
            citations_payload.append(
                {
                    "cite_key": block["cite_key"],
                    "entry_type": block["entry_type"],
                    "author": str(fields.get("author") or "").strip(),
                    "year": str(fields.get("year") or "").strip(),
                    "title": str(fields.get("title") or "").strip().strip("{}"),
                    "publisher_or_journal": str(
                        fields.get("journal")
                        or fields.get("publisher")
                        or fields.get("institution")
                        or ""
                    ).strip(),
                    "doi": block.get("doi"),
                    "fields": fields,
                    "raw": block["raw"],
                }
            )

        catalog = load_asset_catalog(workspace, project_id=project.id)
        figures_payload: list[dict[str, Any]] = []
        seen_fig_paths: set[str] = set()
        for asset in catalog.assets:
            disk_path = workspace.root / asset.relative_path
            if not disk_path.is_file():
                continue
            seen_fig_paths.add(asset.relative_path)
            figures_payload.append(
                {
                    "filename": asset.filename,
                    "relative_path": asset.relative_path,
                    "category": asset.category,
                    "description": asset.description,
                    "width": asset.width,
                    "height": asset.height,
                    "url": _rewrite_asset_url(asset.relative_path, project.id),
                }
            )

        if workspace.assets.is_dir():
            for asset_file in sorted(workspace.assets.rglob("*")):
                if not asset_file.is_file():
                    continue
                if asset_file.suffix.lower() not in {".png", ".jpg", ".jpeg", ".svg", ".webp"}:
                    continue
                rel_p = f"assets/{asset_file.relative_to(workspace.assets).as_posix()}"
                if rel_p in seen_fig_paths:
                    continue
                seen_fig_paths.add(rel_p)
                category = asset_file.parent.name if asset_file.parent != workspace.assets else "custom"
                figures_payload.append(
                    {
                        "filename": asset_file.name,
                        "relative_path": rel_p,
                        "category": category,
                        "description": asset_file.stem,
                        "width": 0,
                        "height": 0,
                        "url": _rewrite_asset_url(rel_p, project.id),
                    }
                )

        preview_manifest = build_or_ensure_preview_manifest(
            workspace,
            project_id=project.id,
        )
        ts_ms = preview_manifest.get("version") or str(int(time.time() * 1000))
        has_pdf = workspace.final_essay_pdf.is_file()
        return {
            "project_id": project.id,
            "project_title": project.title,
            "language": project.language,
            "citation_style": profile.citation_style,
            "sections": sections_payload,
            "citations": citations_payload,
            "figures": figures_payload,
            "pdf_url": preview_manifest.get("pdf_url")
            or (f"/api/projects/{project.id}/export/pdf?v={ts_ms}" if has_pdf else ""),
            "preview": preview_manifest,
            "has_pdf": has_pdf,
            "has_md": workspace.final_essay_md.is_file(),
            "has_docx": workspace.final_essay_docx.is_file(),
            "typst_available": bool(shutil.which("typst")),
        }

    @application.post("/api/projects/{project_id}/editor/save-section")
    def save_editor_section(
        project_id: str,
        payload: EditorSaveSectionRequest,
        background_tasks: BackgroundTasks,
    ) -> dict[str, Any]:
        """Save section Markdown, run ProgrammaticVerifier, trigger background Auto-Skill learning, and recompile MD/PDF/DOCX."""
        project, workspace = _require_project(project_id)
        clean_sec_id = re.sub(r"[^A-Za-z0-9_-]+", "", payload.section_id.strip())
        if not clean_sec_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid section_id.",
            )
        content_md = payload.markdown_content.strip()
        if not content_md:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="markdown_content cannot be empty.",
            )

        before_text = load_draft_section(workspace, clean_sec_id) or ""
        save_draft_section(workspace, clean_sec_id, content_md)

        outline = load_outline(workspace)
        target_words = 0
        section_role: str | None = None
        if outline is not None:
            for sec in outline.sections:
                if sec.id == clean_sec_id:
                    target_words = int(sec.target_words or 0)
                    section_role = getattr(sec, "section_role", None)
                    break

        verifier = ProgrammaticVerifier()
        verifier_report = verifier.verify_section(
            section_id=clean_sec_id,
            target_words=target_words,
            draft_md=content_md,
            workspace=workspace,
            require_retrieval_for_numbers=False,
            language=project.language,
            section_role=section_role,
            strict_local_only=bool(project.strict_local_only),
        )
        actual_words = verifier_report.prose_words

        edit_context = {
            "section_id": clean_sec_id,
            "project_id": project.id,
            "project_title": project.title,
            "skills_dir": cfg.resolved_skills_dir,
        }
        background_tasks.add_task(
            extract_skill_from_edit,
            before_text,
            content_md,
            edit_context,
        )

        rebuilt = _rebuild_essay_artifacts_sync(project, workspace)
        has_pdf = workspace.final_essay_pdf.is_file()
        preview_manifest = rebuilt.get("preview") or build_or_ensure_preview_manifest(
            workspace,
            project_id=project.id,
        )
        ver = preview_manifest.get("version") or str(int(time.time() * 1000))
        pdf_url = preview_manifest.get("pdf_url") or (
            f"/api/projects/{project.id}/export/pdf?v={ver}" if has_pdf else ""
        )

        return {
            "ok": True,
            "section_id": clean_sec_id,
            "actual_words": actual_words,
            "target_words": target_words,
            "verifier_passed": verifier_report.passed,
            "issues": verifier_report.errors,
            "checks": [c.model_dump(mode="json") for c in verifier_report.checks],
            "pdf_url": pdf_url,
            "preview": preview_manifest,
            "rebuilt": rebuilt,
            "exports": {
                "pdf": has_pdf,
                "md": workspace.final_essay_md.is_file(),
                "docx": workspace.final_essay_docx.is_file(),
            },
        }

    @application.post("/api/projects/{project_id}/editor/refine-selection")
    async def refine_editor_selection(
        project_id: str,
        payload: EditorRefineSelectionRequest,
    ) -> dict[str, Any]:
        """Refine a highlighted excerpt using `MODEL_PROSE_WRITER` (Hermes via 9Router, Gemini fallback) while preserving all `[@...]` citations."""
        project, workspace = _require_project(project_id)
        selected_text = payload.selected_text.strip()
        instruction = payload.instruction.strip()
        if not selected_text:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="selected_text cannot be empty.",
            )
        if not instruction:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="instruction cannot be empty.",
            )

        profile = load_or_init_professor_profile(workspace)
        language_label = "Vietnamese" if project.language == "vi" else "English"
        humanizer_text = load_humanizer_skill(settings=cfg, strip_frontmatter=True)
        sm = SkillManager(
            skills_dir=cfg.resolved_skills_dir,
            agents_md_path=cfg.agents_md_path,
        )
        skill_body = ""
        try:
            skill_doc = sm.load_skill("academic-prose-humanizer", include_drafts=False)
            skill_body = skill_doc.body.strip()
        except Exception:
            skill_body = ""

        voice_block = ""
        if (profile.voice_sample or "").strip():
            voice_block = (
                "\n# User Voice Sample (Match Cadence, Rhythm & Academic Register)\n"
                f"{profile.voice_sample.strip()}\n"
            )

        humanizer_block = "\n".join(
            part for part in (skill_body, humanizer_text) if part
        ).strip()
        humanizer_section = (
            f"\n# Anti-AI Humanizer Guidelines\n{humanizer_block[:3000]}\n"
            if humanizer_block
            else ""
        )

        orig_cites = list(dict.fromkeys(_EDITOR_CITE_BRACKET_RE.findall(selected_text)))
        cite_lock_note = (
            f"- MANDATORY CITATION LOCK: Keep EVERY ONE of these exact citation tokens verbatim (including page locators): {', '.join(orig_cites)}\n"
            if orig_cites
            else "- Preserve any citation syntax `[@...]` verbatim if present.\n"
        )

        is_vi_project = (project.language or "").strip().lower() == "vi"
        system_instruction = (
            f"You are an expert {language_label} financial & economic academic copy-editor (anti-ai-humanizer). "
            "Refine ONLY the provided excerpt according to the user's instruction. "
            "Eliminate AI writing clichés, enforce natural Sentence Burstiness, forbid em-dashes (`—`) and en-dashes (`–`), "
            "use Vietnamese Sentence case on any headings preserving proper nouns/acronyms (`Đường Phillips`, `(PPF)`), "
            + (
                "STRICTLY FORBID parenthetical English translations/glosses after Vietnamese terms (never write `chính sách tiền tệ (monetary policy)` or `tăng trưởng kinh tế (economic growth)`; keep ONLY all-uppercase international acronyms like `(GDP)`, `(CPI)`, `(OLS)`, `(PPF)`), "
                if is_vi_project
                else ""
            )
            + "NEVER fabricate numbers, and preserve EVERY citation token `[@...]` verbatim. "
            "Return ONLY the revised excerpt text with no commentary or outer markdown fences."
        )

        prompt = (
            f"# Section ID: {payload.section_id or 'unspecified'}\n"
            f"# Editing Instruction\n{instruction}\n\n"
            "# Hard Invariants\n"
            f"{cite_lock_note}"
            "- Preserve all verified numbers, percentages, years, formulas (`$...$`), and image links verbatim.\n"
            "- Zero em-dashes (`—`) or en-dashes (`–`); use commas or ` - `.\n"
            + (
                "- Zero parenthetical English translation glosses after Vietnamese terms (keep only all-uppercase acronyms like GDP, CPI, OLS, PPF).\n"
                if is_vi_project
                else ""
            )
            + "- Output ONLY the revised passage.\n"
            f"{voice_block}"
            f"{humanizer_section}\n"
            f"# Original Selected Text\n{selected_text}"
        )

        try:
            raw_reply = await call_llm_text(
                active_orchestrator.llm,
                prompt,
                tier="prose_writer",
                task_role="prose_writer",
                system_instruction=system_instruction,
                temperature=0.35,
            )
        except Exception as exc:
            logger.warning(
                "refine_editor_selection failed for %s/%s: %s",
                project_id,
                payload.section_id,
                exc,
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"AI refinement failed: {exc}",
            ) from exc

        cleaned = strip_think_tags(str(raw_reply or "")).strip()
        fence_m = re.fullmatch(
            r"```(?:markdown|md)?\s*\n(.*?)\n```", cleaned, flags=re.DOTALL
        )
        if fence_m:
            cleaned = fence_m.group(1).strip()

        if not cleaned:
            cleaned = selected_text

        cleaned = sanitize_humanizer_tells(cleaned)
        if is_vi_project:
            cleaned = strip_english_parenthetical_glosses(
                cleaned, language=project.language
            )
        revised_text, preserved_cites = _enforce_preserved_citations(
            selected_text, cleaned
        )

        return {
            "ok": True,
            "section_id": payload.section_id,
            "original_text": selected_text,
            "revised_text": revised_text,
            "preserved_citations": preserved_cites,
        }

    @application.post("/api/projects/{project_id}/editor/normalize-text")
    def normalize_editor_text_endpoint(
        project_id: str,
        payload: EditorNormalizeTextRequest,
    ) -> dict[str, Any]:
        """1-click deterministic typography & prose cleaner (Vietnamese Sentence case headings, strip English glosses, semicolon chains, long dashes)."""
        project, _workspace = _require_project(project_id)
        raw_md = payload.markdown_content or ""
        normalized = _normalize_editor_markdown(raw_md, language=project.language)
        return {
            "ok": True,
            "markdown_content": normalized,
            "changed": normalized != raw_md,
            "actual_words": count_prose_words(normalized),
        }

    @application.post("/api/projects/{project_id}/editor/upload-figure")
    async def upload_editor_custom_figure(
        project_id: str,
        file: UploadFile = File(...),
        caption: str = Form(default=""),
    ) -> dict[str, Any]:
        """Upload a new custom figure into `assets/custom/` directly from the Split Editor toolbar."""
        project, workspace = _require_project(project_id)
        image_bytes = await file.read()
        try:
            info = upload_custom_figure(
                workspace,
                project_id=project.id,
                filename=file.filename or "custom_figure.png",
                image_bytes=image_bytes,
                caption=caption,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        return {"ok": True, **info}

    @application.delete("/api/projects/{project_id}/files/{filename}")
    def delete_project_file(project_id: str, filename: str) -> dict[str, str]:
        project = database.get_project(project_id)
        if project is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Project not found."
            )

        safe_name = _sanitize_upload_filename(filename)
        workspace = get_workspace_paths(
            project.slug,
            workspaces_dir=cfg.resolved_workspaces_dir,
        )
        target_path = workspace.inputs / safe_name
        file_existed = target_path.exists()
        if file_existed:
            target_path.unlink()

        removed = database.delete_project_file(project_id, safe_name)
        if not removed and not file_existed:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="File not found."
            )

        all_meta = load_source_metadata(workspace)
        if safe_name in all_meta:
            del all_meta[safe_name]
            save_source_metadata(workspace, all_meta)

        return {"status": "deleted", "filename": safe_name}

    @application.post(
        "/api/projects/{project_id}/ingest", response_model=IngestionResult
    )
    def run_project_ingestion(project_id: str) -> IngestionResult:
        project, _ = _require_project(project_id)
        database.update_project_stage(project_id, StageStatus.INGESTING)
        return ingest_project(
            project_id=project.id,
            project_slug=project.slug,
            db=database,
            workspaces_dir=cfg.resolved_workspaces_dir,
            settings=cfg,
        )

    @application.get(
        "/api/projects/{project_id}/search", response_model=list[ChunkSearchResult]
    )
    def search_project_chunks(
        project_id: str,
        q: str = Query(..., min_length=1, description="Full-text search query"),
        limit: int = Query(default=5, ge=1, le=50),
    ) -> list[ChunkSearchResult]:
        _require_project(project_id)
        return database.search_document_chunks(
            project_id=project_id, query=q, limit=limit
        )

    # ------------------------------------------------------------------
    # Professor Profile & Reusable Presets
    # ------------------------------------------------------------------

    @application.get(
        "/api/projects/{project_id}/profile", response_model=ProfessorProfile
    )
    def get_project_profile(project_id: str) -> ProfessorProfile:
        _project, workspace = _require_project(project_id)
        return load_or_init_professor_profile(workspace)

    @application.put(
        "/api/projects/{project_id}/profile", response_model=ProfessorProfile
    )
    def update_project_profile(
        project_id: str,
        profile: ProfessorProfile,
    ) -> ProfessorProfile:
        _project, workspace = _require_project(project_id)
        workspace.state.mkdir(parents=True, exist_ok=True)
        workspace.professor_profile_json.write_text(
            profile.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return profile

    @application.get(
        "/api/profiles/presets", response_model=list[ProfessorProfilePreset]
    )
    def list_profile_presets(
        include_builtin: bool = Query(default=False),
    ) -> list[ProfessorProfilePreset]:
        user_presets = database.list_profile_presets()
        if not include_builtin:
            return user_presets
        existing_names = {p.profile_name.strip().lower() for p in user_presets}
        builtins = [
            p
            for p in default_builtin_profile_presets()
            if p.profile_name.strip().lower() not in existing_names
        ]
        return [*builtins, *user_presets]

    @application.get(
        "/api/profiles/builtin-presets", response_model=list[ProfessorProfilePreset]
    )
    def list_builtin_profile_presets() -> list[ProfessorProfilePreset]:
        """Return the 3 built-in Domain Mode professor profile presets (Economics, Finance, STEM/Math)."""
        return default_builtin_profile_presets()

    @application.post(
        "/api/profiles/presets",
        response_model=ProfessorProfilePreset,
        status_code=status.HTTP_201_CREATED,
    )
    def save_profile_preset(profile: ProfessorProfile) -> ProfessorProfilePreset:
        return database.save_profile_preset(profile)

    @application.get("/api/templates/authoring-skill")
    def get_authoring_skill_template(
        domain_mode: DomainMode = Query(default="stem_math"),
    ) -> dict[str, Any]:
        if domain_mode == "economics_business":
            skill_path = cfg.economics_skill_path
            content = load_economics_skill(settings=cfg, strip_frontmatter=False)
            exists = skill_path.is_file()
            rel_path = (
                str(skill_path.relative_to(cfg.base_dir))
                if skill_path.is_relative_to(cfg.base_dir)
                else str(skill_path)
            )
        elif domain_mode == "general_academic":
            content = load_domain_skill("general_academic", settings=cfg, strip_frontmatter=False)
            exists = True
            rel_path = "built-in:general_academic"
        else:
            skill_path = cfg.authoring_skill_path
            content = load_authoring_skill(settings=cfg, strip_frontmatter=False)
            exists = skill_path.is_file()
            rel_path = (
                str(skill_path.relative_to(cfg.base_dir))
                if skill_path.is_relative_to(cfg.base_dir)
                else str(skill_path)
            )
        return {
            "domain_mode": domain_mode,
            "path": rel_path,
            "exists": exists,
            "content": content,
        }

    # ------------------------------------------------------------------
    # Pipeline Control: Stage 1–4 Run, Outline Gate, Stage 5–6 Resume
    # ------------------------------------------------------------------

    def _enforce_strict_local_input_guard(
        project: Project,
        workspace: WorkspacePaths,
    ) -> None:
        """Input Guard: block running pipeline in Local Sources Only mode when no source files are uploaded."""
        if not project.strict_local_only:
            return
        disk_files = (
            [
                p
                for p in workspace.inputs.iterdir()
                if p.is_file() and not p.name.startswith(".")
            ]
            if workspace.inputs.is_dir()
            else []
        )
        source_count = max(len(project.files), len(disk_files))
        if source_count == 0:
            guard_msg = (
                "Local-only mode requires at least one uploaded source file. "
                "Upload a document or disable Local Sources Only."
            )
            active_orchestrator.event_bus.publish(
                project.id,
                "log_message",
                {
                    "message": guard_msg,
                    "level": "error",
                    "stage": project.stage.value,
                },
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=guard_msg,
            )

    @application.post("/api/projects/{project_id}/run")
    async def run_pipeline_to_outline_gate(
        project_id: str,
        payload: RunPipelineRequest | None = Body(default=None),
        background: bool = Query(default=True),
    ) -> JSONResponse:
        project, workspace = _require_project(project_id)
        _enforce_strict_local_input_guard(project, workspace)
        force_restart = payload.force_restart if payload is not None else False
        resuming_drafting = (
            not force_restart
            and active_orchestrator.should_resume_from_drafting(project, workspace)
        )

        if background:
            if resuming_drafting:
                resume_stage = active_orchestrator.resolve_resume_stage(
                    project, workspace
                )
                _spawn_pipeline_task(
                    project_id,
                    active_orchestrator.resume_pipeline(
                        project_id,
                        force_restart=False,
                    ),
                )
                return JSONResponse(
                    status_code=status.HTTP_202_ACCEPTED,
                    content={
                        "status": "resumed",
                        "project_id": project.id,
                        "stage": resume_stage.value,
                        "resumed_from": resume_stage.value,
                    },
                )

            _spawn_pipeline_task(
                project_id,
                active_orchestrator.run_until_outline_gate(
                    project_id,
                    force_restart=force_restart,
                ),
            )
            return JSONResponse(
                status_code=status.HTTP_202_ACCEPTED,
                content={
                    "status": "started",
                    "project_id": project.id,
                    "stage": project.stage.value,
                },
            )

        try:
            if resuming_drafting:
                result = await active_orchestrator.resume_pipeline(
                    project_id,
                    force_restart=False,
                )
            else:
                result = await active_orchestrator.run_until_outline_gate(
                    project_id,
                    force_restart=force_restart,
                )
        except ProjectNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc
        except OutlineValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={"message": str(exc), "errors": exc.errors},
            ) from exc
        except PipelineStateError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT, detail=str(exc)
            ) from exc
        except PipelineError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc

        if isinstance(result, PipelineExportResult):
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content={
                    "status": "exported",
                    "project_id": result.project_id,
                    "stage": result.stage.value,
                    "pdf_compiled": result.pdf_compiled,
                    "warnings": result.warnings,
                },
            )

        updated_project = database.get_project(project_id)
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "status": "awaiting_approval",
                "project_id": project.id,
                "stage": (
                    updated_project.stage.value
                    if updated_project
                    else StageStatus.AWAITING_OUTLINE_APPROVAL.value
                ),
                "outline": result.model_dump(mode="json"),
            },
        )

    @application.post("/api/projects/{project_id}/resume")
    async def resume_pipeline_from_checkpoint(
        project_id: str,
        payload: RunPipelineRequest | None = Body(default=None),
        background: bool = Query(default=True),
    ) -> JSONResponse:
        project, workspace = _require_project(project_id)
        _enforce_strict_local_input_guard(project, workspace)
        force_restart = payload.force_restart if payload is not None else False
        target_stage = (
            StageStatus.INPUT
            if force_restart
            else active_orchestrator.resolve_resume_stage(project, workspace)
        )

        if background:
            _spawn_pipeline_task(
                project_id,
                active_orchestrator.resume_pipeline(
                    project_id,
                    force_restart=force_restart,
                ),
            )
            return JSONResponse(
                status_code=status.HTTP_202_ACCEPTED,
                content={
                    "status": "resumed",
                    "project_id": project.id,
                    "stage": target_stage.value,
                    "resumed_from": target_stage.value,
                },
            )

        try:
            result = await active_orchestrator.resume_pipeline(
                project_id,
                force_restart=force_restart,
            )
        except ProjectNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc
        except OutlineValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={"message": str(exc), "errors": exc.errors},
            ) from exc
        except PipelineStateError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT, detail=str(exc)
            ) from exc
        except PipelineError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc

        if isinstance(result, PipelineExportResult):
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content={
                    "status": "exported",
                    "project_id": result.project_id,
                    "stage": result.stage.value,
                    "pdf_compiled": result.pdf_compiled,
                    "warnings": result.warnings,
                },
            )

        updated_project = database.get_project(project_id)
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "status": "awaiting_approval",
                "project_id": project.id,
                "stage": (
                    updated_project.stage.value
                    if updated_project
                    else StageStatus.AWAITING_OUTLINE_APPROVAL.value
                ),
                "outline": result.model_dump(mode="json"),
            },
        )

    @application.get("/api/projects/{project_id}/outline", response_model=Outline)
    def get_project_outline(project_id: str) -> Outline:
        _project, workspace = _require_project(project_id)
        outline = load_outline(workspace)
        if outline is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Outline has not been generated yet.",
            )
        return outline

    @application.put("/api/projects/{project_id}/outline", response_model=Outline)
    def update_project_outline(project_id: str, outline: Outline) -> Outline:
        project, workspace = _require_project(project_id)
        if not outline.sections:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "message": "Outline must contain at least one section.",
                    "errors": ["Outline has 0 sections."],
                },
            )
        check = validate_outline(
            outline,
            workspace=workspace,
            db=database,
            project_id=project.id,
        )
        if not check.passed:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "message": "Outline failed deterministic validation.",
                    "errors": check.errors,
                },
            )
        save_outline(workspace, outline)
        return outline

    @application.post(
        "/api/projects/{project_id}/outline/assign-figure",
        response_model=Outline,
    )
    def assign_figure_to_outline_section(
        project_id: str,
        payload: AssignFigureRequest,
    ) -> Outline:
        """Pin or unpin a visual asset path on a specific section in `state/outline.json`."""
        _project, workspace = _require_project(project_id)
        outline = load_outline(workspace)
        if outline is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Outline has not been generated yet.",
            )

        target_section_id = payload.section_id.strip()
        raw_fig = payload.figure_path.strip().replace("\\", "/")
        if raw_fig.startswith("../assets/"):
            norm_fig = raw_fig[len("../") :]
        elif raw_fig.startswith("./assets/"):
            norm_fig = raw_fig[len("./") :]
        else:
            norm_fig = raw_fig.lstrip("/")

        if not norm_fig:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="figure_path must not be empty.",
            )

        section_idx = next(
            (idx for idx, sec in enumerate(outline.sections) if sec.id == target_section_id),
            None,
        )
        if section_idx is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Section '{target_section_id}' was not found in outline.",
            )

        if payload.action == "add":
            resolved, err = resolve_workspace_asset_path(
                norm_fig,
                workspace=workspace,
                base_dir=workspace.root,
            )
            if resolved is None or err is not None:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=err or f"Invalid figure path '{norm_fig}'.",
                )

        updated_sections = list(outline.sections)
        section = updated_sections[section_idx]
        existing_figs = list(section.assigned_figures)

        def _norm_compare(path: str) -> str:
            p = path.strip().replace("\\", "/")
            if p.startswith("../assets/"):
                return p[len("../") :]
            if p.startswith("./assets/"):
                return p[len("./") :]
            return p.lstrip("/")

        if payload.action == "add":
            if not any(_norm_compare(existing) == norm_fig for existing in existing_figs):
                existing_figs.append(norm_fig)
        else:
            existing_figs = [
                existing
                for existing in existing_figs
                if _norm_compare(existing) != norm_fig
            ]

        updated_sections[section_idx] = section.model_copy(
            update={"assigned_figures": existing_figs}
        )
        updated_outline = outline.model_copy(update={"sections": updated_sections})
        save_outline(workspace, updated_outline)
        return updated_outline

    @application.post("/api/projects/{project_id}/approve-outline")
    async def approve_outline_and_resume(
        project_id: str,
        raw_body: dict[str, Any] | None = Body(default=None),
        background: bool = Query(default=True),
    ) -> JSONResponse:
        project, workspace = _require_project(project_id)

        updated_outline: Outline | None = None
        force_redraft = False
        if raw_body:
            if (
                "sections" in raw_body
                and "title" in raw_body
                and "outline" not in raw_body
            ):
                updated_outline = Outline.model_validate(raw_body)
            else:
                req = ApproveOutlineRequest.model_validate(raw_body)
                updated_outline = req.outline
                force_redraft = req.force_redraft

        candidate_outline = (
            updated_outline if updated_outline is not None else load_outline(workspace)
        )
        if candidate_outline is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot approve outline: state/outline.json does not exist yet.",
            )
        if not candidate_outline.sections:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "message": "Outline must contain at least one section.",
                    "errors": ["Outline has 0 sections."],
                },
            )

        check = validate_outline(
            candidate_outline,
            workspace=workspace,
            db=database,
            project_id=project.id,
        )
        if not check.passed:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "message": "Outline failed deterministic validation before Stage 5.",
                    "errors": check.errors,
                },
            )

        if updated_outline is not None:
            save_outline(workspace, updated_outline)

        if background:
            _spawn_pipeline_task(
                project_id,
                active_orchestrator.approve_outline_and_resume(
                    project_id,
                    updated_outline=updated_outline,
                    force_redraft=force_redraft,
                ),
            )
            return JSONResponse(
                status_code=status.HTTP_202_ACCEPTED,
                content={
                    "status": "drafting_started",
                    "project_id": project.id,
                    "stage": StageStatus.DRAFTING.value,
                },
            )

        try:
            result = await active_orchestrator.approve_outline_and_resume(
                project_id,
                updated_outline=updated_outline,
                force_redraft=force_redraft,
            )
        except ProjectNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc
        except OutlineValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={"message": str(exc), "errors": exc.errors},
            ) from exc
        except PipelineStateError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT, detail=str(exc)
            ) from exc

        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "status": "exported",
                "project_id": result.project_id,
                "stage": result.stage.value,
                "pdf_compiled": result.pdf_compiled,
                "warnings": result.warnings,
            },
        )

    # ------------------------------------------------------------------
    # Real-Time Server-Sent Events (SSE) Stream
    # ------------------------------------------------------------------

    @application.get("/api/projects/{project_id}/events")
    async def stream_project_events(
        project_id: str,
        request: Request,
        after_id: int = Query(default=0, ge=0),
        replay_only: bool = Query(default=False),
        max_events: int | None = Query(default=None, ge=1, le=1000),
    ) -> StreamingResponse:
        _require_project(project_id)

        last_event_header = request.headers.get("last-event-id", "").strip()
        effective_after_id = after_id
        if last_event_header.isdigit():
            effective_after_id = max(effective_after_id, int(last_event_header))

        async def event_generator() -> AsyncIterator[str]:
            event_bus = active_orchestrator.event_bus
            queue = event_bus.register_queue(project_id)
            seen_ids: set[int] = set()
            emitted = 0

            try:
                yield ": connected\n\n"

                history = database.list_stage_events(
                    project_id=project_id,
                    after_id=effective_after_id,
                    limit=500,
                )
                for row in history:
                    ev_id = int(row["id"])
                    seen_ids.add(ev_id)
                    data_json = {
                        "id": ev_id,
                        "project_id": row["project_id"],
                        "event_type": row["event_type"],
                        "timestamp": row["created_at"],
                        **row["payload"],
                    }
                    yield (
                        f"id: {ev_id}\n"
                        f"event: {row['event_type']}\n"
                        f"data: {json.dumps(data_json, ensure_ascii=False)}\n\n"
                    )
                    emitted += 1
                    if max_events is not None and emitted >= max_events:
                        return

                if replay_only:
                    yield ": replay-complete\n\n"
                    return

                heartbeat_interval = float(
                    getattr(
                        application.state,
                        "sse_heartbeat_interval_seconds",
                        SSE_HEARTBEAT_INTERVAL_SECONDS,
                    )
                )
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await asyncio.wait_for(
                            queue.get(), timeout=heartbeat_interval
                        )
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue

                    if event.id in seen_ids:
                        continue
                    seen_ids.add(event.id)
                    yield event.to_sse_string()
                    emitted += 1
                    if max_events is not None and emitted >= max_events:
                        return
            finally:
                event_bus.unregister_queue(project_id, queue)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ------------------------------------------------------------------
    # Citations Management, Asset Serving & HTMX Markdown Preview Fallback
    # ------------------------------------------------------------------

    @application.delete("/api/projects/{project_id}/citations/{cite_key}")
    def delete_project_citation(project_id: str, cite_key: str) -> dict[str, str]:
        _project, workspace = _require_project(project_id)
        removed = _delete_bibtex_entry(workspace, cite_key)
        if not removed:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Citation key '{cite_key}' not found.",
            )
        return {"status": "deleted", "cite_key": cite_key}

    @application.get("/api/projects/{project_id}/assets/{subpath:path}")
    def serve_project_asset(project_id: str, subpath: str) -> FileResponse:
        _project, workspace = _require_project(project_id)
        target = _resolve_safe_asset_path(workspace, subpath)
        if not target.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Asset not found.",
            )
        media_type, _ = mimetypes.guess_type(str(target))
        return FileResponse(
            path=target,
            media_type=media_type or "application/octet-stream",
        )

    @application.delete("/api/projects/{project_id}/assets/{subpath:path}")
    def delete_project_asset(project_id: str, subpath: str) -> dict[str, str]:
        project, workspace = _require_project(project_id)
        target = _resolve_safe_asset_path(workspace, subpath)
        if not target.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Asset not found.",
            )
        rel_asset_path = (
            f"assets/{target.relative_to(workspace.assets.resolve()).as_posix()}"
        )
        target.unlink()

        catalog = load_asset_catalog(workspace, project_id=project.id)
        catalog.assets = [
            a for a in catalog.assets if a.relative_path != rel_asset_path
        ]
        save_asset_catalog(workspace, catalog)
        return {"status": "deleted", "asset_path": rel_asset_path}

    @application.get("/api/projects/{project_id}/preview/manifest")
    def get_typst_preview_manifest(
        project_id: str,
        refresh: bool = Query(default=False),
    ) -> JSONResponse:
        """Return Typst SVG preview page manifest, auto-compiling SVGs on first request if `.typ` exists."""
        project, workspace = _require_project(project_id)
        manifest = build_or_ensure_preview_manifest(
            workspace,
            project_id=project.id,
            force_recompile=refresh,
        )
        return JSONResponse(
            content=manifest,
            headers={"Cache-Control": "no-cache"},
        )

    @application.get("/api/projects/{project_id}/preview/pages/{filename:path}")
    def get_typst_preview_page_svg(
        project_id: str,
        filename: str,
    ) -> FileResponse:
        """Safely serve a single Typst-rendered SVG preview page (`^page-\\d+\\.svg$`)."""
        _, workspace = _require_project(project_id)
        if (
            not filename
            or "/" in filename
            or "\\" in filename
            or ".." in filename
            or not PREVIEW_PAGE_FILENAME_RE.match(filename)
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid preview page filename.",
            )
        preview_root = workspace.preview_dir.resolve()
        target = (workspace.preview_dir / filename).resolve()
        try:
            target.relative_to(preview_root)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Preview page path escapes preview directory.",
            ) from exc
        if not target.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Preview page not found.",
            )
        return FileResponse(
            path=target,
            media_type="image/svg+xml",
            headers={"Cache-Control": "no-cache"},
        )

    @application.get(
        "/api/projects/{project_id}/preview-html", response_class=HTMLResponse
    )
    def get_markdown_preview_html(project_id: str) -> HTMLResponse:
        project, workspace = _require_project(project_id)
        if workspace.final_essay_md.is_file():
            md_text = apply_hierarchical_heading_numbering(
                workspace.final_essay_md.read_text(encoding="utf-8")
            )
        else:
            parts: list[str] = []
            outline = load_outline(workspace)
            if outline is not None:
                parts.append(
                    f"# {normalize_vietnamese_heading_case(outline.title.strip())}"
                )
                for sec in outline.sections:
                    draft_md = load_draft_section(workspace, sec.id)
                    if draft_md:
                        parts.append(draft_md)
            elif workspace.drafts.is_dir():
                for draft_file in sorted(workspace.drafts.glob("*.md")):
                    parts.append(draft_file.read_text(encoding="utf-8").strip())
            md_text = apply_hierarchical_heading_numbering(
                "\n\n".join(p for p in parts if p)
            )

        profile = load_or_init_professor_profile(workspace)
        parsed_bib = (
            parse_bibtex_entries(workspace.references_bib.read_text(encoding="utf-8"))
            if workspace.references_bib.is_file()
            else []
        )
        bib_by_key = {
            str(entry["cite_key"]): entry
            for entry in parsed_bib
            if entry.get("cite_key")
        }
        ieee_index_map = {
            str(entry["cite_key"]): idx
            for idx, entry in enumerate(parsed_bib, start=1)
            if entry.get("cite_key")
        }
        return HTMLResponse(
            content=_render_markdown_preview_html(
                md_text,
                project.id,
                bib_entries_by_key=bib_by_key,
                citation_style=profile.citation_style,
                ieee_index_map=ieee_index_map,
            )
        )

    # ------------------------------------------------------------------
    # Export Routes: PDF, Markdown, BibTeX, Bundle, LaTeX, Overleaf ZIP, DOCX & Google Docs
    # ------------------------------------------------------------------

    @application.post("/api/projects/{project_id}/export/google-docs")
    def export_project_to_google_docs(
        project_id: str,
        create_new: bool = Query(default=False),
        payload: GoogleDocsExportRequest | None = Body(default=None),
    ) -> dict[str, Any]:
        project, workspace = _require_project(project_id)
        if not workspace.final_essay_md.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Final Markdown essay is not available yet.",
            )

        effective_create_new = create_new or bool(
            payload.create_new if payload is not None else False
        )
        profile = load_or_init_professor_profile(workspace)
        try:
            result = active_google_docs.sync_project_to_google_docs(
                project=project,
                workspace=workspace,
                db=database,
                profile=profile,
                create_new=effective_create_new,
            )
        except GoogleCredentialsMissingError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except GoogleNotConnectedError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(exc),
            ) from exc
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            logger.exception(
                "Google Docs export failed for project %s: %s", project_id, exc
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Google Docs synchronization failed: {exc}",
            ) from exc

        return result.model_dump(mode="json")

    @application.get("/api/projects/{project_id}/export/{fmt}")
    def export_project_artifact(
        project_id: str,
        fmt: str,
        download: bool = Query(default=False),
        compile_pdf: bool = Query(default=False),
    ) -> Response:
        project, workspace = _require_project(project_id)
        fmt_lower = fmt.strip().lower()
        if fmt_lower not in SUPPORTED_EXPORT_FORMATS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Unsupported export format '{fmt}'. Expected one of: "
                    "pdf, md, bib, zip, tex, latex_zip, docx."
                ),
            )

        if fmt_lower == "pdf":
            if not workspace.final_essay_pdf.is_file():
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Compiled PDF is not available yet.",
                )
            disposition = "attachment" if download else "inline"
            return FileResponse(
                path=workspace.final_essay_pdf,
                media_type="application/pdf",
                headers={
                    "Content-Disposition": f'{disposition}; filename="{project.slug}.pdf"'
                },
            )

        if fmt_lower == "md":
            if not workspace.final_essay_md.is_file():
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Final Markdown essay is not available yet.",
                )
            return FileResponse(
                path=workspace.final_essay_md,
                media_type="text/markdown; charset=utf-8",
                headers={
                    "Content-Disposition": f'attachment; filename="{project.slug}.md"'
                },
            )

        if fmt_lower == "bib":
            if not workspace.references_bib.is_file():
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="references.bib is not available.",
                )
            return FileResponse(
                path=workspace.references_bib,
                media_type="application/x-bibtex; charset=utf-8",
                headers={
                    "Content-Disposition": f'attachment; filename="{project.slug}_references.bib"'
                },
            )

        if fmt_lower in {"tex", "latex_zip"}:
            if not workspace.final_essay_md.is_file():
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Final Markdown essay is not available yet.",
                )
            profile = load_or_init_professor_profile(workspace)
            export_latex(
                project=project,
                workspace=workspace,
                profile=profile,
                settings=cfg,
                compile_pdf=compile_pdf,
            )
            if fmt_lower == "tex":
                return FileResponse(
                    path=workspace.final_essay_tex,
                    media_type="application/x-tex; charset=utf-8",
                    headers={
                        "Content-Disposition": f'attachment; filename="{project.slug}.tex"'
                    },
                )
            return FileResponse(
                path=workspace.latex_overleaf_zip,
                media_type="application/zip",
                headers={
                    "Content-Disposition": f'attachment; filename="{project.slug}_overleaf.zip"'
                },
            )

        if fmt_lower == "docx":
            if not workspace.final_essay_md.is_file():
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Final Markdown essay is not available yet.",
                )
            profile = load_or_init_professor_profile(workspace)
            export_docx(
                project=project,
                workspace=workspace,
                profile=profile,
                settings=cfg,
            )
            return FileResponse(
                path=workspace.final_essay_docx,
                media_type=DOCX_MIME_TYPE,
                headers={
                    "Content-Disposition": f'attachment; filename="{project.slug}.docx"'
                },
            )

        # fmt_lower == "zip"
        zip_bytes = _build_project_zip_bytes(workspace)
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{project.slug}_bundle.zip"'
            },
        )

    # ------------------------------------------------------------------
    # Agentic Harness: Observability, Approval Gates, Memory & Skills
    # ------------------------------------------------------------------

    @application.get("/api/projects/{project_id}/observability")
    def get_project_observability(project_id: str) -> dict[str, Any]:
        _require_project(project_id)
        pending = database.list_approval_gates(project_id, status_filter="pending")
        return summarize_project_observability(
            runs_dir=cfg.resolved_runs_dir,
            project_id=project_id,
            pending_approvals_count=len(pending),
        )

    @application.get("/api/projects/{project_id}/approvals")
    def list_project_approvals(
        project_id: str,
        status_filter: str | None = Query(default=None),
    ) -> dict[str, Any]:
        _require_project(project_id)
        items = database.list_approval_gates(project_id, status_filter=status_filter)
        return {"project_id": project_id, "approvals": items}

    @application.post("/api/projects/{project_id}/approvals/{approval_id}")
    def decide_project_approval(
        project_id: str,
        approval_id: str,
        payload: ApprovalDecisionRequest,
    ) -> dict[str, Any]:
        _require_project(project_id)
        updated = database.decide_approval_gate(
            approval_id,
            decision=payload.decision,
            note=payload.note,
            project_id=project_id,
        )
        if updated is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Approval ticket '{approval_id}' not found.",
            )
        return {"status": updated["status"], "approval": updated}

    @application.get("/api/projects/{project_id}/memory")
    def list_project_memory(
        project_id: str,
        include_inactive: bool = Query(default=True),
    ) -> dict[str, Any]:
        _require_project(project_id)
        mm = MemoryManager(database)
        session_items = [
            r.model_dump(mode="json")
            for r in mm.list_records(
                scope="session", project_id=project_id, include_inactive=include_inactive
            )
        ]
        ltm_items = [
            r.model_dump(mode="json")
            for r in mm.list_records(scope="long_term", include_inactive=include_inactive)
        ]
        return {
            "project_id": project_id,
            "session_memory": session_items,
            "long_term_memory": ltm_items,
        }

    @application.post("/api/projects/{project_id}/memory")
    def write_project_memory(
        project_id: str,
        payload: MemoryWriteRequest,
    ) -> dict[str, Any]:
        _require_project(project_id)
        mm = MemoryManager(database)
        rec = mm.write(
            memory_key=payload.memory_key,
            content=payload.content,
            scope=payload.scope,
            project_id=project_id if payload.scope == "session" else None,
            category=payload.category,
            source_ref=payload.source_ref,
            reason=payload.reason,
        )
        return {"status": "stored", "record": rec.model_dump(mode="json")}

    @application.delete("/api/projects/{project_id}/memory/{memory_key}")
    def forget_project_memory(
        project_id: str,
        memory_key: str,
        scope: Literal["session", "long_term"] = Query(default="session"),
        reason: str = Query(default="Explicitly forgotten via API."),
    ) -> dict[str, Any]:
        _require_project(project_id)
        mm = MemoryManager(database)
        forgotten = mm.forget(
            memory_key,
            scope=scope,
            project_id=project_id if scope == "session" else None,
            reason=reason,
        )
        return {
            "status": "forgotten" if forgotten > 0 else "not_found",
            "memory_key": memory_key,
            "scope": scope,
            "forgotten_count": forgotten,
        }

    @application.get("/api/skills")
    def list_skills(include_drafts: bool = Query(default=True)) -> dict[str, Any]:
        sm = SkillManager(
            skills_dir=cfg.resolved_skills_dir,
            agents_md_path=cfg.agents_md_path,
        )
        items = [s.model_dump(mode="json") for s in sm.list_skills_metadata(include_drafts=include_drafts)]
        return {"skills": items}

    @application.post("/api/skills/learned/{slug}/approve")
    def approve_learned_skill(slug: str) -> dict[str, Any]:
        sm = SkillManager(
            skills_dir=cfg.resolved_skills_dir,
            agents_md_path=cfg.agents_md_path,
        )
        try:
            doc = sm.approve_learned_skill(slug)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return {"status": "active", "skill": doc.model_dump(mode="json")}

    return application


app = create_app()


def main() -> None:
    """CLI entrypoint for launching the FinEco Agent FastAPI server."""
    import argparse
    import uvicorn

    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="FinEco Agent Web Server"
    )
    parser.add_argument(
        "--host",
        default=settings.host,
        help=f"Bind host (default: {settings.host})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=settings.port,
        help=f"Bind port (default: {settings.port})",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for local development.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show detailed HTTP access logs and INFO server logs.",
    )
    args = parser.parse_args()
    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info" if args.verbose else "warning",
        access_log=bool(args.verbose),
    )


if __name__ == "__main__":
    main()
