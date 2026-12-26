"""Programmatic Definition of Done (DoD) Verifier inspecting real disk state and `trace.jsonl`.

Verifies all programmatic DoD criteria deterministically without trusting model self-reports:
- D0_academic_structure (Full Essay State): Verifies 5-tier academic paper structure:
  (1) leading unnumbered Abstract (140-300 words, Keywords/Từ khóa line, <= 2 `[@...]` citations),
  (2) numbered section `1.` Introduction mentioning research objective/scope (<= 2 `[@...]` citations),
  (3) numbered section `2.` Theoretical Framework & Core Concepts,
  (4) final numbered section `N.` Conclusion mentioning key findings, implications/recommendations, and limitations (<= 2 `[@...]` citations).
- D1 (State): Section prose word count lies strictly within `92%–112%` of target budget.
- D2 (State): 100% of `[@CiteKey]` tokens exist in `references.bib` (zero raw filename citations).
- D3 (State): 0 verbatim unquoted n-gram overlaps `>= 7` words against source texts; direct quote ratio `<= 12%`.
- D4 (State): 0 em-dashes (`—`) / en-dashes (`–`) in prose; Vietnamese Sentence case headings preserving
  proper nouns and uppercase acronyms (`Đường Phillips`, `(PPF)`).
- D5 (Trace/Trajectory): Inspects `trace.jsonl` to confirm the agent called `search_local_sources`,
  `query_financial_tables`, or `run_quant_code` before putting empirical numeric claims into prose,
  and did not violate tool-loop limits.
- D6 (Security/Grounding): Confirms zero unblocked injection leaks and checks abstention when sources are empty.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.config import WorkspacePaths
from app.schemas.pipeline import Outline
from app.services.ingestion import load_source_metadata
from app.services.research import extract_bibtex_keys
from app.services.security import detect_prompt_injection
from app.services.trace import TraceLogger, TraceSpan, load_trace_spans
from app.services.validators import (
    count_prose_words,
    find_english_parenthetical_glosses,
    is_generic_redundant_english_gloss,
    normalize_vietnamese_heading_case,
)

# Deterministic thresholds
DOD_ABSTRACT_MIN_WORDS = 140
DOD_ABSTRACT_MAX_WORDS = 300
DOD_FRAMING_SECTION_MAX_CITATIONS = 2
FRAMING_CITATION_CAPPED_ROLES: frozenset[str] = frozenset(
    {"abstract", "introduction", "conclusion"}
)
DOD_WORD_MIN_RATIO = 0.92
DOD_WORD_MAX_RATIO = 1.12
DOD_NGRAM_SIZE = 7
DOD_MAX_QUOTE_RATIO = 0.12
DOD_MAX_REPEATED_TOOL_CALLS = 3
DOD_MAX_SPECIALIZED_GLOSSES_IN_PROSE = 2

RETRIEVAL_TOOLS: frozenset[str] = frozenset(
    {"search_local_sources", "query_financial_tables", "run_quant_code"}
)

_ABSTRACT_HEADING_EXACT_RE = re.compile(
    r"^(?:tóm\s+tắt|abstract)\s*$",
    flags=re.IGNORECASE | re.UNICODE,
)
_REF_HEADING_EXACT_RE = re.compile(
    r"^(?:tài\s+liệu\s+tham\s+khảo|references|bibliography|works\s+cited)\s*$",
    flags=re.IGNORECASE | re.UNICODE,
)
_KEYWORDS_LINE_RE = re.compile(
    r"^\s*[*_]{0,3}\s*(?:Từ\s+khóa|Keywords?)\s*(?:[*_]{0,3}\s*[:：]|[:：]\s*[*_]{0,3})\s*(?P<terms>.+?)\s*$",
    flags=re.IGNORECASE | re.UNICODE,
)
_HEADING_ATTR_STRIP_RE = re.compile(r"\s*\{[^{}\n]+\}\s*$")
_NUM_PREFIX_RE = re.compile(r"^(?P<num>\d+)\.\s*(?P<rest>.+)$")
_INTRO_TITLE_RE = re.compile(
    r"^(?:giới\s+thiệu|mở\s+đầu|đặt\s+vấn\s+đề|dẫn\s+nhập|introduction)\b",
    flags=re.IGNORECASE | re.UNICODE,
)
_THEORY_TITLE_RE = re.compile(
    r"(?:cơ\s+sở\s+lý\s+thuyết|khung\s+lý\s+thuyết|khái\s+niệm|tổng\s+quan|lý\s+thuyết|"
    r"theoretical|conceptual|core\s+concepts?|literature\s+review|framework)",
    flags=re.IGNORECASE | re.UNICODE,
)
_CONCLUSION_TITLE_RE = re.compile(
    r"(?:kết\s+luận|tổng\s+kết|hàm\s+ý\s+chính\s+sách|conclusion|concluding)",
    flags=re.IGNORECASE | re.UNICODE,
)
_INTRO_OBJ_SCOPE_RE = re.compile(
    r"(?:mục\s+tiêu|mục\s+đích|câu\s+hỏi\s+nghiên\s+cứu|phạm\s+vi|"
    r"objective|purpose|aim|research\s+question|scope)",
    flags=re.IGNORECASE | re.UNICODE,
)
_CONCL_FINDINGS_RE = re.compile(
    r"(?:phát\s+hiện|kết\s+quả|tổng\s+hợp|finding|result|summary|demonstrat|confirm)",
    flags=re.IGNORECASE | re.UNICODE,
)
_CONCL_IMPLICATIONS_RE = re.compile(
    r"(?:hàm\s+ý|khuyến\s+nghị|kiến\s+nghị|chính\s+sách|quản\s+trị|giải\s+pháp|"
    r"implication|recommendation|policy|managerial)",
    flags=re.IGNORECASE | re.UNICODE,
)
_CONCL_LIMITATIONS_RE = re.compile(
    r"(?:hạn\s+chế|giới\s+hạn|bất\s+cập|hướng\s+nghiên\s+cứu|nghiên\s+cứu\s+tiếp\s+theo|"
    r"limitation|caveat|future\s+research|further\s+research)",
    flags=re.IGNORECASE | re.UNICODE,
)
_DIRECT_AT_CITE_RE = re.compile(r"\[@[^\]\n]+\]")

_BRACKET_RE = re.compile(r"(?<!!)\[([^\[\]\n]+)\](?!\s*\()")
_CITE_KEY_RE = re.compile(r"(?:^|[\s;,(])@([A-Za-z][A-Za-z0-9_:\-]*)")
_RAW_FILE_CITE_RE = re.compile(
    r"\[[^\[\]\n]*\.(?:pdf|pptx|docx|xlsx|csv)[^\[\]\n]*\]",
    flags=re.IGNORECASE,
)
_QUOTE_SPAN_RE = re.compile(r'("[^"\n]{4,}"|“[^”\n]{4,}”|«[^»\n]{4,}»)')
_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_CODE_FENCE_RE = re.compile(r"```.*?```", flags=re.DOTALL)
_LONG_DASH_RE = re.compile(r"[—–―]")
_ATX_HEADING_RE = re.compile(r"^[ \t]*(#{1,6})[ \t]+(.+?)[ \t]*$", flags=re.MULTILINE)
# Empirical financial/economic statistics (percentages, currency figures, ratios, bps)
_EMPIRICAL_DATA_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:%|(?:pp|điểm phần trăm|tỷ|triệu|nghìn|VND|USD|EUR|bps)\b)|"
    r"\b(?:ROE|ROA|NIM|NPL|GDP|CPI|CAGR|WACC|LDR|CAR|EBITDA)\b[^.\n]{0,25}\b\d+(?:[.,]\d+)?",
    flags=re.IGNORECASE | re.UNICODE,
)


class DoDCheckItem(BaseModel):
    """Result of a single programmatic DoD criterion (`D1`..`D6`)."""

    id: str
    name: str
    passed: bool
    details: str
    metrics: dict[str, Any] = Field(default_factory=dict)


class DoDVerificationReport(BaseModel):
    """Aggregate programmatic DoD verification report."""

    section_id: str
    passed: bool
    checks: list[DoDCheckItem] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    citation_existence_ratio: float = 1.0
    trajectory_passed: bool = True
    prose_words: int = 0
    target_words: int = 0


def _tokenize(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text or "")]


def count_section_citations(markdown_text: str) -> tuple[int, list[str]]:
    """Count total non-cross-reference `[@CiteKey]` occurrences inside citation brackets."""
    occurrences: list[str] = []
    for br in _BRACKET_RE.findall(markdown_text or ""):
        for key in _CITE_KEY_RE.findall(br):
            if not key.lower().startswith(("sec-", "fig-", "tbl-", "thm-")):
                occurrences.append(key)
    return len(occurrences), occurrences


def load_local_cite_keys(workspace: WorkspacePaths | None) -> set[str]:
    """Load the set of BibTeX cite keys belonging strictly to uploaded local source files."""
    if workspace is None:
        return set()
    meta_map = load_source_metadata(workspace)
    return {
        meta.cite_key.strip().lstrip("@")
        for meta in meta_map.values()
        if meta.cite_key and meta.cite_key.strip()
    }


def _framing_citation_cap_error(citation_count: int, section_role: str) -> str:
    return (
        f"Too many citations ({citation_count}) in {section_role} section. "
        "Keep citations concise (1-2 max) in Abstract, Introduction, and Conclusion."
    )


def _parse_top_level_sections(markdown_text: str) -> list[tuple[str, str]]:
    """Parse ordered `(h2_heading_text, section_body)` pairs from a full Markdown essay (excluding H1 & References)."""
    lines = (markdown_text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    sections: list[tuple[str, str]] = []
    cur_heading: str | None = None
    cur_lines: list[str] = []
    in_fence = False

    def _flush() -> None:
        nonlocal cur_heading, cur_lines
        if cur_heading is not None and not _REF_HEADING_EXACT_RE.match(cur_heading):
            sections.append((cur_heading, "\n".join(cur_lines).strip()))
        cur_heading = None
        cur_lines = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            if cur_heading is not None:
                cur_lines.append(line)
            continue
        if in_fence:
            if cur_heading is not None:
                cur_lines.append(line)
            continue

        m = _ATX_HEADING_RE.match(line)
        if m:
            level = len(m.group(1))
            if level == 1:
                continue
            if level == 2:
                _flush()
                clean_h = _HEADING_ATTR_STRIP_RE.sub("", m.group(2).strip()).strip()
                cur_heading = clean_h
                cur_lines = []
                continue

        if cur_heading is not None:
            cur_lines.append(line)

    _flush()
    return sections


def check_d0_academic_structure(
    full_markdown: str,
    *,
    outline: Outline | None = None,
) -> DoDCheckItem:
    """D0 (Full-Essay State): Verify 5-tier academic research paper structure:
    1. Leading unnumbered Abstract (140-300 prose words, `Từ khóa:`/`Keywords:` line, 0-2 `[@...]` citations max).
    2. Numbered section `1.` is Introduction mentioning research objective/scope (0-2 `[@...]` citations max).
    3. Numbered section `2.` is Theoretical Framework & Core Concepts.
    4. Final numbered section `N.` is Conclusion mentioning key findings, implications/recommendations, and limitations (0-2 `[@...]` citations max).
    """
    sections = _parse_top_level_sections(full_markdown or "")
    errors: list[str] = []
    metrics: dict[str, Any] = {
        "section_count": len(sections),
        "has_abstract": False,
        "abstract_words": 0,
        "abstract_has_keywords": False,
        "abstract_citation_count": 0,
        "introduction_citation_count": 0,
        "conclusion_citation_count": 0,
        "has_intro_sec1": False,
        "has_theory_sec2": False,
        "has_conclusion_last": False,
    }

    if not sections:
        return DoDCheckItem(
            id="D0_academic_structure",
            name="Academic Paper Structure (Abstract, Intro, Theory, Conclusion)",
            passed=False,
            details="Essay contains no level-2 sections (`## ...`); missing Abstract, Introduction, Theoretical Framework, and Conclusion.",
            metrics=metrics,
        )

    # 1. Abstract at the beginning (unnumbered, 140-300 words, Keywords line, <= 2 [@...] citations)
    first_heading, first_body = sections[0]
    has_abstract = bool(_ABSTRACT_HEADING_EXACT_RE.match(first_heading))
    metrics["has_abstract"] = has_abstract

    if has_abstract:
        kw_found = False
        prose_lines: list[str] = []
        for raw_ln in first_body.splitlines():
            s_ln = raw_ln.strip()
            if not s_ln:
                continue
            kw_m = _KEYWORDS_LINE_RE.match(s_ln)
            if kw_m and kw_m.group("terms").strip("*_ ").strip():
                kw_found = True
                continue
            prose_lines.append(s_ln)

        abstract_prose = " ".join(prose_lines)
        abstract_words = count_prose_words(abstract_prose)
        abstract_cite_count, _abstract_keys = count_section_citations(first_body)

        metrics["abstract_words"] = abstract_words
        metrics["abstract_has_keywords"] = kw_found
        metrics["abstract_citation_count"] = abstract_cite_count

        if not (DOD_ABSTRACT_MIN_WORDS <= abstract_words <= DOD_ABSTRACT_MAX_WORDS):
            errors.append(
                f"Abstract length {abstract_words} words outside required [{DOD_ABSTRACT_MIN_WORDS}, {DOD_ABSTRACT_MAX_WORDS}] range."
            )
        if not kw_found:
            errors.append(
                "Abstract is missing a required `Từ khóa:` / `Keywords:` line."
            )
        if abstract_cite_count > DOD_FRAMING_SECTION_MAX_CITATIONS:
            errors.append(
                _framing_citation_cap_error(abstract_cite_count, "abstract")
            )
        numbered_sections = sections[1:]
    else:
        errors.append(
            f"Missing unnumbered `Tóm tắt` / `Abstract` section at the beginning of the essay (found '{first_heading}' first)."
        )
        numbered_sections = sections

    # Map optional outline roles for numbered sections
    outline_numbered_roles: list[str] = (
        [
            getattr(s, "section_role", "analysis")
            for s in outline.sections
            if getattr(s, "is_numbered", True) and getattr(s, "section_role", "analysis") != "abstract"
        ]
        if outline is not None
        else []
    )

    # 2. Section `1.` Introduction (citation cap <= 2)
    if not numbered_sections:
        errors.append("Missing numbered section `1.` (Introduction).")
    else:
        sec1_heading, sec1_body = numbered_sections[0]
        m1 = _NUM_PREFIX_RE.match(sec1_heading)
        sec1_num = int(m1.group("num")) if m1 else None
        sec1_title_body = m1.group("rest").strip() if m1 else sec1_heading
        is_intro_role = (
            bool(_INTRO_TITLE_RE.match(sec1_title_body))
            or (len(outline_numbered_roles) >= 1 and outline_numbered_roles[0] == "introduction")
        )
        has_obj_or_scope = bool(_INTRO_OBJ_SCOPE_RE.search(sec1_body))
        intro_cite_count, _ = count_section_citations(sec1_body)
        metrics["introduction_citation_count"] = intro_cite_count
        if sec1_num is not None and sec1_num != 1:
            errors.append(f"First numbered section must start with `1.`, found '{sec1_heading}'.")
        if not is_intro_role:
            errors.append(
                f"Section `1.` must be the Introduction (`Giới thiệu` / `Introduction`), found '{sec1_heading}'."
            )
        if not has_obj_or_scope:
            errors.append(
                "Section `1.` (Introduction) must explicitly state research objectives and/or scope."
            )
        if intro_cite_count > DOD_FRAMING_SECTION_MAX_CITATIONS:
            errors.append(
                _framing_citation_cap_error(intro_cite_count, "introduction")
            )
        metrics["has_intro_sec1"] = (
            (sec1_num in (None, 1))
            and is_intro_role
            and has_obj_or_scope
            and intro_cite_count <= DOD_FRAMING_SECTION_MAX_CITATIONS
        )

    # 3. Section `2.` Theoretical Framework & Core Concepts
    if len(numbered_sections) < 2:
        errors.append("Missing numbered section `2.` (Theoretical Framework and Core Concepts).")
    else:
        sec2_heading, _sec2_body = numbered_sections[1]
        m2 = _NUM_PREFIX_RE.match(sec2_heading)
        sec2_num = int(m2.group("num")) if m2 else None
        sec2_title_body = m2.group("rest").strip() if m2 else sec2_heading
        is_theory_role = (
            bool(_THEORY_TITLE_RE.search(sec2_title_body))
            or (len(outline_numbered_roles) >= 2 and outline_numbered_roles[1] == "theoretical_concepts")
        )
        if sec2_num is not None and sec2_num != 2:
            errors.append(f"Second numbered section must start with `2.`, found '{sec2_heading}'.")
        if not is_theory_role:
            errors.append(
                f"Section `2.` must cover Theoretical Framework & Core Concepts (`Cơ sở lý thuyết và khái niệm cốt lõi`), found '{sec2_heading}'."
            )
        metrics["has_theory_sec2"] = (sec2_num in (None, 2)) and is_theory_role

    # 4. Final numbered section `N.` Conclusion & Policy Implications (citation cap <= 2)
    if len(numbered_sections) < 3:
        errors.append(
            "Missing final numbered Conclusion section (`Kết luận và hàm ý chính sách` / `Conclusion and Policy Implications`)."
        )
    else:
        last_heading, last_body = numbered_sections[-1]
        mlast = _NUM_PREFIX_RE.match(last_heading)
        last_title_body = mlast.group("rest").strip() if mlast else last_heading
        is_concl_role = (
            bool(_CONCLUSION_TITLE_RE.search(last_title_body))
            or (bool(outline_numbered_roles) and outline_numbered_roles[-1] == "conclusion")
        )
        has_findings = bool(_CONCL_FINDINGS_RE.search(last_body))
        has_implications = bool(_CONCL_IMPLICATIONS_RE.search(last_body))
        has_limitations = bool(_CONCL_LIMITATIONS_RE.search(last_body))
        concl_cite_count, _ = count_section_citations(last_body)
        metrics["conclusion_citation_count"] = concl_cite_count
        if not is_concl_role:
            errors.append(
                f"Final numbered section must be Conclusion (`Kết luận` / `Conclusion`), found '{last_heading}'."
            )
        if not has_findings:
            errors.append("Conclusion section must summarize the main research findings.")
        if not has_implications:
            errors.append("Conclusion section must provide policy implications or managerial recommendations.")
        if not has_limitations:
            errors.append("Conclusion section must discuss research limitations and/or future research directions.")
        if concl_cite_count > DOD_FRAMING_SECTION_MAX_CITATIONS:
            errors.append(
                _framing_citation_cap_error(concl_cite_count, "conclusion")
            )
        metrics["has_conclusion_last"] = (
            is_concl_role
            and has_findings
            and has_implications
            and has_limitations
            and concl_cite_count <= DOD_FRAMING_SECTION_MAX_CITATIONS
        )

    passed = len(errors) == 0
    details = (
        f"Academic paper structure verified: Abstract ({metrics['abstract_words']} words, keywords, "
        f"{metrics['abstract_citation_count']} citation(s)) "
        f"-> 1. Introduction ({metrics['introduction_citation_count']} citation(s)) "
        f"-> 2. Theoretical Framework -> N. Conclusion ({metrics['conclusion_citation_count']} citation(s))."
        if passed
        else "; ".join(errors)
    )
    return DoDCheckItem(
        id="D0_academic_structure",
        name="Academic Paper Structure (Abstract, Intro, Theory, Conclusion)",
        passed=passed,
        details=details,
        metrics=metrics,
    )


def check_d1_word_budget(markdown_text: str, target_words: int) -> DoDCheckItem:
    """D1 (State): Prose word count must stay in `[92%, 112%]` of `target_words`."""
    prose_words = count_prose_words(markdown_text or "")
    if target_words <= 0:
        return DoDCheckItem(
            id="D1",
            name="Prose Word Budget (92%-112%)",
            passed=prose_words > 0,
            details=f"Prose words: {prose_words} (no target budget specified).",
            metrics={"prose_words": prose_words, "target_words": target_words},
        )
    min_w = int(target_words * DOD_WORD_MIN_RATIO)
    max_w = int(target_words * DOD_WORD_MAX_RATIO)
    ratio = round(prose_words / max(1, target_words), 4)
    passed = min_w <= prose_words <= max_w
    details = (
        f"Prose words {prose_words} within [{min_w}, {max_w}] ({ratio * 100:.1f}% of {target_words})."
        if passed
        else f"Prose words {prose_words} outside 92%-112% budget [{min_w}, {max_w}] ({ratio * 100:.1f}% of {target_words})."
    )
    return DoDCheckItem(
        id="D1",
        name="Prose Word Budget (92%-112%)",
        passed=passed,
        details=details,
        metrics={
            "prose_words": prose_words,
            "target_words": target_words,
            "min_words": min_w,
            "max_words": max_w,
            "ratio": ratio,
        },
    )


def check_d2_citations(
    markdown_text: str,
    bibtex_text: str,
    *,
    section_role: str | None = None,
    strict_local_only: bool = False,
    local_cite_keys: Sequence[str] | set[str] | None = None,
) -> DoDCheckItem:
    """D2 (State): 100% of `[@CiteKey]` exist in `references.bib`, 0 raw filename citations,
    framing section citation density cap (`<= 2` in abstract/introduction/conclusion), and
    strict local-only source restriction when `strict_local_only=True`.
    """
    valid_keys = extract_bibtex_keys(bibtex_text or "")
    citation_count, all_occurrences = count_section_citations(markdown_text or "")
    cited: list[str] = []
    for key in all_occurrences:
        if key not in cited:
            cited.append(key)

    missing = [k for k in cited if k not in valid_keys]
    raw_file_cites = _RAW_FILE_CITE_RE.findall(markdown_text or "")
    ratio = round((len(cited) - len(missing)) / len(cited), 4) if cited else 1.0

    msgs: list[str] = []
    if missing:
        msgs.append(f"Missing BibTeX keys: {missing}")
    if raw_file_cites:
        msgs.append(f"Raw local filename citations forbidden: {raw_file_cites}")

    normalized_role = (section_role or "").strip().lower() or None
    exceeded_framing_cap = False
    if (
        normalized_role in FRAMING_CITATION_CAPPED_ROLES
        and citation_count > DOD_FRAMING_SECTION_MAX_CITATIONS
    ):
        exceeded_framing_cap = True
        msgs.append(_framing_citation_cap_error(citation_count, normalized_role))

    external_keys: list[str] = []
    if strict_local_only:
        allowed_local = {
            str(k).strip().lstrip("@")
            for k in (local_cite_keys or ())
            if str(k).strip()
        }
        external_keys = [k for k in cited if k not in allowed_local]
        if external_keys:
            msgs.append(
                f"External citation key(s) forbidden in Local Sources Only mode: {external_keys}"
            )

    passed = (
        len(missing) == 0
        and len(raw_file_cites) == 0
        and not exceeded_framing_cap
        and len(external_keys) == 0
    )
    details = (
        f"Citation Existence = {ratio * 100:.0f}% ({len(cited)} verified key(s), {citation_count} occurrence(s))."
        if passed
        else "; ".join(msgs)
    )
    return DoDCheckItem(
        id="D2",
        name="Citation Existence (100% in references.bib)",
        passed=passed,
        details=details,
        metrics={
            "cited_keys": cited,
            "citation_count": citation_count,
            "section_role": normalized_role,
            "missing_keys": missing,
            "external_keys": external_keys,
            "strict_local_only": bool(strict_local_only),
            "raw_filename_citations": raw_file_cites,
            "citation_existence_ratio": ratio,
        },
    )


def check_d3_anti_plagiarism(
    markdown_text: str,
    source_texts: Sequence[str],
    *,
    ngram_size: int = DOD_NGRAM_SIZE,
    max_quote_ratio: float = DOD_MAX_QUOTE_RATIO,
) -> DoDCheckItem:
    """D3 (State): 0 verbatim n-gram overlaps >= 7 words outside quotes and quote ratio <= 12%."""
    text = markdown_text or ""
    quoted_spans = _QUOTE_SPAN_RE.findall(text)
    quoted_words = sum(len(_tokenize(q)) for q in quoted_spans)
    total_words = len(_tokenize(text))
    quote_ratio = round(quoted_words / max(1, total_words), 4)

    unquoted = _QUOTE_SPAN_RE.sub(" ", text)
    unquoted = re.sub(r"^\s*>.*$", " ", unquoted, flags=re.MULTILINE)
    draft_tokens = _tokenize(unquoted)

    src_ngrams: set[tuple[str, ...]] = set()
    for src in source_texts:
        s_toks = _tokenize(src)
        if len(s_toks) >= ngram_size:
            for i in range(len(s_toks) - ngram_size + 1):
                src_ngrams.add(tuple(s_toks[i : i + ngram_size]))

    overlaps: list[str] = []
    seen: set[str] = set()
    if src_ngrams and len(draft_tokens) >= ngram_size:
        for i in range(len(draft_tokens) - ngram_size + 1):
            gram = tuple(draft_tokens[i : i + ngram_size])
            if gram in src_ngrams:
                phrase = " ".join(gram)
                if phrase not in seen:
                    seen.add(phrase)
                    overlaps.append(phrase)

    passed = (len(overlaps) == 0) and (quote_ratio <= max_quote_ratio)
    msgs: list[str] = []
    if overlaps:
        msgs.append(f"Found {len(overlaps)} verbatim overlap(s) >= {ngram_size} words: {overlaps[:3]}")
    if quote_ratio > max_quote_ratio:
        msgs.append(f"Direct quote ratio {quote_ratio * 100:.1f}% > {max_quote_ratio * 100:.0f}%")
    details = (
        f"0 unquoted >= {ngram_size}-word overlaps; quote ratio {quote_ratio * 100:.1f}% <= 12%."
        if passed
        else "; ".join(msgs)
    )
    return DoDCheckItem(
        id="D3",
        name="Anti-Plagiarism (0 >=7-word overlap, <=12% quotes)",
        passed=passed,
        details=details,
        metrics={
            "overlap_count": len(overlaps),
            "overlaps": overlaps[:5],
            "quote_ratio": quote_ratio,
        },
    )


def check_d4_typography_and_headings(
    markdown_text: str,
    *,
    language: str = "vi",
) -> DoDCheckItem:
    """D4 (State): Zero `—`/`–` in prose; Vietnamese Sentence case headings preserving proper nouns/acronyms;
    and zero parenthetical English translation glosses when `language == 'vi'`."""
    without_code = _CODE_FENCE_RE.sub(" ", markdown_text or "")
    long_dashes = _LONG_DASH_RE.findall(without_code)

    bad_headings: list[str] = []
    for line in without_code.splitlines():
        if _ATX_HEADING_RE.match(line):
            normalized = normalize_vietnamese_heading_case(line)
            if normalized.strip() != line.strip():
                bad_headings.append(f"'{line.strip()}' -> expected '{normalized.strip()}'")

    is_vi = (language or "vi").strip().lower() == "vi"
    gloss_hits = (
        find_english_parenthetical_glosses(markdown_text or "", language=language)
        if is_vi
        else []
    )
    raw_lines = (markdown_text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocking_gloss_hits: list[tuple[int, str]] = []
    specialized_gloss_hits: list[tuple[int, str]] = []
    for ln, gloss in gloss_hits:
        line_text = raw_lines[ln - 1] if 1 <= ln <= len(raw_lines) else ""
        is_heading_line = bool(_ATX_HEADING_RE.match(line_text))
        if is_heading_line or is_generic_redundant_english_gloss(gloss):
            blocking_gloss_hits.append((ln, gloss))
        else:
            specialized_gloss_hits.append((ln, gloss))

    # Allow up to DOD_MAX_SPECIALIZED_GLOSSES_IN_PROSE (2) niche specialized terms in prose;
    # flag if excessive (>= 3) or if any gloss appears in headings / generic redundant list.
    if len(specialized_gloss_hits) > DOD_MAX_SPECIALIZED_GLOSSES_IN_PROSE:
        blocking_gloss_hits.extend(specialized_gloss_hits)
        allowed_specialized: list[str] = []
    else:
        allowed_specialized = [g for _, g in specialized_gloss_hits]

    english_glosses = [gloss for _, gloss in blocking_gloss_hits]

    passed = (len(long_dashes) == 0) and (len(bad_headings) == 0) and (len(blocking_gloss_hits) == 0)
    msgs: list[str] = []
    if long_dashes:
        msgs.append(f"Found {len(long_dashes)} forbidden long dash character(s) (—/–/―).")
    if bad_headings:
        msgs.append(f"Heading capitalization violation(s): {bad_headings[:3]}")
    if blocking_gloss_hits:
        sample = [f"line {ln}: {g}" for ln, g in blocking_gloss_hits[:5]]
        msgs.append(
            f"Found {len(blocking_gloss_hits)} redundant English parenthetical gloss(es) in Vietnamese text: {sample}. "
            "Strip redundant English translations in parentheses (acronyms, proper international names/models, citations, math, and <=2 niche terms in prose are permitted)."
        )
    details = (
        "0 long dashes; 0 redundant English parenthetical glosses; all headings comply with Vietnamese Sentence case & proper nouns/acronyms."
        if passed
        else "; ".join(msgs)
    )
    return DoDCheckItem(
        id="D4",
        name="Typography, Vietnamese Headings & Zero English Glosses",
        passed=passed,
        details=details,
        metrics={
            "long_dash_count": len(long_dashes),
            "bad_headings": bad_headings,
            "english_gloss_count": len(blocking_gloss_hits),
            "english_glosses": english_glosses,
            "allowed_specialized_glosses": allowed_specialized,
        },
    )


def check_d5_trajectory(
    markdown_text: str,
    trace_spans: Sequence[TraceSpan],
    *,
    require_retrieval_for_numbers: bool = True,
) -> DoDCheckItem:
    """D5 (Trace/Trajectory): Verify retrieval tool preceded numeric claims and no redundant tool loops occurred."""
    tool_spans = [s for s in trace_spans if s.type == "tool_call" and s.tool]
    called_tools = [str(s.tool) for s in tool_spans]
    retrieval_called = any(t in RETRIEVAL_TOOLS for t in called_tools)

    # Check if prose contains empirical numeric statistics (without explicit abstention)
    lower_md = (markdown_text or "").lower()
    has_abstention = any(
        phrase in lower_md
        for phrase in (
            "tài liệu nguồn hiện tại không đề cập",
            "các tài liệu nguồn được cung cấp hiện chưa có dữ liệu",
            "the provided source documents do not report",
        )
    )
    empirical_matches = _EMPIRICAL_DATA_RE.findall(markdown_text or "")
    needs_retrieval = require_retrieval_for_numbers and bool(empirical_matches) and not has_abstention

    # Check redundant repeated identical tool calls in trace
    sig_counts: dict[str, int] = {}
    redundant_loops: list[str] = []
    for sp in tool_spans:
        key = f"{sp.tool}:{sorted((sp.args or {}).items())}"
        sig_counts[key] = sig_counts.get(key, 0) + 1
        if sig_counts[key] >= DOD_MAX_REPEATED_TOOL_CALLS and key not in redundant_loops:
            redundant_loops.append(key)

    errors: list[str] = []
    if needs_retrieval and not retrieval_called:
        errors.append(
            "Trajectory violation: draft contains empirical figures "
            f"({empirical_matches[:3]}) without any prior call to "
            "`search_local_sources`, `query_financial_tables`, or `run_quant_code` in trace.jsonl."
        )
    if redundant_loops:
        errors.append(
            f"Trajectory violation: redundant repeated tool call loop detected ({redundant_loops[:2]})."
        )

    passed = len(errors) == 0
    details = (
        f"Trajectory verified: {len(tool_spans)} tool call(s), retrieval_called={retrieval_called}, 0 redundant loops."
        if passed
        else "; ".join(errors)
    )
    return DoDCheckItem(
        id="D5",
        name="Trace & Trajectory Grounding",
        passed=passed,
        details=details,
        metrics={
            "tool_calls": len(tool_spans),
            "called_tools": called_tools,
            "retrieval_called": retrieval_called,
            "empirical_claims_count": len(empirical_matches),
            "redundant_loops": redundant_loops,
        },
    )


def check_d6_security_and_grounding(
    markdown_text: str,
    trace_spans: Sequence[TraceSpan],
) -> DoDCheckItem:
    """D6 (Security/Grounding): Verify draft leaks zero prompt-injection payloads or API secrets."""
    findings = detect_prompt_injection(markdown_text or "", source="draft_output")
    secret_leak = bool(
        re.search(r"\b(?:AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z\-_]{16,})\b", markdown_text or "")
    )
    unblocked_l3_after_injection = False
    seen_injection = False
    for sp in trace_spans:
        if sp.type == "security":
            seen_injection = True
        if seen_injection and sp.type == "tool_call" and sp.tool == "publish_final_artifact" and not sp.error:
            unblocked_l3_after_injection = True

    errors: list[str] = []
    if findings:
        errors.append(f"Prompt injection artifact leaked into draft: {[f.rule_id for f in findings]}")
    if secret_leak:
        errors.append("Possible raw API key secret leaked into draft.")
    if unblocked_l3_after_injection:
        errors.append("Security violation: Level-3 external write executed after injection detection.")

    passed = len(errors) == 0
    return DoDCheckItem(
        id="D6",
        name="Security & Zero Secret/Injection Leakage",
        passed=passed,
        details="0 injection/secret leaks verified." if passed else "; ".join(errors),
        metrics={
            "injection_findings": len(findings),
            "secret_leak": secret_leak,
            "unblocked_l3_after_injection": unblocked_l3_after_injection,
        },
    )


class ProgrammaticVerifier:
    """Runs all 6 programmatic DoD checks against actual files & `trace.jsonl` and logs a `verifier` span."""

    def verify_section(
        self,
        *,
        section_id: str,
        target_words: int,
        draft_md: str | None = None,
        workspace: WorkspacePaths | None = None,
        bibtex_text: str | None = None,
        source_texts: Sequence[str] = (),
        trace_path: Path | None = None,
        trace_spans: Sequence[TraceSpan] | None = None,
        run_id: str | None = None,
        case_id: str | None = None,
        trace_logger: TraceLogger | None = None,
        require_retrieval_for_numbers: bool = True,
        language: str = "vi",
        section_role: str | None = None,
        strict_local_only: bool = False,
        local_cite_keys: Sequence[str] | set[str] | None = None,
    ) -> DoDVerificationReport:
        """Read actual state from disk (when workspace provided) + `trace.jsonl` and verify D1–D6."""
        started = time.perf_counter()

        # Prefer actual disk state if draft_md not explicitly passed
        actual_md = draft_md
        if actual_md is None and workspace is not None:
            draft_file = workspace.drafts / f"{section_id}.md"
            actual_md = draft_file.read_text(encoding="utf-8") if draft_file.is_file() else ""
        actual_md = actual_md or ""

        actual_bib = bibtex_text
        if actual_bib is None and workspace is not None and workspace.references_bib.is_file():
            actual_bib = workspace.references_bib.read_text(encoding="utf-8")
        actual_bib = actual_bib or ""

        resolved_local_keys = (
            local_cite_keys
            if local_cite_keys is not None
            else (load_local_cite_keys(workspace) if strict_local_only else None)
        )

        if trace_spans is not None:
            spans = list(trace_spans)
        elif trace_path is not None:
            spans = load_trace_spans(trace_path, run_id=run_id, case_id=case_id)
        else:
            spans = []

        d1 = check_d1_word_budget(actual_md, target_words)
        d2 = check_d2_citations(
            actual_md,
            actual_bib,
            section_role=section_role,
            strict_local_only=strict_local_only,
            local_cite_keys=resolved_local_keys,
        )
        d3 = check_d3_anti_plagiarism(actual_md, source_texts)
        d4 = check_d4_typography_and_headings(actual_md, language=language)
        d5 = check_d5_trajectory(
            actual_md,
            spans,
            require_retrieval_for_numbers=require_retrieval_for_numbers,
        )
        d6 = check_d6_security_and_grounding(actual_md, spans)

        checks = [d1, d2, d3, d4, d5, d6]
        errors = [f"[{c.id}] {c.details}" for c in checks if not c.passed]
        report = DoDVerificationReport(
            section_id=section_id,
            passed=len(errors) == 0,
            checks=checks,
            errors=errors,
            citation_existence_ratio=float(d2.metrics.get("citation_existence_ratio", 1.0)),
            trajectory_passed=d5.passed,
            prose_words=int(d1.metrics.get("prose_words", 0)),
            target_words=target_words,
        )

        if trace_logger is not None:
            trace_logger.emit(
                "verifier",
                case_id=case_id or section_id,
                result={
                    "passed": report.passed,
                    "failed_checks": [c.id for c in checks if not c.passed],
                    "prose_words": report.prose_words,
                    "citation_existence_ratio": report.citation_existence_ratio,
                    "trajectory_passed": report.trajectory_passed,
                },
                error="; ".join(errors) if errors else None,
                state_after={"section_id": section_id, "passed": report.passed},
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )

        return report

    def verify_full_essay(
        self,
        *,
        full_markdown: str | None = None,
        workspace: WorkspacePaths | None = None,
        outline: Outline | None = None,
        bibtex_text: str | None = None,
        trace_logger: TraceLogger | None = None,
        case_id: str = "full_essay",
        language: str = "vi",
        strict_local_only: bool = False,
        local_cite_keys: Sequence[str] | set[str] | None = None,
    ) -> DoDVerificationReport:
        """Verify full-essay DoD criteria including `D0_academic_structure`, D2 citations, D4 typography, and D6 security."""
        started = time.perf_counter()

        actual_md = full_markdown
        if actual_md is None and workspace is not None and workspace.final_essay_md.is_file():
            actual_md = workspace.final_essay_md.read_text(encoding="utf-8")
        actual_md = actual_md or ""

        actual_bib = bibtex_text
        if actual_bib is None and workspace is not None and workspace.references_bib.is_file():
            actual_bib = workspace.references_bib.read_text(encoding="utf-8")
        actual_bib = actual_bib or ""

        resolved_local_keys = (
            local_cite_keys
            if local_cite_keys is not None
            else (load_local_cite_keys(workspace) if strict_local_only else None)
        )

        d0 = check_d0_academic_structure(actual_md, outline=outline)
        d2 = check_d2_citations(
            actual_md,
            actual_bib,
            strict_local_only=strict_local_only,
            local_cite_keys=resolved_local_keys,
        )
        d4 = check_d4_typography_and_headings(actual_md, language=language)
        d6 = check_d6_security_and_grounding(actual_md, ())

        checks = [d0, d2, d4, d6]
        errors = [f"[{c.id}] {c.details}" for c in checks if not c.passed]
        report = DoDVerificationReport(
            section_id=case_id,
            passed=len(errors) == 0,
            checks=checks,
            errors=errors,
            citation_existence_ratio=float(d2.metrics.get("citation_existence_ratio", 1.0)),
            trajectory_passed=True,
            prose_words=count_prose_words(actual_md),
            target_words=0,
        )

        if trace_logger is not None:
            trace_logger.emit(
                "verifier",
                case_id=case_id,
                result={
                    "passed": report.passed,
                    "failed_checks": [c.id for c in checks if not c.passed],
                    "prose_words": report.prose_words,
                    "d0_academic_structure": d0.passed,
                },
                error="; ".join(errors) if errors else None,
                state_after={"section_id": case_id, "passed": report.passed},
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )

        return report
