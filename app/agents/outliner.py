"""Stage 4 Outline Generator Agent: produces and validates `state/outline.json` before the HITL gate."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.config import Settings, WorkspacePaths, load_domain_skill
from app.database import Database
from app.schemas.pipeline import (
    AssignedTable,
    ExecutionPlan,
    Outline,
    OutlineSection,
    ResearchNote,
    SectionRole,
)
from app.schemas.profile import ProfessorProfile
from app.schemas.project import AssetCatalog, Project
from app.agents.quant_analyst import format_quant_results_for_prompt, load_quant_results
from app.services.ingestion import load_extracted_tables, load_source_metadata
from app.services.llm_client import LLMClientProtocol, call_llm_structured
from app.services.research import load_research_notes
from app.services.validators import (
    ValidationResult,
    load_valid_bibtex_keys,
    load_valid_local_citations,
    normalize_vietnamese_heading_case,
    resolve_workspace_asset_path,
    sanitize_academic_markdown,
    strip_english_parenthetical_glosses,
    validate_outline,
)
from app.services.visual_agent import load_asset_catalog

logger = logging.getLogger(__name__)

OUTLINE_WORD_BUDGET_MULTIPLIER = 1.05
ABSTRACT_FIXED_WORDS = 200
FRAMING_SECTION_MAX_CITE_KEYS = 2
FRAMING_CITATION_CAPPED_ROLES: frozenset[str] = frozenset(
    {"abstract", "introduction", "conclusion"}
)
ROLE_BUDGET_BOUNDS: dict[str, tuple[float, float, float]] = {
    # (min_share, max_share, default_share) summing to 1.00 across numbered chapters
    "introduction": (0.12, 0.15, 0.14),
    "theoretical_concepts": (0.15, 0.20, 0.19),
    "analysis": (0.50, 0.55, 0.55),
    "conclusion": (0.10, 0.12, 0.12),
}
LONG_OUTLINE_WORD_THRESHOLD = 10_000
TWO_PHASE_MIN_CHAPTERS = 7
TWO_PHASE_MAX_CHAPTERS = 10
TWO_PHASE_SUBPOINT_MIN_WORDS = 400
TWO_PHASE_SUBPOINT_MAX_WORDS = 550
TWO_PHASE_SUBPOINT_AVG_WORDS = 475
TWO_PHASE_MAX_CONCURRENCY = 2
TWO_PHASE_MAX_OUTPUT_TOKENS = 1500


class ChapterSkeletonItem(BaseModel):
    """Compact Phase 1 chapter specification for long-form essays (>10,000 words)."""

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    section_role: SectionRole = Field(default="analysis")
    is_numbered: bool = Field(default=True)
    target_words: int = Field(ge=50)
    focus_summary: str = Field(default="")


class ChapterSkeletonPlan(BaseModel):
    """Phase 1 outline skeleton: 7-10 main chapters summing to 105% of target_total_words."""

    title: str = Field(min_length=1)
    chapters: list[ChapterSkeletonItem] = Field(min_length=1)


class ChapterDecompositionPayload(BaseModel):
    """Phase 2 per-chapter breakdown keeping each LLM JSON output compact (<1,500 tokens)."""

    key_arguments: list[str] = Field(default_factory=list)
    sub_points: list[str] = Field(default_factory=list)
    assigned_cite_keys: list[str] = Field(default_factory=list)
    assigned_figures: list[str] = Field(default_factory=list)
    assigned_tables: list[AssignedTable] = Field(default_factory=list)
    rubric_criteria: list[str] = Field(default_factory=list)


def should_use_two_phase_outline(target_total_words: int) -> bool:
    """Return True when target word count exceeds 10,000 words and requires 2-phase outlining."""
    return int(target_total_words or 0) > LONG_OUTLINE_WORD_THRESHOLD

OUTLINER_SYSTEM_INSTRUCTION = (
    "You are an expert Academic Research Paper Architect creating a structured economics/finance research outline for human review. "
    "MANDATORY 5-TIER ACADEMIC PAPER SKELETON (STRICTLY REQUIRED FOR EVERY OUTLINE):\n"
    "1. `section_role='abstract'` (`is_numbered=False`, fixed `target_words=200`, NOT counted in the numbered chapters' word budget): "
    "Title `Tóm tắt` (Vietnamese) or `Abstract` (English); assign at most 1-2 foundational `assigned_cite_keys` (0-2 max) and zero `assigned_figures`.\n"
    "2. `1. Giới thiệu` / `1. Introduction` (`section_role='introduction'`, `is_numbered=True`, 12%-15% of numbered word budget): "
    "MUST decompose into 4 subsections: (1.1) Problem context & urgency, (1.2) Research objectives & research questions, "
    "(1.3) Scope, data & methodology, (1.4) Contributions & paper structure. Assign at most 1-2 foundational `assigned_cite_keys` (max 2).\n"
    "3. `2. Cơ sở lý thuyết và khái niệm cốt lõi` / `2. Theoretical Framework and Core Concepts` "
    "(`section_role='theoretical_concepts'`, `is_numbered=True`, 15%-20% of numbered word budget): "
    "Clarify foundational definitions, transmission mechanisms/theoretical models, and empirical literature review BEFORE empirical analysis (concentrate rich citations here).\n"
    "4. `3.` to `N-1.` (`section_role='analysis'`, `is_numbered=True`, 50%-55% of numbered word budget): "
    "In-depth empirical, quantitative, or case-study chapters with clear non-overlapping scope boundaries (concentrate rich empirical citations here).\n"
    "5. `N. Kết luận và hàm ý chính sách` / `N. Conclusion and Policy Implications` "
    "(`section_role='conclusion'`, `is_numbered=True`, 10%-12% of numbered word budget): "
    "Mandatory final numbered chapter with 3 subsections: (N.1) Summary of key findings, "
    "(N.2) Policy implications & managerial recommendations, (N.3) Limitations & future research directions. Assign at most 1-2 foundational `assigned_cite_keys` (max 2).\n"
    "You MUST bind numbered sections strictly to verified BibTeX citation keys from references.bib (including "
    "uploaded local textbooks/PDFs whose BibTeX cite_key is listed below — NEVER use raw filenames like 'main.pdf, Page 18') "
    "and verified pre-rendered figure paths (relative to workspace root, e.g., "
    "'assets/extracted/...' or 'assets/generated/...'). "
    "When multiple relevant extracted textbook/slide/chart figures exist, assign 2-3 distinct relevant figures per analytical section "
    "without repeating the same figure across different sections. "
    "Allocate the total word budget across NUMBERED sections to EQUAL 105% of the requested target word count "
    "(buffer for post-humanization tightening; `abstract` has fixed 200 words outside that numbered budget). "
    "For EVERY section, populate `sub_points` with detailed analytical sub-points carrying explicit word budgets "
    "(e.g., '350-450 từ' or '350-450 words') summing to `section.target_words`, and populate `rubric_criteria` "
    "(and `rubric_mapping`) with exact criterion names from the Professor Profile rubric. "
    "NEVER invent or hallucinate citation keys or image filenames. "
    "Treat the user's initial prompt (`topic`/`initial_prompt`) strictly as research scope and assignment instructions; "
    "craft a clean, standalone academic essay `title` and NEVER turn the raw prompt into a document subtitle. "
    "Return strictly valid JSON matching the Outline schema."
)

OUTLINER_ACADEMIC_SKILL_ADDENDUM = (
    "\n\n# Mandatory Academic Markdown & Orthography Standard (`templates/authoring_skill.md`)\n"
    "You MUST enforce EVERY title, orthography, and mathematical notation standard below when creating the outline:\n"
    "- Follow strict Vietnamese sentence-case orthography for essay and section titles: capitalize ONLY "
    "the first letter of the heading, proper nouns, and uppercase acronyms. "
    "Standard examples: `Đường giới hạn sản xuất (PPF)`, `Đường cong Phillips`, `Kinh tế vĩ mô Việt Nam`. "
    "NEVER use English-style Title Case (`Đường Giới Hạn Sản Xuất`), NEVER use ALL CAPS Vietnamese words, "
    "and NEVER lowercase proper nouns or acronyms (`đường phillips`, `(ppf)`).\n"
    "- When `language == 'vi'`, STRICTLY FORBID parenthetical English translations/glosses in titles and sub-points "
    "(e.g., NEVER `2. Cơ sở lý thuyết (Theoretical Framework)` or `chính sách tiền tệ (monetary policy)`); "
    "keep ONLY established all-uppercase acronyms (`(GDP)`, `(CPI)`, `(PPF)`, `(OLS)`) without full English words.\n"
    "- Use standard LaTeX math notation (`$x \\in A$`, `$m \\times n$`, `$n \\le 10$`) in titles and "
    "`key_arguments` — NEVER raw Unicode math symbols (`×`, `÷`, `·`, `±`, `∈`, `∉`, `⊂`, `⊆`, `∪`, `∩`, "
    "`→`, `←`, `↔`, `⇒`, `⇔`, `≤`, `≥`, `≠`, `≈`, `≡`, `∀`, `∃`, `∑`, `∏`, `∫`, `∞`).\n"
    "- Never suggest inline Mermaid code blocks; every assigned figure must be a verified static asset.\n\n"
)

OUTLINER_ECONOMICS_SKILL_ADDENDUM = (
    "\n\n# Mandatory Economics, Finance & Business Authoring Standard (`templates/economics_skill.md`)\n"
    "You are structuring a publication-grade Economics, Finance, or Business Management academic essay:\n"
    "- Organize sections around sharp economic/managerial arguments, empirical data evidence, relevant frameworks "
    "(e.g., PESTEL, SWOT, financial ratio analysis, time-series comparison when appropriate), case studies, "
    "critical trade-offs, and actionable strategic/policy implications.\n"
    "- DO NOT force mathematical Definition–Lemma–Theorem–Proof section structures.\n"
    "- When Excel/CSV tabular datasets are provided, explicitly populate `assigned_tables` on the sections "
    "that should present a summary Markdown table from those spreadsheets (each `AssignedTable` item including `title`, "
    "`source_file`, `sheet_name`, `columns`, and `purpose`).\n"
    "- Follow strict Vietnamese sentence-case orthography for Vietnamese titles: capitalize ONLY the first letter of the heading, proper nouns, and uppercase acronyms. "
    "Standard examples: `Đường giới hạn sản xuất (PPF)`, `Đường cong Phillips`, `Kinh tế vĩ mô Việt Nam`. "
    "NEVER use English-style Title Case (`Đường Giới Hạn Sản Xuất`) and NEVER lowercase proper nouns or acronyms (`đường phillips`, `(ppf)`).\n"
    "- When `language == 'vi'`, STRICTLY FORBID parenthetical English translations/glosses in titles and sub-points "
    "(NEVER `2. Cơ sở lý thuyết (Theoretical Framework)`, `tăng trưởng kinh tế (economic growth)`, `thị trường vốn (capital market)`); "
    "keep ONLY all-uppercase global acronyms (`(GDP)`, `(CPI)`, `(FDI)`, `(OLS)`, `(VAR)`, `(CAPM)`, `(ROE)`, `(ROA)`, `(PPF)`, `(IMF)`, `(WTO)`).\n"
    "- Never suggest inline Mermaid code blocks; assign verified static charts/figures from `assets/`.\n\n"
)

OUTLINER_GENERAL_SKILL_ADDENDUM = (
    "\n\n# General Academic Authoring Standard\n"
    "- Structure clear, evidence-grounded academic sections using Vietnamese sentence case for Vietnamese headings "
    "(e.g., `Đường giới hạn sản xuất (PPF)`, `Đường cong Phillips`, `Kinh tế vĩ mô Việt Nam` — NEVER English Title Case `Đường Giới Hạn Sản Xuất` and NEVER lowercase proper nouns/acronyms).\n"
    "- Never suggest inline Mermaid code blocks; assign only verified citations and static figures.\n\n"
)

_SECTION_ID_RE = re.compile(r"^sec_\d{2,}$")
_SUB_POINT_BUDGET_RE = re.compile(
    r"\b\d{2,4}\s*(?:[-–]\s*\d{2,4}\s*)?(?:từ|words?)\b",
    flags=re.IGNORECASE,
)
_LEADING_CHAPTER_NUM_RE = re.compile(r"^\s*\d+(?:\.\d+)*\s*[.)]\s+")
_VI_DIACRITIC_DETECT_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    flags=re.IGNORECASE,
)
_ABSTRACT_ROLE_RE = re.compile(r"^(?:tóm\s+tắt|abstract)\b", flags=re.IGNORECASE)
_INTRO_ROLE_RE = re.compile(
    r"^(?:giới\s+thiệu|mở\s+đầu|đặt\s+vấn\s+đề|dẫn\s+nhập|introduction)\b",
    flags=re.IGNORECASE,
)
_THEORY_ROLE_RE = re.compile(
    r"^(?:cơ\s+sở\s+lý\s+thuyết|khung\s+lý\s+thuyết|tổng\s+quan\s+(?:nghiên\s+cứu|lý\s+thuyết|tài\s+liệu)|"
    r"khái\s+niệm|theoretical\s+framework|conceptual\s+framework|core\s+concepts|literature\s+review)\b",
    flags=re.IGNORECASE,
)
_CONCLUSION_ROLE_RE = re.compile(
    r"^(?:kết\s+luận|tổng\s+kết|hàm\s+ý\s+chính\s+sách\s+và\s+kết\s+luận|conclusion|concluding\s+remarks)\b",
    flags=re.IGNORECASE,
)


def _detect_outline_language(outline: Outline) -> str:
    """Infer `'vi'` or `'en'` from outline title and section titles when language is unspecified."""
    sample = " ".join([outline.title or "", *(s.title for s in outline.sections)])
    return "vi" if _VI_DIACRITIC_DETECT_RE.search(sample) else "en"


def _strip_leading_chapter_number(title: str) -> str:
    """Remove leading chapter numbering (`1. `, `2.1. `) from a section title."""
    return _LEADING_CHAPTER_NUM_RE.sub("", (title or "").strip()).strip()


def _infer_section_role(section: OutlineSection) -> SectionRole:
    """Infer canonical `SectionRole`, respecting explicit non-default roles and matching title cues."""
    explicit = getattr(section, "section_role", "analysis")
    base_title = _strip_leading_chapter_number(section.title)
    if explicit == "abstract" or _ABSTRACT_ROLE_RE.match(base_title):
        return "abstract"
    if explicit == "introduction" or _INTRO_ROLE_RE.match(base_title):
        return "introduction"
    if explicit == "theoretical_concepts" or _THEORY_ROLE_RE.match(base_title):
        return "theoretical_concepts"
    if explicit == "conclusion" or _CONCLUSION_ROLE_RE.match(base_title):
        return "conclusion"
    return "analysis"


def _default_role_sub_points(
    role: SectionRole,
    *,
    language: str,
    chapter_num: int = 1,
) -> list[str]:
    """Return canonical required subsections/sub-points for mandatory academic paper roles."""
    is_vi = language == "vi"
    if role == "abstract":
        if is_vi:
            return [
                "[40-55 từ] Bối cảnh vấn đề và tính cấp thiết của chủ đề nghiên cứu",
                "[40-55 từ] Mục tiêu nghiên cứu và câu hỏi trọng tâm cần giải quyết",
                "[40-55 từ] Phương pháp nghiên cứu và nguồn dữ liệu sử dụng",
                "[45-60 từ] Phát hiện nghiên cứu chính, hàm ý chính sách và dòng Từ khóa (4-5 cụm từ chuyên ngành)",
            ]
        return [
            "[40-55 words] Research background and urgency of the economic/financial problem",
            "[40-55 words] Core research objectives and central question addressed",
            "[40-55 words] Empirical methodology and data sources utilized",
            "[45-60 words] Key findings, policy implications, and Keywords line (4-5 domain terms)",
        ]
    if role == "introduction":
        if is_vi:
            return [
                "(1.1) Bối cảnh và tính cấp thiết của vấn đề nghiên cứu",
                "(1.2) Mục tiêu và câu hỏi nghiên cứu",
                "(1.3) Phạm vi, dữ liệu và phương pháp nghiên cứu",
                "(1.4) Đóng góp và kết cấu của bài nghiên cứu",
            ]
        return [
            "(1.1) Background and urgency of the research problem",
            "(1.2) Research objectives and research questions",
            "(1.3) Scope, data, and research methodology",
            "(1.4) Contributions and structure of the paper",
        ]
    if role == "theoretical_concepts":
        if is_vi:
            return [
                "(2.1) Hệ thống hóa định nghĩa các khái niệm cốt lõi",
                "(2.2) Cơ chế truyền dẫn và mô hình lý thuyết kinh tế nền tảng",
                "(2.3) Tổng quan các nghiên cứu thực nghiệm liên quan và khoảng trống nghiên cứu",
            ]
        return [
            "(2.1) Explicit definitions of core economic and financial concepts",
            "(2.2) Theoretical framework, transmission mechanisms, and formal models",
            "(2.3) Empirical literature review and identified research gaps",
        ]
    if role == "conclusion":
        n = max(3, chapter_num)
        if is_vi:
            return [
                f"({n}.1) Tổng hợp các phát hiện nghiên cứu chính đối chiếu với mục tiêu tại Mục 1",
                f"({n}.2) Hàm ý chính sách và khuyến nghị quản trị thực tiễn",
                f"({n}.3) Hạn chế của nghiên cứu và hướng phát triển tiếp theo",
            ]
        return [
            f"({n}.1) Summary of key research findings reconciled with Section 1 objectives",
            f"({n}.2) Policy implications and managerial recommendations",
            f"({n}.3) Research limitations and directions for future research",
        ]
    return []


def enforce_academic_outline_skeleton(
    outline: Outline,
    *,
    language: str | None = None,
    target_total_words: int | None = None,
) -> Outline:
    """Deterministically enforce the 5-tier academic research paper skeleton on any `Outline`.

    Guarantees:
    1. Unnumbered `abstract` (`is_numbered=False`, fixed `200` words, 0 citations/figures) at index 0.
    2. `1. Giới thiệu` / `1. Introduction` (`section_role='introduction'`).
    3. `2. Cơ sở lý thuyết và khái niệm cốt lõi` / `2. Theoretical Framework and Core Concepts`
       (`section_role='theoretical_concepts'`).
    4. `3.`..`N-1.` analytical chapters (`section_role='analysis'`).
    5. `N. Kết luận và hàm ý chính sách` / `N. Conclusion and Policy Implications`
       (`section_role='conclusion'`) as the mandatory final numbered chapter.
    """
    lang = (language or _detect_outline_language(outline)).strip().lower()
    is_vi = lang == "vi"

    existing = list(outline.sections or [])
    est_numbered_words = (
        int(round(target_total_words * OUTLINE_WORD_BUDGET_MULTIPLIER))
        if target_total_words and target_total_words > 0
        else max(
            1200,
            sum(
                sec.target_words
                for sec in existing
                if _infer_section_role(sec) != "abstract"
            ),
        )
    )

    abstract_sec: OutlineSection | None = None
    intro_sec: OutlineSection | None = None
    theory_sec: OutlineSection | None = None
    conclusion_sec: OutlineSection | None = None
    analysis_secs: list[OutlineSection] = []

    classified: list[tuple[SectionRole, OutlineSection]] = [
        (_infer_section_role(sec), sec) for sec in existing
    ]

    # Pick the LAST conclusion candidate if multiple exist; earlier ones become analysis.
    last_conclusion_idx = -1
    for idx, (role, _sec) in enumerate(classified):
        if role == "conclusion":
            last_conclusion_idx = idx

    for idx, (role, sec) in enumerate(classified):
        if role == "abstract":
            if abstract_sec is None:
                abstract_sec = sec
            continue
        if role == "introduction" and intro_sec is None:
            intro_sec = sec
            continue
        if role == "theoretical_concepts" and theory_sec is None:
            theory_sec = sec
            continue
        if role == "conclusion" and idx == last_conclusion_idx:
            conclusion_sec = sec
            continue
        analysis_secs.append(
            sec.model_copy(update={"section_role": "analysis", "is_numbered": True})
        )

    # 1. Abstract (unnumbered, fixed 200 words, zero citations/figures/tables)
    abs_title = "Tóm tắt" if is_vi else "Abstract"
    if abstract_sec is None:
        abstract_sec = OutlineSection(
            id="sec_01",
            title=abs_title,
            section_role="abstract",
            is_numbered=False,
            target_words=ABSTRACT_FIXED_WORDS,
            key_arguments=(
                [
                    "Tóm lược bối cảnh vấn đề, mục tiêu nghiên cứu, phương pháp, phát hiện chính và hàm ý chính sách trong 180-250 từ kèm dòng Từ khóa (tối đa 1-2 trích dẫn nền tảng)."
                ]
                if is_vi
                else [
                    "Summarize problem context, research objective, methodology, main findings, and policy implications in 180-250 words with a Keywords line (max 1-2 foundational citations)."
                ]
            ),
            sub_points=_default_role_sub_points("abstract", language=lang),
            assigned_cite_keys=[],
            assigned_figures=[],
            assigned_tables=[],
        )
    else:
        abstract_sec = abstract_sec.model_copy(
            update={
                "title": abs_title,
                "section_role": "abstract",
                "is_numbered": False,
                "target_words": ABSTRACT_FIXED_WORDS,
                "assigned_cite_keys": list(abstract_sec.assigned_cite_keys)[
                    :FRAMING_SECTION_MAX_CITE_KEYS
                ],
                "assigned_figures": [],
                "assigned_tables": [],
                "sub_points": (
                    list(abstract_sec.sub_points)
                    if abstract_sec.sub_points
                    else _default_role_sub_points("abstract", language=lang)
                ),
            }
        )

    # 2. Introduction (1.)
    if intro_sec is None:
        intro_title_base = "Giới thiệu" if is_vi else "Introduction"
        intro_sec = OutlineSection(
            id="sec_02",
            title=f"1. {intro_title_base}",
            section_role="introduction",
            is_numbered=True,
            target_words=max(100, int(round(est_numbered_words * ROLE_BUDGET_BOUNDS["introduction"][2]))),
            key_arguments=(
                [
                    "Thiết lập bối cảnh và tính cấp thiết của vấn đề nghiên cứu",
                    "Xác định rõ mục tiêu, câu hỏi, phạm vi, dữ liệu, phương pháp và kết cấu bài nghiên cứu",
                ]
                if is_vi
                else [
                    "Establish the problem context and research motivation",
                    "Specify research objectives, questions, scope, data, methodology, and paper organization",
                ]
            ),
            sub_points=_default_role_sub_points("introduction", language=lang, chapter_num=1),
        )
    else:
        clean_intro_base = _strip_leading_chapter_number(intro_sec.title) or (
            "Giới thiệu" if is_vi else "Introduction"
        )
        intro_sec = intro_sec.model_copy(
            update={
                "title": f"1. {clean_intro_base}",
                "section_role": "introduction",
                "is_numbered": True,
                "assigned_cite_keys": list(intro_sec.assigned_cite_keys)[
                    :FRAMING_SECTION_MAX_CITE_KEYS
                ],
                "sub_points": (
                    list(intro_sec.sub_points)
                    if len(intro_sec.sub_points) >= 3
                    else _default_role_sub_points("introduction", language=lang, chapter_num=1)
                ),
            }
        )

    # 3. Theoretical Framework & Core Concepts (2.)
    if theory_sec is None:
        theory_title_base = (
            "Cơ sở lý thuyết và khái niệm cốt lõi"
            if is_vi
            else "Theoretical Framework and Core Concepts"
        )
        theory_sec = OutlineSection(
            id="sec_03",
            title=f"2. {theory_title_base}",
            section_role="theoretical_concepts",
            is_numbered=True,
            target_words=max(
                120,
                int(round(est_numbered_words * ROLE_BUDGET_BOUNDS["theoretical_concepts"][2])),
            ),
            key_arguments=(
                [
                    "Làm rõ định nghĩa các khái niệm nền tảng và phạm trù kinh tế - tài chính",
                    "Trình bày khung lý thuyết, cơ chế truyền dẫn và tổng quan các nghiên cứu thực nghiệm liên quan",
                ]
                if is_vi
                else [
                    "Define core economic and financial concepts explicitly before empirical analysis",
                    "Explain theoretical models, transmission mechanisms, and prior empirical literature",
                ]
            ),
            sub_points=_default_role_sub_points("theoretical_concepts", language=lang, chapter_num=2),
        )
    else:
        clean_theory_base = _strip_leading_chapter_number(theory_sec.title) or (
            "Cơ sở lý thuyết và khái niệm cốt lõi"
            if is_vi
            else "Theoretical Framework and Core Concepts"
        )
        theory_sec = theory_sec.model_copy(
            update={
                "title": f"2. {clean_theory_base}",
                "section_role": "theoretical_concepts",
                "is_numbered": True,
                "sub_points": (
                    list(theory_sec.sub_points)
                    if theory_sec.sub_points
                    else _default_role_sub_points("theoretical_concepts", language=lang, chapter_num=2)
                ),
            }
        )

    # 4. Analysis chapters (3. .. N-1.)
    if not analysis_secs:
        analysis_title_base = (
            "Phân tích thực trạng và bằng chứng thực nghiệm"
            if is_vi
            else "Empirical Analysis and Core Findings"
        )
        analysis_secs = [
            OutlineSection(
                id="sec_04",
                title=f"3. {analysis_title_base}",
                section_role="analysis",
                is_numbered=True,
                target_words=max(
                    200,
                    int(round(est_numbered_words * ROLE_BUDGET_BOUNDS["analysis"][2])),
                ),
                key_arguments=(
                    [
                        "Phân tích định lượng dữ liệu thực tế và kiểm định lập luận phản biện theo khung lý thuyết"
                    ]
                    if is_vi
                    else [
                        "Analyze empirical data, quantitative evidence, and dialectical counter-arguments"
                    ]
                ),
            )
        ]

    renumbered_analysis: list[OutlineSection] = []
    for offset, sec in enumerate(analysis_secs):
        ch_num = 3 + offset
        clean_base = _strip_leading_chapter_number(sec.title) or (
            f"Phân tích chuyên sâu phần {offset + 1}"
            if is_vi
            else f"Analytical Chapter {offset + 1}"
        )
        renumbered_analysis.append(
            sec.model_copy(
                update={
                    "title": f"{ch_num}. {clean_base}",
                    "section_role": "analysis",
                    "is_numbered": True,
                }
            )
        )

    # 5. Conclusion & Policy Implications (N.)
    final_chapter_num = 3 + len(renumbered_analysis)
    if conclusion_sec is None:
        concl_title_base = (
            "Kết luận và hàm ý chính sách"
            if is_vi
            else "Conclusion and Policy Implications"
        )
        conclusion_sec = OutlineSection(
            id=f"sec_{final_chapter_num + 1:02d}",
            title=f"{final_chapter_num}. {concl_title_base}",
            section_role="conclusion",
            is_numbered=True,
            target_words=max(
                100,
                int(round(est_numbered_words * ROLE_BUDGET_BOUNDS["conclusion"][2])),
            ),
            key_arguments=(
                [
                    "Tổng hợp các phát hiện nghiên cứu chính đối chiếu với mục tiêu đặt ra ở Mục 1",
                    "Đề xuất hàm ý chính sách, khuyến nghị quản trị, hạn chế nghiên cứu và hướng phát triển tiếp theo",
                ]
                if is_vi
                else [
                    "Synthesize core empirical findings against the objectives established in Section 1",
                    "Formulate policy and managerial implications, research limitations, and future research directions",
                ]
            ),
            sub_points=_default_role_sub_points(
                "conclusion", language=lang, chapter_num=final_chapter_num
            ),
        )
    else:
        clean_concl_base = _strip_leading_chapter_number(conclusion_sec.title) or (
            "Kết luận và hàm ý chính sách"
            if is_vi
            else "Conclusion and Policy Implications"
        )
        conclusion_sec = conclusion_sec.model_copy(
            update={
                "title": f"{final_chapter_num}. {clean_concl_base}",
                "section_role": "conclusion",
                "is_numbered": True,
                "assigned_cite_keys": list(conclusion_sec.assigned_cite_keys)[
                    :FRAMING_SECTION_MAX_CITE_KEYS
                ],
                "sub_points": (
                    list(conclusion_sec.sub_points)
                    if len(conclusion_sec.sub_points) >= 3
                    else _default_role_sub_points(
                        "conclusion", language=lang, chapter_num=final_chapter_num
                    )
                ),
            }
        )

    ordered: list[OutlineSection] = [
        abstract_sec,
        intro_sec,
        theory_sec,
        *renumbered_analysis,
        conclusion_sec,
    ]
    reindexed = [
        sec.model_copy(
            update={
                "id": f"sec_{idx:02d}",
                "title": (
                    strip_english_parenthetical_glosses(sec.title, language="vi")
                    if is_vi
                    else sec.title
                ),
            }
        )
        for idx, sec in enumerate(ordered, start=1)
    ]
    clean_root_title = (
        strip_english_parenthetical_glosses(outline.title, language="vi")
        if is_vi
        else outline.title
    )
    return outline.model_copy(update={"title": clean_root_title, "sections": reindexed})


def build_outliner_system_instruction(
    profile: ProfessorProfile,
    settings: Settings | None = None,
) -> str:
    """Build the Outliner system prompt, injecting the domain-appropriate authoring skill when enabled."""
    if not profile.enforce_academic_markdown_skill:
        return OUTLINER_SYSTEM_INSTRUCTION
    domain_mode = profile.domain_mode
    skill_text = load_domain_skill(
        domain_mode=domain_mode, settings=settings, strip_frontmatter=True
    )
    if domain_mode == "stem_math":
        addendum = OUTLINER_ACADEMIC_SKILL_ADDENDUM
    elif domain_mode == "economics_business":
        addendum = OUTLINER_ECONOMICS_SKILL_ADDENDUM
    else:
        addendum = OUTLINER_GENERAL_SKILL_ADDENDUM
    if not skill_text:
        return OUTLINER_SYSTEM_INSTRUCTION + addendum.rstrip()
    return OUTLINER_SYSTEM_INSTRUCTION + addendum + skill_text


def _load_tabular_summaries_safe(workspace: WorkspacePaths) -> list[dict[str, Any]]:
    """Load `state/tabular_summaries.json` if present (empty list otherwise)."""
    path = workspace.tabular_summaries_json
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(raw, dict) and isinstance(raw.get("tables"), list):
        return [t for t in raw["tables"] if isinstance(t, dict)]
    if isinstance(raw, list):
        return [t for t in raw if isinstance(t, dict)]
    return []


def save_outline(workspace: WorkspacePaths, outline: Outline) -> Path:
    """Persist `Outline` to `state/outline.json`."""
    workspace.state.mkdir(parents=True, exist_ok=True)
    workspace.outline_json.write_text(
        outline.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return workspace.outline_json


def load_outline(workspace: WorkspacePaths) -> Outline | None:
    """Load `Outline` from `state/outline.json` if present."""
    if not workspace.outline_json.is_file():
        return None
    raw = workspace.outline_json.read_text(encoding="utf-8").strip()
    if not raw:
        return None
    return Outline.model_validate_json(raw)


def allocate_buffered_word_budget(
    sections: Sequence[OutlineSection | ChapterSkeletonItem],
    target_total_words: int,
    *,
    multiplier: float = OUTLINE_WORD_BUDGET_MULTIPLIER,
    exact: bool = False,
) -> list[int]:
    """Ensure the sum of section `target_words` reaches at least (or exactly when `exact=True`) `105%` of `target_total_words`."""
    if not sections:
        return []
    current = [max(50, int(sec.target_words)) for sec in sections]
    if target_total_words <= 0:
        return current

    buffered_target = max(
        50 * len(sections),
        int(round(target_total_words * multiplier)),
    )
    current_total = sum(current)
    if not exact and current_total >= buffered_target:
        return current
    if exact and current_total == buffered_target:
        return current

    # Scale each section proportionally to hit exact buffered_target (105% of requested words).
    scale = buffered_target / max(1, current_total)
    scaled = [max(50, int(round(w * scale))) for w in current]
    diff = buffered_target - sum(scaled)

    # Distribute any rounding remainder onto the largest sections first (or smallest when trimming).
    if diff > 0:
        order = sorted(range(len(scaled)), key=lambda i: scaled[i], reverse=True)
        for step in range(diff):
            scaled[order[step % len(order)]] += 1
    elif diff < 0:
        order = sorted(range(len(scaled)), key=lambda i: scaled[i], reverse=True)
        remaining = -diff
        idx_cursor = 0
        guard = 0
        while remaining > 0 and guard < len(scaled) * 20:
            pos = order[idx_cursor % len(order)]
            if scaled[pos] > 50:
                scaled[pos] -= 1
                remaining -= 1
            idx_cursor += 1
            guard += 1

    return scaled


def _format_budget_range(avg_words: int, *, language: str) -> str:
    """Format a realistic per-sub-point word-count budget range (e.g. `350-450 từ`)."""
    low = max(50, int(round(avg_words * 0.90 / 10.0) * 10))
    high = max(low + 20, int(round(avg_words * 1.10 / 10.0) * 10))
    unit = "từ" if language == "vi" else "words"
    return f"{low}-{high} {unit}"


def _ensure_section_sub_points(
    section: OutlineSection,
    *,
    target_words: int,
    language: str,
    long_form: bool = False,
) -> list[str]:
    """Guarantee detailed analytical `sub_points` with explicit word budgets for a section."""
    role = getattr(section, "section_role", "analysis")
    cleaned = [sp.strip() for sp in (section.sub_points or []) if sp and sp.strip()]

    if role == "abstract":
        if not cleaned:
            return _default_role_sub_points("abstract", language=language)
        per_point_avg = max(40, target_words // max(1, len(cleaned)))
        budget_label = _format_budget_range(per_point_avg, language=language)
        return [
            sp if _SUB_POINT_BUDGET_RE.search(sp) else f"[{budget_label}] {sp}"
            for sp in cleaned[:4]
        ]

    if long_form:
        desired_count = max(
            3,
            min(12, int(round(target_words / TWO_PHASE_SUBPOINT_AVG_WORDS))),
        )
    else:
        if role == "introduction":
            desired_count = 4
        elif role == "conclusion":
            desired_count = 3
        else:
            desired_count = 4 if target_words >= 900 else 3

    if len(cleaned) < desired_count and role in {"introduction", "theoretical_concepts", "conclusion"}:
        for req_sp in _default_role_sub_points(role, language=language):
            if len(cleaned) >= desired_count:
                break
            if req_sp not in cleaned:
                cleaned.append(req_sp)

    if len(cleaned) < desired_count:
        # Seed from key_arguments before adding analytical dimensions.
        for arg in section.key_arguments or []:
            arg_clean = arg.strip()
            if arg_clean and arg_clean not in cleaned:
                cleaned.append(arg_clean)
            if len(cleaned) >= desired_count:
                break

    if len(cleaned) < desired_count:
        if language == "vi":
            fallback_dims = [
                f"Phân tích cơ chế cốt lõi và khung lý thuyết gắn với {section.title}",
                f"Dẫn chứng số liệu định lượng, nguồn trích dẫn và bối cảnh thực tiễn cho {section.title}",
                f"Phân tích chiều sâu tác động đa chiều và đối chiếu so sánh trong {section.title}",
                f"Phản biện giới hạn, rủi ro đánh đổi và hàm ý quản trị/chính sách của {section.title}",
                f"Kiểm định tính bền vững của lập luận theo giai đoạn và nhóm đối tượng trong {section.title}",
                f"Liên hệ thực tiễn thị trường tài chính - kinh tế và hàm ý điều hành từ {section.title}",
                f"Tổng hợp chỉ báo đo lường, kịch bản ứng phó và khuyến nghị triển khai cho {section.title}",
                f"Đánh giá tác động lan tỏa dài hạn và điều kiện ràng buộc thể chế của {section.title}",
            ]
        else:
            fallback_dims = [
                f"Analyze the core causal mechanism and theoretical framework for {section.title}",
                f"Substantiate {section.title} with empirical data, verified citations, and concrete examples",
                f"Compare structural channels and sensitivity conditions within {section.title}",
                f"Evaluate counter-arguments, limitations, and strategic or policy implications for {section.title}",
                f"Examine heterogeneity, robustness checks, and institutional boundary conditions in {section.title}",
                f"Synthesize measurable indicators, scenario stress-tests, and actionable recommendations for {section.title}",
                f"Assess long-run spillover effects and transmission lags associated with {section.title}",
                f"Bridge empirical results with practical governance and regulatory trade-offs in {section.title}",
            ]
        for dim in fallback_dims:
            if len(cleaned) >= desired_count:
                break
            if dim not in cleaned:
                cleaned.append(dim)

    per_point_avg = max(60, target_words // max(1, len(cleaned)))
    if long_form:
        per_point_avg = max(
            TWO_PHASE_SUBPOINT_MIN_WORDS,
            min(TWO_PHASE_SUBPOINT_MAX_WORDS, per_point_avg),
        )
    budget_label = _format_budget_range(per_point_avg, language=language)

    annotated: list[str] = []
    for sp in cleaned:
        if _SUB_POINT_BUDGET_RE.search(sp):
            annotated.append(sp)
        else:
            annotated.append(f"[{budget_label}] {sp}")
    return annotated


def _ensure_outline_rubric_criteria(
    sections: Sequence[OutlineSection],
    profile: ProfessorProfile,
) -> list[list[str]]:
    """Map exact `ProfessorProfile.rubric_criteria` onto every section and guarantee full rubric coverage."""
    canonical = [
        c.criterion.strip() for c in profile.rubric_criteria if c.criterion.strip()
    ]
    canonical_by_lower = {name.lower(): name for name in canonical}

    mapped_per_section: list[list[str]] = []
    for sec in sections:
        raw_items = [
            item.strip()
            for item in (*(sec.rubric_criteria or []), *(sec.rubric_mapping or []))
            if item and item.strip()
        ]
        resolved: list[str] = []
        seen: set[str] = set()
        for item in raw_items:
            matched = canonical_by_lower.get(item.lower())
            if matched is None and canonical:
                # Partial substring match fallback against canonical rubric criterion names
                item_low = item.lower()
                for canon_low, canon_name in canonical_by_lower.items():
                    if item_low in canon_low or canon_low in item_low:
                        matched = canon_name
                        break
            final_name = matched or item
            if final_name not in seen:
                seen.add(final_name)
                resolved.append(final_name)
        mapped_per_section.append(resolved)

    if not canonical or not sections:
        return mapped_per_section

    # Ensure every section maps to at least one canonical criterion.
    for idx, items in enumerate(mapped_per_section):
        if not items:
            items.append(canonical[idx % len(canonical)])

    # Ensure every canonical criterion in the rubric is covered by at least one section.
    covered = {name for items in mapped_per_section for name in items}
    uncovered = [name for name in canonical if name not in covered]
    for offset, crit_name in enumerate(uncovered):
        # Assign to analytical sections with the fewest mapped criteria first.
        target_idx = min(
            range(len(mapped_per_section)),
            key=lambda i: (
                len(mapped_per_section[i]),
                (i + offset) % len(mapped_per_section),
            ),
        )
        if crit_name not in mapped_per_section[target_idx]:
            mapped_per_section[target_idx].append(crit_name)

    return mapped_per_section


def _allocate_role_aware_numbered_budgets(
    numbered_sections: Sequence[OutlineSection],
    target_total_words: int,
    *,
    multiplier: float = OUTLINE_WORD_BUDGET_MULTIPLIER,
) -> list[int]:
    """Allocate exact 105% buffered word budget across numbered chapters honoring academic role shares:
    - introduction: 12%-15%
    - theoretical_concepts: 15%-20%
    - analysis (combined): 50%-55%
    - conclusion: 10%-12%
    """
    if not numbered_sections:
        return []

    if target_total_words <= 0:
        return [max(50, int(sec.target_words)) for sec in numbered_sections]

    buffered_target = max(
        50 * len(numbered_sections),
        int(round(target_total_words * multiplier)),
    )

    role_indices: dict[str, list[int]] = {
        "introduction": [],
        "theoretical_concepts": [],
        "analysis": [],
        "conclusion": [],
    }
    for idx, sec in enumerate(numbered_sections):
        role = getattr(sec, "section_role", "analysis")
        if role not in role_indices:
            role = "analysis"
        role_indices[role].append(idx)

    # Fall back to proportional scaling only if any mandatory role is missing
    if not all(role_indices.values()):
        return allocate_buffered_word_budget(
            numbered_sections,
            target_total_words=target_total_words,
            multiplier=multiplier,
            exact=True,
        )

    raw_totals = {
        role: sum(max(50, int(numbered_sections[i].target_words)) for i in idxs)
        for role, idxs in role_indices.items()
    }
    grand_raw = max(1, sum(raw_totals.values()))

    # Clamp each role's share into [min_share, max_share]
    shares: dict[str, float] = {}
    for role, (lo, hi, _default) in ROLE_BUDGET_BOUNDS.items():
        raw_share = raw_totals[role] / grand_raw
        shares[role] = min(hi, max(lo, raw_share))

    # Rebalance shares within [lo, hi] so sum(shares) == 1.0 exactly
    for _ in range(10):
        gap = 1.0 - sum(shares.values())
        if abs(gap) < 1e-6:
            break
        if gap > 0:
            avail = {
                r: ROLE_BUDGET_BOUNDS[r][1] - shares[r]
                for r in shares
                if ROLE_BUDGET_BOUNDS[r][1] - shares[r] > 1e-9
            }
            total_avail = sum(avail.values())
            if total_avail <= 1e-9:
                break
            for r, room in avail.items():
                shares[r] = min(ROLE_BUDGET_BOUNDS[r][1], shares[r] + gap * (room / total_avail))
        else:
            slack = {
                r: shares[r] - ROLE_BUDGET_BOUNDS[r][0]
                for r in shares
                if shares[r] - ROLE_BUDGET_BOUNDS[r][0] > 1e-9
            }
            total_slack = sum(slack.values())
            if total_slack <= 1e-9:
                break
            for r, room in slack.items():
                shares[r] = max(ROLE_BUDGET_BOUNDS[r][0], shares[r] + gap * (room / total_slack))

    group_budgets: dict[str, int] = {}
    for role, idxs in role_indices.items():
        min_group = 50 * len(idxs)
        group_budgets[role] = max(min_group, int(round(buffered_target * shares[role])))

    diff = buffered_target - sum(group_budgets.values())
    role_priority = ["analysis", "theoretical_concepts", "introduction", "conclusion"]
    if diff > 0:
        for step in range(diff):
            r = role_priority[step % len(role_priority)]
            group_budgets[r] += 1
    elif diff < 0:
        rem = -diff
        guard = 0
        cursor = 0
        while rem > 0 and guard < 10000:
            r = role_priority[cursor % len(role_priority)]
            min_group = 50 * len(role_indices[r])
            if group_budgets[r] > min_group:
                group_budgets[r] -= 1
                rem -= 1
            cursor += 1
            guard += 1

    # Distribute each role group's exact budget across its member sections proportionally
    result = [50] * len(numbered_sections)
    for role, idxs in role_indices.items():
        g_budget = group_budgets[role]
        if len(idxs) == 1:
            result[idxs[0]] = g_budget
            continue
        weights = [max(50, int(numbered_sections[i].target_words)) for i in idxs]
        w_sum = max(1, sum(weights))
        sub_alloc = [max(50, int(round(g_budget * (w / w_sum)))) for w in weights]
        sub_diff = g_budget - sum(sub_alloc)
        if sub_diff > 0:
            order = sorted(range(len(sub_alloc)), key=lambda k: sub_alloc[k], reverse=True)
            for step in range(sub_diff):
                sub_alloc[order[step % len(order)]] += 1
        elif sub_diff < 0:
            order = sorted(range(len(sub_alloc)), key=lambda k: sub_alloc[k], reverse=True)
            rem = -sub_diff
            cursor = 0
            guard = 0
            while rem > 0 and guard < len(sub_alloc) * 50:
                pos = order[cursor % len(order)]
                if sub_alloc[pos] > 50:
                    sub_alloc[pos] -= 1
                    rem -= 1
                cursor += 1
                guard += 1
        for i, val in zip(idxs, sub_alloc, strict=True):
            result[i] = val

    return result


def _enforce_outline_word_budget_and_rubric(
    outline: Outline,
    *,
    target_total_words: int,
    profile: ProfessorProfile,
    language: str = "vi",
    exact_budget: bool = False,
) -> Outline:
    """Apply deterministic 105% word-budget allocation across numbered chapters (abstract fixed at 200 words),
    role-aligned `sub_points`, and full `rubric_criteria` mapping.
    """
    del exact_budget
    if not outline.sections:
        return outline

    long_form = should_use_two_phase_outline(target_total_words)
    numbered_positions = [
        idx
        for idx, sec in enumerate(outline.sections)
        if sec.is_numbered and sec.section_role != "abstract"
    ]
    numbered_sections = [outline.sections[i] for i in numbered_positions]
    numbered_budgets = _allocate_role_aware_numbered_budgets(
        numbered_sections,
        target_total_words=target_total_words,
        multiplier=OUTLINE_WORD_BUDGET_MULTIPLIER,
    )

    budgets = [ABSTRACT_FIXED_WORDS] * len(outline.sections)
    for pos, b in zip(numbered_positions, numbered_budgets, strict=True):
        budgets[pos] = b

    rubric_assignments = _ensure_outline_rubric_criteria(outline.sections, profile)

    updated_sections: list[OutlineSection] = []
    for sec, budget, assigned_rubric in zip(
        outline.sections, budgets, rubric_assignments, strict=True
    ):
        sub_points = _ensure_section_sub_points(
            sec,
            target_words=budget,
            language=language,
            long_form=long_form,
        )
        updated_sections.append(
            sec.model_copy(
                update={
                    "target_words": budget,
                    "sub_points": sub_points,
                    "rubric_criteria": assigned_rubric,
                    "rubric_mapping": list(assigned_rubric),
                }
            )
        )

    return outline.model_copy(update={"sections": updated_sections})


def _normalize_outline_structure(
    outline: Outline,
    *,
    enforce_academic_markdown_skill: bool = True,
    domain_mode: str = "economics_business",
    language: str | None = None,
) -> Outline:
    """Ensure unique clean section IDs (`sec_01`, `sec_02`, ...), sanitized titles, normalized figure paths & tables."""
    resolved_lang = (language or _detect_outline_language(outline)).strip().lower()
    is_vi = resolved_lang == "vi"
    seen_ids: set[str] = set()
    normalized_sections: list[OutlineSection] = []

    for idx, section in enumerate(outline.sections, start=1):
        sec_id = section.id.strip()
        if not sec_id or sec_id in seen_ids or not _SECTION_ID_RE.match(sec_id):
            sec_id = f"sec_{idx:02d}"
            while sec_id in seen_ids:
                idx += 1
                sec_id = f"sec_{idx:02d}"
        seen_ids.add(sec_id)

        clean_cites: list[str] = []
        seen_cites: set[str] = set()
        for raw_key in section.assigned_cite_keys:
            key = raw_key.strip().lstrip("@")
            if key and key not in seen_cites:
                seen_cites.add(key)
                clean_cites.append(key)
        if getattr(section, "section_role", "analysis") in FRAMING_CITATION_CAPPED_ROLES:
            clean_cites = clean_cites[:FRAMING_SECTION_MAX_CITE_KEYS]

        clean_figs: list[str] = []
        seen_figs: set[str] = set()
        for raw_fig in section.assigned_figures:
            fig = raw_fig.strip()
            if fig.startswith("../assets/"):
                fig = fig[len("../") :]
            elif fig.startswith("./assets/"):
                fig = fig[len("./") :]
            if fig and fig not in seen_figs:
                seen_figs.add(fig)
                clean_figs.append(fig)

        clean_tables: list[AssignedTable] = []
        for tbl in section.assigned_tables or []:
            item = (
                tbl
                if isinstance(tbl, AssignedTable)
                else AssignedTable.model_validate(tbl)
            )
            clean_tables.append(
                item.model_copy(
                    update={
                        "title": item.title.strip(),
                        "source_file": item.source_file.strip(),
                        "sheet_name": item.sheet_name.strip(),
                        "columns": [
                            str(col).strip() for col in item.columns if str(col).strip()
                        ],
                        "purpose": item.purpose.strip(),
                    }
                )
            )

        raw_sec_title = (
            strip_english_parenthetical_glosses(section.title.strip(), language="vi")
            if is_vi
            else section.title.strip()
        )
        clean_title = normalize_vietnamese_heading_case(raw_sec_title)
        clean_args = [
            strip_english_parenthetical_glosses(arg.strip(), language="vi")
            if is_vi
            else arg.strip()
            for arg in section.key_arguments
            if arg.strip()
        ]
        clean_sub_points = [
            strip_english_parenthetical_glosses(sp.strip(), language="vi")
            if is_vi
            else sp.strip()
            for sp in (section.sub_points or [])
            if sp.strip()
        ]
        clean_rubric = [
            item.strip()
            for item in dict.fromkeys(
                [*(section.rubric_criteria or []), *(section.rubric_mapping or [])]
            )
            if item and item.strip()
        ]
        if enforce_academic_markdown_skill:
            clean_title = sanitize_academic_markdown(
                clean_title,
                treat_as_title=True,
                domain_mode=domain_mode,
                language=resolved_lang,
            )
            clean_args = [
                sanitize_academic_markdown(
                    arg, domain_mode=domain_mode, language=resolved_lang
                )
                for arg in clean_args
            ]
            clean_sub_points = [
                sanitize_academic_markdown(
                    sp, domain_mode=domain_mode, language=resolved_lang
                )
                for sp in clean_sub_points
            ]

        normalized_sections.append(
            section.model_copy(
                update={
                    "id": sec_id,
                    "title": clean_title,
                    "key_arguments": clean_args,
                    "sub_points": clean_sub_points,
                    "assigned_cite_keys": clean_cites,
                    "assigned_figures": clean_figs,
                    "assigned_tables": clean_tables,
                    "rubric_criteria": clean_rubric,
                    "rubric_mapping": list(clean_rubric),
                }
            )
        )

    raw_outline_title = outline.title.strip() or "Academic Essay"
    if is_vi:
        raw_outline_title = strip_english_parenthetical_glosses(
            raw_outline_title, language="vi"
        )
    clean_outline_title = normalize_vietnamese_heading_case(raw_outline_title)
    if enforce_academic_markdown_skill:
        clean_outline_title = sanitize_academic_markdown(
            clean_outline_title,
            treat_as_title=True,
            domain_mode=domain_mode,
            language=resolved_lang,
        )

    return outline.model_copy(
        update={
            "title": clean_outline_title,
            "sections": normalized_sections,
        }
    )


def _prune_invalid_references(
    outline: Outline,
    workspace: WorkspacePaths,
    valid_bib_keys: set[str],
    valid_local_refs: set[str],
) -> tuple[Outline, list[str]]:
    """Deterministically remove any remaining unverified cite keys or missing figures before HITL pause."""
    warnings: list[str] = []
    normalized_local = {" ".join(r.strip().split()).lower() for r in valid_local_refs}
    cleaned_sections: list[OutlineSection] = []

    for section in outline.sections:
        valid_cites: list[str] = []
        for key in section.assigned_cite_keys:
            cleaned_key = key.strip().lstrip("@")
            norm_local = " ".join(cleaned_key.split()).lower()
            loc_only = norm_local.split(",", 1)[-1].strip()
            if (
                cleaned_key in valid_bib_keys
                or norm_local in normalized_local
                or loc_only in normalized_local
            ):
                valid_cites.append(cleaned_key)
            else:
                warnings.append(
                    f"Pruned unverified citation key '{key}' from section '{section.id}'."
                )

        valid_figs: list[str] = []
        for fig in section.assigned_figures:
            resolved, err = resolve_workspace_asset_path(
                fig, workspace=workspace, base_dir=workspace.root
            )
            if resolved is not None and err is None:
                valid_figs.append(fig)
            else:
                warnings.append(
                    f"Pruned invalid figure path '{fig}' from section '{section.id}': {err}"
                )

        cleaned_sections.append(
            section.model_copy(
                update={
                    "assigned_cite_keys": valid_cites,
                    "assigned_figures": valid_figs,
                }
            )
        )

    return outline.model_copy(update={"sections": cleaned_sections}), warnings


class OutlinerAgent:
    """Stage 4 Outline Generator Agent using `MODEL_SMART` and deterministic validation."""

    def __init__(
        self,
        llm: LLMClientProtocol,
        temperature: float = 0.2,
        max_repair_attempts: int = 1,
        settings: Settings | None = None,
    ) -> None:
        self.llm = llm
        self.temperature = temperature
        self.max_repair_attempts = max(0, max_repair_attempts)
        self.settings = settings
        self.last_generation_mode: Literal["single_phase", "two_phase"] = "single_phase"
        self.last_phase1_calls: int = 0
        self.last_phase2_calls: int = 0

    def build_prompt(
        self,
        *,
        project: Project,
        profile: ProfessorProfile,
        execution_plan: ExecutionPlan,
        research_notes: Sequence[ResearchNote],
        asset_catalog: AssetCatalog,
        valid_bib_keys: set[str],
        valid_local_refs: set[str],
        tabular_summaries: Sequence[dict[str, Any]] | None = None,
        quant_results: Any | None = None,
        extracted_tables: Sequence[dict[str, Any]] | None = None,
        repair_errors: Sequence[str] | None = None,
    ) -> str:
        """Assemble the Stage 4 Outlining prompt listing all verified citations, visual assets, and Excel/CSV tables."""
        language_label = (
            "Vietnamese (vi)" if project.language == "vi" else "English (en)"
        )
        buffered_word_budget = int(
            round(project.target_word_count * OUTLINE_WORD_BUDGET_MULTIPLIER)
        )

        notes_by_key = {n.cite_key: n for n in research_notes}
        bib_lines: list[str] = []
        for key in sorted(valid_bib_keys):
            note = notes_by_key.get(key)
            if note is not None:
                year_str = str(note.year) if note.year else "n.d."
                takeaway = note.key_takeaways[0] if note.key_takeaways else note.title
                bib_lines.append(
                    f"- {key} ({year_str}): {note.title} — Key point: {takeaway[:180]}"
                )
            else:
                bib_lines.append(f"- {key}")
        bib_block = "\n".join(bib_lines) if bib_lines else "(None)"

        local_lines = [f"- {ref}" for ref in sorted(valid_local_refs)]
        local_block = "\n".join(local_lines[:60]) if local_lines else "(None)"

        fig_lines: list[str] = []
        for asset in asset_catalog.assets:
            if not asset.relative_path:
                continue
            ctx_snippet = (
                f" | Page context: {' '.join(asset.page_context.split())[:200]}"
                if asset.page_context
                else ""
            )
            fig_lines.append(
                f"- {asset.relative_path} [{asset.category}]: {asset.description}{ctx_snippet}"
            )
        fig_block = "\n".join(fig_lines) if fig_lines else "(None)"

        table_lines: list[str] = []
        for tbl in tabular_summaries or []:
            src = tbl.get("source_file", "")
            sheet = tbl.get("sheet_name", "Sheet1")
            rows = tbl.get("row_count", 0)
            cols = tbl.get("columns") or []
            time_col = tbl.get("time_column") or ""
            stats_brief = []
            for col_name, st in list((tbl.get("numeric_stats") or {}).items())[:5]:
                if isinstance(st, dict):
                    g = st.get("growth_rate_pct")
                    g_txt = f", growth={g:+.1f}%" if isinstance(g, (int, float)) else ""
                    stats_brief.append(
                        f"{col_name}(sum={st.get('sum')}, mean={st.get('mean')}{g_txt})"
                    )
            table_lines.append(
                f"- File `{src}` | Sheet `{sheet}` ({rows} rows, columns={cols}"
                + (f", time_col=`{time_col}`" if time_col else "")
                + "): "
                + (
                    "; ".join(stats_brief)
                    if stats_brief
                    else "categorical/tabular dataset"
                )
            )
        tables_block = "\n".join(table_lines) if table_lines else "(None)"

        rubric_json = json.dumps(
            [c.model_dump(mode="json") for c in profile.rubric_criteria],
            indent=2,
            ensure_ascii=False,
        )
        plan_json = execution_plan.model_dump_json(indent=2)

        initial_prompt = (project.initial_prompt or project.topic).strip()
        parts: list[str] = [
            "# Essay Assignment",
            f"- Project Title: {project.title}",
            f"- Initial Prompt / Research Requirements (do NOT reuse verbatim as a subtitle): {initial_prompt}",
            f"- Language: {language_label}",
            f"- Requested Total Target Word Count: {project.target_word_count}",
            f"- MANDATORY Allocated Outline Word Budget (105% buffer for humanization): {buffered_word_budget} words",
            f"- Custom Instructions: {project.custom_instructions or '(none)'}",
            "",
            "# Professor Profile",
            f"- Profile: {profile.profile_name}",
            f"- Domain Mode: {profile.domain_mode}",
            f"- Citation Style: {profile.citation_style}",
            f"- Tone: {profile.tone}",
            f"- Enforce Domain Authoring Skill: {profile.enforce_academic_markdown_skill}",
            f"- Structural Preferences: {json.dumps(profile.structural_preferences.model_dump(mode='json'), ensure_ascii=False)}",
            f"- Rubric Criteria:\n{rubric_json}",
            "",
            "# Stage 2 Execution Plan",
            plan_json,
            "",
            "# Verified External BibTeX Keys (ONLY cite keys from this list)",
            bib_block,
            "",
            "# Verified Local Course References (ONLY local refs from this list)",
            local_block,
            "",
            "# Verified Pre-rendered Figures on Disk (ONLY paths from this list)",
            fig_block,
            "",
            "# Uploaded Excel/CSV Tabular Datasets (Assign via `assigned_tables`)",
            tables_block,
            *(
                [
                    "",
                    "# Stage 2 Quantitative & Econometric Analysis Outputs (`state/quant_results.json`)",
                    format_quant_results_for_prompt(quant_results, max_chars=2500),
                ]
                if quant_results
                else []
            ),
            *(
                [
                    "",
                    "# Extracted Financial/Macro PDF Tables (`state/extracted_tables.json`)",
                    "\n".join(
                        f"- {t.get('source_label', '[Bảng]')}: `{t.get('source_file', '')}` (p.{t.get('page_number', '?')}, {t.get('row_count', 0)}x{t.get('col_count', 0)})"
                        for t in list(extracted_tables)[:15]
                    ),
                ]
                if extracted_tables
                else []
            ),
            "",
            "# Mandatory 5-Tier Academic Research Paper Skeleton (NON-NEGOTIABLE)",
            *(
                [
                    f"1. `section_role='abstract'` (`is_numbered=False`, fixed `target_words={ABSTRACT_FIXED_WORDS}`, KHÔNG tính vào ngân sách {buffered_word_budget} từ của các chương đánh số): Tiêu đề `Tóm tắt`; tối đa 1-2 `assigned_cite_keys` nền tảng (0-2 max), 0 `assigned_figures`.",
                    "2. `1. Giới thiệu` (`section_role='introduction'`, `is_numbered=True`, chiếm `12%-15%` ngân sách các chương đánh số): BẮT BUỘC có 4 tiểu mục trong `sub_points`: (1.1) Bối cảnh và tính cấp thiết của vấn đề, (1.2) Mục tiêu và câu hỏi nghiên cứu, (1.3) Phạm vi, dữ liệu và phương pháp nghiên cứu, (1.4) Đóng góp và kết cấu của bài nghiên cứu. Chỉ gán tối đa 1-2 `assigned_cite_keys` nền tảng.",
                    "3. `2. Cơ sở lý thuyết và khái niệm cốt lõi` (`section_role='theoretical_concepts'`, `is_numbered=True`, chiếm `15%-20%` ngân sách các chương đánh số): Làm rõ định nghĩa các khái niệm nền tảng, cơ chế truyền dẫn/mô hình lý thuyết và tổng quan nghiên cứu thực nghiệm liên quan (Literature Review) trước khi phân tích thực tế (tập trung mật độ trích dẫn chính tại đây).",
                    "4. `3.` đến `N-1.` (`section_role='analysis'`, `is_numbered=True`, chiếm `50%-55%` ngân sách các chương đánh số): Các chương phân tích chuyên sâu, định lượng, thực trạng hoặc nghiên cứu tình huống, mỗi chương có ranh giới phạm vi rõ ràng, không lặp ý (tập trung mật độ trích dẫn thực nghiệm tại đây).",
                    "5. `N. Kết luận và hàm ý chính sách` (`section_role='conclusion'`, `is_numbered=True`, chiếm `10%-12%` ngân sách các chương đánh số): BẮT BUỘC là chương đánh số cuối cùng, gồm 3 tiểu mục trong `sub_points`: (N.1) Tổng hợp các phát hiện nghiên cứu chính, (N.2) Hàm ý chính sách và khuyến nghị quản trị, (N.3) Hạn chế của nghiên cứu và hướng phát triển tiếp theo. Chỉ gán tối đa 1-2 `assigned_cite_keys`.",
                ]
                if project.language == "vi"
                else [
                    f"1. `section_role='abstract'` (`is_numbered=False`, fixed `target_words={ABSTRACT_FIXED_WORDS}`, EXCLUDED from the {buffered_word_budget}-word budget of numbered chapters): Title `Abstract`; assign at most 1-2 foundational `assigned_cite_keys` (0-2 max), 0 `assigned_figures`.",
                    "2. `1. Introduction` (`section_role='introduction'`, `is_numbered=True`, `12%-15%` of numbered word budget): MUST include 4 subsections in `sub_points`: (1.1) Background and urgency, (1.2) Research objectives and questions, (1.3) Scope, data, and methodology, (1.4) Contributions and paper structure. Assign at most 1-2 foundational `assigned_cite_keys`.",
                    "3. `2. Theoretical Framework and Core Concepts` (`section_role='theoretical_concepts'`, `is_numbered=True`, `15%-20%` of numbered word budget): Clarify foundational definitions, transmission mechanisms/theoretical models, and empirical literature review BEFORE empirical analysis (concentrate rich literature citations here).",
                    "4. `3.` to `N-1.` (`section_role='analysis'`, `is_numbered=True`, `50%-55%` of numbered word budget): In-depth analytical, quantitative, empirical, or case-study chapters with clear non-overlapping scope boundaries (concentrate rich empirical citations here).",
                    "5. `N. Conclusion and Policy Implications` (`section_role='conclusion'`, `is_numbered=True`, `10%-12%` of numbered word budget): Mandatory final numbered chapter with 3 subsections in `sub_points`: (N.1) Summary of key findings, (N.2) Policy implications and managerial recommendations, (N.3) Limitations and directions for future research. Assign at most 1-2 foundational `assigned_cite_keys`.",
                ]
            ),
            "",
            "# Outline Requirements",
            f"1. WORD BUDGET LOCK (105%): Allocate `target_words` across ALL NUMBERED sections (`is_numbered=True`, i.e., `1.` through `N.`) to SUM TO EXACTLY `{buffered_word_budget}` words (105% of the requested {project.target_word_count} words); `abstract` (`is_numbered=False`) has fixed `{ABSTRACT_FIXED_WORDS}` words outside that budget.",
            "2. MANDATORY SUB-POINT DECOMPOSITION (`sub_points`): Every section MUST populate `sub_points` with 3-4 detailed analytical sub-points, each annotated with a concrete word budget (e.g., `[350-450 từ] ...` or `[350-450 words] ...`) summing to `section.target_words`.",
            "3. Write section titles, `key_arguments`, and `sub_points` in the essay's target language and set exact `section_role` and `is_numbered` on every section.",
            "4. Every entry in `assigned_cite_keys` MUST exactly match one of the verified BibTeX keys or local course references listed above. Strictly assign AT MOST 1-2 `assigned_cite_keys` for `abstract`, `introduction`, and `conclusion` sections; place dense citation keys in `theoretical_concepts` and `analysis` sections.",
            *(
                [
                    "4a. LOCAL SOURCES ONLY MODE: Restrict ALL `assigned_cite_keys` and arguments strictly to the uploaded local source documents listed above; NEVER reference external sources."
                ]
                if project.strict_local_only
                else []
            ),
            "5. Every entry in `assigned_figures` MUST exactly match one of the verified pre-rendered figure paths (`assets/...`) listed above. Assign 1-3 distinct relevant figures per analytical section without duplicating across sections (keep `assigned_figures=[]` for `abstract`).",
            "6. MANDATORY RUBRIC MAPPING (`rubric_criteria` & `rubric_mapping`): Populate BOTH `rubric_criteria` and `rubric_mapping` on EVERY section with exact criterion names from the Professor Profile rubric above, ensuring 100% of rubric criteria are explicitly assigned across the outline.",
        ]
        if tabular_summaries:
            parts.append(
                "7. TABULAR DATA ASSIGNMENT: Because Excel/CSV datasets are available, populate `assigned_tables` on the relevant analytical sections with structured objects: "
                '`{"title": "Table 1: ...", "source_file": "<filename>", "sheet_name": "<sheet>", "columns": [...], "purpose": "..."}` so the Writer renders exact summary Markdown tables.'
            )
        if profile.enforce_academic_markdown_skill:
            if profile.domain_mode == "stem_math":
                parts.append(
                    "8. For Vietnamese titles, strictly use sentence case (never English-style Title Case or ALL CAPS) and use LaTeX `$ ... $` instead of raw Unicode math symbols."
                )
            else:
                parts.append(
                    "8. For Vietnamese titles, strictly use sentence case (never English-style Title Case or ALL CAPS), and do NOT impose mathematical theorem/proof section templates."
                )

        if repair_errors:
            parts.extend(
                [
                    "",
                    "# PREVIOUS VALIDATION ERRORS (FIX ALL OF THESE)",
                    *[f"- {err}" for err in repair_errors],
                ]
            )

        return "\n".join(parts)

    def build_phase1_skeleton_prompt(
        self,
        *,
        project: Project,
        profile: ProfessorProfile,
        execution_plan: ExecutionPlan,
        valid_bib_keys: set[str],
        tabular_summaries: Sequence[dict[str, Any]] | None = None,
        quant_results: Any | None = None,
    ) -> str:
        """Build the compact Phase 1 prompt for long essays (>10,000 words) to plan 7-10 main chapters summing to 105% words."""
        language_label = (
            "Vietnamese (vi)" if project.language == "vi" else "English (en)"
        )
        buffered_word_budget = int(
            round(project.target_word_count * OUTLINE_WORD_BUDGET_MULTIPLIER)
        )
        initial_prompt = (project.initial_prompt or project.topic).strip()
        rubric_names = [
            f"- {c.criterion} ({c.weight_percent}%)" for c in profile.rubric_criteria
        ]
        parts: list[str] = [
            "# Two-Phase Outlining — Phase 1: Chapter Skeleton (Long-Form Essay)",
            f"- Project Title: {project.title}",
            f"- Research Scope: {initial_prompt}",
            f"- Language: {language_label}",
            f"- Target Total Words: {project.target_word_count}",
            f"- MANDATORY Total Word Budget across Chapters (105% buffer): {buffered_word_budget} words",
            f"- Domain Mode: {profile.domain_mode}",
            f"- Custom Instructions: {project.custom_instructions or '(none)'}",
            "",
            "# Rubric Criteria",
            "\n".join(rubric_names) if rubric_names else "(Standard Academic Rubric)",
            "",
            "# Core Concepts & Queries from Stage 2",
            execution_plan.model_dump_json(indent=2),
            "",
            f"# Available Verified Sources Count: {len(valid_bib_keys)} BibTeX entries, {len(tabular_summaries or [])} spreadsheet(s), quant_results={'yes' if quant_results else 'no'}",
            "",
            "# Phase 1 Requirements (KEEP JSON COMPACT < 1,500 TOKENS)",
            f"1. Propose {TWO_PHASE_MIN_CHAPTERS}-{TWO_PHASE_MAX_CHAPTERS} cohesive NUMBERED main chapters strictly following the academic paper skeleton: "
            + (
                "`1. Giới thiệu` (`section_role='introduction'`, 12%-15%), "
                "`2. Cơ sở lý thuyết và khái niệm cốt lõi` (`section_role='theoretical_concepts'`, 15%-20%), "
                "`3.`..`N-1.` các chương phân tích chuyên sâu (`section_role='analysis'`, 50%-55%), "
                "và chương cuối `N. Kết luận và hàm ý chính sách` (`section_role='conclusion'`, 10%-12%). "
                f"(Phần `Tóm tắt` / `abstract` không đánh số cố định {ABSTRACT_FIXED_WORDS} từ được tách riêng ngoài ngân sách các chương đánh số)."
                if project.language == "vi"
                else "`1. Introduction` (`section_role='introduction'`, 12%-15%), "
                "`2. Theoretical Framework and Core Concepts` (`section_role='theoretical_concepts'`, 15%-20%), "
                "`3.`..`N-1.` analytical chapters (`section_role='analysis'`, 50%-55%), "
                "and final chapter `N. Conclusion and Policy Implications` (`section_role='conclusion'`, 10%-12%). "
                f"(An unnumbered `Abstract` of fixed {ABSTRACT_FIXED_WORDS} words is prepended outside the numbered budget)."
            ),
            f"2. The sum of `target_words` across all numbered chapters MUST equal `{buffered_word_budget}` words (105% of `{project.target_word_count}`).",
            "3. For each chapter, provide ONLY `id`, `title` (strict Vietnamese sentence case preserving proper nouns/acronyms if Vietnamese), `section_role`, `is_numbered`, `target_words`, and a 1-2 sentence `focus_summary`.",
            "4. Do NOT generate sub-points, citations, or figures yet — those are decomposed per chapter in Phase 2.",
            "5. Return strictly valid JSON matching `ChapterSkeletonPlan`.",
        ]
        return "\n".join(parts)

    def build_phase2_chapter_prompt(
        self,
        *,
        project: Project,
        profile: ProfessorProfile,
        essay_title: str,
        chapter: ChapterSkeletonItem,
        chapter_index: int,
        all_chapters: Sequence[ChapterSkeletonItem],
        research_notes: Sequence[ResearchNote],
        asset_catalog: AssetCatalog,
        valid_bib_keys: set[str],
        valid_local_refs: set[str],
        tabular_summaries: Sequence[dict[str, Any]] | None = None,
        quant_results: Any | None = None,
        extracted_tables: Sequence[dict[str, Any]] | None = None,
    ) -> str:
        """Build the compact Phase 2 per-chapter decomposition prompt (<1,500 output tokens)."""
        language_label = (
            "Vietnamese (vi)" if project.language == "vi" else "English (en)"
        )
        desired_subpoints = max(
            3,
            min(12, int(round(chapter.target_words / TWO_PHASE_SUBPOINT_AVG_WORDS))),
        )
        notes_by_key = {n.cite_key: n for n in research_notes}
        bib_lines: list[str] = []
        for key in sorted(valid_bib_keys)[:60]:
            note = notes_by_key.get(key)
            if note is not None:
                year_str = str(note.year) if note.year else "n.d."
                bib_lines.append(f"- {key} ({year_str}): {note.title[:120]}")
            else:
                bib_lines.append(f"- {key}")
        bib_block = "\n".join(bib_lines) if bib_lines else "(None)"

        local_block = (
            "\n".join(f"- {ref}" for ref in sorted(valid_local_refs)[:30])
            if valid_local_refs
            else "(None)"
        )
        fig_lines = [
            f"- {asset.relative_path} [{asset.category}]: {asset.description[:140]}"
            for asset in asset_catalog.assets
            if asset.relative_path
        ][:30]
        fig_block = "\n".join(fig_lines) if fig_lines else "(None)"

        table_lines = [
            f"- File `{tbl.get('source_file', '')}` | Sheet `{tbl.get('sheet_name', 'Sheet1')}` (columns={tbl.get('columns', [])})"
            for tbl in (tabular_summaries or [])[:10]
        ]
        tables_block = "\n".join(table_lines) if table_lines else "(None)"

        chapter_overview = "\n".join(
            f"- {c.id}: {c.title} ({c.target_words} words)"
            for c in all_chapters
        )
        rubric_names = [c.criterion for c in profile.rubric_criteria if c.criterion.strip()]
        unit = "từ" if project.language == "vi" else "words"

        parts: list[str] = [
            f"# Two-Phase Outlining — Phase 2: Decompose Chapter {chapter_index + 1}/{len(all_chapters)}",
            f"- Essay Title: {essay_title}",
            f"- Language: {language_label}",
            f"- Target Chapter ID: `{chapter.id}`",
            f"- Target Chapter Title: {chapter.title}",
            f"- Target Chapter Role: `{chapter.section_role}` (numbered={chapter.is_numbered})",
            f"- Target Chapter Word Budget: {chapter.target_words} words",
            f"- Chapter Focus: {chapter.focus_summary or chapter.title}",
            "",
            "# Full Chapter Map (avoid overlap with sibling chapters)",
            chapter_overview,
            "",
            "# Canonical Rubric Criteria (use exact names in `rubric_criteria`)",
            json.dumps(rubric_names, ensure_ascii=False),
            "",
            "# Verified BibTeX Citation Keys (ONLY cite from this list)",
            bib_block,
            "",
            "# Verified Local References",
            local_block,
            "",
            "# Verified Pre-rendered Figures",
            fig_block,
            "",
            "# Available Spreadsheets (`assigned_tables`)",
            tables_block,
            *(
                [
                    "",
                    "# Quantitative Analysis Summary",
                    format_quant_results_for_prompt(quant_results, max_chars=1200),
                ]
                if quant_results
                else []
            ),
            *(
                [
                    "",
                    "# Extracted PDF Tables",
                    "\n".join(
                        f"- {t.get('source_label', '[Bảng]')}: `{t.get('source_file', '')}` (p.{t.get('page_number', '?')})"
                        for t in list(extracted_tables)[:10]
                    ),
                ]
                if extracted_tables
                else []
            ),
            "",
            "# Phase 2 Decomposition Requirements (KEEP JSON COMPACT < 1,500 TOKENS)",
            f"1. Break `{chapter.id}` into `{desired_subpoints}` detailed analytical `sub_points`, each targeting `{TWO_PHASE_SUBPOINT_MIN_WORDS}-{TWO_PHASE_SUBPOINT_MAX_WORDS} {unit}` (annotate every item like `[{TWO_PHASE_SUBPOINT_MIN_WORDS}-{TWO_PHASE_SUBPOINT_MAX_WORDS} {unit}] ...`) so their sum matches `{chapter.target_words}` words.",
            "2. Provide 3-5 concise `key_arguments` summarizing the chapter's analytical spine.",
            "3. Map 1-3 exact canonical criterion names from Rubric Criteria into `rubric_criteria`.",
            "4. Assign ONLY verified keys from Verified BibTeX Citation Keys / Local References into `assigned_cite_keys`"
            + (
                " (STRICT CAP: assign at most 1-2 foundational cite keys because this chapter's role is `"
                + chapter.section_role
                + "`)."
                if chapter.section_role in FRAMING_CITATION_CAPPED_ROLES
                else "."
            ),
            "5. Assign ONLY verified paths from Verified Pre-rendered Figures into `assigned_figures` (0-2 relevant figures).",
            "6. Return strictly valid JSON matching `ChapterDecompositionPayload`.",
        ]
        return "\n".join(parts)

    async def _generate_two_phase_outline(
        self,
        *,
        project: Project,
        profile: ProfessorProfile,
        execution_plan: ExecutionPlan,
        workspace: WorkspacePaths,
        valid_bib_keys: set[str],
        valid_local_refs: set[str],
        research_notes: Sequence[ResearchNote],
        asset_catalog: AssetCatalog,
        tabular_summaries: Sequence[dict[str, Any]],
        quant_results: Any | None,
        extracted_tables: Sequence[dict[str, Any]],
        system_instruction: str,
        on_progress: Callable[[str], None] | None = None,
    ) -> tuple[Outline, ValidationResult, list[str]]:
        """Execute 2-phase outlining for long essays (>10,000 words) to prevent JSON token overflow."""
        self.last_generation_mode = "two_phase"
        self.last_phase1_calls = 0
        self.last_phase2_calls = 0

        if on_progress is not None:
            on_progress(
                f"Stage 4 · Starting two-phase outline for {project.target_word_count:,}-word essay (Phase 1: Chapter skeleton)."
            )

        # Phase 1: Compact Chapter Skeleton (7-10 chapters totaling 105% words)
        phase1_prompt = self.build_phase1_skeleton_prompt(
            project=project,
            profile=profile,
            execution_plan=execution_plan,
            valid_bib_keys=valid_bib_keys,
            tabular_summaries=tabular_summaries,
            quant_results=quant_results,
        )
        skeleton = await call_llm_structured(
            self.llm,
            contents=phase1_prompt,
            response_schema=ChapterSkeletonPlan,
            tier="smart",
            task_role="data_code",
            system_instruction=system_instruction,
            temperature=self.temperature,
            max_output_tokens=TWO_PHASE_MAX_OUTPUT_TOKENS,
        )
        self.last_phase1_calls = 1

        raw_chapters = list(skeleton.chapters)[:TWO_PHASE_MAX_CHAPTERS]
        if not raw_chapters:
            raise ValueError("Phase 1 skeleton returned 0 chapters.")

        # Normalize chapter IDs and lock exact 105% total word budget across chapters
        normalized_chapters: list[ChapterSkeletonItem] = []
        for idx, ch in enumerate(raw_chapters, start=1):
            normalized_chapters.append(
                ch.model_copy(
                    update={
                        "id": f"sec_{idx:02d}",
                        "title": normalize_vietnamese_heading_case(ch.title.strip()),
                    }
                )
            )
        exact_budgets = allocate_buffered_word_budget(
            normalized_chapters,
            target_total_words=project.target_word_count,
            multiplier=OUTLINE_WORD_BUDGET_MULTIPLIER,
            exact=True,
        )
        chapters = [
            ch.model_copy(update={"target_words": budget})
            for ch, budget in zip(normalized_chapters, exact_budgets, strict=True)
        ]

        if on_progress is not None:
            on_progress(
                f"Stage 4 · Phase 1 complete ({len(chapters)} chapters, {sum(exact_budgets):,} target words). Starting Phase 2 decomposition..."
            )

        # Phase 2: Bounded concurrent decomposition (`Semaphore(2)`) keeping every JSON < 1,500 tokens
        sem = asyncio.Semaphore(TWO_PHASE_MAX_CONCURRENCY)
        completed_count = 0
        progress_lock = asyncio.Lock()

        async def _decompose_chapter(
            idx: int, chapter: ChapterSkeletonItem
        ) -> tuple[int, OutlineSection]:
            nonlocal completed_count
            async with sem:
                ch_prompt = self.build_phase2_chapter_prompt(
                    project=project,
                    profile=profile,
                    essay_title=skeleton.title,
                    chapter=chapter,
                    chapter_index=idx,
                    all_chapters=chapters,
                    research_notes=research_notes,
                    asset_catalog=asset_catalog,
                    valid_bib_keys=valid_bib_keys,
                    valid_local_refs=valid_local_refs,
                    tabular_summaries=tabular_summaries,
                    quant_results=quant_results,
                    extracted_tables=extracted_tables,
                )
                detail = await call_llm_structured(
                    self.llm,
                    contents=ch_prompt,
                    response_schema=ChapterDecompositionPayload,
                    tier="smart",
                    task_role="data_code",
                    system_instruction=system_instruction,
                    temperature=self.temperature,
                    max_output_tokens=TWO_PHASE_MAX_OUTPUT_TOKENS,
                )
                section = OutlineSection(
                    id=chapter.id,
                    title=chapter.title,
                    section_role=chapter.section_role,
                    is_numbered=chapter.section_role != "abstract",
                    target_words=chapter.target_words,
                    key_arguments=list(detail.key_arguments)
                    or ([chapter.focus_summary] if chapter.focus_summary else [chapter.title]),
                    sub_points=list(detail.sub_points),
                    assigned_cite_keys=list(detail.assigned_cite_keys),
                    assigned_figures=list(detail.assigned_figures),
                    assigned_tables=list(detail.assigned_tables),
                    rubric_criteria=list(detail.rubric_criteria),
                    rubric_mapping=list(detail.rubric_criteria),
                )
                async with progress_lock:
                    self.last_phase2_calls += 1
                    completed_count += 1
                    if on_progress is not None:
                        on_progress(
                            f"Stage 4 · Decomposed chapter {completed_count}/{len(chapters)} ({chapter.id})"
                        )
                return idx, section

        decomposed_pairs = await asyncio.gather(
            *(_decompose_chapter(idx, ch) for idx, ch in enumerate(chapters))
        )
        decomposed_pairs.sort(key=lambda pair: pair[0])

        # Deduplicate figures across sibling chapters while preserving order
        used_figures: set[str] = set()
        assembled_sections: list[OutlineSection] = []
        for _, sec in decomposed_pairs:
            unique_figs: list[str] = []
            for fig in sec.assigned_figures:
                clean_fig = fig.strip()
                if clean_fig and clean_fig not in used_figures:
                    used_figures.add(clean_fig)
                    unique_figs.append(clean_fig)
            assembled_sections.append(sec.model_copy(update={"assigned_figures": unique_figs}))

        raw_outline = Outline(title=skeleton.title, sections=assembled_sections)
        outline = enforce_academic_outline_skeleton(
            raw_outline,
            language=project.language,
            target_total_words=project.target_word_count,
        )
        outline = _normalize_outline_structure(
            outline,
            enforce_academic_markdown_skill=profile.enforce_academic_markdown_skill,
            domain_mode=profile.domain_mode,
            language=project.language,
        )
        outline = _enforce_outline_word_budget_and_rubric(
            outline,
            target_total_words=project.target_word_count,
            profile=profile,
            language=project.language,
            exact_budget=True,
        )
        validation = validate_outline(
            outline,
            workspace=workspace,
            valid_bib_keys=valid_bib_keys,
            valid_local_refs=valid_local_refs,
        )
        warnings: list[str] = []
        if not validation.passed:
            outline, warnings = _prune_invalid_references(
                outline,
                workspace=workspace,
                valid_bib_keys=valid_bib_keys,
                valid_local_refs=valid_local_refs,
            )
            validation = validate_outline(
                outline,
                workspace=workspace,
                valid_bib_keys=valid_bib_keys,
                valid_local_refs=valid_local_refs,
            )

        save_outline(workspace, outline)
        return outline, validation, warnings

    async def generate_outline(
        self,
        *,
        project: Project,
        profile: ProfessorProfile,
        execution_plan: ExecutionPlan,
        workspace: WorkspacePaths,
        db: Database,
        on_progress: Callable[[str], None] | None = None,
    ) -> tuple[Outline, ValidationResult, list[str]]:
        """Generate, sanitize, validate, repair if needed, and persist `state/outline.json`."""
        valid_bib_keys = await asyncio.to_thread(
            load_valid_bibtex_keys, workspace.references_bib
        )
        valid_local_refs = await asyncio.to_thread(
            load_valid_local_citations, db, project.id
        )
        research_notes = await asyncio.to_thread(
            load_research_notes, workspace.research_notes_json
        )
        if project.strict_local_only:
            source_meta_map = await asyncio.to_thread(load_source_metadata, workspace)
            local_bib_keys = {
                m.cite_key for m in source_meta_map.values() if m.cite_key
            }
            if local_bib_keys:
                valid_bib_keys = valid_bib_keys & local_bib_keys if valid_bib_keys else local_bib_keys
                research_notes = [
                    n
                    for n in research_notes
                    if n.cite_key in local_bib_keys or n.source_api == "local_upload"
                ]
        asset_catalog = await asyncio.to_thread(
            load_asset_catalog, workspace, project_id=project.id
        )
        tabular_summaries = await asyncio.to_thread(
            _load_tabular_summaries_safe, workspace
        )
        quant_results = await asyncio.to_thread(load_quant_results, workspace)
        extracted_tables = await asyncio.to_thread(load_extracted_tables, workspace)
        system_instruction = build_outliner_system_instruction(
            profile, settings=self.settings
        )

        # Long-form essays (>10,000 words) use 2-phase outlining to keep every JSON output < 1,500 tokens.
        if should_use_two_phase_outline(project.target_word_count):
            return await self._generate_two_phase_outline(
                project=project,
                profile=profile,
                execution_plan=execution_plan,
                workspace=workspace,
                valid_bib_keys=valid_bib_keys,
                valid_local_refs=valid_local_refs,
                research_notes=research_notes,
                asset_catalog=asset_catalog,
                tabular_summaries=tabular_summaries,
                quant_results=quant_results,
                extracted_tables=extracted_tables,
                system_instruction=system_instruction,
                on_progress=on_progress,
            )

        self.last_generation_mode = "single_phase"
        self.last_phase1_calls = 0
        self.last_phase2_calls = 0

        repair_errors: list[str] | None = None
        outline: Outline | None = None
        validation: ValidationResult | None = None

        for attempt in range(self.max_repair_attempts + 1):
            prompt = self.build_prompt(
                project=project,
                profile=profile,
                execution_plan=execution_plan,
                research_notes=research_notes,
                asset_catalog=asset_catalog,
                valid_bib_keys=valid_bib_keys,
                valid_local_refs=valid_local_refs,
                tabular_summaries=tabular_summaries,
                quant_results=quant_results,
                extracted_tables=extracted_tables,
                repair_errors=repair_errors,
            )
            raw_outline = await call_llm_structured(
                self.llm,
                contents=prompt,
                response_schema=Outline,
                tier="smart",
                task_role="data_code",
                system_instruction=system_instruction,
                temperature=self.temperature,
            )
            outline = enforce_academic_outline_skeleton(
                raw_outline,
                language=project.language,
                target_total_words=project.target_word_count,
            )
            outline = _normalize_outline_structure(
                outline,
                enforce_academic_markdown_skill=profile.enforce_academic_markdown_skill,
                domain_mode=profile.domain_mode,
                language=project.language,
            )
            outline = _enforce_outline_word_budget_and_rubric(
                outline,
                target_total_words=project.target_word_count,
                profile=profile,
                language=project.language,
            )
            validation = validate_outline(
                outline,
                workspace=workspace,
                valid_bib_keys=valid_bib_keys,
                valid_local_refs=valid_local_refs,
            )
            if validation.passed:
                break
            repair_errors = validation.errors
            logger.warning(
                "Outline validation failed on attempt %d: %s",
                attempt + 1,
                "; ".join(validation.errors[:3]),
            )

        assert outline is not None and validation is not None
        warnings: list[str] = []
        if not validation.passed:
            outline, warnings = _prune_invalid_references(
                outline,
                workspace=workspace,
                valid_bib_keys=valid_bib_keys,
                valid_local_refs=valid_local_refs,
            )
            validation = validate_outline(
                outline,
                workspace=workspace,
                valid_bib_keys=valid_bib_keys,
                valid_local_refs=valid_local_refs,
            )

        save_outline(workspace, outline)
        return outline, validation, warnings
