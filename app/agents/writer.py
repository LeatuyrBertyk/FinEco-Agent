"""Stage 5a Rolling Section Writer Agent (`MODEL_SMART`, temp=0.35) + pure-Python rolling summarizer (0 LLM calls)."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.config import (
    PROJECT_ROOT,
    Settings,
    WorkspacePaths,
    load_domain_skill,
    load_humanizer_skill,
)
from app.schemas.pipeline import (
    AssignedTable,
    ChunkSearchResult,
    CriticReport,
    DraftSection,
    Outline,
    OutlineSection,
    ResearchNote,
    SectionRole,
)
from app.schemas.profile import ProfessorProfile
from app.schemas.project import AssetCatalog, Project, SourceMetadata
from app.agents.quant_analyst import format_quant_results_for_prompt
from app.services.ingestion import format_extracted_tables_for_prompt
from app.services.llm_client import (
    LLMClientProtocol,
    call_llm_structured,
    call_llm_text,
)
from app.services.validators import (
    count_prose_words,
    extract_citations_from_markdown,
    extract_image_paths_from_markdown,
    normalize_vietnamese_heading_case,
    sanitize_academic_markdown,
    strip_english_parenthetical_glosses,
)

logger = logging.getLogger(__name__)

WRITER_TEMPERATURE = 0.35
HUMANIZE_TEMPERATURE = 0.35
HUMANIZE_MIN_PRESERVE_RATIO = 0.92
MAX_WRITER_FTS_CHUNKS = 4
MAX_WRITER_FTS_WORDS = 1500
ROLLING_SUMMARY_HEAD_WORDS = 150
ROLLING_SUMMARY_TAIL_WORDS = 150

WRITER_SYSTEM_INSTRUCTION = (
    "You are an expert Academic Essay Writer crafting a publication-grade section in Markdown. "
    "Strictly adhere to the Professor Profile's tone, perspective, citation style, and rubric requirements. "
    "Hard constraints:\n"
    "1. NEVER invent citations and STRICTLY FORBID raw filename citations such as `[main.pdf, Page 18]` or `[file.pptx, Slide 2]`. "
    "Cite ALL papers, textbooks, and local documents using their verified BibTeX key from `references.bib`: `[@CiteKey]` or with localized page locator "
    "`[@CiteKey, tr. 18]` (Vietnamese) / `[@CiteKey, p. 18]` (English).\n"
    "1a. DEPTH & WORD-BUDGET COMPLIANCE: Expand EVERY assigned `sub_point` sequentially into 1-2 rigorous analytical paragraphs "
    "(explaining causal economic/technical mechanisms, exact empirical evidence from FTS5 chunks/literature, concrete real-world examples, "
    "and explicit counter-arguments/limitations) so the section fully meets `section.target_words` (never below 90% of `target_words`). "
    "NEVER pad with hollow filler sentences.\n"
    "1b. SENTENCE BURSTINESS & ANTI-AI HUMANIZER (26 PATTERNS): Deliberately alternate concise, crisp analytical claims (6-12 words) "
    "with rich multi-clause explanatory sentences (25-35 words). NEVER write 2-3 consecutive sentences with the same opening structure or uniform length. "
    "FORBID negative parallelism ('Không chỉ dừng lại ở X, mà còn là Y', 'Điều này không có nghĩa là X. Nó có nghĩa là Y'), "
    "theatrical/chat openers ('Hãy cùng đi sâu vào...', 'Dưới đây là phân tích...', 'Bảng dưới đây so sánh...', 'Tóm lại...'), "
    "formulaic wrap-ups ('Đây chính là yếu tố then chốt', 'Điều này cho thấy tầm quan trọng của...', 'Qua đó khẳng định...'), "
    "strawman opponents ('Nhiều người lầm tưởng rằng...'), vague authority ('Các chuyên gia cho rằng...' without [@CiteKey]), "
    "forced triads, stacked hedging, AI long dashes (`—`, `–`), and bold lead-in bullet lists (`- **Label:** ...`). "
    "Diversify citation placement by weaving citations naturally into the opening or middle of sentences.\n"
    "1c. VIETNAMESE HEADING CAPITALIZATION & ZERO ENGLISH GLOSSES: Capitalize ONLY the first letter of each heading, proper nouns, and uppercase acronyms "
    "(correct: `Đường giới hạn sản xuất (PPF)`, `Đường Phillips`, `Kinh tế vĩ mô Việt Nam`; NEVER Title Case `Đường Giới Hạn Sản Xuất` and NEVER lowercase proper nouns/acronyms like `đường phillips` or `(ppf)`). "
    "When writing in Vietnamese, STRICTLY FORBID parenthetical English translations/glosses after Vietnamese terms in both headings and prose "
    "(NEVER write `chính sách tiền tệ (monetary policy)`, `tăng trưởng kinh tế (economic growth)`, `thị trường vốn (capital market)`, `biến động (volatility)`); "
    "keep ONLY established all-uppercase global acronyms (`GDP`, `CPI`, `FDI`, `OLS`, `VAR`, `CAPM`, `ROE`, `ROA`, `PPF`, `IMF`, `WTO`) without full English phrases inside parentheses.\n"
    "2. MANDATORY FIGURE EMBEDDING: If `section.assigned_figures` is non-empty, you MUST embed and analytically discuss "
    "EVERY SINGLE image path in `section.assigned_figures` using Markdown image syntax `![Chú thích](assets/...)` "
    "(or the exact provided relative path). NEVER omit an assigned figure, NEVER invent unverified image paths, "
    "and NEVER emit inline Mermaid blocks or external URLs.\n"
    "3. ALWAYS insert a blank line before AND after every Markdown list, table, and `$$` display math block.\n"
    "4. NEVER use any banned AI cliché phrases listed in the Professor Profile.\n"
    "Return strictly valid JSON matching the WriterDraftPayload schema."
)

WRITER_ACADEMIC_SKILL_ADDENDUM = (
    "\n\n# Mandatory Academic Markdown & Rigor Standard (`templates/authoring_skill.md`)\n"
    "You MUST follow EVERY formatting, prose, cross-reference, and mathematical rigor rule below without exception:\n"
    "- NEVER use repetitive bold lead-in bullet points (`- **Label:** ...`); write cohesive analytical paragraphs.\n"
    "- Strictly follow Vietnamese sentence-case orthography: capitalize ONLY the first letter of a sentence/heading, "
    "proper nouns, and acronyms (`Đường giới hạn sản xuất (PPF)`, `Đường Phillips`, `Kinh tế vĩ mô Việt Nam`). "
    "NEVER use English-style Title Case (`Đường Giới Hạn Sản Xuất`), NEVER use ALL CAPS Vietnamese words, and NEVER lowercase proper nouns/acronyms.\n"
    "- NEVER append redundant English translations in parentheses after established Vietnamese academic terms "
    "(e.g., write 'học sâu', NOT 'học sâu (Deep Learning)').\n"
    "- NEVER use decorative emojis, filler horizontal rules (`---`, `***`, `___`), or conversational meta-transitions.\n"
    "- Assign English lowercase ASCII kebab-case Pandoc IDs to headings (`## Tiêu đề {#sec-slug}`) and never use raw HTML `<a id=...>`.`\n"
    "- Whenever presenting mathematical or technical theory, explicitly separate Definitions, Lemmas, Theorems, Corollaries, and Proofs "
    "using Pandoc fenced divs (`::: {.definition}`, `::: {.lemma}`, `::: {.theorem #thm-slug}`, `::: {.corollary}`, `::: {.proof}`) "
    "and cross-reference them with `@sec-...` / `@thm-...`.\n"
    "- Use pure LaTeX math macros (`\\times`, `\\div`, `\\cdot`, `\\pm`, `\\in`, `\\notin`, `\\subset`, `\\subseteq`, `\\cup`, `\\cap`, "
    "`\\to`, `\\leftarrow`, `\\leftrightarrow`, `\\Rightarrow`, `\\Leftrightarrow`, `\\le`, `\\ge`, `\\neq`, `\\approx`, `\\equiv`, "
    "`\\forall`, `\\exists`, `\\sum`, `\\prod`, `\\int`, `\\infty`) inside `$ ... $` or `$$ ... $$` — NEVER raw Unicode math symbols, "
    "and NEVER add spaces immediately inside inline `$...$` delimiters (`$x$`, never `$ x $`).\n\n"
)

WRITER_ECONOMICS_SKILL_ADDENDUM = (
    "\n\n# Mandatory Economics, Finance & Business Authoring Standard (`templates/economics_skill.md`)\n"
    "You MUST write sharp, evidence-driven Economics, Finance, or Business Management academic prose ready for Word (.docx) and PDF:\n"
    "- Ground arguments in exact quantitative figures from uploaded Excel/CSV datasets, financial statements, peer-reviewed studies (`[@CiteKey]`), and real-world case studies.\n"
    "- Apply analytical frameworks (PESTEL, SWOT, Porter's Five Forces, time-series growth/YoY/CAGR, financial ratios such as ROE/ROA/D/E/margins) purposefully when relevant to the prompt.\n"
    "- DO NOT wrap economic arguments in mathematical `::: {.theorem}` / `::: {.lemma}` / `::: {.proof}` fenced divs.\n"
    "- Whenever `section.assigned_tables` is provided, you MUST render a clean standard Markdown pipe table (`| Col 1 | Col 2 | ...`) with a blank line before AND after the table, a numbered title (`Table 1:` / `Bảng 1:`), units/source note, and thorough economic interpretation of the numbers.\n"
    "- Write cohesive analytical paragraphs with deliberate Sentence Burstiness (alternate 6-12 word claims with 25-35 word multi-clause analysis; never 3 consecutive sentences with the same opener/length; no formulaic paragraph-ending clichés like 'Điều này cho thấy...', 'Qua đó khẳng định...', 'Từ những phân tích trên...'). "
    "Avoid repetitive bold lead-in bullet lists (`- **Label:** ...`), decorative emojis, filler horizontal rules (`---`), AI clichés, and Vietnamese Title Case (`Đường Giới Hạn Sản Xuất`); follow standard Vietnamese sentence case preserving proper nouns and acronyms (`Đường giới hạn sản xuất (PPF)`, `Đường Phillips`, `Kinh tế vĩ mô Việt Nam`).\n\n"
)

WRITER_GENERAL_SKILL_ADDENDUM = (
    "\n\n# General Academic Authoring Standard\n"
    "- Write formal, cohesive academic prose with strict Markdown block spacing (blank lines before/after lists and tables).\n"
    "- Follow Vietnamese sentence-case orthography, avoid bold lead-in bullet spam, emojis, filler horizontal rules (`---`), and AI clichés.\n\n"
)

_MD_IMAGE_STRIP_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_CODE_FENCE_STRIP_RE = re.compile(r"```.*?```", flags=re.DOTALL)
_SKILL_FRONTMATTER_RE = re.compile(r"\A---\r?\n.*?\r?\n---\r?\n?", flags=re.DOTALL)


def load_academic_paper_structure_skill(settings: Settings | None = None) -> str:
    """Load `skills/core/academic-paper-structure/SKILL.md` (body without YAML frontmatter)."""
    skills_root = (
        settings.resolved_skills_dir
        if settings is not None
        else (PROJECT_ROOT / "skills")
    )
    skill_path = skills_root / "core" / "academic-paper-structure" / "SKILL.md"
    if not skill_path.is_file():
        return ""
    raw = skill_path.read_text(encoding="utf-8")
    return _SKILL_FRONTMATTER_RE.sub("", raw, count=1).strip()


def load_strict_local_grounding_skill(settings: Settings | None = None) -> str:
    """Load `skills/core/strict-local-grounding/SKILL.md` (body without YAML frontmatter)."""
    skills_root = (
        settings.resolved_skills_dir
        if settings is not None
        else (PROJECT_ROOT / "skills")
    )
    skill_path = skills_root / "core" / "strict-local-grounding" / "SKILL.md"
    if not skill_path.is_file():
        return ""
    raw = skill_path.read_text(encoding="utf-8")
    return _SKILL_FRONTMATTER_RE.sub("", raw, count=1).strip()


def build_section_role_instructions(
    section_role: SectionRole,
    *,
    language: str = "vi",
) -> str:
    """Return mandatory role-specific writing discipline aligned with `skills/core/academic-paper-structure/SKILL.md`."""
    is_vi = language == "vi"
    if section_role == "abstract":
        if is_vi:
            return (
                "# KỶ LUẬT VIẾT CHO VAI TRÒ `abstract` (`skills/core/academic-paper-structure/SKILL.md`)\n"
                "- Viết ĐÚNG 1 đoạn văn súc tích dài `180-250` từ tổng hợp tuần tự đủ 4 thành phần: "
                "Bối cảnh vấn đề -> Mục tiêu nghiên cứu -> Phương pháp & nguồn dữ liệu -> Phát hiện chính và hàm ý.\n"
                "- Ngay bên dưới đoạn tóm tắt (cách 1 dòng trống), thêm dòng từ khóa chuẩn: "
                "`**Từ khóa:** cụm từ 1, cụm từ 2, cụm từ 3, cụm từ 4, cụm từ 5` (gồm 4-5 cụm từ chuyên ngành cách nhau bởi dấu phẩy).\n"
                "- GIỚI HẠN MẬT ĐỘ TRÍCH DẪN (1–2 tối đa): Chỉ dùng tối đa `1` đến `2` mã trích dẫn `[@...]` trong toàn bộ phần Tóm tắt (`0 <= citation_count <= 2`, chỉ nêu nguồn nền tảng quan trọng nhất làm điểm tựa bối cảnh nếu thực sự cần; TUYỆT ĐỐI KHÔNG nhồi từ 3 trích dẫn trở lên).\n"
                "- Không dùng tiêu đề con (`###`), không chèn bảng, hình ảnh hay danh sách gạch đầu dòng."
            )
        return (
            "# ROLE DISCIPLINE FOR `abstract` (`skills/core/academic-paper-structure/SKILL.md`)\n"
            "- Write EXACTLY ONE cohesive, concise paragraph of `180-250` words synthesizing all 4 elements in order: "
            "Problem context -> Research objective -> Methodology & data sources -> Main findings and implications.\n"
            "- Immediately below the paragraph (after one blank line), add the standard keywords line: "
            "`**Keywords:** term 1, term 2, term 3, term 4, term 5` (4-5 domain terms separated by commas).\n"
            "- CITATION DENSITY CAP (1-2 max): Restrict citations strictly to `1` to at most `2` `[@...]` tokens across the entire Abstract (`0 <= citation_count <= 2`, citing only the pivotal context anchor if needed; NEVER 3+ citations).\n"
            "- Do NOT include subheadings (`###`), tables, figures, or bullet lists."
        )
    if section_role == "introduction":
        if is_vi:
            return (
                "# KỶ LUẬT VIẾT CHO VAI TRÒ `introduction` (`skills/core/academic-paper-structure/SKILL.md`)\n"
                "- Tập trung thiết lập bài toán nghiên cứu theo 4 tiểu mục rõ ràng (`### 1.1.`, `### 1.2.`, `### 1.3.`, `### 1.4.`): "
                "(1.1) Bối cảnh và tính cấp thiết, (1.2) Mục tiêu và câu hỏi nghiên cứu, (1.3) Phạm vi, dữ liệu và phương pháp nghiên cứu, "
                "(1.4) Đóng góp và kết cấu toàn bài.\n"
                "- Kết thúc mục bằng đoạn dẫn nhập bố cục toàn bài (ví dụ: *\"Phần còn lại của bài nghiên cứu được tổ chức như sau: Mục 2 hệ thống hóa cơ sở lý thuyết...\"*).\n"
                "- GIỚI HẠN MẬT ĐỘ TRÍCH DẪN (1–2 tối đa): Toàn bộ Mục 1 chỉ sử dụng tối đa `1` đến `2` mã trích dẫn `[@...]` cho nguồn nền tảng quan trọng nhất (`0 <= citation_count <= 2`; TUYỆT ĐỐI KHÔNG dùng từ 3 trích dẫn trở lên). Dồn trích dẫn chuyên sâu vào Mục 2 (`theoretical_concepts`) và các Mục 3 đến N-1 (`analysis`).\n"
                "- TUYỆT ĐỐI CẤM viết tràn lan sang phân tích chi tiết số liệu thực trạng hay tranh luận sâu vốn thuộc về Mục 2 và các Mục 3+."
            )
        return (
            "# ROLE DISCIPLINE FOR `introduction` (`skills/core/academic-paper-structure/SKILL.md`)\n"
            "- Focus on problem framing across 4 clear subsections (`### 1.1.`, `### 1.2.`, `### 1.3.`, `### 1.4.`): "
            "(1.1) Problem context & urgency, (1.2) Research objectives & research questions, "
            "(1.3) Scope, data & methodology, (1.4) Contributions & paper roadmap.\n"
            "- Conclude the section with an explicit roadmap paragraph (*\"The remainder of this paper is organized as follows: Section 2...\"*).\n"
            "- CITATION DENSITY CAP (1-2 max): Restrict citations strictly to `1` to at most `2` `[@...]` tokens across the entire Introduction (`0 <= citation_count <= 2`; NEVER 3+ citations). Concentrate dense literature synthesis in Section 2 (`theoretical_concepts`) and Sections 3..N-1 (`analysis`).\n"
            "- STRICTLY FORBID sprawling into detailed empirical data tables or deep analytical debates that belong to Section 2 and Sections 3+."
        )
    if section_role == "theoretical_concepts":
        if is_vi:
            return (
                "# KỶ LUẬT VIẾT CHO VAI TRÒ `theoretical_concepts` (`skills/core/academic-paper-structure/SKILL.md`)\n"
                "- Định nghĩa tường minh các khái niệm trung tâm trước khi đi vào phân tích thực tế.\n"
                "- Giải thích khung lý thuyết, cơ chế truyền dẫn và mô hình kinh tế nền tảng (kèm công thức LaTeX `$ ... $` / `$$ ... $$` khi phù hợp).\n"
                "- Tổng hợp và đối chiếu các nghiên cứu thực nghiệm đi trước (*Literature Review*) bằng các trích dẫn `[@CiteKey]` đã xác minh để làm nổi bật khoảng trống nghiên cứu."
            )
        return (
            "# ROLE DISCIPLINE FOR `theoretical_concepts` (`skills/core/academic-paper-structure/SKILL.md`)\n"
            "- Explicitly define all core economic/financial concepts before empirical analysis.\n"
            "- Explain the underlying theoretical framework, transmission mechanisms, and economic models (with LaTeX equations where appropriate).\n"
            "- Synthesize and contrast prior empirical literature (*Literature Review*) with verified `[@CiteKey]` citations to identify the research gap."
        )
    if section_role == "conclusion":
        if is_vi:
            return (
                "# KỶ LUẬT VIẾT CHO VAI TRÒ `conclusion` (`skills/core/academic-paper-structure/SKILL.md`)\n"
                "- Đối chiếu trực tiếp với các mục tiêu và câu hỏi nghiên cứu đã đặt ra ở Mục 1 để tổng kết các phát hiện chính "
                "(chỉ truy xuất số liệu và kết quả đã xác minh từ `working_memory` và các chương trước; TUYỆT ĐỐI KHÔNG bịa số liệu mới).\n"
                "- GIỚI HẠN MẬT ĐỘ TRÍCH DẪN (1–2 tối đa): Toàn bộ phần Kết luận chỉ sử dụng tối đa `1` đến `2` mã trích dẫn `[@...]` khi cần đối chiếu kết quả chính (`0 <= citation_count <= 2`; TUYỆT ĐỐI KHÔNG nhồi từ 3 trích dẫn trở lên).\n"
                "- Trình bày đầy đủ 3 phần rõ ràng: (N.1) Tổng hợp các phát hiện nghiên cứu chính, "
                "(N.2) Hàm ý chính sách và khuyến nghị quản trị cụ thể cho nhà hoạch định chính sách/doanh nghiệp, "
                "(N.3) Hạn chế về dữ liệu/phương pháp của nghiên cứu và hướng phát triển tiếp theo."
            )
        return (
            "# ROLE DISCIPLINE FOR `conclusion` (`skills/core/academic-paper-structure/SKILL.md`)\n"
            "- Directly reconcile findings against the objectives posed in Section 1 using ONLY verified results from `working_memory` and prior sections "
            "(NEVER fabricate new statistics).\n"
            "- CITATION DENSITY CAP (1-2 max): Restrict citations strictly to `1` to at most `2` `[@...]` tokens across the entire Conclusion (`0 <= citation_count <= 2`; NEVER 3+ citations).\n"
            "- Structure clearly into 3 parts: (N.1) Summary of key research findings, "
            "(N.2) Concrete policy implications and managerial recommendations for policymakers/firms, "
            "(N.3) Data/methodological limitations and directions for future research."
        )
    # Default: analysis
    if is_vi:
        return (
            "# KỶ LUẬT VIẾT CHO VAI TRÒ `analysis` (`skills/core/academic-paper-structure/SKILL.md`)\n"
            "- Đi thẳng vào phân tích dữ liệu định lượng, bằng chứng thực nghiệm và lập luận phản biện theo đúng `sub_points` được giao.\n"
            "- KHÔNG lặp lại phần định nghĩa khái niệm nền tảng đã trình bày ở Mục 2; tập trung vào cơ chế, bằng chứng, đánh đổi và diễn giải kinh tế."
        )
    return (
        "# ROLE DISCIPLINE FOR `analysis` (`skills/core/academic-paper-structure/SKILL.md`)\n"
        "- Dive directly into quantitative data analysis, empirical evidence, and dialectical counter-arguments strictly within assigned `sub_points`.\n"
        "- Do NOT repeat foundational conceptual definitions already established in Section 2; focus on mechanisms, empirical evidence, and economic trade-offs."
    )


def build_writer_system_instruction(
    profile: ProfessorProfile,
    settings: Settings | None = None,
    *,
    strict_local_only: bool = False,
) -> str:
    """Build the Writer system prompt, injecting domain authoring skill + 26-pattern humanizer skill (+ strict local grounding when enabled)."""
    humanizer_text = load_humanizer_skill(settings=settings, strip_frontmatter=True)
    humanizer_block = (
        f"\n\n# Academic Prose Humanizer Rules (`templates/humanizer_skill.md`)\n{humanizer_text}"
        if humanizer_text
        else ""
    )
    local_grounding_block = ""
    if strict_local_only:
        strict_skill = load_strict_local_grounding_skill(settings=settings)
        if strict_skill:
            local_grounding_block = (
                "\n\n# MANDATORY LOCAL SOURCES ONLY SKILL (`skills/core/strict-local-grounding/SKILL.md`)\n"
                + strict_skill
            )

    if not profile.enforce_academic_markdown_skill:
        return WRITER_SYSTEM_INSTRUCTION + humanizer_block + local_grounding_block

    domain_mode = profile.domain_mode
    skill_text = load_domain_skill(
        domain_mode=domain_mode, settings=settings, strip_frontmatter=True
    )
    if domain_mode == "stem_math":
        addendum = WRITER_ACADEMIC_SKILL_ADDENDUM
    elif domain_mode == "economics_business":
        addendum = WRITER_ECONOMICS_SKILL_ADDENDUM
    else:
        addendum = WRITER_GENERAL_SKILL_ADDENDUM
    if not skill_text:
        return (
            WRITER_SYSTEM_INSTRUCTION
            + addendum.rstrip()
            + humanizer_block
            + local_grounding_block
        )
    return (
        WRITER_SYSTEM_INSTRUCTION
        + addendum
        + skill_text
        + humanizer_block
        + local_grounding_block
    )


class WriterDraftPayload(BaseModel):
    """Structured output returned by `WriterAgent` (`MODEL_SMART`)."""

    content_md: str = Field(min_length=1)


def count_words(markdown_text: str) -> int:
    """Count Unicode words in Markdown text (ignoring fenced code blocks)."""
    without_code = _CODE_FENCE_STRIP_RE.sub(" ", markdown_text)
    return len(re.findall(r"[^\W_]+", without_code, flags=re.UNICODE))


def extract_rolling_summary(
    content_md: str,
    *,
    head_words: int = ROLLING_SUMMARY_HEAD_WORDS,
    tail_words: int = ROLLING_SUMMARY_TAIL_WORDS,
) -> str:
    """Pure-Python rolling summary (0 LLM calls): extract ~150 leading and ~150 trailing words of the previous section."""
    cleaned = _CODE_FENCE_STRIP_RE.sub(" ", content_md or "")
    cleaned = _MD_IMAGE_STRIP_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\{#[a-z0-9\-]+\}", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    tokens = cleaned.split()
    if not tokens:
        return ""

    head_n = max(1, int(head_words))
    tail_n = max(1, int(tail_words))
    if len(tokens) <= head_n + tail_n:
        return " ".join(tokens).strip()

    head_part = " ".join(tokens[:head_n]).strip()
    tail_part = " ".join(tokens[-tail_n:]).strip()
    return f"{head_part} [...] {tail_part}"


def save_draft_section(
    workspace: WorkspacePaths,
    section_id: str,
    content_md: str,
) -> Path:
    """Write a section draft Markdown file to `drafts/<section_id>.md`."""
    workspace.drafts.mkdir(parents=True, exist_ok=True)
    target = workspace.drafts / f"{section_id}.md"
    target.write_text(content_md.rstrip() + "\n", encoding="utf-8")
    return target


def load_draft_section(workspace: WorkspacePaths, section_id: str) -> str | None:
    """Load an existing section draft Markdown file from `drafts/<section_id>.md`."""
    target = workspace.drafts / f"{section_id}.md"
    if not target.is_file():
        return None
    content = target.read_text(encoding="utf-8").strip()
    return content or None


def _to_draft_relative_asset(path: str) -> str:
    """Normalize an outline asset path (`assets/...`) into a draft-relative path (`../assets/...`)."""
    cleaned = path.strip()
    if cleaned.startswith("../assets/"):
        return cleaned
    if cleaned.startswith("./assets/"):
        return "../" + cleaned[2:]
    if cleaned.startswith("assets/"):
        return "../" + cleaned
    return cleaned


def _normalize_workspace_asset(path: str) -> str:
    """Normalize an asset path to workspace-root relative `assets/...`."""
    cleaned = path.strip().replace("\\", "/")
    if cleaned.startswith("../assets/"):
        return cleaned[len("../") :]
    if cleaned.startswith("./assets/"):
        return cleaned[len("./") :]
    return cleaned.lstrip("/")


def _truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + "..."


def _format_assigned_tables_block(
    assigned_tables: Sequence[AssignedTable | dict[str, Any]],
    tabular_summaries: Sequence[dict[str, Any]] | None,
) -> str:
    """Format `section.assigned_tables` enriched with exact spreadsheet stats & preview rows."""
    if not assigned_tables:
        return "(None assigned)"

    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    by_file: dict[str, dict[str, Any]] = {}
    for summary in tabular_summaries or []:
        src = str(summary.get("source_file", "")).strip()
        sheet = str(summary.get("sheet_name", "")).strip()
        if src:
            by_key[(src.lower(), sheet.lower())] = summary
            by_file.setdefault(src.lower(), summary)

    blocks: list[str] = []
    for idx, raw_tbl in enumerate(assigned_tables, start=1):
        tbl = (
            raw_tbl.model_dump(mode="json")
            if isinstance(raw_tbl, AssignedTable)
            else dict(raw_tbl)
        )
        src = str(tbl.get("source_file") or "").strip()
        sheet = str(tbl.get("sheet_name") or "").strip()
        title = str(
            tbl.get("title") or tbl.get("table_title") or f"Table {idx}"
        ).strip()
        columns = tbl.get("columns") or []
        purpose = str(tbl.get("purpose") or "").strip()
        matched = by_key.get((src.lower(), sheet.lower())) or by_file.get(src.lower())

        lines = [
            f"### Assigned Table {idx}: {title}",
            f"- Source: `{src or 'dataset'}`"
            + (f" (Sheet: `{sheet}`)" if sheet else ""),
        ]
        if columns:
            lines.append(f"- Columns: {', '.join(str(c) for c in columns)}")
        if purpose:
            lines.append(f"- Analytical Purpose: {purpose}")
        if matched:
            stats = matched.get("numeric_stats") or {}
            if stats:
                lines.append(
                    f"- Summary Metrics: {json.dumps(stats, ensure_ascii=False)}"
                )
            md_preview = str(matched.get("markdown_preview") or "").strip()
            if md_preview:
                lines.append(
                    "- Ground-Truth Data Table (use exact figures):\n" + md_preview
                )
        else:
            lines.append(f"- Specification: {json.dumps(tbl, ensure_ascii=False)}")
        blocks.append("\n".join(lines))

    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# Prose Humanization Post-Processor (`humanize_prose` / `humanize_academic_prose`)
# ---------------------------------------------------------------------------

_CITE_TOKEN_RE = re.compile(r"\[@[^\]]+\]")
_IMG_TARGET_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)")
_DMATH_RE = re.compile(r"\$\$.*?\$\$", flags=re.DOTALL)
_IMATH_RE = re.compile(r"(?<!\$)\$(?!\$)([^\n$]+?)(?<!\$)\$(?!\$)")
_NUM_TOKEN_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?")
_HEADING_LINE_RE = re.compile(r"^\s*#{1,6}\s+", flags=re.MULTILINE)
_BOLD_LEADIN_LIST_ITEM_RE = re.compile(
    r"^([ \t]*(?:[-*+]|\d+[.)])[ \t]+)(?:\*\*([^*\n]+?)([:：])\*\*|\*\*([^*\n]+?)\*\*([:：]))"
)
_NUMERIC_LONG_DASH_RE = re.compile(r"(?<=\d)\s*[—–―]\s*(?=\d)")
_PROSE_LONG_DASH_RE = re.compile(r"\s*[—–―]\s*")

_AI_CLICHE_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Group A: Negative parallelism & formulaic wrap-ups & theatrical openers
    (
        re.compile(
            r"\bKhông chỉ dừng lại ở\s+([^,.;:\n]+?)(?:,\s*|\s+)mà còn(?:\s+là)?\s+",
            flags=re.IGNORECASE | re.UNICODE,
        ),
        r"Bên cạnh \1, cơ chế này đồng thời ",
    ),
    (
        re.compile(
            r"\bĐiều này không có nghĩa là\s+([^.;:\n]+?)\.\s*Nó có nghĩa là\s+",
            flags=re.IGNORECASE | re.UNICODE,
        ),
        r"Thay vì \1, kết quả phản ánh trực tiếp ",
    ),
    (
        re.compile(
            r"\bĐiều này cho thấy tầm quan trọng của(?:\s+việc)?\s+",
            flags=re.IGNORECASE | re.UNICODE,
        ),
        "Dữ liệu thực nghiệm nhấn mạnh tác động trực tiếp của ",
    ),
    (
        re.compile(
            r"\bĐây chính là yếu tố then chốt\b",
            flags=re.IGNORECASE | re.UNICODE,
        ),
        "Cơ chế này trực tiếp chi phối kết quả",
    ),
    (
        re.compile(
            r"\bHãy cùng đi sâu vào(?:\s+phân tích)?\s+",
            flags=re.IGNORECASE | re.UNICODE,
        ),
        "Phân tích trực tiếp ",
    ),
    (
        re.compile(
            r"\bNhiều người lầm tưởng rằng\s+",
            flags=re.IGNORECASE | re.UNICODE,
        ),
        "Cách tiếp cận truyền thống giả định rằng ",
    ),
    # Group C: Inflated AI vocabulary tells
    (
        re.compile(
            r"\bbức tranh toàn cảnh\b",
            flags=re.IGNORECASE | re.UNICODE,
        ),
        "cấu trúc tổng thể",
    ),
    (
        re.compile(
            r"\bđóng vai trò then chốt\b",
            flags=re.IGNORECASE | re.UNICODE,
        ),
        "quyết định trực tiếp",
    ),
    (
        re.compile(
            r"\bđóng vai trò vô cùng quan trọng\b",
            flags=re.IGNORECASE | re.UNICODE,
        ),
        "tác động mạnh mẽ",
    ),
    (
        re.compile(
            r"\bbước ngoặt mang tính lịch sử\b",
            flags=re.IGNORECASE | re.UNICODE,
        ),
        "chuyển dịch cấu trúc đáng kể",
    ),
    (
        re.compile(
            r"\bminh chứng sống động\b",
            flags=re.IGNORECASE | re.UNICODE,
        ),
        "bằng chứng thực nghiệm rõ ràng",
    ),
    # Group E: Chatbot meta-transitions
    (
        re.compile(
            r"^\s*Dưới đây là phân tích(?:\s+chi tiết)?(?:\s+về)?\s*",
            flags=re.IGNORECASE | re.UNICODE,
        ),
        "Phần phân tích tập trung vào ",
    ),
    (
        re.compile(
            r"\bBảng dưới đây so sánh\b",
            flags=re.IGNORECASE | re.UNICODE,
        ),
        "Số liệu đối chiếu trực tiếp",
    ),
    (
        re.compile(
            r"^\s*Tóm lại,\s+",
            flags=re.IGNORECASE | re.UNICODE,
        ),
        "Tổng hợp dữ kiện cho thấy ",
    ),
)


def _capitalize_sentence_start(line: str) -> str:
    """Ensure the first alphabetic character of a rewritten non-heading sentence is capitalized."""
    stripped = line.lstrip()
    if not stripped:
        return line
    indent = line[: len(line) - len(stripped)]
    first = stripped[0]
    if first.isalpha() and first.islower():
        return indent + first.upper() + stripped[1:]
    return line


def sanitize_humanizer_tells(markdown_text: str) -> str:
    """Deterministically enforce heading Sentence case (protecting proper nouns/acronyms),
    remove AI long dashes, strip bold lead-in list spam, and scrub residual AI cliché frames
    without altering code blocks, math expressions, citations, numbers, or image paths.
    """
    if not markdown_text or not markdown_text.strip():
        return markdown_text

    lines = markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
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

        # Normalize headings to strict Vietnamese Sentence case preserving proper nouns/acronyms
        if stripped.startswith("#"):
            fixed_heading = _NUMERIC_LONG_DASH_RE.sub("-", line)
            fixed_heading = _PROSE_LONG_DASH_RE.sub(" - ", fixed_heading)
            fixed_heading = normalize_vietnamese_heading_case(fixed_heading)
            out.append(fixed_heading)
            continue

        # Skip pure image lines, tables, and Pandoc fenced divs
        if (
            stripped.startswith("![")
            or stripped.startswith(":::")
            or ("|" in line and stripped.startswith("|"))
        ):
            out.append(line)
            continue

        # Strip decorative bold lead-in colon markers on bullet/numbered list items
        m_bold_list = _BOLD_LEADIN_LIST_ITEM_RE.match(line)
        if m_bold_list:
            prefix = m_bold_list.group(1)
            label = (m_bold_list.group(2) or m_bold_list.group(4) or "").strip()
            colon = m_bold_list.group(3) or m_bold_list.group(5) or ":"
            rest = line[m_bold_list.end() :]
            line = f"{prefix}{label}{colon}{rest}"

        # Protect inline math & citations while replacing long dashes and residual AI clichés
        placeholders: dict[str, str] = {}

        def _stash(match: re.Match[str]) -> str:
            token = f"__HPROTECT{len(placeholders)}__"
            placeholders[token] = match.group(0)
            return token

        protected = re.sub(
            r"`[^`\n]+`|\$\$[^$\n]+\$\$|(?<!\$)\$(?!\$)[^\n$]+?(?<!\$)\$(?!\$)|!\[[^\]]*\]\([^)]+\)|\[@[^\]]+\]",
            _stash,
            line,
        )

        # Replace long dashes
        protected = _NUMERIC_LONG_DASH_RE.sub("-", protected)
        protected = _PROSE_LONG_DASH_RE.sub(" - ", protected)

        # Replace residual AI cliché frames
        changed_cliche = False
        for pattern, replacement in _AI_CLICHE_REPLACEMENTS:
            new_protected, count = pattern.subn(replacement, protected)
            if count > 0:
                protected = new_protected
                changed_cliche = True

        if changed_cliche:
            protected = re.sub(r"[ \t]{2,}", " ", protected)
            protected = _capitalize_sentence_start(protected)

        for token, original in placeholders.items():
            protected = protected.replace(token, original)

        out.append(protected)

    return "\n".join(out)


def _extract_prose_invariants(markdown_text: str) -> dict[str, Any]:
    """Capture citations, image targets, math spans, headings, and numeric tokens that MUST survive humanization."""
    cites = sorted(set(_CITE_TOKEN_RE.findall(markdown_text)))
    images = sorted(set(_IMG_TARGET_RE.findall(markdown_text)))
    dmaths = _DMATH_RE.findall(markdown_text)
    stripped_dmath = _DMATH_RE.sub("", markdown_text)
    imaths = _IMATH_RE.findall(stripped_dmath)
    numbers = sorted(set(_NUM_TOKEN_RE.findall(markdown_text)))
    heading_count = len(_HEADING_LINE_RE.findall(markdown_text))
    words = count_prose_words(markdown_text)
    return {
        "cites": cites,
        "images": images,
        "dmaths": dmaths,
        "imaths": imaths,
        "numbers": numbers,
        "heading_count": heading_count,
        "words": words,
    }


def _verify_humanized_integrity(
    original_md: str,
    rewritten_md: str,
    *,
    target_words: int | None = None,
    preserve_word_count: bool = True,
    min_preserve_ratio: float = HUMANIZE_MIN_PRESERVE_RATIO,
) -> bool:
    """Return True iff `rewritten_md` preserves 100% of citations, image paths, math blocks, numbers,
    heading structure, and word count floor (`>= 92%` when `preserve_word_count=True`).
    """
    if not rewritten_md or not rewritten_md.strip():
        return False
    orig = _extract_prose_invariants(original_md)
    rew = _extract_prose_invariants(rewritten_md)

    # Every original citation token must remain present
    rew_cite_set = set(rew["cites"])
    if not all(c in rew_cite_set for c in orig["cites"]):
        return False

    # Every original image target must remain verbatim
    rew_img_set = set(rew["images"])
    if not all(img in rew_img_set for img in orig["images"]):
        return False

    # Every display math and inline math expression must survive
    if len(rew["dmaths"]) < len(orig["dmaths"]):
        return False
    for dm in orig["dmaths"]:
        if dm not in rewritten_md:
            return False
    if len(rew["imaths"]) < len(orig["imaths"]):
        return False

    # Every numeric token in the original prose must remain present
    rew_num_set = set(rew["numbers"])
    if not all(num in rew_num_set for num in orig["numbers"]):
        return False

    # Heading structure and word count preservation bounds
    if orig["heading_count"] > 0 and rew["heading_count"] < orig["heading_count"]:
        return False
    if orig["words"] >= 20:
        ratio = rew["words"] / max(1, orig["words"])
        if preserve_word_count:
            if rew["words"] < int(orig["words"] * min_preserve_ratio):
                return False
            if (
                target_words is not None
                and target_words > 0
                and orig["words"] >= int(target_words * min_preserve_ratio)
                and rew["words"] < int(target_words * min_preserve_ratio)
            ):
                return False
            if ratio > 1.45:
                return False
        else:
            if ratio < 0.72 or ratio > 1.45:
                return False

    return True


async def humanize_prose(
    content_md: str,
    *,
    llm: LLMClientProtocol,
    project: Project,
    profile: ProfessorProfile,
    section: OutlineSection,
    temperature: float = HUMANIZE_TEMPERATURE,
    preserve_word_count: bool = True,
    settings: Settings | None = None,
) -> str:
    """Run a prose-polishing pass applying all 26 patterns in `templates/humanizer_skill.md`
    and optional `profile.voice_sample`, strictly enforcing `preserve_word_count` (>= 92% of
    `target_words` / original draft) and preserving 100% of citations, numbers, math, tables,
    headings (proper nouns & acronyms), and image links.
    """
    if not content_md or count_words(content_md) < 20:
        if not content_md:
            return content_md
        short_clean = sanitize_humanizer_tells(content_md)
        if (project.language or "").strip().lower() == "vi":
            short_clean = strip_english_parenthetical_glosses(
                short_clean, language=project.language
            )
        return short_clean

    is_vi_project = (project.language or "").strip().lower() == "vi"
    baseline_md = (
        strip_english_parenthetical_glosses(content_md, language=project.language)
        if is_vi_project
        else content_md
    )
    language_label = "Vietnamese" if is_vi_project else "English"
    humanizer_skill_text = load_humanizer_skill(
        settings=settings, strip_frontmatter=True
    )
    orig_prose_words = count_prose_words(content_md)
    target_floor_words = (
        int(section.target_words * HUMANIZE_MIN_PRESERVE_RATIO)
        if section.target_words > 0
        else 0
    )
    min_required_words = (
        max(
            int(orig_prose_words * HUMANIZE_MIN_PRESERVE_RATIO),
            min(orig_prose_words, target_floor_words),
        )
        if preserve_word_count
        else int(orig_prose_words * 0.80)
    )

    voice_block = ""
    if (profile.voice_sample or "").strip():
        voice_block = (
            "\n# User Voice Sample (Mirror Sentence Rhythm, Clause Cadence & Register)\n"
            "Match the natural academic voice, sentence pacing, and phrasing style of the user's writing sample below "
            "(do NOT copy facts from it; imitate ONLY its sentence cadence and tone):\n"
            f"{profile.voice_sample.strip()}\n"
        )

    skill_block = (
        f"\n# 26-Pattern Anti-AI Humanizer Ruleset (`templates/humanizer_skill.md`)\n{humanizer_skill_text}\n"
        if humanizer_skill_text
        else ""
    )

    preserve_block = (
        "# MANDATORY WORD COUNT PRESERVATION (`preserve_word_count=True`)\n"
        f"- Original prose word count: {orig_prose_words} words | Section target: {section.target_words} words.\n"
        f"- HARD FLOOR: The rewritten section MUST contain AT LEAST {min_required_words} actual prose words "
        f"(NEVER drop below 92% of `target_words` = {target_floor_words} words when the original meets that floor, "
        "and NEVER shrink the original draft below 92% of its word count).\n"
        "- Whenever you eliminate an AI cliché or hedging phrase, REPLACE it with substantive analytical mechanism, "
        "quantitative interpretation, concrete example, or critical nuance rather than deleting length.\n\n"
        if preserve_word_count
        else ""
    )

    role_humanize_note = ""
    sec_role_val = getattr(section, "section_role", "analysis")
    if sec_role_val == "abstract":
        role_humanize_note = (
            "- ABSTRACT INVARIANT: Keep strictly 1 concise paragraph (180-250 words), "
            "preserve the `Từ khóa:` / `Keywords:` line below it, and keep `[@...]` citations strictly within 0-2 max (NEVER >= 3).\n"
        )
    elif sec_role_val in {"introduction", "conclusion"}:
        role_humanize_note = (
            f"- {sec_role_val.upper()} CITATION CAP: Keep `[@...]` citations concise (1-2 max; NEVER add citations that push the section above 2).\n"
        )

    gloss_humanize_rule = (
        "6. STRICTLY FORBID parenthetical English translations/glosses after Vietnamese terms in headings and prose "
        "(NEVER `chính sách tiền tệ (monetary policy)`, `tăng trưởng kinh tế (economic growth)`, `biến động (volatility)`); "
        "keep ONLY all-uppercase global acronyms (`GDP`, `CPI`, `FDI`, `OLS`, `VAR`, `CAPM`, `ROE`, `ROA`, `PPF`, `IMF`, `WTO`) without full English expansions.\n"
        if is_vi_project
        else ""
    )

    prompt = (
        f"You are an expert {language_label} academic copy-editor applying the 26-pattern Humanizer standard "
        "to eliminate AI writing tells and elevate natural Sentence Burstiness without losing ANY factual content or length.\n\n"
        f"{preserve_block}"
        "# Mandatory Editing Objectives\n"
        "1. Eliminate all 26 AI tells from Groups A-E: negative parallelism ('Không chỉ dừng lại ở X, mà còn là Y', "
        "'Điều này không có nghĩa là X. Nó có nghĩa là Y'), formulaic wrap-ups ('Đây chính là yếu tố then chốt', "
        "'Điều này cho thấy tầm quan trọng của...'), theatrical/chat openers ('Hãy cùng đi sâu vào...', 'Dưới đây là phân tích...', "
        "'Bảng dưới đây so sánh...', 'Tóm lại...'), strawman opponents ('Nhiều người lầm tưởng rằng...'), vague authority "
        "('Các chuyên gia cho rằng...' without [@CiteKey]), forced triads, stacked hedging, AI buzzwords ('bức tranh toàn cảnh', "
        "'đóng vai trò then chốt', 'bước ngoặt mang tính lịch sử', 'minh chứng sống động', 'delve', 'testament', 'pivotal', 'landscape'), "
        "and bold lead-in bullet lists (`- **Label:** ...`).\n"
        "2. Break monotonous sentence cadence: deliberately alternate crisp, direct claims (6-12 words) "
        "with richer multi-clause analytical sentences (25-35 words). Never leave 2-3 consecutive sentences "
        "with the same opening structure or uniform length.\n"
        "3. Vary citation placement naturally at the start, middle, and end of sentences.\n"
        "4. Replace em-dashes/en-dashes (`—`, `–`, `―`) with commas, periods, ` - ` for clause breaks, or `-` for ranges.\n"
        "5. Headings MUST use Sentence case while preserving proper nouns and acronyms verbatim (e.g., `Đường Phillips`, `(PPF)`, `Việt Nam`).\n"
        f"{gloss_humanize_rule}"
        f"{voice_block}"
        f"{skill_block}\n"
        "# STRICT INVARIANT RULES (ZERO VIOLATIONS ALLOWED)\n"
        f"{role_humanize_note}"
        "- Preserve EVERY heading (`##`, `###`, `{#sec-...}`) structure and proper nouns/acronyms (`Đường Phillips`, `(PPF)`).\n"
        "- Preserve EVERY citation token `[@...]` verbatim (exact same keys and page locators like `[@Mankiw2021, tr. 18]`).\n"
        "- Preserve EVERY Markdown image `![...](...)` path verbatim.\n"
        "- Preserve EVERY Markdown table, number, percentage, year, and `$...$` / `$$...$$` math formula verbatim.\n"
        "- Preserve blank lines before and after lists, tables, images, and display math blocks.\n"
        "- Output ONLY the revised Markdown text with NO commentary or outer code fence.\n\n"
        f"# Section: {section.title}\n"
        f"# Banned phrases (0 occurrences): {json.dumps(profile.banned_phrases, ensure_ascii=False)}\n\n"
        f"# Original Draft Markdown\n{content_md}"
    )

    try:
        raw_reply = await call_llm_text(
            llm,
            prompt,
            tier="fast",
            task_role="prose_writer",
            system_instruction=(
                "You refine academic prose using the 26-pattern Humanizer standard while strictly preserving "
                "word count (92%-112%), citations, numbers, formulas, tables, headings, proper nouns, acronyms, and image links."
            ),
            temperature=temperature,
        )
    except Exception as exc:
        logger.warning(
            "humanize_prose failed for %s (keeping sanitized original draft): %s",
            section.id,
            exc,
        )
        return content_md

    cleaned = str(raw_reply or "").strip()
    # Strip accidental outer ```markdown ... ``` fence if model added one
    fence_m = re.fullmatch(
        r"```(?:markdown|md)?\s*\n(.*?)\n```", cleaned, flags=re.DOTALL
    )
    if fence_m:
        cleaned = fence_m.group(1).strip()

    cleaned = sanitize_humanizer_tells(cleaned)
    if is_vi_project:
        cleaned = strip_english_parenthetical_glosses(
            cleaned, language=project.language
        )

    if not _verify_humanized_integrity(
        baseline_md,
        cleaned,
        target_words=section.target_words,
        preserve_word_count=preserve_word_count,
    ):
        logger.info(
            "humanize_prose integrity guard rejected rewrite for %s; keeping original draft.",
            section.id,
        )
        return content_md

    return cleaned


# Backward-compatible alias used by Phase 9 tests and external callers.
humanize_academic_prose = humanize_prose


def _format_local_chunk_citation_label(
    chunk: ChunkSearchResult,
    *,
    source_metadata: Mapping[str, SourceMetadata] | None,
    language: str,
) -> str:
    """Format a retrieved local chunk's recommended academic citation token (`[@CiteKey, tr. 18]` or `[@CiteKey, p. 18]`)."""
    meta = source_metadata.get(chunk.source_file) if source_metadata else None
    if meta is None or not meta.cite_key:
        # Fallback to location label without exposing raw filename syntax
        return f"[{chunk.location_label}]"

    loc = (chunk.location_label or "").strip()
    page_m = re.search(
        r"(?:Page|Trang|p\.?|tr\.?)\s*(\d+(?:\s*[-–]\s*\d+)?)", loc, flags=re.IGNORECASE
    )
    slide_m = re.search(r"Slide\s*(\d+)", loc, flags=re.IGNORECASE)
    if page_m:
        num = page_m.group(1).replace("–", "-").replace(" ", "")
        prefix = "tr." if language == "vi" else "p."
        return f"[@{meta.cite_key}, {prefix} {num}]"
    if slide_m:
        num = slide_m.group(1)
        return f"[@{meta.cite_key}, slide {num}]"
    return f"[@{meta.cite_key}]"


class WriterAgent:
    """Stage 5a Rolling Section Writer (`MODEL_SMART`, `temperature=0.35`) with pure-Python rolling summaries."""

    def __init__(
        self,
        llm: LLMClientProtocol,
        temperature: float = WRITER_TEMPERATURE,
        settings: Settings | None = None,
    ) -> None:
        self.llm = llm
        self.temperature = temperature
        self.settings = settings

    def build_prompt(
        self,
        *,
        project: Project,
        profile: ProfessorProfile,
        outline: Outline,
        section: OutlineSection,
        local_chunks: Sequence[ChunkSearchResult],
        research_notes: Sequence[ResearchNote],
        asset_catalog: AssetCatalog,
        tabular_summaries: Sequence[dict[str, Any]] | None = None,
        source_metadata: Mapping[str, SourceMetadata] | None = None,
        previous_summary: str = "",
        iteration: int = 1,
        previous_draft_md: str | None = None,
        critic_report: CriticReport | None = None,
        deterministic_errors: Sequence[str] | None = None,
        deterministic_warnings: Sequence[str] | None = None,
        rubric_gaps: Sequence[str] | None = None,
        quant_results: Any | None = None,
        extracted_tables: Sequence[dict[str, Any]] | None = None,
        working_memory: Sequence[str] | None = None,
    ) -> str:
        """Assemble the drafting or revision prompt for a single section."""
        language_label = (
            "Vietnamese (vi)" if project.language == "vi" else "English (en)"
        )
        section_role: SectionRole = getattr(section, "section_role", "analysis")
        is_numbered = getattr(section, "is_numbered", section_role != "abstract")
        min_word_floor = (
            180 if section_role == "abstract" else int(section.target_words * 0.90)
        )
        role_discipline_block = build_section_role_instructions(
            section_role,
            language=project.language,
        )

        # Map asset descriptions & page context so the Writer embeds and analyzes every assigned figure accurately.
        asset_desc_by_path = {
            _normalize_workspace_asset(a.relative_path): a for a in asset_catalog.assets
        }
        figure_lines: list[str] = []
        for fig in section.assigned_figures:
            workspace_rel = _normalize_workspace_asset(fig)
            draft_rel = _to_draft_relative_asset(fig)
            asset = asset_desc_by_path.get(workspace_rel)
            desc = asset.description if asset else "Pre-rendered figure"
            ctx = (
                f" | Context: {' '.join(asset.page_context.split())[:220]}"
                if (asset and asset.page_context)
                else ""
            )
            attr = (
                f" (Attribution: {asset.attribution})"
                if (asset and asset.attribution)
                else ""
            )
            figure_lines.append(
                f"- `{workspace_rel}` (or `{draft_rel}`) — {desc}{ctx}{attr}"
            )
        figures_block = "\n".join(figure_lines) if figure_lines else "(None assigned)"

        tables_block = _format_assigned_tables_block(
            section.assigned_tables, tabular_summaries
        )

        # Format assigned/relevant external research notes
        notes_lines: list[str] = []
        for note in research_notes:
            authors_str = ", ".join(note.authors[:3]) if note.authors else "Unknown"
            year_str = str(note.year) if note.year else "n.d."
            takeaways = "; ".join(note.key_takeaways) or note.abstract[:260]
            notes_lines.append(
                f"- `[@{note.cite_key}]` ({authors_str}, {year_str}) — {note.title}\n"
                f"  Takeaways: {takeaways}"
            )
        notes_block = "\n".join(notes_lines) if notes_lines else "(None assigned)"

        # Format retrieved local SQLite FTS5 course chunks: cap at MAX_WRITER_FTS_CHUNKS (4) and <= ~1,500 words total.
        chunk_lines: list[str] = []
        remaining_words = MAX_WRITER_FTS_WORDS
        selected_chunks = list(local_chunks)[:MAX_WRITER_FTS_CHUNKS]
        per_chunk_default_cap = max(
            120, MAX_WRITER_FTS_WORDS // max(1, len(selected_chunks))
        )
        for chunk in selected_chunks:
            if remaining_words <= 0:
                break
            word_cap = min(remaining_words, per_chunk_default_cap)
            excerpt = _truncate_words(" ".join(chunk.content.split()), word_cap)
            used_words = len(excerpt.split())
            remaining_words = max(0, remaining_words - used_words)
            cite_token = _format_local_chunk_citation_label(
                chunk,
                source_metadata=source_metadata,
                language=project.language,
            )
            meta_obj = (
                source_metadata.get(chunk.source_file) if source_metadata else None
            )
            meta_hint = (
                f" ({meta_obj.authors}, {meta_obj.year or 'n.d.'} - {meta_obj.title})"
                if meta_obj is not None
                else f" ({chunk.location_label})"
            )
            chunk_lines.append(f"- CITE AS `{cite_token}`{meta_hint}: {excerpt}")
        chunks_block = "\n".join(chunk_lines) if chunk_lines else "(None retrieved)"

        # Full outline context for structural continuity
        outline_overview = "\n".join(
            f"- {sec.id}: {sec.title} ({sec.target_words} words)"
            for sec in outline.sections
        )

        section_rubric_names = section.rubric_criteria or section.rubric_mapping
        rubric_criteria = [
            c.model_dump(mode="json")
            for c in profile.rubric_criteria
            if not section_rubric_names or c.criterion in section_rubric_names
        ] or [c.model_dump(mode="json") for c in profile.rubric_criteria]

        sub_points_block = (
            "\n".join(
                f"  {idx}. {sp}" for idx, sp in enumerate(section.sub_points, start=1)
            )
            if section.sub_points
            else "  1. Develop core causal/theoretical mechanism, empirical FTS5/literature evidence, real-world examples, and explicit counter-arguments/limitations."
        )

        parts: list[str] = [
            "# Essay Context",
            f"- Essay Title: {outline.title}",
            f"- Topic: {project.topic}",
            f"- Language: {language_label}",
            f"- Custom Instructions: {project.custom_instructions or '(none)'}",
            "",
            "# Full Outline Overview",
            outline_overview,
            "",
            "# Target Section Specification",
            f"- Section ID: {section.id}",
            f"- Section Role: `{section_role}` (is_numbered={is_numbered})",
            f"- Heading: ## {section.title}",
            f"- Target Word Count: {section.target_words} words (HARD MINIMUM FLOOR: >= {min_word_floor} actual prose words; drafts below {min_word_floor} words automatically FAIL deterministic validation)",
            "",
            role_discipline_block,
            "",
            "- Key Arguments to Cover:\n"
            + (
                "\n".join(f"  - {arg}" for arg in section.key_arguments)
                if section.key_arguments
                else "  - Develop rigorous academic analysis aligned with the section heading."
            ),
            "- MANDATORY Analytical Sub-Points (expand EVERY sub-point sequentially into 1-2 deep analytical paragraphs covering mechanism, FTS5/empirical data, concrete examples, and critical counter-arguments/limitations to hit full `target_words`):\n"
            + sub_points_block,
            f"- Assigned Section Rubric Criteria (MUST answer every criterion thoroughly): {section_rubric_names}",
            f"- Assigned Citation Keys (ONLY cite from verified keys): {section.assigned_cite_keys}",
            f"- Assigned Figures (MANDATORY — embed and analyze ALL of these using `![Chú thích](assets/...)`):\n{figures_block}",
            f"- Assigned Data Tables (MANDATORY when present — render clean Markdown pipe table & interpret economically):\n{tables_block}",
            "",
            "# Professor Profile Constraints",
            f"- Profile Name: {profile.profile_name}",
            f"- Domain Mode: {profile.domain_mode}",
            f"- Citation Style: {profile.citation_style}",
            f"- Academic Tone: {profile.tone}",
            f"- Enforce Domain Authoring Skill: {profile.enforce_academic_markdown_skill}",
            f"- Structural Preferences: {json.dumps(profile.structural_preferences.model_dump(mode='json'), ensure_ascii=False)}",
            f"- BANNED PHRASES (0 occurrences allowed): {json.dumps(profile.banned_phrases, ensure_ascii=False)}",
            f"- Relevant Rubric Criteria:\n{json.dumps(rubric_criteria, indent=2, ensure_ascii=False)}",
        ]

        if (profile.voice_sample or "").strip():
            parts.extend(
                [
                    "",
                    "# User Voice Sample (Match This Sentence Cadence & Academic Tone)",
                    profile.voice_sample.strip(),
                ]
            )

        notes_header = (
            "# Verified Uploaded Local Source Notes (`references.bib` — Local Sources Only)"
            if project.strict_local_only
            else "# Verified External Research Notes (`references.bib`)"
        )
        parts.extend(
            [
                "",
                "# Rolling Context from Preceding Section (Leading & Trailing Excerpt)",
                previous_summary.strip()
                or "(This is the opening section of the essay.)",
                "",
                f"# Retrieved Local Course Material Chunks (Slides, Reports & Spreadsheets — Top {len(chunk_lines)} SQLite FTS5 Matches, <= {MAX_WRITER_FTS_WORDS} words)",
                chunks_block,
                "",
                notes_header,
                notes_block,
            ]
        )

        if project.strict_local_only:
            strict_local_skill = load_strict_local_grounding_skill(settings=self.settings)
            allowed_local_keys = sorted(
                {
                    m.cite_key
                    for m in (source_metadata or {}).values()
                    if m.cite_key
                }
            )
            escape_example = (
                '*"Các tài liệu nguồn được cung cấp hiện chưa có dữ liệu định lượng về..."*'
                if project.language == "vi"
                else '*"The provided source documents do not report empirical figures for..."*'
            )
            parts.extend(
                [
                    "",
                    "# LOCAL SOURCES ONLY MODE (STRICT GROUNDING & ESCAPE HATCH)",
                    f"- Allowed Local Citation Keys (ONLY cite from uploaded files): {allowed_local_keys or section.assigned_cite_keys}",
                    "- STRICTLY FORBID external/classic citations not present in the uploaded files.",
                    f"- ESCAPE HATCH: If a requested metric or aspect is absent from the uploaded files, state objectively: {escape_example} — NEVER invent numbers or citations.",
                    *(
                        ["", strict_local_skill]
                        if strict_local_skill
                        else []
                    ),
                ]
            )

        if working_memory:
            parts.extend(
                [
                    "",
                    "# Working Memory (Verified Findings & Ledger from Prior Sections)",
                    "Use ONLY these verified session facts/metrics when synthesizing findings (especially in Conclusion); NEVER fabricate new numbers:",
                    *[f"- {item}" for item in working_memory],
                ]
            )

        # Inject Stage 4 Dialectical Bull vs. Bear analysis when attached to section
        if section.bull_points or section.bear_risks or section.dialectical_synthesis:
            bull_lines = (
                "\n".join(f"  - [BULL] {pt}" for pt in section.bull_points)
                if section.bull_points
                else "  - (None)"
            )
            bear_lines = (
                "\n".join(f"  - [BEAR / RISK] {pt}" for pt in section.bear_risks)
                if section.bear_risks
                else "  - (None)"
            )
            synth_line = (
                f"\n- Dialectical Synthesis: {section.dialectical_synthesis}"
                if section.dialectical_synthesis
                else ""
            )
            parts.extend(
                [
                    "",
                    "# Stage 4 Dialectical Analysis (Bull vs. Bear / Proponent vs. Skeptic)",
                    "Weave BOTH supporting drivers/mechanisms AND macro/policy/econometric risks (policy lags, endogeneity, omitted variable bias, sample limitations) naturally into your discussion so the analysis exhibits balanced academic depth:",
                    "## Proponent / Bull Thesis",
                    bull_lines,
                    "## Skeptic / Bear & Risk Critique",
                    bear_lines + synth_line,
                ]
            )

        # Inject verified Stage 2 quantitative outputs (`state/quant_results.json`) & Stage 1 PDF tables (`state/extracted_tables.json`)
        has_verified_quant = bool(quant_results) or bool(extracted_tables)
        if quant_results:
            quant_block = format_quant_results_for_prompt(quant_results)
            parts.extend(
                [
                    "",
                    "# Verified Quantitative & Econometric Results (`state/quant_results.json`)",
                    "HARD ZERO-FABRICATION RULE: Every statistical estimate, descriptive statistic, CAGR/YoY rate, ROE/ROA/NPL ratio, correlation, OLS coefficient, t-stat, p-value, or R^2 you cite MUST come verbatim from this verified execution output (or verified tables below). NEVER invent or extrapolate numbers.",
                    quant_block,
                ]
            )
        if extracted_tables:
            pdf_tables_block = format_extracted_tables_for_prompt(list(extracted_tables))
            parts.extend(
                [
                    "",
                    "# Verified Coordinate-Anchored Financial/Macro PDF Tables (`state/extracted_tables.json`)",
                    "When referencing figures from these PDF tables, cite the exact source tag (e.g. `[@CiteKey, Bảng 1, tr. 3]` or `[CiteKey, Bảng 1, tr. 3]`) and preserve the exact values:",
                    pdf_tables_block,
                ]
            )
        if has_verified_quant:
            parts.append(
                "STRICT QUANTITATIVE GROUNDING: Only use numbers verified in `state/quant_results.json`, `state/extracted_tables.json`, or `state/tabular_summaries.json`. Never fabricate quantitative claims."
            )

        combined_rubric_gaps: list[str] = []
        for gap in [
            *(rubric_gaps or []),
            *(critic_report.rubric_gaps if critic_report is not None else []),
        ]:
            cleaned_gap = str(gap).strip()
            if cleaned_gap and cleaned_gap not in combined_rubric_gaps:
                combined_rubric_gaps.append(cleaned_gap)

        if iteration > 1 and (
            previous_draft_md
            or deterministic_errors
            or deterministic_warnings
            or critic_report
            or combined_rubric_gaps
        ):
            parts.extend(
                [
                    "",
                    f"# REVISION REQUIRED (Iteration {iteration})",
                    "Your previous draft failed quality auditing. Fix EVERY deterministic error (including any word-count deficit), "
                    "close EVERY rubric gap below by expanding substantive mechanisms/data/counter-arguments (NEVER pad with clichés), "
                    "and resolve all Critic issues while keeping all valid citations and formatting intact.",
                ]
            )
            if deterministic_errors:
                parts.append(
                    "\n## Layer 1 Deterministic Validator Errors (MUST FIX ALL)"
                )
                parts.extend(f"- {err}" for err in deterministic_errors)
            if deterministic_warnings:
                parts.append("\n## Layer 1 Academic Style Warnings (FIX IN REVISION)")
                parts.extend(f"- {warn}" for warn in deterministic_warnings)
            if combined_rubric_gaps:
                parts.append(
                    "\n## Rubric Gaps to Close (MUST EXPAND & ADDRESS EVERY ITEM)"
                )
                parts.extend(f"- {gap}" for gap in combined_rubric_gaps)
            if critic_report is not None:
                parts.append(
                    f"\n## Layer 2 Critic Audit (Rubric Score: {critic_report.rubric_score}/100, Style Passed: {critic_report.style_passed})"
                )
                for issue in critic_report.issues:
                    parts.append(
                        f'- [{issue.severity.upper()}] Quote: "{issue.quote}" | '
                        f"Reason: {issue.reason} | Fix: {issue.fix_instruction}"
                    )
            if previous_draft_md:
                parts.extend(["", "## Previous Draft to Revise", previous_draft_md])

        if section_role == "abstract":
            kw_label = "Từ khóa:" if project.language == "vi" else "Keywords:"
            abs_heading = "Tóm tắt" if project.language == "vi" else "Abstract"
            output_instructions = [
                "",
                "# Output Instructions (Abstract Role Lock)",
                f"Write the complete Markdown for `{section.id}` starting with unnumbered `## {abs_heading}`.",
                "Write EXACTLY 1 cohesive paragraph of 180-250 words covering Problem Context -> Research Objective -> Methodology & Data -> Main Findings & Implications.",
                f"Immediately after a blank line below the paragraph, add `**{kw_label}**` followed by 4-5 specialized comma-separated domain terms.",
                "Keep `[@...]` citations concise: use at most 1-2 foundational citation tokens (`0 <= citation_count <= 2`; NEVER 3+ citations), and include NO subheadings (`###`), tables, figures, or bullet lists inside the Abstract.",
            ]
        else:
            output_instructions = [
                "",
                "# Output Instructions",
                f"Write the complete Markdown for section `{section.id}` starting with `## {section.title}`"
                + (
                    " followed by an explicit English lowercase kebab-case Pandoc ID such as `{#sec-slug}`."
                    if (
                        profile.enforce_academic_markdown_skill
                        and profile.domain_mode == "stem_math"
                    )
                    else "."
                ),
                f"SUB-POINT & LENGTH REQUIREMENT: Develop every `sub_point` into 1-2 substantive analytical paragraphs (mechanism + FTS5/empirical data + concrete example + counter-argument/limitation) so the section reaches ~{section.target_words} words (strictly >= {min_word_floor} actual prose words).",
                *(
                    [
                        f"CITATION CAP FOR `{section_role}`: Strictly keep total `[@...]` citations in this section to at most 1-2 foundational references (NEVER >= 3)."
                    ]
                    if section_role in {"introduction", "conclusion"}
                    else []
                ),
                "Ensure a blank line appears before and after every bullet/numbered list, table, and `$$` display math block, with zero banned phrases and zero hallucinated citations.",
            ]
        if section.assigned_tables:
            output_instructions.append(
                "MANDATORY TABLE REQUIREMENT: You MUST render EVERY assigned data table above as a standard Markdown pipe table (`| ... |`) "
                "with ONE blank line before and ONE blank line after the table, a numbered title (`Table 1` / `Bảng 1`), clear units/source, "
                "and objective economic interpretation explaining trends, growth rates, and managerial/policy meaning using ONLY exact verified numbers."
            )
        if section.assigned_figures:
            required_list = ", ".join(
                f"`{_normalize_workspace_asset(fig)}`"
                for fig in section.assigned_figures
            )
            output_instructions.append(
                f"MANDATORY VISUAL REQUIREMENT: You MUST embed EVERY assigned figure ({required_list}) "
                "using Markdown image syntax `![Chú thích học thuật](assets/...)` (with a blank line before and after each figure) "
                "and write dedicated analytical prose explaining what each embedded figure demonstrates. Omitting any assigned figure causes automatic validation failure."
            )
        if profile.enforce_academic_markdown_skill:
            if profile.domain_mode == "stem_math":
                output_instructions.append(
                    "Avoid bold lead-in bullet lists (`- **...:**`), Vietnamese Title Case or ALL CAPS emphasis, redundant English parenthetical translations after Vietnamese terms, emojis, horizontal rules `---`, and raw Unicode math symbols."
                )
            else:
                output_instructions.append(
                    "Avoid bold lead-in bullet lists (`- **...:**`), Vietnamese Title Case or ALL CAPS emphasis, redundant English parenthetical translations after Vietnamese terms, emojis, and horizontal rules `---`. Write natural economic/academic prose without mathematical theorem/proof blocks."
                )
        parts.extend(output_instructions)

        return "\n".join(parts)

    async def draft_section(
        self,
        *,
        project: Project,
        profile: ProfessorProfile,
        outline: Outline,
        section: OutlineSection,
        local_chunks: Sequence[ChunkSearchResult],
        research_notes: Sequence[ResearchNote],
        asset_catalog: AssetCatalog,
        tabular_summaries: Sequence[dict[str, Any]] | None = None,
        source_metadata: Mapping[str, SourceMetadata] | None = None,
        previous_summary: str = "",
        iteration: int = 1,
        previous_draft_md: str | None = None,
        critic_report: CriticReport | None = None,
        deterministic_errors: Sequence[str] | None = None,
        deterministic_warnings: Sequence[str] | None = None,
        rubric_gaps: Sequence[str] | None = None,
        enable_humanize: bool = True,
        quant_results: Any | None = None,
        extracted_tables: Sequence[dict[str, Any]] | None = None,
        working_memory: Sequence[str] | None = None,
    ) -> DraftSection:
        """Generate (or revise) a single section draft using `MODEL_SMART` (`temperature=0.35`)."""
        prompt = self.build_prompt(
            project=project,
            profile=profile,
            outline=outline,
            section=section,
            local_chunks=local_chunks,
            research_notes=research_notes,
            asset_catalog=asset_catalog,
            tabular_summaries=tabular_summaries,
            source_metadata=source_metadata,
            previous_summary=previous_summary,
            iteration=iteration,
            previous_draft_md=previous_draft_md,
            critic_report=critic_report,
            deterministic_errors=deterministic_errors,
            deterministic_warnings=deterministic_warnings,
            rubric_gaps=rubric_gaps,
            quant_results=quant_results,
            extracted_tables=extracted_tables,
            working_memory=working_memory,
        )

        system_instruction = build_writer_system_instruction(
            profile,
            settings=self.settings,
            strict_local_only=bool(project.strict_local_only),
        )
        payload = await call_llm_structured(
            self.llm,
            contents=prompt,
            response_schema=WriterDraftPayload,
            tier="smart",
            task_role="prose_writer",
            system_instruction=system_instruction,
            temperature=self.temperature,
        )
        content_md = payload.content_md.strip()
        if enable_humanize:
            content_md = await self.humanize_prose(
                content_md,
                project=project,
                profile=profile,
                section=section,
            )
        if profile.enforce_academic_markdown_skill:
            content_md = sanitize_academic_markdown(
                content_md,
                domain_mode=profile.domain_mode,
                language=project.language,
            )
        else:
            content_md = "\n".join(
                normalize_vietnamese_heading_case(line)
                if line.lstrip().startswith("#")
                else line
                for line in content_md.splitlines()
            )
        if (project.language or "").strip().lower() == "vi":
            content_md = strip_english_parenthetical_glosses(
                content_md, language=project.language
            )

        bib_keys, local_refs = extract_citations_from_markdown(content_md)
        figures = extract_image_paths_from_markdown(content_md)

        clean_section_title = (
            strip_english_parenthetical_glosses(section.title, language=project.language)
            if (project.language or "").strip().lower() == "vi"
            else section.title
        )
        return DraftSection(
            section_id=section.id,
            title=normalize_vietnamese_heading_case(clean_section_title),
            content_md=content_md,
            word_count=count_prose_words(content_md),
            rolling_summary="",
            cite_keys_used=[*bib_keys, *local_refs],
            figures_used=figures,
            iteration=iteration,
            status="revising" if iteration > 1 else "drafting",
        )

    async def humanize_prose(
        self,
        content_md: str,
        *,
        project: Project,
        profile: ProfessorProfile,
        section: OutlineSection,
        preserve_word_count: bool = True,
    ) -> str:
        """Run post-draft prose refinement applying `templates/humanizer_skill.md` + `voice_sample` with `preserve_word_count`."""
        return await humanize_prose(
            content_md,
            llm=self.llm,
            project=project,
            profile=profile,
            section=section,
            preserve_word_count=preserve_word_count,
            settings=self.settings,
        )

    async def humanize_academic_prose(
        self,
        content_md: str,
        *,
        project: Project,
        profile: ProfessorProfile,
        section: OutlineSection,
        preserve_word_count: bool = True,
    ) -> str:
        """Backward-compatible wrapper around `humanize_prose`."""
        return await self.humanize_prose(
            content_md,
            project=project,
            profile=profile,
            section=section,
            preserve_word_count=preserve_word_count,
        )

    async def summarize_section(
        self,
        section: OutlineSection,
        content_md: str,
        *,
        language: str = "vi",
    ) -> str:
        """Generate a pure-Python rolling summary (~150 leading + ~150 trailing words) with 0 LLM calls."""
        del section, language
        return extract_rolling_summary(
            content_md,
            head_words=ROLLING_SUMMARY_HEAD_WORDS,
            tail_words=ROLLING_SUMMARY_TAIL_WORDS,
        )
