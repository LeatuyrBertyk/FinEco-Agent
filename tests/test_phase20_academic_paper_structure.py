"""Phase 20 tests: Complete Academic Research Paper Structure across Schema, Outliner,
Role-Specific Skill & Writer, Typst/LaTeX/DOCX Exporters, and DoD Verifier (`D0_academic_structure`).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, TypeVar

import pytest
from docx import Document

from app.agents.outliner import (
    ABSTRACT_FIXED_WORDS,
    OUTLINE_WORD_BUDGET_MULTIPLIER,
    ChapterDecompositionPayload,
    ChapterSkeletonItem,
    ChapterSkeletonPlan,
    OutlinerAgent,
    enforce_academic_outline_skeleton,
)
from app.agents.writer import (
    WriterAgent,
    build_section_role_instructions,
    load_academic_paper_structure_skill,
)
from app.config import PROJECT_ROOT, Settings, init_project_workspace
from app.database import Database
from app.pipeline.section_writer import SectionWriterAgent
from app.schemas.outline import Outline, OutlineSection, SectionRole
from app.schemas.pipeline import (
    DraftSection,
    ExecutionPlan,
    OutlineSection as PipelineOutlineSection,
    ResearchNote,
)
from app.schemas.profile import ProfessorProfile
from app.schemas.project import AssetCatalog, Project, ProjectCreate
from app.services.compiler import (
    assemble_markdown_essay,
    extract_abstract_block,
    render_typst_document,
)
from app.services.exporters import export_docx, export_latex
from app.services.skill_manager import SkillManager
from app.services.verifier import (
    ProgrammaticVerifier,
    check_d0_academic_structure,
)

T = TypeVar("T")


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        base_dir=PROJECT_ROOT,
        workspaces_dir=tmp_path / "workspaces",
        runs_dir=tmp_path / "runs",
        database_path=tmp_path / "test_phase20.db",
        gemini_api_key="",
    )


def _sample_vietnamese_abstract_body(word_count: int = 195) -> str:
    sentences = [
        "Trong bối cảnh bất ổn kinh tế vĩ mô toàn cầu và áp lực lạm phát kéo dài, cơ chế truyền dẫn chính sách tiền tệ tại các nền kinh tế mới nổi đặt ra nhiều thách thức đối với ổn định tài chính.",
        "Nghiên cứu này nhằm đánh giá định lượng mức độ tác động của lãi suất điều hành và tăng trưởng tín dụng đến lạm phát cũng như tăng trưởng sản lượng thực tại Việt Nam giai đoạn 2015-2024.",
        "Bài viết kết hợp phân tích chuỗi thời gian vĩ mô từ số liệu chính thức, ước lượng mô hình hồi quy tuyến tính và đối chiếu các kịch bản độ trễ truyền dẫn giữa khu vực ngân hàng và doanh nghiệp.",
        "Kết quả thực nghiệm chỉ ra rằng lãi suất điều hành phát huy hiệu quả rõ nét đối với lạm phát kỳ vọng sau độ trễ từ hai đến ba quý, trong khi tăng trưởng tín dụng nóng làm gia tăng rủi ro nợ xấu.",
        "Từ các phát hiện này, nghiên cứu đề xuất hàm ý phối hợp chặt chẽ giữa chính sách tiền tệ thận trọng và công cụ an toàn vĩ mô nhằm bảo đảm tăng trưởng bền vững cho hệ thống tài chính.",
    ]
    words: list[str] = []
    idx = 0
    while len(words) < word_count:
        words.extend(sentences[idx % len(sentences)].split())
        idx += 1
    return " ".join(words[:word_count])


def _sample_full_academic_essay_vi(*, abstract_text: str | None = None, include_abstract: bool = True, include_conclusion: bool = True, abstract_keywords: str = "**Từ khóa:** chính sách tiền tệ, lãi suất điều hành, truyền dẫn tín dụng, lạm phát, ổn định tài chính") -> str:
    abs_body = abstract_text if abstract_text is not None else _sample_vietnamese_abstract_body(195)
    parts: list[str] = [
        "# Tác động của chính sách tiền tệ đến ổn định kinh tế vĩ mô tại Việt Nam",
    ]
    if include_abstract:
        kw_block = f"\n\n{abstract_keywords}" if abstract_keywords else ""
        parts.append(f"## Tóm tắt\n\n{abs_body}{kw_block}")

    parts.append(
        "## 1. Giới thiệu\n\n"
        "### 1.1. Bối cảnh và tính cấp thiết của vấn đề\n\n"
        "Biến động lãi suất quốc tế tạo áp lực trực tiếp lên điều hành chính sách tiền tệ nội địa [@Mankiw2021].\n\n"
        "### 1.2. Mục tiêu và câu hỏi nghiên cứu\n\n"
        "Mục tiêu nghiên cứu là đo lường cơ chế truyền dẫn lãi suất và tăng trưởng tín dụng trong giai đoạn 2015-2024.\n\n"
        "### 1.3. Phạm vi, dữ liệu và phương pháp nghiên cứu\n\n"
        "Phạm vi nghiên cứu tập trung vào dữ liệu vĩ mô Việt Nam kết hợp phân tích định lượng chuỗi thời gian.\n\n"
        "### 1.4. Đóng góp và kết cấu của bài nghiên cứu\n\n"
        "Phần còn lại của bài nghiên cứu được tổ chức như sau: Mục 2 hệ thống hóa cơ sở lý thuyết, Mục 3 phân tích thực nghiệm và Mục 4 nêu kết luận."
    )
    parts.append(
        "## 2. Cơ sở lý thuyết và khái niệm cốt lõi\n\n"
        "Cơ chế truyền dẫn chính sách tiền tệ mô tả cách thay đổi lãi suất điều hành lan tỏa sang tổng cầu và giá cả thông qua kênh lãi suất và kênh tín dụng [@Mankiw2021]."
    )
    parts.append(
        "## 3. Phân tích thực nghiệm cơ chế truyền dẫn lãi suất và tín dụng\n\n"
        "Số liệu thực nghiệm giai đoạn 2015-2024 cho thấy mối quan hệ có ý nghĩa thống kê giữa lãi suất điều hành, tăng trưởng tín dụng và lạm phát [@Mankiw2021]."
    )
    if include_conclusion:
        parts.append(
            "## 4. Kết luận và hàm ý chính sách\n\n"
            "### 4.1. Tổng hợp các phát hiện nghiên cứu chính\n\n"
            "Các phát hiện nghiên cứu chính khẳng định mục tiêu đặt ra ở Mục 1 rằng lãi suất điều hành chi phối kỳ vọng lạm phát với độ trễ nhất định.\n\n"
            "### 4.2. Hàm ý chính sách và khuyến nghị quản trị\n\n"
            "Hàm ý chính sách và khuyến nghị quản trị nhấn mạnh việc phối hợp công cụ lãi suất với giám sát an toàn vốn ngân hàng.\n\n"
            "### 4.3. Hạn chế của nghiên cứu và hướng phát triển tiếp theo\n\n"
            "Hạn chế của nghiên cứu nằm ở chuỗi dữ liệu mẫu ngắn và hướng nghiên cứu tiếp theo nên mở rộng sang dữ liệu bảng theo từng ngân hàng."
        )
    parts.append(
        "## Tài liệu tham khảo\n\n"
        "- Mankiw, N. G. (2021). *Principles of Economics*."
    )
    return "\n\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# 1. Schema & Outliner (1-phase, 2-phase, and enforce_academic_outline_skeleton)
# ---------------------------------------------------------------------------


def test_outline_section_schema_roles_and_numbering_invariant() -> None:
    """`OutlineSection` exposes `section_role` and locks `is_numbered=False` strictly for `abstract`."""
    assert OutlineSection is PipelineOutlineSection

    abs_sec = OutlineSection(
        id="sec_01",
        title="Tóm tắt",
        section_role="abstract",
        is_numbered=True,  # Validator MUST force False for abstract
        target_words=200,
    )
    assert abs_sec.section_role == "abstract"
    assert abs_sec.is_numbered is False

    intro_sec = OutlineSection(
        id="sec_02",
        title="1. Giới thiệu",
        section_role="introduction",
        target_words=600,
    )
    assert intro_sec.section_role == "introduction"
    assert intro_sec.is_numbered is True


def test_enforce_academic_outline_skeleton_backfills_all_5_tiers_vi_and_en() -> None:
    """`enforce_academic_outline_skeleton` normalizes incomplete outlines into all 5 mandatory layers."""
    # Incomplete Vietnamese outline jumping straight into empirical analysis (missing abstract, intro, theory, conclusion)
    raw_vi = Outline(
        title="Phân tích rủi ro thanh khoản ngân hàng thương mại Việt Nam",
        sections=[
            OutlineSection(
                id="sec_01",
                title="Thực trạng thanh khoản hệ thống ngân hàng giai đoạn 2020-2024",
                target_words=1500,
                key_arguments=["Tỷ lệ LDR và dự trữ thanh khoản"],
            ),
            OutlineSection(
                id="sec_02",
                title="Kiểm định sức chịu đựng trước cú sốc lãi suất",
                target_words=1500,
                key_arguments=["Mô phỏng cú sốc lãi suất liên ngân hàng"],
            ),
        ],
    )
    enforced_vi = enforce_academic_outline_skeleton(raw_vi, language="vi", target_total_words=4000)
    roles_vi = [s.section_role for s in enforced_vi.sections]
    assert roles_vi == [
        "abstract",
        "introduction",
        "theoretical_concepts",
        "analysis",
        "analysis",
        "conclusion",
    ]
    assert enforced_vi.sections[0].is_numbered is False
    assert enforced_vi.sections[0].title == "Tóm tắt"
    assert enforced_vi.sections[0].target_words == ABSTRACT_FIXED_WORDS
    assert enforced_vi.sections[0].assigned_cite_keys == []
    assert all(s.is_numbered is True for s in enforced_vi.sections[1:])
    assert enforced_vi.sections[1].title.startswith("1. ")
    assert enforced_vi.sections[2].title.startswith("2. ")
    assert enforced_vi.sections[3].title.startswith("3. ")
    assert enforced_vi.sections[4].title.startswith("4. ")
    assert enforced_vi.sections[-1].title.startswith("5. ")
    assert "kết luận" in enforced_vi.sections[-1].title.lower()

    # English outline check
    raw_en = Outline(
        title="Monetary Policy Transmission in Emerging Markets",
        sections=[
            OutlineSection(
                id="sec_01",
                title="Empirical VAR Evidence from ASEAN Economies",
                target_words=2000,
            )
        ],
    )
    enforced_en = enforce_academic_outline_skeleton(raw_en, language="en", target_total_words=4000)
    assert [s.section_role for s in enforced_en.sections] == [
        "abstract",
        "introduction",
        "theoretical_concepts",
        "analysis",
        "conclusion",
    ]
    assert enforced_en.sections[0].title == "Abstract"
    assert enforced_en.sections[0].is_numbered is False
    assert enforced_en.sections[1].title == "1. Introduction"
    assert enforced_en.sections[2].title == "2. Theoretical Framework and Core Concepts"
    assert enforced_en.sections[-1].title == "4. Conclusion and Policy Implications"


@pytest.mark.asyncio
async def test_outliner_1phase_and_2phase_enforce_5_tier_structure_and_word_budgets(
    tmp_path: Path,
) -> None:
    """Both 1-phase and 2-phase (>10,000 words) Outliner modes enforce the 5-tier structure,
    fixed 200-word unnumbered abstract outside numbered budget, and 105% numbered budget lock.
    """
    db = Database(tmp_path / "outliner_p20.db")
    db.init_db()
    ws = init_project_workspace("p20-outliner", workspaces_dir=tmp_path)
    ws.references_bib.write_text(
        "@book{Mankiw2021,\n  author = {N. Gregory Mankiw},\n  title = {Principles of Economics},\n  year = {2021}\n}\n",
        encoding="utf-8",
    )
    profile = ProfessorProfile()

    # --- 1-phase test (4,000 words) ---
    proj_short = db.create_project(
        ProjectCreate(
            title="Chính sách tiền tệ và lạm phát tại Việt Nam",
            topic="Đánh giá cơ chế truyền dẫn lãi suất và tín dụng",
            target_word_count=4000,
            language="vi",
        )
    )

    class _Minimal1PhaseLLM:
        async def generate_structured(self, contents: Any, response_schema: type[T], **kwargs: Any) -> T:
            assert response_schema is Outline
            # Simulate LLM returning only 2 analysis sections (forgetting abstract, intro, theory, conclusion)
            return Outline(
                title="Chính sách tiền tệ và lạm phát tại Việt Nam",
                sections=[
                    OutlineSection(
                        id="sec_01",
                        title="Phân tích dữ liệu lạm phát và lãi suất giai đoạn 2015-2024",
                        target_words=1800,
                        assigned_cite_keys=["Mankiw2021"],
                    ),
                    OutlineSection(
                        id="sec_02",
                        title="Đánh giá kênh tín dụng ngân hàng và rủi ro nợ xấu",
                        target_words=1800,
                        assigned_cite_keys=["Mankiw2021"],
                    ),
                ],
            )  # type: ignore[return-value]

        async def generate_text(self, *args: Any, **kwargs: Any) -> str:
            return ""

    outliner_1p = OutlinerAgent(llm=_Minimal1PhaseLLM())  # type: ignore[arg-type]
    outline_1p, val_1p, _ = await outliner_1p.generate_outline(
        project=proj_short,
        profile=profile,
        execution_plan=ExecutionPlan(),
        workspace=ws,
        db=db,
    )
    assert val_1p.passed is True, val_1p.errors
    assert [s.section_role for s in outline_1p.sections] == [
        "abstract",
        "introduction",
        "theoretical_concepts",
        "analysis",
        "analysis",
        "conclusion",
    ]
    abs_1p = outline_1p.sections[0]
    assert abs_1p.is_numbered is False
    assert abs_1p.target_words == ABSTRACT_FIXED_WORDS
    numbered_1p = [s for s in outline_1p.sections if s.is_numbered]
    expected_num_1p = int(round(4000 * OUTLINE_WORD_BUDGET_MULTIPLIER))
    assert sum(s.target_words for s in numbered_1p) == expected_num_1p == 4200

    # Verify role percentage shares within specified bands
    intro_share = numbered_1p[0].target_words / expected_num_1p
    theory_share = numbered_1p[1].target_words / expected_num_1p
    analysis_share = sum(s.target_words for s in numbered_1p[2:-1]) / expected_num_1p
    concl_share = numbered_1p[-1].target_words / expected_num_1p
    assert 0.115 <= intro_share <= 0.155
    assert 0.145 <= theory_share <= 0.205
    assert 0.495 <= analysis_share <= 0.555
    assert 0.095 <= concl_share <= 0.125

    # --- 2-phase test (15,000 words) ---
    proj_long = db.create_project(
        ProjectCreate(
            title="Cấu trúc thị trường vốn và tăng trưởng kinh tế dài hạn",
            topic="Phân tích sâu về thị trường trái phiếu doanh nghiệp và ngân hàng",
            target_word_count=15000,
            language="vi",
        )
    )

    class _TwoPhaseAcademicLLM:
        async def generate_structured(self, contents: Any, response_schema: type[T], **kwargs: Any) -> T:
            if response_schema is ChapterSkeletonPlan:
                return ChapterSkeletonPlan(
                    title="Cấu trúc thị trường vốn và tăng trưởng kinh tế dài hạn",
                    chapters=[
                        ChapterSkeletonItem(id="sec_01", title="1. Giới thiệu", section_role="introduction", target_words=2200),
                        ChapterSkeletonItem(id="sec_02", title="2. Cơ sở lý thuyết và khái niệm cốt lõi", section_role="theoretical_concepts", target_words=3000),
                        ChapterSkeletonItem(id="sec_03", title="3. Thực trạng thị trường tín dụng ngân hàng", section_role="analysis", target_words=2800),
                        ChapterSkeletonItem(id="sec_04", title="4. Phát triển thị trường trái phiếu doanh nghiệp", section_role="analysis", target_words=2800),
                        ChapterSkeletonItem(id="sec_05", title="5. Tác động đến tăng trưởng kinh tế và rủi ro hệ thống", section_role="analysis", target_words=2800),
                        ChapterSkeletonItem(id="sec_06", title="6. So sánh kinh nghiệm khu vực châu Á", section_role="analysis", target_words=1200),
                        ChapterSkeletonItem(id="sec_07", title="7. Kết luận và hàm ý chính sách", section_role="conclusion", target_words=1800),
                    ],
                )  # type: ignore[return-value]
            if response_schema is ChapterDecompositionPayload:
                return ChapterDecompositionPayload(
                    key_arguments=["Lập luận phân tích định lượng cốt lõi"],
                    sub_points=["[450-500 từ] Phân tích cơ chế và bằng chứng thực nghiệm"],
                    assigned_cite_keys=["Mankiw2021"],
                )  # type: ignore[return-value]
            raise AssertionError(f"Unexpected schema {response_schema}")

        async def generate_text(self, *args: Any, **kwargs: Any) -> str:
            return ""

    outliner_2p = OutlinerAgent(llm=_TwoPhaseAcademicLLM())  # type: ignore[arg-type]
    outline_2p, val_2p, _ = await outliner_2p.generate_outline(
        project=proj_long,
        profile=profile,
        execution_plan=ExecutionPlan(),
        workspace=ws,
        db=db,
    )
    assert outliner_2p.last_generation_mode == "two_phase"
    assert val_2p.passed is True, val_2p.errors
    assert outline_2p.sections[0].section_role == "abstract"
    assert outline_2p.sections[0].is_numbered is False
    assert outline_2p.sections[0].target_words == ABSTRACT_FIXED_WORDS
    assert outline_2p.sections[1].section_role == "introduction"
    assert outline_2p.sections[2].section_role == "theoretical_concepts"
    assert outline_2p.sections[-1].section_role == "conclusion"
    numbered_2p = [s for s in outline_2p.sections if s.is_numbered]
    assert sum(s.target_words for s in numbered_2p) == int(round(15000 * OUTLINE_WORD_BUDGET_MULTIPLIER)) == 15750


# ---------------------------------------------------------------------------
# 2. Skill Discovery & Role-Specific Writer Prompt Discipline
# ---------------------------------------------------------------------------


def test_academic_paper_structure_skill_and_writer_role_prompts() -> None:
    """`skills/core/academic-paper-structure/SKILL.md` loads via SkillManager and injects role rules into WriterAgent."""
    skill_text = load_academic_paper_structure_skill()
    assert skill_text
    assert "180–250" in skill_text or "180-250" in skill_text
    assert "Từ khóa:" in skill_text
    assert "Keywords:" in skill_text

    sm = SkillManager()
    meta_names = [m.name for m in sm.list_skills_metadata()]
    assert "academic-paper-structure" in meta_names
    loaded = sm.load_skill("academic-paper-structure")
    assert loaded.line_count < 150

    project = Project(
        id="p20",
        slug="p20",
        title="Nghiên cứu chính sách tiền tệ",
        topic="Lãi suất và lạm phát",
        language="vi",
        target_word_count=3000,
    )
    profile = ProfessorProfile()
    outline = enforce_academic_outline_skeleton(
        Outline(title=project.title, sections=[]),
        language="vi",
        target_total_words=3000,
    )

    writer = WriterAgent(llm=None)  # type: ignore[arg-type]
    catalog = AssetCatalog(project_id=project.id, assets=[])

    # Abstract prompt forbids [@...] and requires Từ khóa:
    abs_prompt = writer.build_prompt(
        project=project,
        profile=profile,
        outline=outline,
        section=outline.sections[0],
        local_chunks=[],
        research_notes=[],
        asset_catalog=catalog,
    )
    assert "section_role" in abs_prompt.lower() or "Section Role: `abstract`" in abs_prompt
    assert "Từ khóa:" in abs_prompt
    assert "[@...]" in abs_prompt

    # Introduction prompt forbids sprawling into empirical analysis & requires roadmap
    intro_prompt = writer.build_prompt(
        project=project,
        profile=profile,
        outline=outline,
        section=outline.sections[1],
        local_chunks=[],
        research_notes=[],
        asset_catalog=catalog,
    )
    assert "Section Role: `introduction`" in intro_prompt
    assert "Phần còn lại của bài nghiên cứu" in intro_prompt

    # Conclusion prompt injects working_memory and requires limitations & implications
    concl_prompt = writer.build_prompt(
        project=project,
        profile=profile,
        outline=outline,
        section=outline.sections[-1],
        local_chunks=[],
        research_notes=[],
        asset_catalog=catalog,
        working_memory=["[SESSION:cpi_2024] Lạm phát CPI bình quân đạt 3.63% năm 2024."],
    )
    assert "Section Role: `conclusion`" in concl_prompt
    assert "working_memory" in concl_prompt
    assert "3.63%" in concl_prompt
    assert "hạn chế" in concl_prompt.lower()

    # Check all 5 roles produce distinct guidance
    for role in ("abstract", "introduction", "theoretical_concepts", "analysis", "conclusion"):
        instr = build_section_role_instructions(role, language="en")  # type: ignore[arg-type]
        assert role in instr


# ---------------------------------------------------------------------------
# 3. Compiler (Markdown + Typst) & Exporters (LaTeX + DOCX)
# ---------------------------------------------------------------------------


def test_compiler_and_exporters_place_abstract_between_title_and_sec1_and_refs_after_conclusion(
    tmp_path: Path,
) -> None:
    """Markdown, Typst, LaTeX, and DOCX render Abstract + Keywords between Title and `1. ...`,
    with References strictly after the Conclusion chapter.
    """
    settings = _make_settings(tmp_path)
    ws = init_project_workspace("p20-exports", workspaces_dir=settings.resolved_workspaces_dir)
    ws.references_bib.write_text(
        "@book{Mankiw2021,\n  author = {N. Gregory Mankiw},\n  title = {Principles of Economics},\n  year = {2021},\n  publisher = {Cengage Learning}\n}\n",
        encoding="utf-8",
    )

    project = Project(
        id="p20-exp",
        slug="p20-exports",
        title="Tác động của chính sách tiền tệ đến ổn định kinh tế vĩ mô tại Việt Nam",
        topic="Chính sách tiền tệ và lạm phát",
        language="vi",
        target_word_count=3000,
    )
    profile = ProfessorProfile()

    outline = enforce_academic_outline_skeleton(
        Outline(
            title=project.title,
            sections=[
                OutlineSection(
                    id="sec_a",
                    title="Phân tích thực nghiệm cơ chế truyền dẫn lãi suất và tín dụng",
                    section_role="analysis",
                    target_words=1500,
                    assigned_cite_keys=["Mankiw2021"],
                )
            ],
        ),
        language="vi",
        target_total_words=3000,
    )

    abs_body = _sample_vietnamese_abstract_body(195)
    drafts = [
        DraftSection(
            section_id=outline.sections[0].id,
            title=outline.sections[0].title,
            content_md=(
                f"## Tóm tắt\n\n{abs_body}\n\n"
                "**Từ khóa:** chính sách tiền tệ, lãi suất điều hành, tín dụng, lạm phát, ổn định tài chính"
            ),
        ),
        DraftSection(
            section_id=outline.sections[1].id,
            title=outline.sections[1].title,
            content_md=(
                "## 1. Giới thiệu\n\n"
                "### Bối cảnh và mục tiêu nghiên cứu\n\n"
                "Mục tiêu và phạm vi nghiên cứu tập trung vào cơ chế truyền dẫn tiền tệ tại Việt Nam [@Mankiw2021]."
            ),
        ),
        DraftSection(
            section_id=outline.sections[2].id,
            title=outline.sections[2].title,
            content_md=(
                "## 2. Cơ sở lý thuyết và khái niệm cốt lõi\n\n"
                "Khung lý thuyết kinh tế vĩ mô mô tả tác động của lãi suất điều hành lên tổng cầu [@Mankiw2021]."
            ),
        ),
        DraftSection(
            section_id=outline.sections[3].id,
            title=outline.sections[3].title,
            content_md=(
                "## 3. Phân tích thực nghiệm cơ chế truyền dẫn lãi suất và tín dụng\n\n"
                "Phân tích dữ liệu chuỗi thời gian giai đoạn 2015-2024 cho thấy độ trễ truyền dẫn rõ nét [@Mankiw2021]."
            ),
        ),
        DraftSection(
            section_id=outline.sections[4].id,
            title=outline.sections[4].title,
            content_md=(
                "## 4. Kết luận và hàm ý chính sách\n\n"
                "Các phát hiện nghiên cứu chính củng cố hàm ý chính sách và khuyến nghị quản trị, đồng thời chỉ ra hạn chế về độ dài chuỗi mẫu."
            ),
        ),
    ]
    notes = [
        ResearchNote(
            cite_key="Mankiw2021",
            title="Principles of Economics",
            authors=["N. Gregory Mankiw"],
            year=2021,
        )
    ]

    # 1. Markdown assembly: Abstract stays unnumbered, Introduction is `1.`, References after Conclusion
    md_path = assemble_markdown_essay(
        project=project,
        outline=outline,
        drafts=drafts,
        research_notes=notes,
        workspace=ws,
        profile=profile,
    )
    md_text = md_path.read_text(encoding="utf-8")
    idx_title = md_text.index("# Tác động của chính sách tiền tệ")
    idx_abs = md_text.index("## Tóm tắt")
    idx_sec1 = md_text.index("## 1. Giới thiệu")
    idx_concl = md_text.index("## 4. Kết luận và hàm ý chính sách")
    idx_refs = md_text.index("## Tài liệu tham khảo")
    assert idx_title < idx_abs < idx_sec1 < idx_concl < idx_refs
    assert "## 1. Tóm tắt" not in md_text

    # Verify extract_abstract_block parses body & keywords cleanly
    ext_title, ext_body, ext_kw, ext_rem = extract_abstract_block(md_text)
    assert ext_title == "Tóm tắt"
    assert "chính sách tiền tệ" in ext_body
    assert "lãi suất điều hành" in ext_kw
    assert "## Tóm tắt" not in ext_rem
    assert "## 1. Giới thiệu" in ext_rem

    # 2. Typst template rendering: Abstract + Keywords + thin divider between Title and `1. Giới thiệu`, bibliography at end
    typ_path = render_typst_document(
        project=project,
        outline=outline,
        profile=profile,
        workspace=ws,
        settings=settings,
    )
    typ_text = typ_path.read_text(encoding="utf-8")
    t_title = typ_text.index("Tác động của chính sách tiền tệ")
    t_abs = typ_text.index("[Tóm tắt]")
    t_kw = typ_text.index("*Từ khóa:*")
    t_divider = typ_text.index('#line(length: 100%, stroke: 0.5pt + rgb("#cbd5e1"))')
    t_sec1 = typ_text.index("1. Giới thiệu")
    t_concl = typ_text.index("4. Kết luận và hàm ý chính sách")
    t_bib = typ_text.index("#bibliography(")
    assert t_title < t_abs < t_kw < t_divider < t_sec1 < t_concl < t_bib
    assert "size: 10.5pt" in typ_text

    # 3. LaTeX export (both fallback and default): Abstract + Keywords + rule between Title and 1. Giới thiệu, printbibliography after Conclusion
    tex_res = export_latex(
        project=project,
        workspace=ws,
        profile=profile,
        settings=settings,
        force_fallback=True,
    )
    tex_text = Path(tex_res.tex_path).read_text(encoding="utf-8")
    l_title = tex_text.index(r"\LARGE\bfseries")
    l_abs = tex_text.index(r"\begin{quote}")
    l_kw = tex_text.index("Từ khóa:")
    l_rule = tex_text.index(r"\rule{\textwidth}{0.4pt}")
    l_sec1 = tex_text.index("1. Giới thiệu")
    l_concl = tex_text.index("4. Kết luận và hàm ý chính sách")
    l_bib = tex_text.index(r"\printbibliography")
    assert l_title < l_abs < l_kw < l_rule < l_sec1 < l_concl < l_bib
    assert r"\fontsize{10.5pt}" in tex_text

    # 4. DOCX export (`python-docx` fallback): Abstract & Keywords indented between Title and Heading 1 (`1. ...`), References after Conclusion
    docx_res = export_docx(
        project=project,
        workspace=ws,
        profile=profile,
        settings=settings,
        force_fallback=True,
    )
    doc = Document(docx_res.docx_path)
    para_texts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    d_title = next(i for i, t in enumerate(para_texts) if t.startswith("Tác động của chính sách tiền tệ"))
    d_abs_hdr = next(i for i, t in enumerate(para_texts) if t == "Tóm tắt")
    d_kw = next(i for i, t in enumerate(para_texts) if t.startswith("Từ khóa:"))
    d_sec1 = next(i for i, t in enumerate(para_texts) if t.startswith("1. Giới thiệu"))
    d_concl = next(i for i, t in enumerate(para_texts) if t.startswith("4. Kết luận"))
    d_refs = next(i for i, t in enumerate(para_texts) if t == "Tài liệu tham khảo")
    assert d_title < d_abs_hdr < d_kw < d_sec1 < d_concl < d_refs

    # Verify Abstract paragraphs carry academic left & right indentation and are NOT Heading 1
    non_empty_paras = [p for p in doc.paragraphs if p.text.strip()]
    abs_body_para = non_empty_paras[d_abs_hdr + 1]
    assert abs_body_para.paragraph_format.left_indent is not None
    assert abs_body_para.paragraph_format.right_indent is not None
    assert (non_empty_paras[d_abs_hdr].style.name if non_empty_paras[d_abs_hdr].style else "") != "Heading 1"
    assert (non_empty_paras[d_sec1].style.name if non_empty_paras[d_sec1].style else "") == "Heading 1"

    # 5. Also verify Pandoc paths (when pandoc is installed) preserve identical Abstract placement
    tex_pandoc = export_latex(
        project=project,
        workspace=ws,
        profile=profile,
        settings=settings,
        force_fallback=False,
    )
    tex_p_text = Path(tex_pandoc.tex_path).read_text(encoding="utf-8")
    assert tex_p_text.index(r"\begin{quote}") < tex_p_text.index("1. Giới thiệu") < tex_p_text.index(r"\printbibliography")

    docx_pandoc = export_docx(
        project=project,
        workspace=ws,
        profile=profile,
        settings=settings,
        force_fallback=False,
    )
    p_doc = Document(docx_pandoc.docx_path)
    p_texts = [p.text.strip() for p in p_doc.paragraphs if p.text.strip()]
    pd_abs = next(i for i, t in enumerate(p_texts) if t == "Tóm tắt")
    pd_kw = next(i for i, t in enumerate(p_texts) if t.startswith("Từ khóa:"))
    pd_sec1 = next(i for i, t in enumerate(p_texts) if t.startswith("1. Giới thiệu"))
    pd_concl = next(i for i, t in enumerate(p_texts) if t.startswith("4. Kết luận"))
    pd_refs = next(i for i, t in enumerate(p_texts) if t == "Tài liệu tham khảo")
    assert pd_abs < pd_kw < pd_sec1 < pd_concl < pd_refs


# ---------------------------------------------------------------------------
# 4. Verifier (`D0_academic_structure` & `verify_full_essay`)
# ---------------------------------------------------------------------------


def test_verifier_d0_academic_structure_passes_valid_and_catches_all_violations() -> None:
    """`D0_academic_structure` passes on complete 5-tier papers and flags missing Abstract,
    missing Conclusion, citations inside Abstract, wrong abstract length, or missing Keywords.
    """
    bib_text = (
        "@book{Mankiw2021,\n  author = {N. Gregory Mankiw},\n  title = {Principles of Economics},\n  year = {2021}\n}\n"
    )
    verifier = ProgrammaticVerifier()

    # Case 1: Complete valid academic paper -> PASS
    good_md = _sample_full_academic_essay_vi()
    d0_ok = check_d0_academic_structure(good_md)
    assert d0_ok.id == "D0_academic_structure"
    assert d0_ok.passed is True, d0_ok.details
    assert 140 <= d0_ok.metrics["abstract_words"] <= 300
    assert d0_ok.metrics["abstract_has_keywords"] is True
    assert d0_ok.metrics["abstract_citation_count"] == 0

    full_report = verifier.verify_full_essay(full_markdown=good_md, bibtex_text=bib_text)
    assert full_report.passed is True, full_report.errors

    # Case 2: Missing Abstract -> FAIL
    no_abs_md = _sample_full_academic_essay_vi(include_abstract=False)
    d0_no_abs = check_d0_academic_structure(no_abs_md)
    assert d0_no_abs.passed is False
    assert "abstract" in d0_no_abs.details.lower() or "tóm tắt" in d0_no_abs.details.lower()

    # Case 3: Missing Conclusion -> FAIL
    no_concl_md = _sample_full_academic_essay_vi(include_conclusion=False)
    d0_no_concl = check_d0_academic_structure(no_concl_md)
    assert d0_no_concl.passed is False
    assert "conclusion" in d0_no_concl.details.lower() or "kết luận" in d0_no_concl.details.lower()

    # Case 4: Abstract allows 1-2 citations (PASS), but >= 3 citations -> FAIL
    cited_abs_ok = (
        _sample_vietnamese_abstract_body(188)
        + " Theo khung phân tích chuẩn hóa [@Mankiw2021] và đối chiếu thực nghiệm [@Mankiw2021]."
    )
    cited_abs_ok_md = _sample_full_academic_essay_vi(abstract_text=cited_abs_ok)
    d0_cited_abs_ok = check_d0_academic_structure(cited_abs_ok_md)
    assert d0_cited_abs_ok.passed is True, d0_cited_abs_ok.details
    assert d0_cited_abs_ok.metrics["abstract_citation_count"] == 2

    cited_abs_too_many = (
        _sample_vietnamese_abstract_body(185)
        + " Theo [@Mankiw2021], [@Mankiw2021] và [@Mankiw2021]."
    )
    cited_abs_fail_md = _sample_full_academic_essay_vi(abstract_text=cited_abs_too_many)
    d0_cited_abs_fail = check_d0_academic_structure(cited_abs_fail_md)
    assert d0_cited_abs_fail.passed is False
    assert d0_cited_abs_fail.metrics["abstract_citation_count"] == 3
    assert "Too many citations (3) in abstract section." in d0_cited_abs_fail.details

    # Case 5: Abstract missing Keywords line -> FAIL
    no_kw_md = _sample_full_academic_essay_vi(abstract_keywords="")
    d0_no_kw = check_d0_academic_structure(no_kw_md)
    assert d0_no_kw.passed is False
    assert "từ khóa" in d0_no_kw.details.lower() or "keywords" in d0_no_kw.details.lower()

    # Case 6: Abstract too short (< 140 words) -> FAIL
    short_abs_md = _sample_full_academic_essay_vi(
        abstract_text="Bài viết tóm tắt ngắn gọn về chính sách tiền tệ và lạm phát tại Việt Nam."
    )
    d0_short_abs = check_d0_academic_structure(short_abs_md)
    assert d0_short_abs.passed is False
    assert "outside required [140, 300]" in d0_short_abs.details
