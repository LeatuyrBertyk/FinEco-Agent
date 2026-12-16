"""Phase 10 tests: blader/humanizer 26-pattern skill, voice_sample, 105% Outliner word budget,
Word Count Floor validator, preserve_word_count guard, and Rubric-gap revision loop (max_revisions=2, score>=85).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.agents.critic import (
    DEFAULT_MIN_RUBRIC_SCORE,
    CriticAgent,
    CriticAuditPayload,
    needs_revision,
)
from app.agents.outliner import OUTLINE_WORD_BUDGET_MULTIPLIER, OutlinerAgent
from app.agents.writer import (
    WriterAgent,
    WriterDraftPayload,
    humanize_prose,
)
from app.config import Settings, init_project_workspace, load_humanizer_skill
from app.database import Database
from app.pipeline.orchestrator import (
    MAX_REVISIONS_PER_SECTION,
    PipelineOrchestrator,
)
from app.schemas.pipeline import (
    CriticIssue,
    CriticReport,
    ExecutionPlan,
    Outline,
    OutlineSection,
)
from app.schemas.profile import ProfessorProfile, RubricCriterion
from app.schemas.project import Project, ProjectCreate, StageStatus
from app.services.validators import (
    count_prose_words,
    validate_markdown_draft,
)


def _generate_vietnamese_prose_words(word_count: int) -> str:
    """Generate clean, non-cliché Vietnamese academic prose containing an exact number of prose words."""
    base_sentences = [
        "Lãi suất điều hành tác động trực tiếp đến chi phí vốn vay của doanh nghiệp sản xuất trong ngắn hạn.",
        "Khi ngân hàng trung ương thu hẹp cung tiền, tổng cầu nội địa chậm lại và áp lực giá tiêu dùng giảm dần.",
        "Số liệu điều tra doanh nghiệp cho thấy biên lợi nhuận ròng phụ thuộc mạnh vào cơ cấu chi phí đầu vào.",
        "Tỷ giá hối đoái biến động làm thay đổi sức cạnh tranh xuất khẩu của nhóm hàng chế biến chế tạo.",
        "Chính sách tài khóa mở rộng cần phối hợp chặt chẽ với mục tiêu ổn định lạm phát kỳ vọng của thị trường.",
    ]
    tokens: list[str] = []
    idx = 0
    while len(tokens) < word_count:
        sentence_words = base_sentences[idx % len(base_sentences)].split()
        tokens.extend(sentence_words)
        idx += 1
    trimmed = tokens[:word_count]
    # Group into natural 12-word sentences inside paragraphs
    paragraphs: list[str] = []
    para_words: list[str] = []
    for pos, tok in enumerate(trimmed, start=1):
        clean_tok = tok.strip(".,;:")
        if not para_words:
            clean_tok = clean_tok[0].upper() + clean_tok[1:] if clean_tok else clean_tok
        para_words.append(clean_tok)
        if pos % 15 == 0 or pos == len(trimmed):
            para_words[-1] = para_words[-1] + "."
        if pos % 60 == 0 or pos == len(trimmed):
            paragraphs.append(" ".join(para_words))
            para_words = []
    return "\n\n".join(paragraphs)


# ---------------------------------------------------------------------------
# 1. Word Count Floor in validators.py
# ---------------------------------------------------------------------------


def test_word_count_floor_blocks_under_90_percent_and_passes_at_or_above_90_percent(
    tmp_path: Path,
) -> None:
    """`validate_markdown_draft` fails when 650/1000 words and passes when >= 900/1000 words,
    excluding Markdown/LaTeX/URL syntax from the word count.
    """
    workspace = init_project_workspace("word-floor-test", workspaces_dir=tmp_path)
    profile = ProfessorProfile(enforce_academic_markdown_skill=True)

    # 650 actual prose words + heavy Markdown/LaTeX/URL syntax that MUST NOT inflate the word count
    short_prose = _generate_vietnamese_prose_words(645)
    short_draft = (
        "## 1. Đường Phillips tại Việt Nam\n\n"
        f"{short_prose}\n\n"
        "$$\\pi_t = \\pi_t^e - \\beta(u_t - u_n) + \\epsilon_t$$\n\n"
        "Nguồn tham khảo dữ liệu trực tuyến: https://data.worldbank.org/indicator/FP.CPI.TOTL.ZG\n"
    )
    short_actual = count_prose_words(short_draft)
    assert 640 <= short_actual <= 670

    short_res = validate_markdown_draft(
        short_draft,
        workspace=workspace,
        profile=profile,
        valid_bib_keys=set(),
        valid_local_refs=set(),
        target_words=1000,
    )
    assert short_res.passed is False
    assert short_res.actual_word_count == short_actual
    assert len(short_res.word_count_errors) == 1
    assert "Section thiếu từ:" in short_res.word_count_errors[0]
    assert "/1000 từ" in short_res.word_count_errors[0]
    assert "cấm nhồi câu sáo rỗng" in short_res.word_count_errors[0]

    # >= 900 actual prose words -> PASS
    long_prose = _generate_vietnamese_prose_words(905)
    long_draft = f"## 1. Đường Phillips tại Việt Nam\n\n{long_prose}\n"
    long_actual = count_prose_words(long_draft)
    assert long_actual >= 900

    long_res = validate_markdown_draft(
        long_draft,
        workspace=workspace,
        profile=profile,
        valid_bib_keys=set(),
        valid_local_refs=set(),
        target_words=1000,
    )
    assert long_res.passed is True, long_res.errors
    assert long_res.word_count_errors == []
    assert long_res.actual_word_count >= 900


# ---------------------------------------------------------------------------
# 2. blader/humanizer 26-Pattern Skill, voice_sample, Heading Preservation & preserve_word_count
# ---------------------------------------------------------------------------


def test_humanizer_skill_template_exists_with_all_26_patterns_and_groups() -> None:
    """`templates/humanizer_skill.md` loads cleanly and systematizes all 26 patterns across Groups A-E."""
    skill_text = load_humanizer_skill()
    assert skill_text
    for marker in (
        "Group A",
        "Group B",
        "Group C",
        "Group D",
        "Group E",
        "Không chỉ dừng lại ở",
        "Điều này cho thấy tầm quan trọng",
        "Đây chính là yếu tố then chốt",
        "Hãy cùng đi sâu vào",
        "Nhiều người lầm tưởng rằng",
        "bức tranh toàn cảnh",
        "đóng vai trò then chốt",
        "bước ngoặt mang tính lịch sử",
        "minh chứng sống động",
        "Đường Phillips",
        "(PPF)",
        "preserve_word_count",
        "voice_sample",
        "26.",
    ):
        assert marker in skill_text, (
            f"Missing expected marker in humanizer_skill.md: {marker}"
        )


@pytest.mark.asyncio
async def test_humanize_prose_strips_ai_patterns_preserves_proper_nouns_and_enforces_word_floor() -> (
    None
):
    """`humanize_prose` removes AI patterns from `templates/humanizer_skill.md`, preserves proper nouns/acronyms
    (`Đường Phillips`, `(PPF)`), injects `voice_sample`, and rejects rewrites shrinking below 92% `target_words`.
    """
    captured_prompts: list[str] = []

    class _MockHumanizerLLM:
        def __init__(self, reply: str) -> None:
            self.reply = reply

        async def generate_text(self, contents: Any, **kwargs: Any) -> str:
            captured_prompts.append(str(contents))
            return self.reply

        async def generate_structured(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Unexpected structured call")

    voice_sample = (
        "Tăng trưởng tín dụng nhanh thường đi kèm rủi ro nợ xấu trễ hai quý. "
        "Khi lãi suất thực dương duy trì ổn định, dòng vốn quay lại khu vực sản xuất thay vì đầu cơ tài sản."
    )
    profile = ProfessorProfile(voice_sample=voice_sample)
    project = Project(
        id="proj_p10",
        slug="proj-p10",
        title="Phân tích đường Phillips và đường giới hạn sản xuất (PPF)",
        topic="Lạm phát, thất nghiệp và đánh đổi nguồn lực",
        language="vi",
        target_word_count=5000,
    )
    section = OutlineSection(
        id="sec_01",
        title="Đường Phillips và đường giới hạn sản xuất (PPF)",
        target_words=100,
    )

    body_padding = _generate_vietnamese_prose_words(75)
    original_md = (
        "## 1. đường phillips và Đường Giới Hạn Sản Xuất (ppf)\n\n"
        "Hãy cùng đi sâu vào cơ chế đánh đổi lạm phát trong ngắn hạn [@Mankiw2021, tr. 18]. "
        "Không chỉ dừng lại ở ổn định giá cả, mà còn định hình kỳ vọng lạm phát ở mức 4.2% trong năm 2024 — "
        "đây chính là yếu tố then chốt. "
        "Điều này cho thấy tầm quan trọng của việc duy trì kỷ luật tiền tệ. "
        f"{body_padding}\n"
    )

    # Case A: Clean humanized output removing AI tells (even if model left a lowercase heading or one residual tell)
    rewritten_md = (
        "## 1. đường phillips và Đường Giới Hạn Sản Xuất (ppf)\n\n"
        "Cơ chế đánh đổi giữa lạm phát và thất nghiệp thể hiện trực tiếp qua dữ liệu năm 2024 khi CPI chạm 4.2% [@Mankiw2021, tr. 18]. "
        "Không chỉ dừng lại ở ổn định giá cả, mà còn định hình kỳ vọng của hộ gia đình lẫn doanh nghiệp sản xuất. "
        "Điều này cho thấy tầm quan trọng của kỷ luật tiền tệ trong việc neo kỳ vọng giá cả trung hạn. "
        f"{body_padding}\n"
    )

    result = await humanize_prose(
        original_md,
        llm=_MockHumanizerLLM(rewritten_md),  # type: ignore[arg-type]
        project=project,
        profile=profile,
        section=section,
        preserve_word_count=True,
    )

    # Prompt must inject humanizer_skill.md, voice_sample, and preserve_word_count floor
    assert captured_prompts
    assert "templates/humanizer_skill.md" in captured_prompts[0]
    assert (
        "Tăng trưởng tín dụng nhanh thường đi kèm rủi ro nợ xấu" in captured_prompts[0]
    )
    assert "preserve_word_count=True" in captured_prompts[0]
    assert "92%" in captured_prompts[0]

    # AI patterns removed
    assert "Không chỉ dừng lại ở" not in result
    assert "Điều này cho thấy tầm quan trọng" not in result
    assert "Hãy cùng đi sâu vào" not in result
    assert "đây chính là yếu tố then chốt" not in result.lower()
    assert "—" not in result

    # Heading normalized to Sentence case while preserving proper noun & acronym verbatim
    first_line = result.splitlines()[0]
    assert "Đường Phillips" in first_line
    assert "(PPF)" in first_line
    assert "Đường Giới Hạn Sản Xuất" not in first_line
    assert first_line == "## 1. Đường Phillips và đường giới hạn sản xuất (PPF)"

    # Citation and figures preserved
    assert "[@Mankiw2021, tr. 18]" in result
    assert "4.2%" in result
    assert "2024" in result

    # Case B: Shrinkage violation (< 92% of target_words / original draft) -> MUST reject & keep original
    too_short_md = (
        "## 1. Đường Phillips và đường giới hạn sản xuất (PPF)\n\n"
        "Lạm phát năm 2024 ở mức 4.2% [@Mankiw2021, tr. 18].\n"
    )
    rejected = await humanize_prose(
        original_md,
        llm=_MockHumanizerLLM(too_short_md),  # type: ignore[arg-type]
        project=project,
        profile=profile,
        section=section,
        preserve_word_count=True,
    )
    assert rejected == original_md


# ---------------------------------------------------------------------------
# 3. Outliner 105% Word Budget, sub_points & rubric_criteria Mapping
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_outliner_allocates_at_least_100_percent_budget_and_maps_rubric_criteria(
    tmp_path: Path,
) -> None:
    """`OutlinerAgent` allocates section word budgets to 105% (`>= 100%` `target_total_words`),
    guarantees 3-4 `sub_points` with word budgets, and maps all `rubric_criteria` across sections.
    """
    db = Database(tmp_path / "test_outliner.db")
    db.init_db()
    workspace = init_project_workspace("outliner-budget-5000", workspaces_dir=tmp_path)
    workspace.references_bib.write_text(
        "@book{Mankiw2021,\n  author = {N. Gregory Mankiw},\n  title = {Principles of Economics},\n  year = {2021}\n}\n",
        encoding="utf-8",
    )

    project = db.create_project(
        ProjectCreate(
            title="Phân tích đường Phillips và chính sách tiền tệ Việt Nam",
            topic="Đánh đổi lạm phát - thất nghiệp và đường giới hạn sản xuất (PPF)",
            target_word_count=5000,
            language="vi",
        )
    )
    profile = ProfessorProfile(
        rubric_criteria=[
            RubricCriterion(
                criterion="Cơ sở lý thuyết & Định nghĩa chuẩn",
                weight_percent=30,
                must_have_evidence="Trích dẫn chuẩn giáo trình và bài giảng",
            ),
            RubricCriterion(
                criterion="Phân tích số liệu định lượng & Cơ chế truyền dẫn",
                weight_percent=35,
                must_have_evidence="Số liệu CPI, GDP, lãi suất có nguồn xác minh",
            ),
            RubricCriterion(
                criterion="Phản biện giới hạn & Hàm ý chính sách",
                weight_percent=20,
                must_have_evidence="Phân tích rủi ro đánh đổi và điều kiện áp dụng",
            ),
            RubricCriterion(
                criterion="Chuẩn trích dẫn & Văn phong học thuật",
                weight_percent=15,
                must_have_evidence="100% trích dẫn hợp lệ, không từ sáo rỗng AI",
            ),
        ]
    )

    captured_outliner_prompts: list[str] = []

    class _UnderAllocatingOutlinerLLM:
        """Simulates an LLM that under-allocates only 3000 words for a 5000-word essay and omits some rubric criteria."""

        async def generate_structured(
            self,
            contents: Any,
            response_schema: type[Any],
            **kwargs: Any,
        ) -> Any:
            captured_outliner_prompts.append(str(contents))
            assert response_schema is Outline
            return Outline(
                title="Phân Tích Đường Phillips Và Đường Giới Hạn Sản Xuất (PPF)",
                sections=[
                    OutlineSection(
                        id="sec_01",
                        title="Cơ sở lý thuyết về Đường Phillips và (PPF)",
                        target_words=800,
                        key_arguments=["Định nghĩa đường Phillips ngắn hạn và dài hạn"],
                        assigned_cite_keys=["Mankiw2021"],
                        rubric_criteria=["Cơ sở lý thuyết & Định nghĩa chuẩn"],
                    ),
                    OutlineSection(
                        id="sec_02",
                        title="Phân tích thực nghiệm lạm phát và thất nghiệp tại Việt Nam",
                        target_words=1200,
                        key_arguments=["Chuỗi dữ liệu CPI và thất nghiệp 2018-2024"],
                        assigned_cite_keys=["Mankiw2021"],
                        rubric_criteria=[],  # Deliberately omitted to test deterministic mapping
                    ),
                    OutlineSection(
                        id="sec_03",
                        title="Phản biện giới hạn mô hình và hàm ý điều hành chính sách",
                        target_words=1000,
                        key_arguments=[
                            "Đánh đổi giữa kiểm soát lạm phát và hỗ trợ tăng trưởng"
                        ],
                        assigned_cite_keys=["Mankiw2021"],
                        rubric_criteria=[],  # Deliberately omitted to test deterministic mapping
                    ),
                ],
            )

        async def generate_text(self, *args: Any, **kwargs: Any) -> str:
            return ""

    outliner = OutlinerAgent(llm=_UnderAllocatingOutlinerLLM())  # type: ignore[arg-type]
    outline, validation, _warnings = await outliner.generate_outline(
        project=project,
        profile=profile,
        execution_plan=ExecutionPlan(),
        workspace=workspace,
        db=db,
    )

    assert validation.passed is True, validation.errors
    # Prompt explicitly requested 105% buffered budget (5250 words)
    assert captured_outliner_prompts
    assert "5250" in captured_outliner_prompts[0]
    assert "sub_points" in captured_outliner_prompts[0]
    assert "rubric_criteria" in captured_outliner_prompts[0]

    # Unnumbered Abstract is fixed at 200 words outside the numbered 105% word budget
    assert outline.sections[0].section_role == "abstract"
    assert outline.sections[0].is_numbered is False
    assert outline.sections[0].target_words == 200

    # Total allocated words across numbered chapters MUST equal 105% = 5250
    numbered_sections = [sec for sec in outline.sections if sec.is_numbered]
    total_allocated = sum(sec.target_words for sec in numbered_sections)
    expected_buffered = int(round(5000 * OUTLINE_WORD_BUDGET_MULTIPLIER))
    assert total_allocated >= project.target_word_count
    assert total_allocated == expected_buffered == 5250

    # Every section has 3-4 sub_points with explicit word budgets and non-empty rubric_criteria
    all_mapped_criteria: set[str] = set()
    for sec in outline.sections:
        assert 3 <= len(sec.sub_points) <= 4
        assert all("từ" in sp.lower() for sp in sec.sub_points)
        assert len(sec.rubric_criteria) >= 1
        assert sec.rubric_mapping == sec.rubric_criteria
        all_mapped_criteria.update(sec.rubric_criteria)

    # Every criterion in ProfessorProfile.rubric_criteria is mapped across the outline
    expected_criteria = {c.criterion for c in profile.rubric_criteria}
    assert expected_criteria.issubset(all_mapped_criteria)


# ---------------------------------------------------------------------------
# 4. Critic rubric_gaps & Orchestrator max_revisions=2 (threshold 85) + Word Floor Revision
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_orchestrator_runs_up_to_two_revisions_passing_word_deficit_and_rubric_gaps(
    tmp_path: Path,
) -> None:
    """Orchestrator enforces `max_revisions=2`, `min_rubric_score=85`, and passes both
    deterministic word-count errors and `rubric_gaps` into Writer revision prompts.
    """
    assert MAX_REVISIONS_PER_SECTION == 2
    assert DEFAULT_MIN_RUBRIC_SCORE == 85
    assert (
        needs_revision(
            CriticReport(
                section_id="sec_01",
                iteration=1,
                deterministic_passed=True,
                rubric_score=84,
                rubric_gaps=["Thiếu phản biện giới hạn mô hình"],
                style_passed=True,
                issues=[],
            )
        )
        is True
    )
    assert (
        needs_revision(
            CriticReport(
                section_id="sec_01",
                iteration=1,
                deterministic_passed=True,
                rubric_score=85,
                rubric_gaps=[],
                style_passed=True,
                issues=[],
            )
        )
        is False
    )

    db = Database(tmp_path / "test_orch_p10.db")
    db.init_db()
    settings = Settings(
        _env_file=None,
        database_path=tmp_path / "test_orch_p10.db",
        workspaces_dir=tmp_path / "workspaces",
        gemini_api_key="unit-test-key",
    )
    project = db.create_project(
        ProjectCreate(
            title="Phân tích đường Phillips",
            topic="Đánh đổi lạm phát và thất nghiệp",
            target_word_count=400,
            language="vi",
        )
    )
    workspace = init_project_workspace(
        project.slug, workspaces_dir=settings.resolved_workspaces_dir
    )
    workspace.references_bib.write_text(
        "@book{Mankiw2021,\n  author = {N. Gregory Mankiw},\n  title = {Principles of Economics},\n  year = {2021}\n}\n",
        encoding="utf-8",
    )
    outline = Outline(
        title="Phân tích đường Phillips",
        sections=[
            OutlineSection(
                id="sec_01",
                title="Đường Phillips trong ngắn hạn",
                target_words=400,
                key_arguments=["Cơ chế truyền dẫn kỳ vọng lạm phát"],
                sub_points=[
                    "[130-150 từ] Khung lý thuyết đường Phillips ngắn hạn",
                    "[130-150 từ] Dẫn chứng thực nghiệm CPI và tỷ lệ thất nghiệp",
                    "[120-140 từ] Phản biện giới hạn khi cú sốc cung xảy ra",
                ],
                assigned_cite_keys=["Mankiw2021"],
                rubric_criteria=[
                    "Conceptual Accuracy & Slide Grounding",
                    "Critical Analysis & Evidence Depth",
                ],
            )
        ],
    )
    workspace.outline_json.write_text(
        outline.model_dump_json(indent=2), encoding="utf-8"
    )
    db.update_project_stage(project.id, StageStatus.AWAITING_OUTLINE_APPROVAL)

    writer_prompts: list[str] = []
    writer_calls = 0
    critic_calls = 0

    class _RevisionLoopLLM:
        async def generate_structured(
            self,
            contents: Any,
            response_schema: type[Any],
            **kwargs: Any,
        ) -> Any:
            nonlocal writer_calls, critic_calls
            prompt_text = str(contents)
            if response_schema is WriterDraftPayload:
                writer_calls += 1
                writer_prompts.append(prompt_text)
                if writer_calls == 1:
                    # Iter 1: Too short (~200 words < 360 floor) -> deterministic fail!
                    body = _generate_vietnamese_prose_words(190)
                    return WriterDraftPayload(
                        content_md=(
                            "## 1. Đường Phillips trong ngắn hạn\n\n"
                            f"Theo phân tích kinh điển [@Mankiw2021, tr. 18], {body}\n"
                        )
                    )
                if writer_calls == 2:
                    # Iter 2: Meets word floor (>= 360 words), but Critic flags rubric_score=80 < 85 + rubric_gaps!
                    body = _generate_vietnamese_prose_words(380)
                    return WriterDraftPayload(
                        content_md=(
                            "## 1. Đường Phillips trong ngắn hạn\n\n"
                            f"Theo phân tích kinh điển [@Mankiw2021, tr. 18], {body}\n"
                        )
                    )
                # Iter 3 (2nd revision): Meets word floor + resolves rubric_gaps -> score 90 >= 85 -> APPROVED!
                body = _generate_vietnamese_prose_words(405)
                return WriterDraftPayload(
                    content_md=(
                        "## 1. Đường Phillips trong ngắn hạn\n\n"
                        f"Theo phân tích kinh điển [@Mankiw2021, tr. 18], {body}\n"
                    )
                )

            if response_schema is CriticAuditPayload:
                critic_calls += 1
                if critic_calls == 1:
                    return CriticAuditPayload(
                        rubric_score=70,
                        rubric_gaps=[
                            "Thiếu phân tích cú sốc cung và phản biện giới hạn đường Phillips dài hạn"
                        ],
                        style_passed=True,
                        issues=[
                            CriticIssue(
                                severity="blocker",
                                quote="Đường Phillips trong ngắn hạn",
                                reason="Độ sâu phân tích và số từ chưa đạt yêu cầu.",
                                fix_instruction="Mở rộng cơ chế cú sốc cung và bổ sung bằng chứng thực nghiệm.",
                            )
                        ],
                    )
                if critic_calls == 2:
                    return CriticAuditPayload(
                        rubric_score=80,
                        rubric_gaps=[
                            "Cần bổ sung hàm ý chính sách khi kỳ vọng lạm phát neo yếu"
                        ],
                        style_passed=True,
                        issues=[],
                    )
                return CriticAuditPayload(
                    rubric_score=90,
                    rubric_gaps=[],
                    style_passed=True,
                    issues=[],
                )

            raise AssertionError(f"Unexpected schema: {response_schema}")

        async def generate_text(self, contents: Any, **kwargs: Any) -> str:
            # Return the draft verbatim from the humanizer prompt so word count stays deterministic
            marker = "# Original Draft Markdown\n"
            text = str(contents)
            if marker in text:
                return text.split(marker, 1)[1].strip()
            return text

    async def _noop_compiler(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"pdf_compiled": False, "warnings": []}

    orchestrator = PipelineOrchestrator(
        db=db,
        settings=settings,
        llm=_RevisionLoopLLM(),  # type: ignore[arg-type]
        workspaces_dir=settings.resolved_workspaces_dir,
        compiler_hook=_noop_compiler,
    )

    result = await orchestrator.approve_outline_and_resume(project.id)

    assert result.stage == StageStatus.EXPORTED
    assert writer_calls == 3  # 1 initial draft + 2 revisions
    assert critic_calls == 3
    assert len(result.critic_reports) == 3

    # Iteration 1 failed deterministic word-count floor
    assert result.critic_reports[0].deterministic_passed is False
    assert any(
        "Section thiếu từ:" in err
        for err in result.critic_reports[0].deterministic_errors
    )

    # Iteration 2 prompt MUST include BOTH the missing-word deterministic error AND rubric_gaps
    assert "Section thiếu từ:" in writer_prompts[1]
    assert "Thiếu phân tích cú sốc cung" in writer_prompts[1]
    assert "## Rubric Gaps to Close" in writer_prompts[1]

    # Iteration 3 prompt MUST include iteration 2's rubric_gaps (triggered because 80 < 85)
    assert (
        "Cần bổ sung hàm ý chính sách khi kỳ vọng lạm phát neo yếu" in writer_prompts[2]
    )

    # Final draft approved with >= 90% word count and rubric_score=90
    assert result.critic_reports[2].deterministic_passed is True
    assert result.critic_reports[2].rubric_score == 90
    assert result.drafts[0].status == "approved"
    assert result.drafts[0].word_count >= 360
