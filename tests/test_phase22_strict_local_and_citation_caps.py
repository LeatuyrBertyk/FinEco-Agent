"""Phase 22 Tests: Local Sources Only (`strict_local_only`) mode and Citation Density Caps (1-2 max)
across Abstract, Introduction, and Conclusion.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.agents.outliner import (
    _normalize_outline_structure,
    enforce_academic_outline_skeleton,
)
from app.agents.researcher import ResearcherAgent
from app.agents.writer import (
    WriterAgent,
    build_section_role_instructions,
    build_writer_system_instruction,
    load_strict_local_grounding_skill,
)
from app.config import PROJECT_ROOT, Settings, init_project_workspace
from app.database import Database
from app.main import create_app
from app.pipeline.orchestrator import PipelineError, PipelineOrchestrator
from app.pipeline.section_writer import SectionWriterAgent
from app.schemas.pipeline import (
    ExecutionPlan,
    Outline,
    OutlineSection,
    VisualPlanItem,
)
from app.schemas.profile import ProfessorProfile
from app.schemas.project import AssetCatalog, FileItem, Project, ProjectCreate, SourceMetadata
from app.services.agent_tools import (
    ErrorCategory,
    build_finecon_tool_registry,
)
from app.services.ingestion import save_source_metadata, upsert_source_bibtex
from app.services.skill_manager import SkillManager
from app.services.verifier import (
    ProgrammaticVerifier,
    check_d0_academic_structure,
    check_d2_citations,
)


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        base_dir=PROJECT_ROOT,
        workspaces_dir=tmp_path / "workspaces",
        runs_dir=tmp_path / "runs",
        database_path=tmp_path / "phase22.db",
        gemini_api_key="test-key",
    )


def _sample_vi_abstract(word_count: int = 185) -> str:
    sentences = [
        "Trong bối cảnh lãi suất toàn cầu biến động mạnh, cơ chế truyền dẫn chính sách tiền tệ tại Việt Nam đóng vai trò trung tâm đối với ổn định tài chính.",
        "Nghiên cứu đánh giá tác động định lượng của lãi suất điều hành và tăng trưởng tín dụng đến lạm phát cũng như tăng trưởng sản lượng giai đoạn 2015-2024.",
        "Bài viết sử dụng dữ liệu chuỗi thời gian vĩ mô và mô hình hồi quy nhằm đo lường độ trễ truyền dẫn giữa khu vực ngân hàng và doanh nghiệp.",
        "Kết quả cho thấy lãi suất điều hành tác động rõ rệt lên kỳ vọng lạm phát sau hai đến ba quý, đồng thời tín dụng nóng làm tăng áp lực nợ xấu.",
        "Các phát hiện gợi mở hàm ý phối hợp chính sách tiền tệ thận trọng với giám sát an toàn vĩ mô nhằm bảo đảm tăng trưởng bền vững.",
    ]
    words: list[str] = []
    idx = 0
    while len(words) < word_count:
        words.extend(sentences[idx % len(sentences)].split())
        idx += 1
    return " ".join(words[:word_count])


def _sample_full_essay(
    *,
    abstract_cites: str = "",
    introduction_cites: str = "",
    conclusion_cites: str = "",
    analysis_cites: str = "[@LocalSource2024]",
) -> str:
    abs_text = _sample_vi_abstract(180) + (f" {abstract_cites}" if abstract_cites else "")
    intro_extra = f" {introduction_cites}" if introduction_cites else ""
    concl_extra = f" {conclusion_cites}" if conclusion_cites else ""
    return (
        "# Đánh giá chính sách tiền tệ tại Việt Nam\n\n"
        f"## Tóm tắt\n\n{abs_text}\n\n"
        "**Từ khóa:** chính sách tiền tệ, lãi suất điều hành, tín dụng, lạm phát, ổn định tài chính\n\n"
        "## 1. Giới thiệu\n\n"
        f"Mục tiêu và phạm vi nghiên cứu tập trung đánh giá truyền dẫn lãi suất giai đoạn 2015-2024.{intro_extra}\n\n"
        "## 2. Cơ sở lý thuyết và khái niệm cốt lõi\n\n"
        "Khung lý thuyết vĩ mô làm rõ kênh lãi suất và kênh tín dụng ngân hàng [@LocalSource2024] [@LocalReport2023] [@LocalData2024].\n\n"
        "## 3. Phân tích thực nghiệm\n\n"
        f"Số liệu thực nghiệm khẳng định mối quan hệ có ý nghĩa thống kê giữa tín dụng và lạm phát {analysis_cites}.\n\n"
        "## 4. Kết luận và hàm ý chính sách\n\n"
        "Các phát hiện nghiên cứu chính củng cố hàm ý chính sách và khuyến nghị quản trị rủi ro thanh khoản, "
        f"đồng thời nêu rõ hạn chế về độ dài chuỗi mẫu và hướng nghiên cứu tiếp theo.{concl_extra}\n\n"
        "## Tài liệu tham khảo\n\n"
        "- Uploaded Report (2024).\n"
    )


# ---------------------------------------------------------------------------
# 1. Input Guard: strict_local_only=True with 0 uploaded files -> HTTP 400 & PipelineError
# ---------------------------------------------------------------------------


def test_strict_local_only_blocks_run_when_no_files_uploaded(tmp_path: Path) -> None:
    """Enabling strict_local_only=True with 0 uploaded files blocks POST /run with HTTP 400 and logs to Activity Log."""
    settings = _make_settings(tmp_path)
    db = Database(settings.resolved_database_path)
    db.init_db()
    app = create_app(settings=settings, db=db)

    expected_err = (
        "Local-only mode requires at least one uploaded source file. "
        "Upload a document or disable Local Sources Only."
    )

    with TestClient(app) as client:
        create_resp = client.post(
            "/api/projects",
            json={
                "title": "Local Guard Test",
                "topic": "Analyze local monetary policy data strictly",
                "target_word_count": 2500,
                "language": "vi",
                "strict_local_only": True,
            },
        )
        assert create_resp.status_code == 201
        created = create_resp.json()
        assert created["strict_local_only"] is True
        pid = created["id"]

        run_resp = client.post(f"/api/projects/{pid}/run", json={"force_restart": False})
        assert run_resp.status_code == 400
        assert run_resp.json()["detail"] == expected_err

        # Verify the error message was persisted for Activity Log display
        events = db.list_stage_events(pid)
        assert any(
            ev["event_type"] == "log_message"
            and ev["payload"].get("level") == "error"
            and expected_err in ev["payload"].get("message", "")
            for ev in events
        )


@pytest.mark.asyncio
async def test_orchestrator_input_guard_blocks_strict_local_without_sources(
    tmp_path: Path,
) -> None:
    """PipelineOrchestrator raises PipelineError directly if strict_local_only=True and 0 files uploaded."""
    settings = _make_settings(tmp_path)
    db = Database(settings.resolved_database_path)
    db.init_db()
    project = db.create_project(
        ProjectCreate(
            title="Direct Guard Check",
            topic="Local-only macro study",
            strict_local_only=True,
        )
    )
    orch = PipelineOrchestrator(
        db=db,
        settings=settings,
        workspaces_dir=settings.resolved_workspaces_dir,
    )
    with pytest.raises(PipelineError) as exc_info:
        await orch.run_until_outline_gate(project.id)
    assert (
        "Local-only mode requires at least one uploaded source file. "
        "Upload a document or disable Local Sources Only."
        in str(exc_info.value)
    )


# ---------------------------------------------------------------------------
# 2. Stage 3 Skips External Search + ToolRegistry Least-Privilege Lock
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stage3_strict_local_skips_external_search_and_tool_registry_blocks_level1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With uploaded files and strict_local_only=True:
    - Stage 3 NEVER invokes Crossref, Semantic Scholar, arXiv, Wikimedia, or research_runner.
    - Activity Log records exact local-only mapped message.
    - ToolRegistry strips Level-1 tools from allowlist/schemas and hard-blocks search_academic_papers.
    """
    settings = _make_settings(tmp_path)
    db = Database(settings.resolved_database_path)
    db.init_db()
    project = db.create_project(
        ProjectCreate(
            title="Bank Liquidity Analysis",
            topic="Analyze bank liquidity ratios from uploaded report",
            strict_local_only=True,
        )
    )
    ws = init_project_workspace(project.slug, workspaces_dir=settings.resolved_workspaces_dir)

    # Seed 2 uploaded files in workspace/inputs and SQLite
    f1 = ws.inputs / "sbv_report_2024.txt"
    f1.write_text(
        "State Bank of Vietnam Annual Report 2024.\nCredit growth reached 15.08% in 2024.",
        encoding="utf-8",
    )
    f2 = ws.inputs / "vcb_financials_2024.txt"
    f2.write_text(
        "Vietcombank Financial Report 2024.\nROE was 20.1% and NPL ratio stood at 0.96%.",
        encoding="utf-8",
    )
    for fpath in (f1, f2):
        db.add_project_file(
            project.id,
            FileItem(
                filename=fpath.name,
                file_type="txt",
                size_bytes=fpath.stat().st_size,
                relative_path=f"inputs/{fpath.name}",
            ),
        )
    project = db.get_project(project.id)
    assert project is not None

    # Monkeypatch all external API searchers to fail loudly if ever called
    external_called = False

    async def _forbid_external(*args: Any, **kwargs: Any) -> Any:
        nonlocal external_called
        external_called = True
        raise AssertionError("External search API must NEVER be called in strict_local_only mode!")

    monkeypatch.setattr("app.agents.researcher.search_crossref", _forbid_external)
    monkeypatch.setattr("app.agents.researcher.search_semantic_scholar", _forbid_external)
    monkeypatch.setattr("app.agents.researcher.search_arxiv", _forbid_external)
    monkeypatch.setattr("app.services.visual_agent.download_wikimedia_image", _forbid_external)

    mock_research_runner = AsyncMock(side_effect=_forbid_external)

    orch = PipelineOrchestrator(
        db=db,
        settings=settings,
        workspaces_dir=settings.resolved_workspaces_dir,
        research_runner=mock_research_runner,
    )
    plan = ExecutionPlan(
        external_research_queries=["monetary policy Vietnam", "banking liquidity Basel III"],
        visual_plan=[
            VisualPlanItem(
                purpose="External stock chart",
                strategy="fetch_open_image",
                details="central bank interest rate chart",
            )
        ],
    )

    research_res, visual_res = await orch._run_stage3_research_and_visuals(
        project=project,
        plan=plan,
        workspace=ws,
    )

    assert external_called is False
    assert mock_research_runner.await_count == 0
    assert research_res.queries == []
    assert research_res.records_added == []
    assert len(research_res.notes) == 2
    assert all(n.source_api == "local_upload" for n in research_res.notes)
    assert visual_res.downloaded == []

    # Check exact Activity Log message
    stage_events = db.list_stage_events(project.id)
    assert any(
        "Stage 3 · Local-only mode: mapped 2 uploaded sources (external search disabled)"
        in str(ev["payload"].get("message", ""))
        for ev in stage_events
    )

    # Verify ToolRegistry Least-Privilege enforcement
    registry = build_finecon_tool_registry(
        db=db,
        project_id=project.id,
        workspace=ws,
        strict_local_only=True,
    )
    assert "search_academic_papers" not in registry.allowlist
    assert "web_search" not in registry.allowlist
    assert "fetch_url" not in registry.allowlist
    schema_names = {s["name"] for s in registry.export_prompt_schemas()}
    assert "search_academic_papers" not in schema_names
    assert "search_local_sources" in schema_names
    assert "query_financial_tables" in schema_names

    # Hard block when an agent tries to invoke search_academic_papers / web_search / fetch_url
    for forbidden_tool in ("search_academic_papers", "web_search", "fetch_url"):
        result = await registry.execute(forbidden_tool, {"query": "Vietnam GDP growth"})
        env = result.to_envelope_dict()
        assert result.ok is False
        assert result.error_category == ErrorCategory.SECURITY_BLOCKED
        assert env["ok"] is False
        assert env["error"] == "External search is disabled in Local Sources Only mode"
        assert env["hint"] == "Use search_local_sources or query_financial_tables instead."

    # Verify SectionWriterAgent builds a local-only registry when project.strict_local_only=True
    sw = SectionWriterAgent(llm=None, db=db, settings=settings)  # type: ignore[arg-type]
    from app.services.security import SecurityGuard
    from app.services.trace import TraceLogger

    sw_trace = TraceLogger(project_id=project.id, runs_dir=settings.resolved_runs_dir)
    sw_sec = SecurityGuard(project_id=project.id, run_id=sw_trace.run_id)
    sw_reg = sw._build_registry(
        project_id=project.id,
        workspace=ws,
        security_guard=sw_sec,
        trace_logger=sw_trace,
        run_id=sw_trace.run_id,
        strict_local_only=project.strict_local_only,
    )
    assert "search_academic_papers" not in sw_reg.allowlist


def test_strict_local_grounding_skill_autoloads_into_writer(tmp_path: Path) -> None:
    """`skills/core/strict-local-grounding/SKILL.md` is discovered by SkillManager and injected when strict_local_only=True."""
    skill_text = load_strict_local_grounding_skill()
    assert skill_text
    assert "Các tài liệu nguồn được cung cấp hiện chưa có dữ liệu định lượng về" in skill_text
    assert "The provided source documents do not report empirical figures for" in skill_text

    sm = SkillManager(skills_dir=PROJECT_ROOT / "skills", agents_md_path=PROJECT_ROOT / "AGENTS.md")
    loaded = sm.load_skill("strict-local-grounding")
    assert loaded.status == "active"
    assert loaded.line_count < 150

    profile = ProfessorProfile()
    sys_local = build_writer_system_instruction(profile, strict_local_only=True)
    sys_normal = build_writer_system_instruction(profile, strict_local_only=False)
    assert "strict-local-grounding" in sys_local
    assert "strict-local-grounding" not in sys_normal

    proj_local = Project(
        id="p22",
        slug="p22",
        title="Local Only Study",
        topic="Analyze uploaded credit report",
        language="vi",
        strict_local_only=True,
    )
    outline = enforce_academic_outline_skeleton(
        Outline(title=proj_local.title, sections=[]),
        language="vi",
        target_total_words=2500,
    )
    writer = WriterAgent(llm=None)  # type: ignore[arg-type]
    prompt = writer.build_prompt(
        project=proj_local,
        profile=profile,
        outline=outline,
        section=outline.sections[2],
        local_chunks=[],
        research_notes=[],
        asset_catalog=AssetCatalog(project_id=proj_local.id, assets=[]),
        source_metadata={
            "sbv_2024.pdf": SourceMetadata(
                filename="sbv_2024.pdf",
                cite_key="SBV2024Report",
                authors="SBV",
                year="2024",
                title="Annual Report 2024",
            )
        },
    )
    assert "LOCAL SOURCES ONLY MODE" in prompt
    assert "SBV2024Report" in prompt
    assert "Các tài liệu nguồn được cung cấp hiện chưa có dữ liệu định lượng về" in prompt


# ---------------------------------------------------------------------------
# 3. Verifier Rejects External Citation Keys When strict_local_only=True
# ---------------------------------------------------------------------------


def test_verifier_fails_external_citation_key_in_strict_local_only_mode(tmp_path: Path) -> None:
    """Verifier marks passed=False when draft cites [@ExternalKey] not belonging to uploaded files under strict_local_only=True."""
    settings = _make_settings(tmp_path)
    ws = init_project_workspace("p22-local-verify", workspaces_dir=settings.resolved_workspaces_dir)

    local_meta = SourceMetadata(
        filename="uploaded_report.pdf",
        cite_key="LocalSource2024",
        authors="Ministry of Finance",
        year="2024",
        title="Fiscal Policy Report 2024",
        source_type="report",
    )
    save_source_metadata(ws, {local_meta.filename: local_meta})
    upsert_source_bibtex(ws, local_meta)

    # Append an external entry to references.bib that is NOT in source_metadata (not an uploaded file)
    bib_content = ws.references_bib.read_text(encoding="utf-8") + (
        "\n@article{ExternalKey,\n"
        "  author = {External Author},\n"
        "  title = {External Paper Not Uploaded},\n"
        "  year = {2022}\n"
        "}\n"
    )
    ws.references_bib.write_text(bib_content, encoding="utf-8")

    verifier = ProgrammaticVerifier()

    # Draft citing [@ExternalKey] -> FAIL in strict_local_only mode (even though key exists in references.bib!)
    bad_draft = (
        "## 3. Phân tích thực nghiệm\n\n"
        "Số liệu tài khóa trong báo cáo nội bộ [@LocalSource2024] được đối chiếu với nghiên cứu bên ngoài [@ExternalKey]."
    )
    sec_fail = verifier.verify_section(
        section_id="sec_04",
        target_words=0,
        draft_md=bad_draft,
        workspace=ws,
        require_retrieval_for_numbers=False,
        language="vi",
        section_role="analysis",
        strict_local_only=True,
    )
    assert sec_fail.passed is False
    d2_fail = next(c for c in sec_fail.checks if c.id == "D2")
    assert d2_fail.passed is False
    assert "ExternalKey" in d2_fail.metrics["external_keys"]
    assert "ExternalKey" in d2_fail.details

    # Full essay verification also fails on [@ExternalKey] under strict_local_only=True
    full_bad = _sample_full_essay(analysis_cites="[@LocalSource2024] [@ExternalKey]")
    # Add LocalReport2023 & LocalData2024 only as needed or test clean essay with only LocalSource2024 + ExternalKey
    full_bad_clean = full_bad.replace("[@LocalReport2023] [@LocalData2024]", "")
    full_fail = verifier.verify_full_essay(
        full_markdown=full_bad_clean,
        workspace=ws,
        language="vi",
        strict_local_only=True,
    )
    assert full_fail.passed is False
    assert any("ExternalKey" in err for err in full_fail.errors)

    # Draft citing ONLY [@LocalSource2024] -> PASS in strict_local_only mode
    good_draft = (
        "## 3. Phân tích thực nghiệm\n\n"
        "Số liệu tài khóa trong báo cáo nội bộ khẳng định xu hướng ổn định ngân sách [@LocalSource2024]."
    )
    sec_ok = verifier.verify_section(
        section_id="sec_04",
        target_words=0,
        draft_md=good_draft,
        workspace=ws,
        require_retrieval_for_numbers=False,
        language="vi",
        section_role="analysis",
        strict_local_only=True,
    )
    assert sec_ok.passed is True, sec_ok.errors


# ---------------------------------------------------------------------------
# 4. Citation Density Caps (1-2 max) in Abstract, Introduction, Conclusion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("role", ["abstract", "introduction", "conclusion"])
def test_verifier_allows_1_or_2_citations_and_rejects_3_plus_in_framing_sections(
    role: str,
) -> None:
    """D2 and D0 allow 0, 1, or 2 citations in abstract/introduction/conclusion (PASS)
    and fail immediately with the exact error message when citation_count >= 3."""
    bib_text = (
        "@book{LocalSource2024,\n  author = {Author A},\n  title = {Source A},\n  year = {2024}\n}\n"
        "@article{LocalReport2023,\n  author = {Author B},\n  title = {Source B},\n  year = {2023}\n}\n"
        "@techreport{LocalData2024,\n  author = {Author C},\n  title = {Source C},\n  year = {2024}\n}\n"
    )

    # 1 citation -> PASS
    md_1 = "Nội dung tổng quan nền tảng cho nghiên cứu [@LocalSource2024]."
    d2_1 = check_d2_citations(md_1, bib_text, section_role=role)
    assert d2_1.passed is True, d2_1.details
    assert d2_1.metrics["citation_count"] == 1

    # 2 citations -> PASS
    md_2 = "Bối cảnh kinh tế vĩ mô [@LocalSource2024] gắn với khung phân tích [@LocalReport2023]."
    d2_2 = check_d2_citations(md_2, bib_text, section_role=role)
    assert d2_2.passed is True, d2_2.details
    assert d2_2.metrics["citation_count"] == 2

    # 3 citations -> FAIL with exact required message
    md_3 = (
        "Bối cảnh kinh tế vĩ mô [@LocalSource2024] gắn với khung phân tích "
        "[@LocalReport2023] và dữ liệu bổ sung [@LocalData2024]."
    )
    d2_3 = check_d2_citations(md_3, bib_text, section_role=role)
    assert d2_3.passed is False
    assert d2_3.metrics["citation_count"] == 3
    expected_msg = (
        f"Too many citations (3) in {role} section. "
        "Keep citations concise (1-2 max) in Abstract, Introduction, and Conclusion."
    )
    assert expected_msg in d2_3.details

    # D0 full-essay check mirrors the exact same 1-2 pass / >=3 fail rule
    kwargs_2 = {f"{role}_cites": "Theo [@LocalSource2024] và [@LocalReport2023]."}
    essay_2 = _sample_full_essay(**kwargs_2)  # type: ignore[arg-type]
    d0_2 = check_d0_academic_structure(essay_2)
    assert d0_2.passed is True, d0_2.details

    kwargs_3 = {
        f"{role}_cites": "Theo [@LocalSource2024], [@LocalReport2023] và [@LocalData2024]."
    }
    essay_3 = _sample_full_essay(**kwargs_3)  # type: ignore[arg-type]
    d0_3 = check_d0_academic_structure(essay_3)
    assert d0_3.passed is False
    assert expected_msg in d0_3.details

    # Body roles (`theoretical_concepts`, `analysis`) allow >= 3 citations freely
    d2_body = check_d2_citations(md_3, bib_text, section_role="theoretical_concepts")
    assert d2_body.passed is True
    d2_analysis = check_d2_citations(md_3, bib_text, section_role="analysis")
    assert d2_analysis.passed is True


def test_outliner_and_writer_enforce_framing_citation_caps() -> None:
    """Outliner caps assigned_cite_keys to <= 2 for abstract/introduction/conclusion while keeping full keys for body chapters."""
    raw = Outline(
        title="Nghiên cứu thị trường vốn Việt Nam",
        sections=[
            OutlineSection(
                id="sec_01",
                title="Tóm tắt",
                section_role="abstract",
                is_numbered=False,
                target_words=200,
                assigned_cite_keys=["Key1", "Key2", "Key3", "Key4"],
            ),
            OutlineSection(
                id="sec_02",
                title="1. Giới thiệu",
                section_role="introduction",
                target_words=400,
                assigned_cite_keys=["Key1", "Key2", "Key3", "Key4"],
            ),
            OutlineSection(
                id="sec_03",
                title="2. Cơ sở lý thuyết và khái niệm cốt lõi",
                section_role="theoretical_concepts",
                target_words=600,
                assigned_cite_keys=["Key1", "Key2", "Key3", "Key4"],
            ),
            OutlineSection(
                id="sec_04",
                title="3. Phân tích thực nghiệm",
                section_role="analysis",
                target_words=1000,
                assigned_cite_keys=["Key1", "Key2", "Key3", "Key4"],
            ),
            OutlineSection(
                id="sec_05",
                title="4. Kết luận và hàm ý chính sách",
                section_role="conclusion",
                target_words=350,
                assigned_cite_keys=["Key1", "Key2", "Key3"],
            ),
        ],
    )
    enforced = enforce_academic_outline_skeleton(raw, language="vi", target_total_words=2500)
    normalized = _normalize_outline_structure(enforced, language="vi")

    by_role = {s.section_role: s for s in normalized.sections}
    assert len(by_role["abstract"].assigned_cite_keys) <= 2
    assert len(by_role["introduction"].assigned_cite_keys) <= 2
    assert len(by_role["conclusion"].assigned_cite_keys) <= 2
    assert len(by_role["theoretical_concepts"].assigned_cite_keys) == 4
    assert len(by_role["analysis"].assigned_cite_keys) == 4

    # Check Writer role instructions enforce 1-2 cap across framing roles
    for role in ("abstract", "introduction", "conclusion"):
        vi_instr = build_section_role_instructions(role, language="vi")  # type: ignore[arg-type]
        en_instr = build_section_role_instructions(role, language="en")  # type: ignore[arg-type]
        assert "1–2" in vi_instr or "1-2" in vi_instr
        assert "1-2" in en_instr


# ---------------------------------------------------------------------------
# 5. DB Migration, PATCH /api/projects/{id}, and Flat English UI Controls
# ---------------------------------------------------------------------------


def test_db_migration_patch_endpoint_and_ui_strict_local_controls(tmp_path: Path) -> None:
    """Legacy SQLite DB migrates strict_local_only safely, PATCH persists toggles, and UI exposes flat English controls."""
    settings = _make_settings(tmp_path)
    db_path = settings.resolved_database_path

    # Simulate pre-existing legacy SQLite projects table WITHOUT strict_local_only column
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE projects (
            id TEXT PRIMARY KEY,
            slug TEXT UNIQUE NOT NULL,
            title TEXT NOT NULL,
            topic TEXT NOT NULL,
            target_word_count INTEGER NOT NULL DEFAULT 2500,
            language TEXT NOT NULL DEFAULT 'vi',
            custom_instructions TEXT NOT NULL DEFAULT '',
            stage TEXT NOT NULL DEFAULT 'INPUT',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()

    db = Database(db_path)
    db.init_db()
    with db.connect() as c:
        cols = {r["name"] for r in c.execute("PRAGMA table_info(projects)").fetchall()}
    assert "strict_local_only" in cols

    app = create_app(settings=settings, db=db)
    with TestClient(app) as client:
        # Create project with default strict_local_only=False
        resp = client.post(
            "/api/projects",
            json={
                "title": "Toggle Persistence Project",
                "topic": "Analyze capital markets",
                "target_word_count": 3000,
                "language": "en",
            },
        )
        assert resp.status_code == 201
        proj = resp.json()
        assert proj["strict_local_only"] is False
        pid = proj["id"]

        # Toggle ON via PATCH /api/projects/{id}
        patch_on = client.patch(f"/api/projects/{pid}", json={"strict_local_only": True})
        assert patch_on.status_code == 200
        assert patch_on.json()["strict_local_only"] is True

        # Re-fetch via GET /api/projects/{id} and /state
        get_resp = client.get(f"/api/projects/{pid}")
        assert get_resp.status_code == 200
        assert get_resp.json()["strict_local_only"] is True

        state_resp = client.get(f"/api/projects/{pid}/state")
        assert state_resp.status_code == 200
        assert state_resp.json()["project"]["strict_local_only"] is True

        # Toggle OFF via PATCH /api/projects/{id}
        patch_off = client.patch(f"/api/projects/{pid}", json={"strict_local_only": False})
        assert patch_off.status_code == 200
        assert patch_off.json()["strict_local_only"] is False
        assert db.get_project(pid).strict_local_only is False  # type: ignore[union-attr]

        # Inspect rendered HTML & JS for flat English Local Sources Only UI controls
        html_resp = client.get("/")
        assert html_resp.status_code == 200
        html = html_resp.text
        assert "Local Sources Only" in html
        assert (
            "Restrict research and citations strictly to uploaded files (no external web or academic API search)."
            in html
        )
        assert 'id="new-project-strict-local-toggle"' in html
        assert 'id="project-strict-local-toggle"' in html
        assert 'id="project-local-only-badge"' in html
        assert "LOCAL ONLY" in html
        assert "bg-[#0e1d33]" in html
        assert "border-[#223854]" in html
        assert "text-[#8ea3bc]" in html
        assert "bg-gradient-" not in html

    js_text = (PROJECT_ROOT / "static" / "js" / "app.js").read_text(encoding="utf-8")
    assert "strict_local_only" in js_text
    assert "toggleStrictLocalOnly" in js_text
