"""Phase 21 Tests: Comprehensive ban and deterministic stripping of English parenthetical glosses in Vietnamese essays."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.agents.outliner import (
    _normalize_outline_structure,
    enforce_academic_outline_skeleton,
)
from app.agents.writer import WriterAgent, WriterDraftPayload, humanize_prose
from app.config import PROJECT_ROOT, Settings, init_project_workspace
from app.database import Database
from app.main import _normalize_editor_markdown, create_app
from app.pipeline.section_writer import SectionWriterAgent
from app.schemas.pipeline import Outline, OutlineSection
from app.schemas.profile import ProfessorProfile
from app.schemas.project import AssetCatalog, ProjectCreate
from app.services.skill_manager import SkillManager
from app.services.validators import (
    find_english_parenthetical_glosses,
    strip_english_parenthetical_glosses,
)
from app.services.verifier import ProgrammaticVerifier, check_d4_typography_and_headings


def _setup_project(tmp_path: Path, *, language: str = "vi"):
    ws_dir = tmp_path / "workspaces"
    settings = Settings(
        base_dir=PROJECT_ROOT,
        workspaces_dir=ws_dir,
        database_path=tmp_path / "app.db",
        runs_dir=tmp_path / "runs",
        gemini_api_key="test-key",
    )
    db = Database(settings.resolved_database_path)
    db.init_db()
    project = db.create_project(
        ProjectCreate(
            title="Chính sách tiền tệ và ổn định vĩ mô",
            topic="Tác động của chính sách tiền tệ đến lạm phát kỳ vọng và tăng trưởng kinh tế Việt Nam",
            target_word_count=2500,
            language=language,  # type: ignore[arg-type]
        )
    )
    workspace = init_project_workspace(project.slug, workspaces_dir=ws_dir)
    workspace.references_bib.write_text(
        "@article{Hendry2009,\n"
        "  author = {Hendry, David F.},\n"
        "  title = {Econometric Modeling},\n"
        "  journal = {Journal of Econometrics},\n"
        "  year = {2009}\n"
        "}\n",
        encoding="utf-8",
    )
    profile = ProfessorProfile(
        profile_name="FinEcon Reviewer",
        domain_mode="economics_business",
        citation_style="APA 7th",
        enforce_academic_markdown_skill=True,
    )
    return settings, db, project, workspace, profile


# ---------------------------------------------------------------------------
# 1. Core Deterministic Stripper (`strip_english_parenthetical_glosses`)
# ---------------------------------------------------------------------------


def test_strip_english_parenthetical_glosses_core_sentence() -> None:
    """Requirement 4.1: Strip English glosses while preserving uppercase acronyms and cleaning whitespace."""
    raw = (
        "Chính sách tiền tệ (monetary policy) và lạm phát (Inflation) "
        "tác động mạnh đến GDP (GDP) và tăng trưởng (economic growth)."
    )
    expected = (
        "Chính sách tiền tệ và lạm phát tác động mạnh đến GDP (GDP) và tăng trưởng."
    )
    assert strip_english_parenthetical_glosses(raw) == expected


def test_strip_english_parenthetical_glosses_preserves_exclusions_and_protected_regions() -> None:
    """Requirement 4.2: Preserve citations, LaTeX math, uppercase acronyms, equations, code, URLs, and images."""
    text = (
        "Theo nghiên cứu (Hendry, 2009) và báo cáo (Author et al., 2021, tr. 15) "
        "cũng như dữ liệu (Nguồn: World Bank, 2024), hàm sản xuất $Y = f(K, L)$ "
        "ước lượng bằng phương pháp bình phương tối thiểu (OLS) cùng đường giới hạn (PPF) "
        "và chỉ số (GDP), (CPI), (FDI), (VAR), (CAPM), (ROE), (ROA), (NPL), (SBV), (FED), (IMF), (WTO), (ESG) "
        "được trình bày tại phương trình (1) và (2.1) với biến (X) theo thời gian (t).\n\n"
        "![Biểu đồ sản xuất](assets/fig1.png)\n\n"
        "Xem thêm [tài liệu (annual report)](https://example.org/Inflation_(economics)) "
        "và liên kết trực tiếp https://en.wikipedia.org/wiki/Inflation_(economics) "
        "hoặc trích dẫn [@Hendry2009, tr. 12] và mã nội tuyến `lạm phát (inflation)`.\n\n"
        "```python\n"
        "# chính sách tiền tệ (monetary policy)\n"
        "def run(x): return x\n"
        "```\n\n"
        "$$\n"
        "Y_t = \\alpha + \\beta X_t \\quad \\text{(equilibrium equation)}\n"
        "$$"
    )
    assert strip_english_parenthetical_glosses(text) == text


def test_strip_english_parenthetical_glosses_cleans_headings_and_prose_variants() -> None:
    """Requirement 4.3: Clean ATX headings (end & middle), hyphenated glosses, and acronym+English combos."""
    assert (
        strip_english_parenthetical_glosses("## 2. Cơ sở lý thuyết (Theoretical Framework)")
        == "## 2. Cơ sở lý thuyết"
    )
    assert (
        strip_english_parenthetical_glosses(
            "### 2.1. Bất cân xứng thông tin (Information Asymmetry) trên thị trường vốn (capital market) {#sec-asym}"
        )
        == "### 2.1. Bất cân xứng thông tin trên thị trường vốn {#sec-asym}"
    )
    assert (
        strip_english_parenthetical_glosses(
            "Cú sốc phía cung (supply-side), biến động (Volatility), và rủi ro hệ thống (systemic risk) "
            "làm gia tăng lạm phát kỳ vọng (expected inflation)."
        )
        == "Cú sốc phía cung, biến động, và rủi ro hệ thống làm gia tăng lạm phát kỳ vọng."
    )
    # Acronym + English expansion combo preserves only the uppercase acronym
    assert (
        strip_english_parenthetical_glosses(
            "Tổng sản phẩm quốc nội (Gross Domestic Product - GDP) tăng ổn định."
        )
        == "Tổng sản phẩm quốc nội (GDP) tăng ổn định."
    )
    # Vietnamese parenthetical notes with diacritics are preserved 100%
    vi_note = "Lạm phát cơ bản (không tính giá lương thực và năng lượng) duy trì ổn định."
    assert strip_english_parenthetical_glosses(vi_note) == vi_note
    # English language mode is a complete no-op
    en_sample = "Monetary policy (central bank rate setting) shapes inflation (price growth)."
    assert strip_english_parenthetical_glosses(en_sample, language="en") == en_sample


def test_strip_and_d4_preserve_international_proper_names_models_and_niche_terms() -> None:
    """Balanced filtering preserves international institutions, standards, eponymous models, and acronyms,
    while D4 permits up to 2 narrow specialized terms in prose without failing."""
    proper_vi = (
        "## 2. Đường giới hạn khả năng sản xuất (PPF) và chuẩn mực (Basel III)\n\n"
        "Báo cáo của Ngân hàng Thế giới (World Bank) và Cục Dự trữ Liên bang Mỹ (Federal Reserve) "
        "áp dụng hàm sản xuất (Cobb-Douglas), khung (Mundell-Fleming), quy tắc (Taylor Rule) "
        "và kiểm định (Dickey-Fuller) theo chuẩn (Basel III)."
    )
    assert strip_english_parenthetical_glosses(proper_vi) == proper_vi
    d4_proper = check_d4_typography_and_headings(proper_vi, language="vi")
    assert d4_proper.passed is True
    assert d4_proper.metrics["english_gloss_count"] == 0

    # D4 allows up to 2 narrow specialized terms in prose (not in headings, not generic glosses)
    niche_ok_vi = (
        "## 3. Cơ chế truyền dẫn tín dụng\n\n"
        "Trong điều kiện bất cân xứng, hiện tượng rủi ro đạo đức (moral hazard) và "
        "hiệu ứng lấn át (crowding-out) có thể làm suy giảm hiệu lực chính sách."
    )
    d4_niche_ok = check_d4_typography_and_headings(niche_ok_vi, language="vi")
    assert d4_niche_ok.passed is True
    assert d4_niche_ok.metrics["english_gloss_count"] == 0
    assert d4_niche_ok.metrics["allowed_specialized_glosses"] == [
        "(moral hazard)",
        "(crowding-out)",
    ]

    # Excessive (>= 3) narrow specialized glosses in prose still fail D4
    niche_spam_vi = (
        "## 3. Cơ chế truyền dẫn tín dụng\n\n"
        "Rủi ro đạo đức (moral hazard), lựa chọn bất lợi (adverse selection) và "
        "hiệu ứng lấn át (crowding-out) xuất hiện đồng thời."
    )
    d4_niche_spam = check_d4_typography_and_headings(niche_spam_vi, language="vi")
    assert d4_niche_spam.passed is False
    assert d4_niche_spam.metrics["english_gloss_count"] == 3


# ---------------------------------------------------------------------------
# 2. Skills & AGENTS.md Rule Presence
# ---------------------------------------------------------------------------


def test_agents_md_and_core_skills_enforce_zero_english_glosses() -> None:
    """Verify AGENTS.md and all 3 required core SKILL.md files include the English gloss ban and acronym rule."""
    agents_md = (PROJECT_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "monetary policy" in agents_md
    assert "GDP" in agents_md

    required_skills = [
        PROJECT_ROOT / "skills" / "core" / "vietnamese-academic-hygiene" / "SKILL.md",
        PROJECT_ROOT / "skills" / "core" / "anti-ai-humanizer" / "SKILL.md",
        PROJECT_ROOT / "skills" / "core" / "academic-paper-structure" / "SKILL.md",
    ]
    for skill_path in required_skills:
        assert skill_path.is_file(), f"Missing skill file: {skill_path}"
        content = skill_path.read_text(encoding="utf-8")
        assert len(content.splitlines()) < 150
        assert "English glosses" in content
        assert "GDP" in content and "PPF" in content

    sm = SkillManager(
        skills_dir=PROJECT_ROOT / "skills",
        agents_md_path=PROJECT_ROOT / "AGENTS.md",
    )
    skill_names = {s.name for s in sm.list_skills_metadata()}
    assert {
        "vietnamese-academic-hygiene",
        "anti-ai-humanizer",
        "academic-paper-structure",
    }.issubset(skill_names)


# ---------------------------------------------------------------------------
# 3. Verifier D4 Integration
# ---------------------------------------------------------------------------


def test_verifier_d4_flags_english_glosses_in_vietnamese_and_allows_clean_or_en() -> None:
    """D4 fails when English parenthetical glosses remain in VI drafts and passes once cleaned or for EN."""
    dirty_vi = (
        "## 2. Cơ sở lý thuyết (Theoretical Framework)\n\n"
        "Chính sách tiền tệ (monetary policy) ảnh hưởng mạnh đến tăng trưởng kinh tế (economic growth)."
    )
    d4_fail = check_d4_typography_and_headings(dirty_vi, language="vi")
    assert d4_fail.passed is False
    assert d4_fail.metrics["english_gloss_count"] == 3
    assert "(Theoretical Framework)" in d4_fail.metrics["english_glosses"]
    assert "(monetary policy)" in d4_fail.metrics["english_glosses"]

    # Stripping deterministically makes D4 pass
    clean_vi = strip_english_parenthetical_glosses(dirty_vi, language="vi")
    d4_pass = check_d4_typography_and_headings(clean_vi, language="vi")
    assert d4_pass.passed is True
    assert d4_pass.metrics["english_gloss_count"] == 0

    # Allowed exclusions (citations, acronyms, math, images) pass D4
    allowed_vi = (
        "## 2. Đường giới hạn sản xuất (PPF)\n\n"
        "Theo nghiên cứu (Hendry, 2009), mô hình $Y = f(K, L)$ ước lượng bằng (OLS) "
        "tại phương trình (1) phản ánh tốc độ tăng (GDP) và ![Biểu đồ](assets/fig1.png)."
    )
    assert find_english_parenthetical_glosses(allowed_vi, language="vi") == []
    assert check_d4_typography_and_headings(allowed_vi, language="vi").passed is True

    # English language disables VI English-gloss enforcement
    verifier = ProgrammaticVerifier()
    en_report = verifier.verify_section(
        section_id="sec_01",
        target_words=10,
        draft_md="## 2. Theoretical Framework\n\nMonetary policy (interest rate setting) stabilizes output growth.",
        language="en",
        require_retrieval_for_numbers=False,
    )
    d4_en = next(c for c in en_report.checks if c.id == "D4")
    assert d4_en.passed is True


# ---------------------------------------------------------------------------
# 4. Pipeline Integration (Outliner, Writer, Humanizer, SectionWriterAgent, Split Editor)
# ---------------------------------------------------------------------------


def test_outliner_strips_english_glosses_from_titles() -> None:
    """Outliner skeleton & normalization clean English parenthetical glosses from VI essay and section titles."""
    raw_outline = Outline(
        title="Phân tích chính sách tiền tệ (Monetary Policy) tại Việt Nam",
        sections=[
            OutlineSection(
                id="sec_01",
                title="1. Giới thiệu (Introduction)",
                section_role="introduction",
                target_words=400,
                key_arguments=["Làm rõ lạm phát kỳ vọng (expected inflation)"],
            ),
            OutlineSection(
                id="sec_02",
                title="2. Cơ sở lý thuyết (Theoretical Framework) và đường giới hạn (PPF)",
                section_role="theoretical_concepts",
                target_words=500,
                key_arguments=["Trình bày rủi ro hệ thống (systemic risk)"],
            ),
            OutlineSection(
                id="sec_03",
                title="3. Thị trường vốn (Capital Market) và tăng trưởng (GDP)",
                section_role="analysis",
                target_words=1000,
                key_arguments=["Đo lường biến động (volatility) theo phương pháp (OLS)"],
            ),
            OutlineSection(
                id="sec_04",
                title="4. Kết luận (Conclusion)",
                section_role="conclusion",
                target_words=350,
            ),
        ],
    )
    skeleton = enforce_academic_outline_skeleton(
        raw_outline, language="vi", target_total_words=2500
    )
    normalized = _normalize_outline_structure(
        skeleton,
        enforce_academic_markdown_skill=True,
        domain_mode="economics_business",
        language="vi",
    )
    assert "(Monetary Policy)" not in normalized.title
    titles = [s.title for s in normalized.sections]
    assert all("(Introduction)" not in t for t in titles)
    assert all("(Theoretical Framework)" not in t for t in titles)
    assert all("(Capital Market)" not in t for t in titles)
    assert all("(Conclusion)" not in t for t in titles)
    assert any("(PPF)" in t for t in titles)
    assert any("(GDP)" in t for t in titles)


@pytest.mark.asyncio
async def test_writer_humanizer_and_section_writer_strip_english_glosses(tmp_path: Path) -> None:
    """WriterAgent, humanize_prose, and SectionWriterAgent strip English glosses automatically for VI projects."""
    settings, db, project, workspace, profile = _setup_project(tmp_path, language="vi")

    section = OutlineSection(
        id="sec_02",
        title="2. Cơ sở lý thuyết (Theoretical Framework)",
        section_role="theoretical_concepts",
        target_words=60,
        key_arguments=["Cơ chế truyền dẫn chính sách tiền tệ"],
    )
    outline = Outline(title=project.title, sections=[section])

    dirty_md = (
        "## 2. Cơ sở lý thuyết (Theoretical Framework)\n\n"
        "Chính sách tiền tệ (monetary policy) và lạm phát kỳ vọng (expected inflation) "
        "tác động trực tiếp đến thị trường vốn (capital market) và tăng trưởng (GDP) "
        "theo ước lượng (OLS) trong nghiên cứu (Hendry, 2009) với hàm $Y = f(K, L)$."
    )

    class _StubLLM:
        async def generate_structured(self, *args: Any, **kwargs: Any) -> Any:
            return WriterDraftPayload(content_md=dirty_md)

        async def generate_text(self, *args: Any, **kwargs: Any) -> str:
            return dirty_md

    llm = _StubLLM()
    writer = WriterAgent(llm, settings=settings)  # type: ignore[arg-type]
    draft = await writer.draft_section(
        project=project,
        profile=profile,
        outline=outline,
        section=section,
        local_chunks=[],
        research_notes=[],
        asset_catalog=AssetCatalog(project_id=project.id, assets=[]),
        enable_humanize=True,
    )
    assert "(Theoretical Framework)" not in draft.content_md
    assert "(monetary policy)" not in draft.content_md
    assert "(expected inflation)" not in draft.content_md
    assert "(capital market)" not in draft.content_md
    assert "(GDP)" in draft.content_md
    assert "(OLS)" in draft.content_md
    assert "(Hendry, 2009)" in draft.content_md
    assert "$Y = f(K, L)$" in draft.content_md

    # Direct humanize_prose call also strips glosses
    humanized = await humanize_prose(
        dirty_md,
        llm=llm,  # type: ignore[arg-type]
        project=project,
        profile=profile,
        section=section,
        settings=settings,
    )
    assert "(monetary policy)" not in humanized
    assert "(Theoretical Framework)" not in humanized
    assert "(GDP)" in humanized

    # SectionWriterAgent cleans before writing to disk
    sw = SectionWriterAgent(llm=llm, db=db, settings=settings)  # type: ignore[arg-type]
    sw_res = await sw.research_and_draft_section(
        project=project,
        profile=profile,
        outline=outline,
        section=section,
        workspace=workspace,
        asset_catalog=AssetCatalog(project_id=project.id, assets=[]),
        enable_react_loop=False,
    )
    disk_md = Path(sw_res.draft_path).read_text(encoding="utf-8")
    assert "(Theoretical Framework)" not in disk_md
    assert "(monetary policy)" not in disk_md
    assert "(GDP)" in disk_md
    assert check_d4_typography_and_headings(disk_md, language="vi").passed is True


def test_split_editor_normalize_format_and_refine_selection_strip_glosses(tmp_path: Path) -> None:
    """Split Editor `Normalize Format` button endpoint and `refine-selection` strip English glosses for VI projects."""
    settings, db, project, _workspace, _profile = _setup_project(tmp_path, language="vi")

    class _StubRefineLLM:
        async def generate_text(self, *args: Any, **kwargs: Any) -> str:
            return (
                "Chính sách tiền tệ (monetary policy) kiểm soát lạm phát kỳ vọng (expected inflation) "
                "và ổn định tăng trưởng (GDP) [@Hendry2009]."
            )

    app = create_app(settings=settings, db=db, llm_client=_StubRefineLLM())  # type: ignore[arg-type]

    with TestClient(app) as client:
        # 1. Normalize Format endpoint
        raw_md = (
            "## 2. Cơ sở lý thuyết (Theoretical Framework)\n\n"
            "Chính sách tiền tệ (monetary policy) và lạm phát (Inflation) "
            "tác động mạnh đến GDP (GDP) và tăng trưởng (economic growth)."
        )
        norm_resp = client.post(
            f"/api/projects/{project.id}/editor/normalize-text",
            json={"markdown_content": raw_md},
        )
        assert norm_resp.status_code == 200
        norm_md = norm_resp.json()["markdown_content"]
        assert "## 2. Cơ sở lý thuyết" in norm_md
        assert "(Theoretical Framework)" not in norm_md
        assert (
            "Chính sách tiền tệ và lạm phát tác động mạnh đến GDP (GDP) và tăng trưởng."
            in norm_md
        )

        # Direct helper check
        assert (
            _normalize_editor_markdown("## 2. Cơ sở lý thuyết (Theoretical Framework)")
            == "## 2. Cơ sở lý thuyết"
        )

        # 2. AI Refine Selection endpoint strips glosses returned by model while preserving citations
        ref_resp = client.post(
            f"/api/projects/{project.id}/editor/refine-selection",
            json={
                "section_id": "sec_02",
                "selected_text": "Chính sách tiền tệ tác động đến lạm phát [@Hendry2009].",
                "instruction": "Viết học thuật và súc tích hơn",
            },
        )
        assert ref_resp.status_code == 200
        revised = ref_resp.json()["revised_text"]
        assert "(monetary policy)" not in revised
        assert "(expected inflation)" not in revised
        assert "(GDP)" in revised
        assert "[@Hendry2009]" in revised
