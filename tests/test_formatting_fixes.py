"""Unit & integration tests for the 3 formatting fixes:

(a) Vietnamese heading sentence-case normalization (`normalize_vietnamese_heading_case`) across
    `outline.json`, section drafts, and final essay title.
(b) AI long-dash (`—`, `–`, `―`) normalization into ` - ` / numeric-range `-` + deterministic validator
    blocking (`check_ai_long_dashes`) + skill template rules.
(c) Synchronized hierarchical heading numbering (`1.`, `1.1.`, `2.`) across `final_essay.md`,
    Document View HTML, Word (`.docx` Pandoc + python-docx fallback), LaTeX (`.tex`), and Typst (`.typ`)
    without missing or duplicated (`1. 1.`) numbering.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from docx import Document

from app.agents.outliner import _normalize_outline_structure
from app.config import Settings, WorkspacePaths, init_project_workspace
from app.main import _render_markdown_preview_html
from app.schemas.pipeline import DraftSection, Outline, OutlineSection, ResearchNote
from app.schemas.profile import ProfessorProfile
from app.schemas.project import Project
from app.services.compiler import (
    apply_hierarchical_heading_numbering,
    assemble_markdown_essay,
    render_typst_document,
)
from app.services.exporters import export_docx, export_latex
from app.services.validators import (
    check_ai_long_dashes,
    normalize_vietnamese_heading_case,
    sanitize_academic_markdown,
    validate_markdown_draft,
)


def _make_project_workspace(tmp_path: Path) -> tuple[Settings, Project, WorkspacePaths]:
    settings = Settings(
        WORKSPACES_DIR=tmp_path / "workspaces",
        DATABASE_PATH=tmp_path / "fmt_test.db",
        SECRETS_DIR=tmp_path / ".secrets",
    )
    project = Project(
        id="fmt-test-01",
        slug="fmt-test-01",
        title="PHÂN TÍCH TĂNG TRƯỞNG GDP CỦA VIỆT NAM",
        topic="Phân tích đường giới hạn sản xuất và tăng trưởng GDP của Việt Nam",
        language="vi",
    )
    workspace = init_project_workspace(
        project.slug,
        workspaces_dir=settings.resolved_workspaces_dir,
    )
    return settings, project, workspace


# ---------------------------------------------------------------------------
# (a) Vietnamese Heading Sentence-Case Normalization
# ---------------------------------------------------------------------------


def test_normalize_vietnamese_heading_case_all_caps_and_lowercase_starts() -> None:
    """Verify exact sentence-case normalization preserving prefixes, acronyms, and proper nouns."""
    # Exact test case (a) from specification
    assert (
        normalize_vietnamese_heading_case(
            "## 2. ĐƯỜNG GIỚI HẠN SẢN XUẤT CỦA VIỆT NAM VÀ GDP"
        )
        == "## 2. Đường giới hạn sản xuất của Việt Nam và GDP"
    )

    # Mandatory capitalization of first content letter after `#` and numbering prefixes
    assert (
        normalize_vietnamese_heading_case("## 1. đường giới hạn sản xuất")
        == "## 1. Đường giới hạn sản xuất"
    )
    assert (
        normalize_vietnamese_heading_case("### 1.1. phân tích mô hình tăng trưởng")
        == "### 1.1. Phân tích mô hình tăng trưởng"
    )
    assert (
        normalize_vietnamese_heading_case("#### 2.3. đánh giá tác động của CPI và AI")
        == "#### 2.3. Đánh giá tác động của CPI và AI"
    )
    assert (
        normalize_vietnamese_heading_case("## 1. Đường Giới Hạn Sản Xuất")
        == "## 1. Đường giới hạn sản xuất"
    )

    # Preserves acronyms (GDP, CPI, AI, IT, SWOT, PESTEL, API, SQL, PDF, IEEE, APA, COVID-19)
    # and Vietnamese proper nouns (Việt Nam, Hà Nội, TP. Hồ Chí Minh, Đông Nam Á)
    assert (
        normalize_vietnamese_heading_case(
            "### 1.2. TÁC ĐỘNG CỦA COVID-19 ĐẾN GDP VÀ CPI TẠI TP. HỒ CHÍ MINH, HÀ NỘI VÀ ĐÔNG NAM Á {#sec-covid}"
        )
        == "### 1.2. Tác động của COVID-19 đến GDP và CPI tại TP. Hồ Chí Minh, Hà Nội và Đông Nam Á {#sec-covid}"
    )
    assert (
        normalize_vietnamese_heading_case(
            "## 3. ỨNG DỤNG AI, IT, API, SQL VÀ PDF THEO CHUẨN IEEE, APA TRONG PHÂN TÍCH SWOT VÀ PESTEL"
        )
        == "## 3. Ứng dụng AI, IT, API, SQL và PDF theo chuẩn IEEE, APA trong phân tích SWOT và PESTEL"
    )

    # Plain title string (used in outline.json and essay main title)
    assert (
        normalize_vietnamese_heading_case("đường giới hạn sản xuất của việt nam")
        == "Đường giới hạn sản xuất của Việt Nam"
    )


def test_outliner_and_assembler_apply_heading_case_normalization(
    tmp_path: Path,
) -> None:
    """Verify outline titles, section headings, and final essay main title are all normalized."""
    _settings, project, workspace = _make_project_workspace(tmp_path)

    raw_outline = Outline(
        title="ĐƯỜNG GIỚI HẠN SẢN XUẤT CỦA VIỆT NAM VÀ GDP",
        sections=[
            OutlineSection(
                id="sec_01",
                title="tổng quan về kinh tế việt nam",
                target_words=300,
                key_arguments=["Phân tích dữ liệu 2020–2024—theo báo cáo mới nhất."],
            ),
            OutlineSection(
                id="sec_02",
                title="PHÂN TÍCH SWOT VÀ PESTEL TẠI TP. HỒ CHÍ MINH",
                target_words=400,
                key_arguments=["Đánh giá tăng trưởng GDP."],
            ),
        ],
    )

    normalized_outline = _normalize_outline_structure(
        raw_outline,
        enforce_academic_markdown_skill=True,
        domain_mode="economics_business",
    )
    assert normalized_outline.title == "Đường giới hạn sản xuất của Việt Nam và GDP"
    assert normalized_outline.sections[0].title == "Tổng quan về kinh tế Việt Nam"
    assert (
        normalized_outline.sections[1].title
        == "Phân tích SWOT và PESTEL tại TP. Hồ Chí Minh"
    )
    assert (
        normalized_outline.sections[0].key_arguments[0]
        == "Phân tích dữ liệu 2020-2024 - theo báo cáo mới nhất."
    )

    # Also verify assemble_markdown_essay normalizes main title & section headings even if raw draft bypassed writer
    drafts = [
        DraftSection(
            section_id="sec_01",
            title=normalized_outline.sections[0].title,
            content_md="## tổng quan về kinh tế việt nam\n\nNội dung mở đầu.",
        ),
        DraftSection(
            section_id="sec_02",
            title=normalized_outline.sections[1].title,
            content_md="## ĐƯỜNG GIỚI HẠN SẢN XUẤT CỦA VIỆT NAM VÀ GDP\n\nNội dung phân tích.",
        ),
    ]
    md_path = assemble_markdown_essay(
        project=project,
        outline=raw_outline,
        drafts=drafts,
        research_notes=[],
        workspace=workspace,
    )
    assembled = md_path.read_text(encoding="utf-8")
    assert "# Đường giới hạn sản xuất của Việt Nam và GDP" in assembled
    assert "## 1. Tổng quan về kinh tế Việt Nam" in assembled
    assert "## 2. Đường giới hạn sản xuất của Việt Nam và GDP" in assembled


# ---------------------------------------------------------------------------
# (b) AI Long-Dash (`—`, `–`, `―`) Normalization & Validation
# ---------------------------------------------------------------------------


def test_long_dash_normalization_preserves_math_code_and_tables(
    tmp_path: Path,
) -> None:
    """Verify em-dash/en-dash/horizontal-bar conversion, exceptions, validator, and skill rules."""
    _settings, _project, workspace = _make_project_workspace(tmp_path)
    profile = ProfessorProfile(domain_mode="economics_business")

    # Exact test case (b) from specification
    raw_sentence = "Tăng trưởng kinh tế—như đã phân tích ở giai đoạn 2020–2024—cho thấy xu hướng rõ nét"
    expected_sentence = "Tăng trưởng kinh tế - như đã phân tích ở giai đoạn 2020-2024 - cho thấy xu hướng rõ nét"
    sanitized = sanitize_academic_markdown(
        raw_sentence, domain_mode="economics_business"
    )
    assert sanitized == expected_sentence

    # Additional ranges, horizontal bar (U+2015), extra spaces, math, code, and table separator preservation
    complex_md = (
        "## 1. Phân tích xu hướng 2020–2025 {#sec-trends}\n\n"
        "Biên lợi nhuận tăng 10–15%   ―   cao hơn mức trung bình ngành, "
        "trong khi công thức $a – b$ và biến `raw—code` được giữ nguyên.\n\n"
        "$$\n"
        "x — y = 0\n"
        "$$\n\n"
        "```python\n"
        "label = '2020–2025 — raw code block'\n"
        "```\n\n"
        "| Năm | Tăng trưởng |\n"
        "| --- | ---: |\n"
        "| 2020–2024 | 6.5% |\n"
    )
    cleaned_md = sanitize_academic_markdown(
        complex_md, domain_mode="economics_business"
    )
    assert "## 1. Phân tích xu hướng 2020-2025 {#sec-trends}" in cleaned_md
    assert "Biên lợi nhuận tăng 10-15% - cao hơn mức trung bình ngành," in cleaned_md
    assert "$a – b$" in cleaned_md
    assert "`raw—code`" in cleaned_md
    assert "x — y = 0" in cleaned_md
    assert "label = '2020–2025 — raw code block'" in cleaned_md
    assert "| --- | ---: |" in cleaned_md
    assert "| 2020-2024 | 6.5% |" in cleaned_md

    # Validator catches leftover long dashes in prose, passes after sanitization
    raw_errors = check_ai_long_dashes(raw_sentence)
    assert raw_errors, "check_ai_long_dashes should flag raw em-dash and en-dash"
    assert check_ai_long_dashes(cleaned_md) == []

    bad_validation = validate_markdown_draft(
        f"## 1. Nhận định\n\n{raw_sentence}.\n",
        workspace=workspace,
        profile=profile,
    )
    assert bad_validation.passed is False
    assert any("long dash" in err.lower() for err in bad_validation.hygiene_errors)

    good_validation = validate_markdown_draft(
        f"## 1. Nhận định\n\n{expected_sentence}.\n",
        workspace=workspace,
        profile=profile,
    )
    assert good_validation.passed is True, good_validation.errors

    # Both skill templates explicitly forbid em-dash / en-dash
    settings = Settings()
    for skill_name in ("authoring_skill.md", "economics_skill.md"):
        skill_text = (settings.templates_dir / skill_name).read_text(encoding="utf-8")
        assert "em-dash" in skill_text.lower() or "en-dash" in skill_text.lower()
        assert " - " in skill_text


# ---------------------------------------------------------------------------
# (c) Synchronized Hierarchical Heading Numbering Across MD, HTML, DOCX, TEX, TYP
# ---------------------------------------------------------------------------


def test_hierarchical_heading_numbering_synchronized_across_all_outputs(
    tmp_path: Path,
) -> None:
    """Verify exact single-layer `1.`, `1.1.`, `2.` numbering in final_essay.md, HTML, DOCX, TEX, and TYP."""
    settings, project, workspace = _make_project_workspace(tmp_path)
    profile = ProfessorProfile(
        domain_mode="economics_business",
        citation_style="APA 7th",
    )

    # Confirm template auto-numbering is turned OFF to prevent `1. 1.` duplication
    typ_template = (settings.templates_dir / "essay_template.typ").read_text(
        encoding="utf-8"
    )
    assert "#set heading(numbering: none)" in typ_template
    assert '#set heading(numbering: "1.1")' not in typ_template

    tex_template = (settings.templates_dir / "essay_template.tex").read_text(
        encoding="utf-8"
    )
    assert r"\setcounter{secnumdepth}{0}" in tex_template

    outline = Outline(
        title="Phân tích tăng trưởng kinh tế Việt Nam",
        sections=[
            OutlineSection(id="sec_01", title="Giới thiệu", target_words=200),
            OutlineSection(
                id="sec_02", title="Phân tích dữ liệu thực nghiệm", target_words=300
            ),
        ],
    )
    notes = [
        ResearchNote(
            cite_key="WorldBank2024Vietnam",
            title="Vietnam Economic Update 2024",
            authors=["World Bank"],
            year=2024,
        )
    ]
    workspace.references_bib.write_text(
        "@report{WorldBank2024Vietnam,\n"
        "  author = {World Bank},\n"
        "  title = {Vietnam Economic Update 2024},\n"
        "  year = {2024}\n"
        "}\n",
        encoding="utf-8",
    )

    drafts = [
        DraftSection(
            section_id="sec_01",
            title="Giới thiệu",
            content_md=(
                "## Giới thiệu {#sec-intro}\n\n"
                "Nội dung mở đầu tham khảo báo cáo [@WorldBank2024Vietnam].\n\n"
                "### Bối cảnh nghiên cứu {#sec-context}\n\n"
                "Bối cảnh kinh tế vĩ mô giai đoạn 2020-2024.\n\n"
                "### Mục tiêu và phạm vi {#sec-scope}\n\n"
                "Xác định mục tiêu phân tích định lượng.\n"
            ),
        ),
        DraftSection(
            section_id="sec_02",
            title="Phân tích dữ liệu thực nghiệm",
            content_md=(
                "## Phân tích dữ liệu thực nghiệm {#sec-empirical}\n\n"
                "Kết quả phân tích chuỗi thời gian GDP và CPI.\n\n"
                "### Thảo luận kết quả {#sec-discussion}\n\n"
                "Tổng hợp hàm ý chính sách.\n"
            ),
        ),
    ]

    # 1. Assembled `final_essay.md`
    md_path = assemble_markdown_essay(
        project=project,
        outline=outline,
        drafts=drafts,
        research_notes=notes,
        workspace=workspace,
    )
    final_md = md_path.read_text(encoding="utf-8")
    assert "## 1. Giới thiệu {#sec-intro}" in final_md
    assert "### 1.1. Bối cảnh nghiên cứu {#sec-context}" in final_md
    assert "### 1.2. Mục tiêu và phạm vi {#sec-scope}" in final_md
    assert "## 2. Phân tích dữ liệu thực nghiệm {#sec-empirical}" in final_md
    assert "### 2.1. Thảo luận kết quả {#sec-discussion}" in final_md
    assert "## Tài liệu tham khảo" in final_md
    assert "## 3. Tài liệu tham khảo" not in final_md
    # Idempotency: applying numbering a second time never creates `1. 1.`
    assert apply_hierarchical_heading_numbering(final_md) == final_md
    assert not re.search(r"\b\d+\.\s+\d+\.", final_md)

    # 2. Document View HTML preview
    preview_html = _render_markdown_preview_html(final_md, project.id)
    assert "1. Giới thiệu" in preview_html
    assert "1.1. Bối cảnh nghiên cứu" in preview_html
    assert "1.2. Mục tiêu và phạm vi" in preview_html
    assert "2. Phân tích dữ liệu thực nghiệm" in preview_html
    assert not re.search(r"\b1\.\s+1\.", preview_html)

    # 3. Word (.docx) — verify python-docx fallback AND Pandoc (when installed)
    fallback_docx = export_docx(
        project=project,
        workspace=workspace,
        profile=profile,
        settings=settings,
        force_fallback=True,
    )
    assert Path(fallback_docx.docx_path).is_file()
    doc_fb = Document(str(workspace.final_essay_docx))
    fb_texts = [p.text.strip() for p in doc_fb.paragraphs if p.text.strip()]
    assert any(t == "1. Giới thiệu" for t in fb_texts), fb_texts
    assert any(t == "1.1. Bối cảnh nghiên cứu" for t in fb_texts), fb_texts
    assert any(t == "1.2. Mục tiêu và phạm vi" for t in fb_texts), fb_texts
    assert any(t == "2. Phân tích dữ liệu thực nghiệm" for t in fb_texts), fb_texts
    assert not any(re.search(r"^\d+\.\s+\d+\.", t) for t in fb_texts), fb_texts

    if shutil.which("pandoc"):
        pandoc_docx = export_docx(
            project=project,
            workspace=workspace,
            profile=profile,
            settings=settings,
            force_fallback=False,
        )
        assert Path(pandoc_docx.docx_path).is_file()
        doc_pd = Document(str(workspace.final_essay_docx))
        pd_texts = [p.text.strip() for p in doc_pd.paragraphs if p.text.strip()]
        assert any("1. Giới thiệu" in t for t in pd_texts), pd_texts
        assert any("1.1. Bối cảnh nghiên cứu" in t for t in pd_texts), pd_texts
        assert any("2. Phân tích dữ liệu thực nghiệm" in t for t in pd_texts), pd_texts
        assert not any(re.search(r"^\d+\.\s+\d+\.", t) for t in pd_texts), pd_texts

    # 4. Typst (.typ) — single layer of numbering and `#set heading(numbering: none)`
    typ_path = render_typst_document(
        project=project,
        outline=outline,
        profile=profile,
        workspace=workspace,
        settings=settings,
    )
    typ_src = typ_path.read_text(encoding="utf-8")
    assert "#set heading(numbering: none)" in typ_src
    assert "1. Giới thiệu" in typ_src
    assert "1.1. Bối cảnh nghiên cứu" in typ_src
    assert "2. Phân tích dữ liệu thực nghiệm" in typ_src
    assert not re.search(r"\b1\.\s+1\.", typ_src)

    # 5. LaTeX (.tex) — `\setcounter{secnumdepth}{0}` + single layer of numbering
    latex_res = export_latex(
        project=project,
        workspace=workspace,
        profile=profile,
        settings=settings,
        compile_pdf=False,
    )
    assert latex_res.tex_path
    tex_src = Path(latex_res.tex_path).read_text(encoding="utf-8")
    assert r"\setcounter{secnumdepth}{0}" in tex_src
    assert "1. Giới thiệu" in tex_src
    assert "1.1. Bối cảnh nghiên cứu" in tex_src
    assert "2. Phân tích dữ liệu thực nghiệm" in tex_src
    assert not re.search(r"\b1\.\s+1\.", tex_src)
