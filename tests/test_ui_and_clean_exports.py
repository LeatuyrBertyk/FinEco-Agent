"""Regression tests for custom UI dropdowns, initial prompt card/API, and clean document export headers."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from fastapi.testclient import TestClient

from app.config import Settings, init_project_workspace
from app.database import Database
from app.main import create_app
from app.schemas.pipeline import DraftSection, Outline, OutlineSection
from app.schemas.profile import ProfessorProfile
from app.schemas.project import ProjectCreate
from app.services.compiler import assemble_markdown_essay, render_typst_document
from app.services.exporters import export_docx, export_latex


def _make_settings(tmp_path: Path) -> Settings:
    repo_root = Path(__file__).resolve().parents[1]
    return Settings(
        base_dir=repo_root,
        workspaces_dir=tmp_path / "workspaces",
        database_path=tmp_path / "test.db",
        runs_dir=tmp_path / "runs",
        gemini_api_key="test-key",
    )


def test_clean_export_headers_exclude_prompt_subtitle_and_profile_meta(tmp_path: Path) -> None:
    """Typst, LaTeX, and Word exports must render only the clean main Title (no prompt subtitle or APA/profile line)."""
    settings = _make_settings(tmp_path)
    db = Database(settings.resolved_database_path)
    db.init_db()

    prompt_text = "Phân tích sâu mô hình hồi quy OLS và các giả định Gauss-Markov trong kinh tế lượng"
    project = db.create_project(
        ProjectCreate(
            title="Kinh tế lượng",
            topic=prompt_text,
            initial_prompt=prompt_text,
            language="vi",
            target_word_count=5000,
        )
    )
    assert project.initial_prompt == prompt_text
    assert project.topic == prompt_text

    workspace = init_project_workspace(
        project.slug, workspaces_dir=settings.resolved_workspaces_dir
    )
    profile = ProfessorProfile(
        profile_name="Tài chính Doanh nghiệp & Định giá (APA 7th, Phân tích BCTC & Tỷ số)",
        citation_style="APA 7th",
    )
    outline = Outline(
        title="Kinh tế lượng và phương pháp ước lượng bình phương tối thiểu",
        sections=[
            OutlineSection(
                id="sec_01",
                title="Tổng quan về kinh tế lượng",
                target_words=400,
            )
        ],
    )
    drafts = [
        DraftSection(
            section_id="sec_01",
            title="Tổng quan về kinh tế lượng",
            content_md="## Tổng quan về kinh tế lượng\n\nKinh tế lượng kết hợp lý thuyết kinh tế và thống kê toán học.",
            word_count=15,
        )
    ]

    assemble_markdown_essay(
        project=project,
        outline=outline,
        drafts=drafts,
        research_notes=[],
        workspace=workspace,
        profile=profile,
    )

    # 1. Typst (.typ)
    typ_path = render_typst_document(
        project=project,
        outline=outline,
        profile=profile,
        workspace=workspace,
        settings=settings,
    )
    typ_src = typ_path.read_text(encoding="utf-8")
    assert outline.title in typ_src
    assert prompt_text not in typ_src
    assert profile.profile_name not in typ_src
    assert "APA 7th" not in typ_src
    assert "{{SUBTITLE_BLOCK}}" not in typ_src
    assert "{{META_LINE}}" not in typ_src

    # 2. LaTeX (.tex) — both Pandoc (if present) and Python fallback
    for force_fb in (False, True):
        tex_res = export_latex(
            project=project,
            workspace=workspace,
            profile=profile,
            settings=settings,
            compile_pdf=False,
            force_fallback=force_fb,
        )
        tex_src = Path(tex_res.tex_path).read_text(encoding="utf-8")
        tex_norm = " ".join(tex_src.split())
        assert outline.title in tex_norm
        assert prompt_text not in tex_norm
        assert profile.profile_name not in tex_norm
        assert "APA 7th" not in tex_norm
        assert r"\maketitle" not in tex_src

    # 3. Word (.docx) — both Pandoc (if present) and python-docx fallback
    for force_fb in (False, True):
        docx_res = export_docx(
            project=project,
            workspace=workspace,
            profile=profile,
            settings=settings,
            force_fallback=force_fb,
        )
        doc = Document(str(docx_res.docx_path))
        non_empty = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        assert non_empty[0] == outline.title
        assert non_empty[1].startswith("1. Tổng quan về kinh tế lượng")
        joined = "\n".join(non_empty)
        assert prompt_text not in joined
        assert profile.profile_name not in joined
        assert "APA 7th" not in joined


def test_project_initial_prompt_update_api_and_ui_custom_dropdowns(tmp_path: Path) -> None:
    """Verify PATCH /api/projects/{id} updates initial_prompt and index.html uses custom dropdowns & prompt card."""
    settings = _make_settings(tmp_path)
    db = Database(settings.resolved_database_path)
    db.init_db()
    app = create_app(settings=settings, db=db)

    with TestClient(app) as client:
        # Create project with initial prompt
        create_resp = client.post(
            "/api/projects",
            json={
                "title": "Kinh tế lượng",
                "topic": "Đại cương về kinh tế lượng",
                "initial_prompt": "Đại cương về kinh tế lượng",
                "language": "vi",
                "target_word_count": 10000,
            },
        )
        assert create_resp.status_code == 201
        created = create_resp.json()
        assert created["initial_prompt"] == "Đại cương về kinh tế lượng"

        # Update prompt via PATCH
        patch_resp = client.patch(
            f"/api/projects/{created['id']}",
            json={"initial_prompt": "Phân tích mô hình hồi quy tuyến tính cổ điển và kiểm định giả thuyết"},
        )
        assert patch_resp.status_code == 200
        updated = patch_resp.json()
        assert updated["initial_prompt"] == "Phân tích mô hình hồi quy tuyến tính cổ điển và kiểm định giả thuyết"
        assert updated["topic"] == updated["initial_prompt"]

        # Verify UI HTML has compact Left Dock (PROJECT, SOURCES, PROFILE), custom dropdowns, and zero visible native <select> elements
        index_html = client.get("/").text
        assert "left-dock" in index_html
        assert "dock-project-section" in index_html
        assert "dock-sources-section" in index_html
        assert "dock-profile-section" in index_html
        assert "project-selector-dropdown" in index_html
        assert "project-selector-menu" in index_html
        assert "project-initial-prompt-card" in index_html
        assert "RESEARCH PROMPT" not in index_html
        assert "edit-project-prompt-btn" in index_html
        assert "dock-add-sources-btn" in index_html
        assert "Drop PDF, CSV, XLSX here" in index_html
        assert "Local only" in index_html
        assert "dock-edit-profile-btn" in index_html
        assert "Edit ↗" in index_html
        assert "dock-profile-chip" in index_html
        assert "ed-dropdown-menu" in index_html
        assert "profile-preset-dropdown-btn" in index_html
        assert "profile-citation-style-btn" in index_html
        assert "linear-gradient" not in index_html
        assert "radial-gradient" not in index_html

        # Verify compact Left Dock default width (248px) and min-width (228px)
        app_js = client.get("/static/js/app.js").text
        assert "DEFAULT_LEFT_WIDTH = 248" in app_js
        assert "leftMin: 228" in app_js

        # Every <select> tag in index.html must include class="hidden"
        select_tags = re.findall(r"<select\b[^>]*>", index_html, flags=re.DOTALL)
        assert len(select_tags) > 0
        for tag in select_tags:
            assert 'class="hidden"' in tag, f"Visible native <select> found: {tag}"
