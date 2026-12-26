"""Phase 23 Verification Tests: Typst SVG Preview Viewer, Parallel PDF+SVG Compile, Safe Endpoints & Expanded Layout."""

from __future__ import annotations

import re
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, init_project_workspace
from app.database import Database
from app.main import create_app
from app.schemas.pipeline import DraftSection, Outline, OutlineSection
from app.schemas.profile import ProfessorProfile
from app.schemas.project import Project, ProjectCreate
from app.services.compiler import (
    EssayCompiler,
    compile_typst_pdf_and_svg_sync,
    compile_typst_with_self_healing,
    find_typst_binary,
    list_preview_svg_files,
)


def _build_test_app(tmp_path: Path) -> tuple[TestClient, Settings, Database]:
    settings = Settings(
        GEMINI_API_KEY="test-phase23-key",
        WORKSPACES_DIR=tmp_path / "workspaces",
        DATABASE_PATH=tmp_path / "phase23.db",
        RUNS_DIR=tmp_path / "runs",
    )
    db = Database(settings.resolved_database_path)
    app = create_app(settings=settings, db=db)
    return TestClient(app), settings, db


@pytest.mark.asyncio
async def test_compiler_generates_pdf_and_svg_and_clears_stale_pages(tmp_path: Path) -> None:
    """1. Compiler generates both final_essay.pdf and output/preview/page-01.svg, clearing orphan SVGs when shorter."""
    if find_typst_binary() is None:
        pytest.skip("Typst CLI not available on host")

    workspaces_dir = tmp_path / "workspaces"
    workspace = init_project_workspace("typst-svg-cleanup-demo", workspaces_dir=workspaces_dir)

    # First compile: 3-page document
    three_page_typ = (
        '#set page(paper: "a4", margin: 2cm)\n'
        "= Page One\nFinancial economics test document.\n"
        "#pagebreak()\n= Page Two\nSecond page content.\n"
        "#pagebreak()\n= Page Three\nThird page content.\n"
    )
    workspace.final_essay_typ.write_text(three_page_typ, encoding="utf-8")

    res_long = await compile_typst_with_self_healing(
        typst_path=workspace.final_essay_typ,
        pdf_path=workspace.final_essay_pdf,
        root_dir=workspace.root,
        preview_dir=workspace.preview_dir,
        project_id="proj-long",
    )
    assert res_long.pdf_compiled is True
    assert workspace.final_essay_pdf.is_file()
    assert workspace.final_essay_pdf.stat().st_size > 0
    assert res_long.preview_page_count == 3
    assert res_long.compile_ms >= 0

    long_svgs = list_preview_svg_files(workspace.preview_dir)
    assert [p.name for p in long_svgs] == ["page-01.svg", "page-02.svg", "page-03.svg"]
    assert "<svg" in (workspace.preview_dir / "page-01.svg").read_text(encoding="utf-8")
    assert workspace.preview_manifest_json.is_file()

    # Second compile: shorter 1-page document -> page-02.svg and page-03.svg MUST be deleted
    one_page_typ = (
        '#set page(paper: "a4", margin: 2cm)\n'
        "= Single Page\nShortened essay with only one page.\n"
    )
    workspace.final_essay_typ.write_text(one_page_typ, encoding="utf-8")

    res_short = await compile_typst_with_self_healing(
        typst_path=workspace.final_essay_typ,
        pdf_path=workspace.final_essay_pdf,
        root_dir=workspace.root,
        preview_dir=workspace.preview_dir,
        project_id="proj-long",
    )
    assert res_short.pdf_compiled is True
    assert res_short.preview_page_count == 1
    short_svgs = list_preview_svg_files(workspace.preview_dir)
    assert [p.name for p in short_svgs] == ["page-01.svg"]
    assert not (workspace.preview_dir / "page-02.svg").exists()
    assert not (workspace.preview_dir / "page-03.svg").exists()


def test_preview_endpoints_svg_serving_security_and_lazy_manifest(tmp_path: Path) -> None:
    """2 & 3. SVG endpoint serves image/svg+xml, blocks traversal, and manifest lazily renders + embeds cache-busting."""
    if find_typst_binary() is None:
        pytest.skip("Typst CLI not available on host")

    client, settings, db = _build_test_app(tmp_path)
    project = db.create_project(
        ProjectCreate(
            title="Typst SVG Preview Project",
            topic="Evaluating central bank liquidity transmission mechanisms",
            target_word_count=1200,
            language="en",
        )
    )
    workspace = init_project_workspace(project.slug, workspaces_dir=settings.resolved_workspaces_dir)

    # Plant a secret file outside preview_dir to verify path traversal protection
    (workspace.output / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")

    # Legacy project scenario: `.typ` exists, `output/preview/` has NO `.svg` files yet
    workspace.final_essay_typ.write_text(
        '#set page(paper: "a4", margin: 2cm)\n'
        "= Monetary Policy Transmission\nFirst page.\n"
        "#pagebreak()\n= Empirical Findings\nSecond page.\n",
        encoding="utf-8",
    )
    assert list_preview_svg_files(workspace.preview_dir) == []

    # 3. Calling /preview/manifest should auto-render SVGs on first request
    t0 = time.perf_counter()
    manifest_resp = client.get(f"/api/projects/{project.id}/preview/manifest")
    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    assert manifest_resp.status_code == 200
    assert "no-cache" in manifest_resp.headers.get("cache-control", "").lower()

    manifest = manifest_resp.json()
    assert manifest["page_count"] == 2
    assert str(manifest["version"]).strip() != ""
    assert len(manifest["pages"]) == 2
    assert manifest["pages"][0].startswith(f"/api/projects/{project.id}/preview/pages/page-01.svg?v=")
    assert manifest["pages"][1].startswith(f"/api/projects/{project.id}/preview/pages/page-02.svg?v=")
    assert "pdf_url" in manifest
    assert isinstance(manifest["compile_ms"], int)
    assert elapsed_ms >= 0

    # 2. Serving page-01.svg returns 200 OK with image/svg+xml and Cache-Control: no-cache
    svg_resp = client.get(f"/api/projects/{project.id}/preview/pages/page-01.svg")
    assert svg_resp.status_code == 200
    assert "image/svg+xml" in svg_resp.headers.get("content-type", "").lower()
    assert "no-cache" in svg_resp.headers.get("cache-control", "").lower()
    assert "<svg" in svg_resp.text

    # Reject path traversal and invalid filenames with 400 or 404
    for bad_path in (
        f"/api/projects/{project.id}/preview/pages/../secret.txt",
        f"/api/projects/{project.id}/preview/pages/%2e%2e%2fsecret.txt",
        f"/api/projects/{project.id}/preview/pages/secret.txt",
        f"/api/projects/{project.id}/preview/pages/page-01.svg.txt",
        f"/api/projects/{project.id}/preview/pages/evil.svg",
    ):
        bad_resp = client.get(bad_path)
        assert bad_resp.status_code in (400, 404), f"Expected 400/404 for {bad_path}, got {bad_resp.status_code}"
        assert "TOP_SECRET" not in bad_resp.text

    # Also compile PDF + SVG in parallel and check pdf_url is populated
    pdf_proc, svg_proc, parallel_manifest = compile_typst_pdf_and_svg_sync(
        workspace.final_essay_typ,
        workspace.final_essay_pdf,
        workspace.preview_dir,
        root_dir=workspace.root,
        project_id=project.id,
    )
    assert pdf_proc.returncode == 0
    assert svg_proc.returncode == 0
    assert parallel_manifest["page_count"] == 2
    assert parallel_manifest["pdf_url"].startswith(f"/api/projects/{project.id}/export/pdf?v=")

    manifest_after = client.get(f"/api/projects/{project.id}/preview/manifest").json()
    assert manifest_after["pdf_url"].startswith(f"/api/projects/{project.id}/export/pdf?v=")


def test_editor_state_and_save_section_embed_preview_manifest(tmp_path: Path) -> None:
    """Verify /editor-state and /editor/save-section embed the Typst SVG preview manifest."""
    if find_typst_binary() is None:
        pytest.skip("Typst CLI not available on host")

    client, settings, db = _build_test_app(tmp_path)
    project = db.create_project(
        ProjectCreate(
            title="Inflation Dynamics Study",
            topic="Analyzing inflation expectations and policy rates",
            target_word_count=800,
            language="en",
        )
    )
    workspace = init_project_workspace(project.slug, workspaces_dir=settings.resolved_workspaces_dir)

    outline = Outline(
        title="Inflation Dynamics Study",
        sections=[
            OutlineSection(
                id="sec_01",
                title="Introduction",
                target_words=200,
            ),
        ],
    )
    workspace.outline_json.write_text(outline.model_dump_json(indent=2), encoding="utf-8")
    (workspace.drafts / "sec_01.md").write_text(
        "## Introduction\n\nCentral bank credibility anchors long-run inflation expectations across cycles.\n",
        encoding="utf-8",
    )

    save_resp = client.post(
        f"/api/projects/{project.id}/editor/save-section",
        json={
            "section_id": "sec_01",
            "markdown_content": "## Introduction\n\nMonetary policy tightening moderates core inflation persistence over four quarters.\n",
        },
    )
    assert save_resp.status_code == 200
    save_data = save_resp.json()
    assert save_data["ok"] is True
    assert "preview" in save_data
    assert save_data["preview"]["page_count"] >= 1
    assert save_data["preview"]["pages"][0].startswith(
        f"/api/projects/{project.id}/preview/pages/page-01.svg?v="
    )
    assert save_data["preview"]["pdf_url"].startswith(
        f"/api/projects/{project.id}/export/pdf?v="
    )

    editor_state = client.get(f"/api/projects/{project.id}/editor-state").json()
    assert "preview" in editor_state
    assert editor_state["preview"]["page_count"] >= 1
    assert editor_state["preview"]["pages"][0].startswith(
        f"/api/projects/{project.id}/preview/pages/page-01.svg?v="
    )


def test_html_removes_pdf_iframes_and_renders_typst_preview_viewer(tmp_path: Path) -> None:
    """4. Rendered HTML has zero PDF <iframe> tags in main preview and Split Editor, and uses TypstPreviewViewer."""
    client, _, _ = _build_test_app(tmp_path)
    resp = client.get("/")
    assert resp.status_code == 200
    html_doc = resp.text

    # No browser PDF iframe or embed elements anywhere in the document
    assert re.search(r"<\s*iframe\b", html_doc, re.IGNORECASE) is None
    assert re.search(r"<\s*embed\b", html_doc, re.IGNORECASE) is None
    assert "pdf-preview-iframe" not in html_doc
    assert "split-editor-pdf-iframe" not in html_doc

    # Reusable TypstPreviewViewer mounted in both Main Right Panel and Split Editor
    assert 'id="typst-preview-main"' in html_doc
    assert 'id="typst-preview-editor"' in html_doc
    assert "typstPreviewViewer(" in html_doc
    assert 'class="typst-page-img"' in html_doc
    assert 'loading="lazy"' in html_doc
    assert 'decoding="async"' in html_doc

    # Compact 40px toolbar controls in English
    assert 'id="pdf-preview-toolbar"' in html_doc
    assert 'id="split-editor-preview-toolbar"' in html_doc
    assert 'id="pdf-toolbar-expand-btn"' in html_doc
    assert 'id="pdf-toolbar-edit-document-btn"' in html_doc
    assert 'id="pdf-toolbar-refresh-btn"' in html_doc
    assert "Open PDF" in html_doc
    assert "Fit" in html_doc

    # Minimal geometric node-mesh empty state preserved
    assert 'id="pdf-empty-constellation"' in html_doc
    assert "No compiled document yet" in html_doc

    # Midnight Navy flat palette & expanded layout classes preserved
    assert "#07111e" in html_doc
    assert "#0c1829" in html_doc
    assert "#182940" in html_doc
    assert "#245b8f" in html_doc
    assert "#38a8d8" in html_doc
    assert "lg:min-w-[460px]" in html_doc
    assert "lg:min-w-[320px]" in html_doc
