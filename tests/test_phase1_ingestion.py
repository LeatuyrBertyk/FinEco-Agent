"""Phase 1 Verification Tests: Schemas, Workspace Layout, SQLite FTS5 BM25, and PDF/PPTX Ingestion."""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib
import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.util import Inches

from app.config import Settings, init_project_workspace
from app.database import Database
from app.main import create_app
from app.schemas import (
    AssetCatalog,
    CriticIssue,
    CriticReport,
    DraftSection,
    ExecutionPlan,
    FileItem,
    Outline,
    OutlineSection,
    ProfessorProfile,
    ProjectCreate,
    RubricCriterion,
    StageStatus,
)
from app.services.ingestion import ingest_project


def _make_png_bytes(
    width: int, height: int, color: tuple[int, int, int], accent: tuple[int, int, int]
) -> bytes:
    """Create a deterministic in-memory PNG image of exact pixel dimensions."""
    img = Image.new("RGB", (width, height), color=color)
    draw = ImageDraw.Draw(img)
    draw.rectangle(
        [10, 10, max(12, width - 10), max(12, height - 10)], outline=accent, width=4
    )
    draw.line([(0, 0), (width - 1, height - 1)], fill=accent, width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _create_sample_pdf(pdf_path: Path) -> None:
    """Create a 2-page PDF with English + Vietnamese text, one large figure (>150px), and one tiny icon (<=150px)."""
    font_path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    assert font_path.exists(), (
        "Expected bundled DejaVuSans.ttf for UTF-8 Vietnamese PDF generation"
    )

    doc = pymupdf.open()

    # Page 1: English Transformer text + 320x240 chart image + 80x80 tiny logo
    page1 = doc.new_page(width=595, height=842)
    page1.insert_font(fontname="dejavu", fontfile=str(font_path))
    page1.insert_text(
        (50, 72),
        (
            "Chapter 1: Transformer Architecture and Scaled Dot-Product Attention.\n"
            "Multi-head self-attention allows sequence models to capture long-range\n"
            "contextual dependencies without recurrent bottlenecks."
        ),
        fontname="dejavu",
        fontsize=11,
    )
    large_pdf_img = _make_png_bytes(320, 240, color=(20, 40, 80), accent=(20, 184, 166))
    tiny_pdf_icon = _make_png_bytes(
        80, 80, color=(120, 120, 120), accent=(255, 255, 255)
    )
    page1.insert_image(pymupdf.Rect(50, 180, 370, 420), stream=large_pdf_img)
    page1.insert_image(pymupdf.Rect(450, 50, 530, 130), stream=tiny_pdf_icon)

    # Page 2: Vietnamese academic text
    page2 = doc.new_page(width=595, height=842)
    page2.insert_font(fontname="dejavu", fontfile=str(font_path))
    page2.insert_text(
        (50, 72),
        (
            "Chương 2: Cơ chế tự chú ý trong xử lý ngôn ngữ tự nhiên.\n"
            "Mô hình ngôn ngữ lớn tận dụng biểu diễn ngữ cảnh đa chiều để nâng cao\n"
            "độ chính xác trong tóm tắt và phân tích học thuật."
        ),
        fontname="dejavu",
        fontsize=11,
    )

    doc.save(str(pdf_path))
    doc.close()


def _create_sample_pptx(pptx_path: Path) -> None:
    """Create a 2-slide PPTX with bullets, speaker notes, table, one large image (>150px), and one tiny icon."""
    prs = Presentation()
    blank_layout = prs.slide_layouts[5]

    # Slide 1: Title, bullets, speaker notes, 400x300 diagram, 100x100 icon
    slide1 = prs.slides.add_slide(blank_layout)
    if slide1.shapes.title is not None:
        slide1.shapes.title.text = "Gradient Descent & Backpropagation"
    textbox = slide1.shapes.add_textbox(
        Inches(0.6), Inches(1.4), Inches(6.0), Inches(1.8)
    )
    tf = textbox.text_frame
    tf.text = "Học sâu và tối ưu hóa hàm mất mát bằng lan truyền ngược."
    p = tf.add_paragraph()
    p.text = "Residual skip connections stabilize deep gradient flow."

    notes = slide1.notes_slide.notes_text_frame
    notes.text = "Instructor note: emphasize vanishing gradient mitigation using residual connections."

    large_slide_img = _make_png_bytes(
        400, 300, color=(15, 23, 42), accent=(56, 189, 248)
    )
    tiny_slide_img = _make_png_bytes(
        100, 100, color=(90, 90, 90), accent=(200, 200, 200)
    )
    slide1.shapes.add_picture(
        io.BytesIO(large_slide_img), Inches(0.6), Inches(3.2), width=Inches(3.5)
    )
    slide1.shapes.add_picture(
        io.BytesIO(tiny_slide_img), Inches(7.5), Inches(0.5), width=Inches(0.8)
    )

    # Slide 2: Table + RAG / BM25 text
    slide2 = prs.slides.add_slide(blank_layout)
    if slide2.shapes.title is not None:
        slide2.shapes.title.text = "Local Knowledge Retrieval"
    table_shape = slide2.shapes.add_table(
        2, 2, Inches(0.6), Inches(1.6), Inches(7.5), Inches(1.8)
    )
    table = table_shape.table
    table.cell(0, 0).text = "Method"
    table.cell(0, 1).text = "Strength"
    table.cell(1, 0).text = "BM25 lexical ranking"
    table.cell(1, 1).text = "Deterministic exact-term retrieval in SQLite FTS5"

    prs.save(str(pptx_path))


@pytest.fixture()
def isolated_env(tmp_path: Path) -> tuple[Settings, Database]:
    """Provide an isolated Settings + initialized SQLite database per test."""
    workspaces_dir = tmp_path / "workspaces"
    db_path = tmp_path / "test_scholar_agent.db"
    settings = Settings(
        GEMINI_API_KEY="",
        WORKSPACES_DIR=workspaces_dir,
        DATABASE_PATH=db_path,
    )
    db = Database(db_path)
    db.init_db()
    return settings, db


def test_schemas_and_workspace_layout(isolated_env: tuple[Settings, Database]) -> None:
    """Verify all Pydantic contracts and Section 5 per-project directory creation."""
    settings, db = isolated_env

    project = db.create_project(
        ProjectCreate(
            title="Phân Tích Kiến Trúc Transformer",
            topic="Đánh giá cơ chế self-attention trong học sâu hiện đại",
            target_word_count=3000,
            language="vi",
        )
    )
    assert project.stage == StageStatus.INPUT
    assert project.slug == "phan-tich-kien-truc-transformer"

    workspace = init_project_workspace(
        project.slug, workspaces_dir=settings.resolved_workspaces_dir
    )
    for required_dir in (
        workspace.inputs,
        workspace.assets_extracted,
        workspace.assets_downloaded,
        workspace.assets_generated,
        workspace.state,
        workspace.drafts,
        workspace.output,
    ):
        assert required_dir.is_dir()
    assert workspace.references_bib.is_file()

    profile = ProfessorProfile(
        profile_name="Prof. Nguyen",
        citation_style="IEEE",
        tone="analytical_critical",
        rubric_criteria=[
            RubricCriterion(
                criterion="Theoretical Rigor",
                weight_percent=50,
                must_have_evidence="Slide definitions + peer-reviewed proofs",
            ),
            RubricCriterion(
                criterion="Empirical Evidence",
                weight_percent=50,
                must_have_evidence="Benchmark tables and ablation figures",
            ),
        ],
    )
    preset = db.save_profile_preset(profile)
    assert preset.profile.citation_style == "IEEE"

    plan = ExecutionPlan(
        core_concepts_from_slides=[
            {
                "concept": "Self-Attention",
                "source_file": "textbook_chapter1.pdf",
                "location_label": "Page 1",
            }
        ],
        external_research_queries=["transformer attention scaling laws"],
        visual_plan=[
            {
                "purpose": "Show attention diagram",
                "strategy": "reuse_from_slide",
                "details": "Reuse diagram from textbook Page 1",
            }
        ],
    )
    assert plan.visual_plan[0].strategy == "reuse_from_slide"

    outline = Outline(
        title="Transformer Analysis",
        sections=[
            OutlineSection(
                id="sec_01",
                title="Introduction",
                target_words=500,
                key_arguments=["Motivation behind parallel sequence modeling"],
                assigned_cite_keys=["Vaswani2017Attention"],
                assigned_figures=["assets/extracted/diagram.png"],
                rubric_mapping=["Theoretical Rigor"],
            )
        ],
    )
    assert outline.sections[0].id == "sec_01"

    draft = DraftSection(
        section_id="sec_01",
        title="Introduction",
        content_md="## Introduction\n\nTransformers replace recurrence with attention [@Vaswani2017Attention].",
        word_count=9,
    )
    report = CriticReport(
        section_id=draft.section_id,
        iteration=1,
        deterministic_passed=True,
        deterministic_errors=[],
        rubric_score=94,
        style_passed=True,
        issues=[
            CriticIssue(
                severity="warning",
                quote="Transformers replace recurrence",
                reason="Minor phrasing improvement possible",
                fix_instruction="Specify sequence length trade-offs briefly.",
            )
        ],
    )
    assert report.rubric_score == 94

    file_item = FileItem(
        filename="textbook_chapter1.pdf",
        file_type="pdf",
        size_bytes=1024,
        relative_path="inputs/textbook_chapter1.pdf",
    )
    db.add_project_file(project.id, file_item)
    reloaded = db.get_project(project.id)
    assert reloaded is not None
    assert len(reloaded.files) == 1
    assert reloaded.files[0].filename == "textbook_chapter1.pdf"


def test_pdf_pptx_ingestion_fts5_bm25_and_image_extraction(
    isolated_env: tuple[Settings, Database],
) -> None:
    """Generate PDF & PPTX with embedded images, ingest them, verify FTS5 BM25 snippets and extracted assets."""
    settings, db = isolated_env

    project = db.create_project(
        ProjectCreate(
            title="Deep Learning Survey",
            topic="Transformers, Backpropagation, and BM25 Retrieval",
            language="vi",
        )
    )
    workspace = init_project_workspace(
        project.slug, workspaces_dir=settings.resolved_workspaces_dir
    )

    pdf_path = workspace.inputs / "textbook_chapter1.pdf"
    pptx_path = workspace.inputs / "lecture_slides.pptx"
    md_path = workspace.inputs / "rubric_notes.md"

    _create_sample_pdf(pdf_path)
    _create_sample_pptx(pptx_path)
    md_path.write_text(
        "# Grading Rubric\n\nEssays must compare attention complexity against recurrent architectures.",
        encoding="utf-8",
    )

    result = ingest_project(
        project_id=project.id,
        project_slug=project.slug,
        db=db,
        workspaces_dir=settings.resolved_workspaces_dir,
        settings=settings,
        use_vision_captioning=False,
    )

    assert set(result.files_processed) == {
        "textbook_chapter1.pdf",
        "lecture_slides.pptx",
        "rubric_notes.md",
    }
    assert result.chunks_indexed == 5  # 2 PDF pages + 2 PPTX slides + 1 Markdown chunk

    # Verify extracted images (> 150x150px only; tiny 80x80 and 100x100 icons must be filtered out)
    extracted_files = sorted(workspace.assets_extracted.iterdir())
    assert len(extracted_files) == 2
    assert len(result.assets_extracted) == 2

    extracted_by_source = {
        asset.source_file: asset for asset in result.assets_extracted
    }
    assert "textbook_chapter1.pdf" in extracted_by_source
    assert "lecture_slides.pptx" in extracted_by_source
    assert extracted_by_source["textbook_chapter1.pdf"].location_label == "Page 1"
    assert extracted_by_source["lecture_slides.pptx"].location_label == "Slide 1"

    for asset in result.assets_extracted:
        disk_path = workspace.root / asset.relative_path
        assert disk_path.is_file()
        assert disk_path.parent == workspace.assets_extracted
        with Image.open(disk_path) as img:
            assert img.width > 150
            assert img.height > 150

    # Verify state/asset_catalog.json contract
    assert workspace.asset_catalog_json.is_file()
    catalog = AssetCatalog.model_validate_json(
        workspace.asset_catalog_json.read_text(encoding="utf-8")
    )
    assert catalog.project_id == project.id
    assert len(catalog.assets) == 2
    assert all(asset.description for asset in catalog.assets)

    # Verify SQLite FTS5 BM25 queries across PDF, PPTX speaker notes, PPTX tables, and Vietnamese text
    pdf_hits = db.search_document_chunks(
        project.id, "scaled dot-product attention", limit=3
    )
    assert len(pdf_hits) >= 1
    assert pdf_hits[0].source_file == "textbook_chapter1.pdf"
    assert pdf_hits[0].location_label == "Page 1"
    assert "<<" in pdf_hits[0].snippet and ">>" in pdf_hits[0].snippet
    assert pdf_hits[0].bm25_score < 0

    notes_hits = db.search_document_chunks(
        project.id, "vanishing gradient mitigation", limit=3
    )
    assert len(notes_hits) >= 1
    assert notes_hits[0].source_file == "lecture_slides.pptx"
    assert notes_hits[0].location_label == "Slide 1"
    assert "vanishing" in notes_hits[0].content.lower()

    table_hits = db.search_document_chunks(project.id, "BM25 lexical ranking", limit=3)
    assert len(table_hits) >= 1
    assert table_hits[0].source_file == "lecture_slides.pptx"
    assert table_hits[0].location_label == "Slide 2"

    vn_hits = db.search_document_chunks(project.id, "cơ chế tự chú ý", limit=3)
    assert len(vn_hits) >= 1
    assert vn_hits[0].source_file == "textbook_chapter1.pdf"
    assert vn_hits[0].location_label == "Page 2"

    vn_ascii_hits = db.search_document_chunks(project.id, "co che tu chu y", limit=3)
    assert len(vn_ascii_hits) >= 1
    assert vn_ascii_hits[0].source_file == "textbook_chapter1.pdf"
    assert vn_ascii_hits[0].location_label == "Page 2"

    # Verify project isolation in FTS5 search
    other_project = db.create_project(
        ProjectCreate(title="Other Project", topic="Unrelated essay", language="en")
    )
    db.insert_document_chunks(
        [
            (
                other_project.id,
                "secret.pdf",
                "Page 1",
                "scaled dot-product attention exclusive secret",
            )
        ]
    )
    isolated_hits = db.search_document_chunks(project.id, "exclusive secret", limit=5)
    assert isolated_hits == []

    # Verify re-ingestion is idempotent (no duplicate chunks)
    second_result = ingest_project(
        project_id=project.id,
        project_slug=project.slug,
        db=db,
        workspaces_dir=settings.resolved_workspaces_dir,
        settings=settings,
        use_vision_captioning=False,
    )
    assert second_result.chunks_indexed == 5
    assert len(db.list_project_chunks(project.id)) == 5


def test_minimal_fastapi_upload_ingest_and_search(
    isolated_env: tuple[Settings, Database],
    tmp_path: Path,
) -> None:
    """Verify minimal Phase 1 FastAPI endpoints end-to-end via TestClient."""
    settings, db = isolated_env
    app = create_app(settings=settings, db=db)

    sample_pdf = tmp_path / "sample.pdf"
    sample_pptx = tmp_path / "sample.pptx"
    _create_sample_pdf(sample_pdf)
    _create_sample_pptx(sample_pptx)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        created = client.post(
            "/api/projects",
            json={
                "title": "API Ingestion Test",
                "topic": "Testing Phase 1 endpoints",
                "language": "en",
            },
        )
        assert created.status_code == 201
        project_id = created.json()["id"]

        listed = client.get("/api/projects")
        assert listed.status_code == 200
        assert len(listed.json()) == 1

        upload = client.post(
            f"/api/projects/{project_id}/files",
            files=[
                ("files", ("sample.pdf", sample_pdf.read_bytes(), "application/pdf")),
                (
                    "files",
                    (
                        "sample.pptx",
                        sample_pptx.read_bytes(),
                        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                    ),
                ),
            ],
        )
        assert upload.status_code == 201
        assert len(upload.json()) == 2

        ingest = client.post(f"/api/projects/{project_id}/ingest")
        assert ingest.status_code == 200
        ingest_body = ingest.json()
        assert ingest_body["chunks_indexed"] == 4
        assert len(ingest_body["assets_extracted"]) == 2

        search = client.get(
            f"/api/projects/{project_id}/search",
            params={"q": "vanishing gradient mitigation", "limit": 3},
        )
        assert search.status_code == 200
        hits = search.json()
        assert len(hits) >= 1
        assert hits[0]["source_file"] == "sample.pptx"
        assert hits[0]["location_label"] == "Slide 1"

        deleted = client.delete(f"/api/projects/{project_id}/files/sample.pptx")
        assert deleted.status_code == 200
        after_delete = client.get(
            f"/api/projects/{project_id}/search",
            params={"q": "vanishing gradient mitigation", "limit": 3},
        )
        assert after_delete.status_code == 200
        assert after_delete.json() == []
