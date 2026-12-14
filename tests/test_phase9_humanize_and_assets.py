"""Phase 9 tests: Vietnamese heading normalization, academic citations for local files,
instant zero-LLM figure replacement, prose humanization, and direct web draft editing.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import docx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.agents.writer import humanize_academic_prose
from app.config import Settings, init_project_workspace
from app.database import Database
from app.main import create_app
from app.schemas.pipeline import DraftSection, Outline, OutlineSection
from app.schemas.profile import ProfessorProfile
from app.schemas.project import AssetCatalog, AssetItem, Project
from app.services.compiler import assemble_markdown_essay
from app.services.exporters import export_docx, format_inline_citation_text
from app.services.ingestion import load_source_metadata
from app.services.validators import (
    sanitize_academic_markdown,
    normalize_vietnamese_heading_case,
    validate_markdown_draft,
)


def _make_valid_png_bytes(
    color: tuple[int, int, int] = (30, 64, 175),
    size: tuple[int, int] = (64, 48),
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


MINIMAL_PNG_BYTES = _make_valid_png_bytes((30, 64, 175), (64, 48))


class SpyZeroCallLLM:
    """Stub LLM that counts every invocation to assert 0-LLM guarantees."""

    def __init__(self, text_response: str | None = None) -> None:
        self.call_count = 0
        self.calls: list[dict[str, Any]] = []
        self.text_response = text_response

    async def generate_text(self, *args: Any, **kwargs: Any) -> str:
        self.call_count += 1
        self.calls.append({"method": "generate_text", "args": args, **kwargs})
        if self.text_response is not None:
            return self.text_response
        return str(args[0]) if args else str(kwargs.get("contents", ""))

    async def generate_structured(self, *args: Any, **kwargs: Any) -> Any:
        self.call_count += 1
        self.calls.append({"method": "generate_structured", "args": args, **kwargs})
        raise AssertionError("LLM should not have been called in zero-LLM flow!")


def _make_sample_pdf_bytes(
    *,
    author: str = "N. Gregory Mankiw",
    title: str = "Principles of Economics",
    year: str = "2021",
    body_text: str = "Chapter 2: Thinking Like an Economist. Production Possibilities Frontier (PPF).",
) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), f"{title}\n{author} ({year})\n\n{body_text}")
    doc.set_metadata(
        {
            "author": author,
            "title": title,
            "creationDate": f"D:{year}0501120000Z",
            "subject": "Cengage Learning",
        }
    )
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_test_app(
    tmp_path: Path, *, llm_client: Any = None
) -> tuple[TestClient, Settings, Database]:
    workspaces_dir = tmp_path / "workspaces"
    workspaces_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "scholaragent_test.db"
    settings = Settings(
        _env_file=None,
        database_path=db_path,
        workspaces_dir=workspaces_dir,
        gemini_api_key="",
        gemini_api_keys="",
        openai_compat_base_url="",
        openai_compat_api_key="",
    )
    db = Database(db_path)
    db.init_db()
    app = create_app(settings=settings, db=db, llm_client=llm_client)
    return TestClient(app), settings, db


# ---------------------------------------------------------------------------
# 1. Vietnamese Heading Capitalization Normalization
# ---------------------------------------------------------------------------


def test_vietnamese_heading_normalization_preserves_acronyms_and_proper_nouns() -> None:
    """Verify exact sentence-case normalization while protecting proper nouns and acronyms."""
    # Exact required cases from specification
    assert (
        normalize_vietnamese_heading_case("## 1. Đường Giới Hạn Sản Xuất (PPF)")
        == "## 1. Đường giới hạn sản xuất (PPF)"
    )
    assert (
        normalize_vietnamese_heading_case(
            "## 2. đường phillips và lạm phát tại việt nam"
        )
        == "## 2. Đường Phillips và lạm phát tại Việt Nam"
    )
    assert (
        normalize_vietnamese_heading_case("## 3. Đường Phillips trong ngắn hạn (GDP)")
        == "## 3. Đường Phillips trong ngắn hạn (GDP)"
    )

    # Additional real-world edge cases
    assert (
        normalize_vietnamese_heading_case(
            "### 1.2. Mối Quan Hệ Giữa Đường Phillips Và Lạm Phát Tại Việt Nam (CPI)"
        )
        == "### 1.2. Mối quan hệ giữa đường Phillips và lạm phát tại Việt Nam (CPI)"
    )
    assert (
        normalize_vietnamese_heading_case(
            "### 2.1. mô hình tăng trưởng solow và cân bằng is-lm tại đông nam á"
        )
        == "### 2.1. Mô hình tăng trưởng Solow và cân bằng IS-LM tại Đông Nam Á"
    )
    assert (
        normalize_vietnamese_heading_case(
            "## 4. Tác Động Của COVID-19 Đến FDI Tại Hà Nội Và Đà Nẵng"
        )
        == "## 4. Tác động của COVID-19 đến FDI tại Hà Nội và Đà Nẵng"
    )
    # Must NOT mistakenly capitalize "mỹ" inside compound "thẩm mỹ"
    assert (
        normalize_vietnamese_heading_case("## 5. Kinh Tế Mỹ Và Thẩm Mỹ Đô Thị")
        == "## 5. Kinh tế Mỹ và thẩm mỹ đô thị"
    )

    # Full markdown document heading pass should leave prose untouched
    md_doc = (
        "## 1. Đường Giới Hạn Sản Xuất (PPF)\n\n"
        "Đoạn văn giữ nguyên Đường Phillips và (GDP).\n\n"
        "## 2. đường phillips và lạm phát tại việt nam\n"
    )
    normalized_doc = sanitize_academic_markdown(md_doc)
    assert "## 1. Đường giới hạn sản xuất (PPF)" in normalized_doc
    assert "## 2. Đường Phillips và lạm phát tại Việt Nam" in normalized_doc
    assert "Đoạn văn giữ nguyên Đường Phillips và (GDP)." in normalized_doc


# ---------------------------------------------------------------------------
# 2. Local Source Metadata Extraction, BibTeX Sync & Academic Citation Rendering
# ---------------------------------------------------------------------------


def test_local_pdf_upload_metadata_bibtex_and_academic_citation_rendering(
    tmp_path: Path,
) -> None:
    """Uploading a PDF populates source_metadata.json + references.bib and renders [@Key, tr. 18] cleanly."""
    spy_llm = SpyZeroCallLLM()
    client, settings, db = _make_test_app(tmp_path, llm_client=spy_llm)

    # Create a Vietnamese economics project
    create_resp = client.post(
        "/api/projects",
        json={
            "title": "Phân tích đường giới hạn sản xuất",
            "topic": "Đường giới hạn sản xuất (PPF) và chi phí cơ hội",
            "language": "vi",
            "target_word_count": 1200,
        },
    )
    assert create_resp.status_code == 201
    project = create_resp.json()
    project_id = project["id"]
    workspace = init_project_workspace(
        project["slug"], workspaces_dir=settings.resolved_workspaces_dir
    )

    # Upload a PDF with complete embedded metadata -> 0 LLM calls needed!
    pdf_bytes = _make_sample_pdf_bytes(
        author="N. Gregory Mankiw",
        title="Principles of Economics",
        year="2021",
    )
    upload_resp = client.post(
        f"/api/projects/{project_id}/files",
        files={"files": ("main.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    assert upload_resp.status_code == 201
    assert spy_llm.call_count == 0

    # Verify state/source_metadata.json & references.bib were populated
    meta_map = load_source_metadata(workspace)
    assert "main.pdf" in meta_map
    meta = meta_map["main.pdf"]
    assert meta.cite_key == "Mankiw2021"
    assert "Mankiw" in meta.authors
    assert meta.year == "2021"
    assert meta.title == "Principles of Economics"

    bib_text = workspace.references_bib.read_text(encoding="utf-8")
    assert "@book{Mankiw2021" in bib_text or "@article{Mankiw2021" in bib_text
    assert "Principles of Economics" in bib_text

    # Verify GET and PUT metadata endpoints update both JSON & BibTeX
    get_meta = client.get(f"/api/projects/{project_id}/sources/main.pdf/metadata")
    assert get_meta.status_code == 200
    assert get_meta.json()["cite_key"] == "Mankiw2021"

    put_meta = client.put(
        f"/api/projects/{project_id}/sources/main.pdf/metadata",
        json={
            "authors": "N. Gregory Mankiw",
            "year": "2021",
            "title": "Principles of Economics (9th Edition)",
            "publisher_or_journal": "Cengage Learning",
            "source_type": "book",
            "cite_key": "Mankiw2021",
        },
    )
    assert put_meta.status_code == 200
    assert put_meta.json()["publisher_or_journal"] == "Cengage Learning"
    assert "Cengage Learning" in workspace.references_bib.read_text(encoding="utf-8")

    # Verify validator blocks raw filename citations like [main.pdf, Page 18]
    bad_draft = (
        "## 1. Khái niệm\n\nĐường PPF thể hiện giới hạn sản xuất [main.pdf, Page 18]."
    )
    bad_result = validate_markdown_draft(
        bad_draft,
        workspace,
    )
    assert not bad_result.passed
    assert any("main.pdf" in err for err in bad_result.errors)

    good_draft = (
        "## 1. Đường giới hạn sản xuất (PPF)\n\n"
        "Đường giới hạn sản xuất (PPF) phản ánh sự đánh đổi nguồn lực trong nền kinh tế "
        "theo phân tích kinh điển [@Mankiw2021, tr. 18].\n"
    )
    good_result = validate_markdown_draft(
        good_draft,
        workspace,
    )
    assert good_result.passed, good_result.errors

    # Verify APA 7th & IEEE inline citation formatting directly
    bib_entries = {
        "Mankiw2021": {
            "cite_key": "Mankiw2021",
            "author": "N. Gregory Mankiw",
            "year": "2021",
            "title": "Principles of Economics (9th Edition)",
        }
    }
    assert (
        format_inline_citation_text(
            "[@Mankiw2021, tr. 18]",
            bib_entries_by_key=bib_entries,
            citation_style="APA 7th",
        )
        == "(Mankiw, 2021, tr. 18)"
    )
    assert (
        format_inline_citation_text(
            "[@Mankiw2021, tr. 18]",
            bib_entries_by_key=bib_entries,
            citation_style="IEEE",
            ieee_index_map={"Mankiw2021": 1},
        )
        == "[1, tr. 18]"
    )

    # Assemble essay + verify Document View preview HTML + DOCX export
    outline = Outline(
        title=project["title"],
        sections=[
            OutlineSection(
                id="sec_1",
                title="Đường giới hạn sản xuất (PPF)",
                target_words=300,
                assigned_cite_keys=["Mankiw2021"],
            )
        ],
    )
    workspace.outline_json.write_text(
        outline.model_dump_json(indent=2), encoding="utf-8"
    )
    (workspace.drafts / "sec_1.md").write_text(good_draft, encoding="utf-8")

    proj_obj = db.get_project(project_id)
    assert proj_obj is not None
    profile = ProfessorProfile(citation_style="APA 7th")
    workspace.professor_profile_json.write_text(
        profile.model_dump_json(indent=2), encoding="utf-8"
    )

    assemble_markdown_essay(
        project=proj_obj,
        outline=outline,
        drafts=[
            DraftSection(
                section_id="sec_1",
                title="Đường giới hạn sản xuất (PPF)",
                content_md=good_draft,
                word_count=25,
            )
        ],
        research_notes=[],
        workspace=workspace,
        profile=profile,
    )

    final_md = workspace.final_essay_md.read_text(encoding="utf-8")
    assert "Tài liệu tham khảo" in final_md
    assert "Mankiw" in final_md
    assert "Principles of Economics (9th Edition)" in final_md
    assert "[main.pdf, Page 18]" not in final_md

    # Document View preview HTML must format [@Mankiw2021, tr. 18] -> (Mankiw, 2021, tr. 18)
    preview_resp = client.get(f"/api/projects/{project_id}/preview-html")
    assert preview_resp.status_code == 200
    assert "(Mankiw, 2021, tr. 18)" in preview_resp.text
    assert "[main.pdf, Page 18]" not in preview_resp.text

    # DOCX export must also format citation cleanly and contain Mankiw in References
    docx_result = export_docx(
        project=proj_obj,
        workspace=workspace,
        profile=profile,
        settings=settings,
    )
    assert Path(docx_result.docx_path).is_file()
    doc_obj = docx.Document(docx_result.docx_path)
    full_docx_text = "\n".join(p.text for p in doc_obj.paragraphs)
    assert "(Mankiw, 2021, tr. 18)" in full_docx_text
    assert "[main.pdf, Page 18]" not in full_docx_text
    assert "Mankiw" in full_docx_text


# ---------------------------------------------------------------------------
# 3. Instant Zero-LLM Manual Figure Replacement
# ---------------------------------------------------------------------------


def test_replace_figure_updates_outline_drafts_and_final_essay_with_zero_llm_calls(
    tmp_path: Path,
) -> None:
    """POST /api/projects/{id}/figures/replace updates catalog, outline, drafts, and outputs with 0 LLM calls."""
    spy_llm = SpyZeroCallLLM()
    client, settings, _db = _make_test_app(tmp_path, llm_client=spy_llm)

    create_resp = client.post(
        "/api/projects",
        json={
            "title": "Mô hình PPF",
            "topic": "Phân tích đường giới hạn sản xuất PPF",
            "language": "vi",
            "target_word_count": 800,
        },
    )
    assert create_resp.status_code == 201
    project = create_resp.json()
    project_id = project["id"]
    workspace = init_project_workspace(
        project["slug"], workspaces_dir=settings.resolved_workspaces_dir
    )

    # Seed existing generated chart + asset_catalog + outline + draft
    old_rel = "assets/charts/ppf_chart.png"
    old_file = workspace.root / old_rel
    old_file.parent.mkdir(parents=True, exist_ok=True)
    old_file.write_bytes(MINIMAL_PNG_BYTES)

    catalog = AssetCatalog(
        project_id=project_id,
        assets=[
            AssetItem(
                filename="ppf_chart.png",
                relative_path=old_rel,
                category="generated",
                source_file="script.py",
                location_label="Generated Chart",
                description="Đường PPF ban đầu",
            )
        ],
    )
    workspace.asset_catalog_json.write_text(
        catalog.model_dump_json(indent=2), encoding="utf-8"
    )

    outline = Outline(
        title=project["title"],
        sections=[
            OutlineSection(
                id="sec_1",
                title="Đường giới hạn sản xuất (PPF)",
                target_words=300,
                assigned_figures=[old_rel],
            )
        ],
    )
    workspace.outline_json.write_text(
        outline.model_dump_json(indent=2), encoding="utf-8"
    )

    initial_draft = (
        "## 1. Đường giới hạn sản xuất (PPF)\n\n"
        "Biểu đồ dưới đây minh họa đường PPF.\n\n"
        "![Hình 1: Đường giới hạn sản xuất](../assets/charts/ppf_chart.png)\n"
    )
    (workspace.drafts / "sec_1.md").write_text(initial_draft, encoding="utf-8")

    # Replace figure via endpoint with a valid manually edited PNG
    custom_bytes = _make_valid_png_bytes((220, 38, 38), (96, 64))
    resp = client.post(
        f"/api/projects/{project_id}/figures/replace",
        data={"old_figure_path": old_rel},
        files={"file": ("ppf_edited.png", io.BytesIO(custom_bytes), "image/png")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "replaced"
    new_rel = body["new_figure_path"]
    assert new_rel.startswith("assets/custom/")
    assert (workspace.root / new_rel).is_file()
    assert (workspace.root / new_rel).read_bytes() == custom_bytes
    assert (workspace.output / new_rel).is_file()

    # Verify asset_catalog.json updated
    updated_catalog = json.loads(
        workspace.asset_catalog_json.read_text(encoding="utf-8")
    )
    assert any(a["relative_path"] == new_rel for a in updated_catalog["assets"])
    assert not any(a["relative_path"] == old_rel for a in updated_catalog["assets"])

    # Verify outline.json updated
    updated_outline = json.loads(workspace.outline_json.read_text(encoding="utf-8"))
    assert updated_outline["sections"][0]["assigned_figures"] == [new_rel]

    # Verify drafts/sec_1.md updated
    updated_draft = (workspace.drafts / "sec_1.md").read_text(encoding="utf-8")
    assert f"../{new_rel}" in updated_draft
    assert "assets/charts/ppf_chart.png" not in updated_draft

    # Verify output/final_essay.md & output/final_essay.docx updated automatically
    assert workspace.final_essay_md.is_file()
    final_md = workspace.final_essay_md.read_text(encoding="utf-8")
    assert new_rel in final_md
    assert "assets/charts/ppf_chart.png" not in final_md
    assert workspace.final_essay_docx.is_file()

    # Strictly ZERO LLM calls!
    assert spy_llm.call_count == 0


# ---------------------------------------------------------------------------
# 4. Direct Chapter Markdown Editing on Web (0 LLM Calls)
# ---------------------------------------------------------------------------


def test_put_draft_section_saves_manual_edits_and_recompiles_exports(
    tmp_path: Path,
) -> None:
    """PUT /api/projects/{id}/drafts/{section_id} persists manual edits and rebuilds MD/DOCX/Preview with 0 LLM calls."""
    spy_llm = SpyZeroCallLLM()
    client, settings, _db = _make_test_app(tmp_path, llm_client=spy_llm)

    create_resp = client.post(
        "/api/projects",
        json={
            "title": "Lạm phát và đường Phillips",
            "topic": "Phân tích đường Phillips tại Việt Nam",
            "language": "vi",
            "target_word_count": 800,
        },
    )
    assert create_resp.status_code == 201
    project = create_resp.json()
    project_id = project["id"]
    workspace = init_project_workspace(
        project["slug"], workspaces_dir=settings.resolved_workspaces_dir
    )

    outline = Outline(
        title=project["title"],
        sections=[
            OutlineSection(
                id="sec_1",
                title="Đường Phillips trong ngắn hạn",
                target_words=300,
            )
        ],
    )
    workspace.outline_json.write_text(
        outline.model_dump_json(indent=2), encoding="utf-8"
    )
    (workspace.drafts / "sec_1.md").write_text(
        "## 1. Đường Phillips trong ngắn hạn\n\nNội dung nháp ban đầu.\n",
        encoding="utf-8",
    )

    edited_md = (
        "## 1. Đường Phillips trong ngắn hạn\n\n"
        "Lạm phát tăng nhanh khi thất nghiệp giảm sâu. Câu văn này đã được người dùng tự biên tập "
        "trực tiếp trên giao diện Web để tạo giọng văn sắc bén và tự nhiên hơn."
    )
    resp = client.put(
        f"/api/projects/{project_id}/drafts/sec_1",
        json={"content_md": edited_md},
    )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["status"] == "saved"
    assert payload["section_id"] == "sec_1"
    assert payload["rebuilt"]["md"] is True
    assert payload["rebuilt"]["docx"] is True

    # Verify disk draft, final_essay.md, DOCX, and preview HTML
    assert "người dùng tự biên tập" in (workspace.drafts / "sec_1.md").read_text(
        encoding="utf-8"
    )
    assert "người dùng tự biên tập" in workspace.final_essay_md.read_text(
        encoding="utf-8"
    )

    preview_resp = client.get(f"/api/projects/{project_id}/preview-html")
    assert preview_resp.status_code == 200
    assert "người dùng tự biên tập" in preview_resp.text

    doc_obj = docx.Document(str(workspace.final_essay_docx))
    docx_text = "\n".join(p.text for p in doc_obj.paragraphs)
    assert "người dùng tự biên tập" in docx_text

    # Strictly ZERO LLM calls!
    assert spy_llm.call_count == 0


# ---------------------------------------------------------------------------
# 5. Prose Humanization Guardrails & Burstiness Post-Processing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_humanize_academic_prose_preserves_integrity_and_rejects_corrupted_rewrites() -> (
    None
):
    """`humanize_academic_prose` accepts rhythm improvements with intact citations/numbers/math and rejects drops."""
    original_md = (
        "## 1. Đường Phillips trong ngắn hạn\n\n"
        "Dữ liệu kinh tế vĩ mô cho thấy tỷ lệ lạm phát đạt 4.2% trong năm 2024 [@Mankiw2021, tr. 18]. "
        "Độ dốc đường Phillips tuân theo phương trình $\\pi_t = \\pi_t^e - \\beta(u_t - u_n)$. "
        "Nhìn chung, điều này cho thấy chính sách tiền tệ cần thận trọng.\n\n"
        "![Hình 1: Đường Phillips](../assets/charts/phillips.png)\n"
    )

    improved_md = (
        "## 1. Đường Phillips trong ngắn hạn\n\n"
        "Lạm phát năm 2024 chạm mốc 4.2% [@Mankiw2021, tr. 18]. "
        "Khi đặt con số này vào phương trình $\\pi_t = \\pi_t^e - \\beta(u_t - u_n)$, "
        "độ nhạy của giá cả trước khoảng trống thất nghiệp lộ rõ áp lực buộc ngân hàng trung ương phải hành động dứt khoát.\n\n"
        "![Hình 1: Đường Phillips](../assets/charts/phillips.png)\n"
    )

    dummy_project = Project(
        id="proj_hum",
        slug="proj-hum",
        title="Đường Phillips",
        topic="Lạm phát và thất nghiệp",
        language="vi",
    )
    dummy_profile = ProfessorProfile()
    dummy_section = OutlineSection(
        id="sec_1",
        title="Đường Phillips trong ngắn hạn",
        target_words=200,
    )

    # Case A: Clean humanization preserving all citations, numbers, math, and image path
    good_llm = SpyZeroCallLLM(text_response=improved_md)
    result_good = await humanize_academic_prose(
        original_md,
        llm=good_llm,
        project=dummy_project,
        profile=dummy_profile,
        section=dummy_section,
    )
    assert good_llm.call_count == 1
    assert "chạm mốc 4.2%" in result_good
    assert "[@Mankiw2021, tr. 18]" in result_good
    assert "../assets/charts/phillips.png" in result_good

    # Case B: Unsafe rewrite that drops the citation -> MUST fall back to original_md
    corrupted_md = (
        "## 1. Đường Phillips trong ngắn hạn\n\n"
        "Lạm phát năm 2024 chạm mốc 4.2%. "
        "Phương trình $\\pi_t = \\pi_t^e - \\beta(u_t - u_n)$ cho thấy áp lực giá cả rất lớn.\n\n"
        "![Hình 1: Đường Phillips](../assets/charts/phillips.png)\n"
    )
    bad_llm = SpyZeroCallLLM(text_response=corrupted_md)
    result_fallback = await humanize_academic_prose(
        original_md,
        llm=bad_llm,
        project=dummy_project,
        profile=dummy_profile,
        section=dummy_section,
    )
    assert result_fallback == original_md
