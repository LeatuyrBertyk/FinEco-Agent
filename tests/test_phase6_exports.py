"""Phase 6 Verification Tests: LaTeX/Overleaf Export, Word (.docx) Export, and Export API Routes."""

from __future__ import annotations

import io
import json
import re
import sqlite3
import zipfile
from pathlib import Path
from typing import Any

import pytest
from docx import Document
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.config import Settings, WorkspacePaths, init_project_workspace
from app.database import Database
from app.main import DOCX_MIME_TYPE, create_app
from app.schemas.profile import ProfessorProfile
from app.schemas.project import Project, ProjectCreate, StageStatus
from app.services.exporters import (
    ensure_academic_reference_docx,
    export_docx,
    export_latex,
)


def _make_sample_png(width: int = 320, height: int = 200) -> bytes:
    img = Image.new("RGB", (width, height), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle([12, 12, width - 12, height - 12], outline=(20, 184, 166), width=5)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


SAMPLE_BIBTEX = """@inproceedings{Vaswani2017Attention,
  author = {Ashish Vaswani and Noam Shazeer},
  title = {{Attention Is All You Need}},
  year = {2017},
  booktitle = {NeurIPS},
  doi = {10.48550/arxiv.1706.03762}
}

@inproceedings{Dao2022FlashAttention,
  author = {Tri Dao and Daniel Y. Fu},
  title = {{FlashAttention: Fast and Memory-Efficient Exact Attention}},
  year = {2022},
  booktitle = {NeurIPS},
  doi = {10.48550/arxiv.2205.14135}
}
"""

SAMPLE_FINAL_MD = """# Phân tích Kiến trúc Transformer và Cơ chế Tự chú ý

## 1. Giới thiệu và Bối cảnh Nghiên cứu

Kiến trúc **Transformer** đã tạo nên *bước ngoặt* trong xử lý ngôn ngữ tự nhiên nhờ loại bỏ hoàn toàn cấu trúc hồi quy tuần tự [@Vaswani2017Attention]. Công thức chú ý tích vô hướng có tỷ lệ được biểu diễn bằng $Attention(Q,K,V) = \\text{softmax}(\\frac{QK^T}{\\sqrt{d_k}})V$.

![Sơ đồ kiến trúc Self-Attention trích xuất từ bài giảng](../assets/extracted/attention_diagram.png)

Các ưu điểm nổi bật bao gồm:

- Khả năng tính toán song song cao trên phần cứng GPU hiện đại.
- Độ dài đường dẫn trực tiếp giữa hai token bất kỳ trong chuỗi.

## 2. Tối ưu hóa Bộ nhớ với FlashAttention

Mặc dù hiệu quả về độ chính xác, cơ chế chú ý chuẩn chịu độ phức tạp bộ nhớ bậc hai. Thuật toán FlashAttention sử dụng kỹ thuật chia khối nhận thức I/O nhằm giảm đọc ghi bộ nhớ HBM [@Dao2022FlashAttention].

![Biểu đồ hiệu năng FlashAttention](../assets/generated/scaling_chart.png)

| Phương pháp | Độ phức tạp Bộ nhớ | Chính xác tuyệt đối |
| :--- | :---: | :---: |
| Standard Attention | $O(N^2)$ | Có |
| FlashAttention | $O(N)$ | Có |

## Tài liệu tham khảo

- [Vaswani2017Attention] Ashish Vaswani, Noam Shazeer (2017). *Attention Is All You Need*. DOI: 10.48550/arxiv.1706.03762.
- [Dao2022FlashAttention] Tri Dao, Daniel Y. Fu (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention*. DOI: 10.48550/arxiv.2205.14135.
"""


def _setup_phase6_workspace(
    tmp_path: Path,
) -> tuple[Settings, Database, Project, WorkspacePaths]:
    settings = Settings(
        GEMINI_API_KEY="test-key",
        WORKSPACES_DIR=tmp_path / "workspaces",
        DATABASE_PATH=tmp_path / "phase6_test.db",
    )
    db = Database(settings.resolved_database_path)
    db.init_db()

    project = db.create_project(
        ProjectCreate(
            title="Phân tích Kiến trúc Transformer",
            topic="Đánh giá cơ chế Self-Attention và FlashAttention",
            target_word_count=1500,
            language="vi",
        )
    )
    db.update_project_stage(project.id, StageStatus.EXPORTED)
    project = db.get_project(project.id)
    assert project is not None

    workspace = init_project_workspace(
        project.slug,
        workspaces_dir=settings.resolved_workspaces_dir,
    )
    workspace.references_bib.write_text(SAMPLE_BIBTEX, encoding="utf-8")
    workspace.final_essay_md.write_text(SAMPLE_FINAL_MD, encoding="utf-8")
    workspace.professor_profile_json.write_text(
        ProfessorProfile(citation_style="APA 7th").model_dump_json(indent=2),
        encoding="utf-8",
    )

    (workspace.assets_extracted / "attention_diagram.png").write_bytes(
        _make_sample_png(360, 220)
    )
    (workspace.assets_generated / "scaling_chart.png").write_bytes(
        _make_sample_png(300, 180)
    )
    return settings, db, project, workspace


# ---------------------------------------------------------------------------
# 1. LaTeX (.tex) & Overleaf Bundle (.zip) Verification
# ---------------------------------------------------------------------------


def test_export_latex_and_overleaf_bundle_pandoc_and_fallback(tmp_path: Path) -> None:
    settings, _db, project, workspace = _setup_phase6_workspace(tmp_path)

    # Primary flow (Pandoc if installed, else Python fallback)
    res_primary = export_latex(
        project=project,
        workspace=workspace,
        settings=settings,
        compile_pdf=False,
    )
    tex_path = Path(res_primary.tex_path)
    zip_path = Path(res_primary.bundle_zip_path)
    assert tex_path.is_file()
    assert zip_path.is_file()

    tex_content = tex_path.read_text(encoding="utf-8")
    assert r"\usepackage{fontspec}" in tex_content
    assert r"\usepackage{polyglossia}" in tex_content
    assert r"\usepackage{booktabs}" in tex_content
    assert r"\usepackage{graphicx}" in tex_content
    assert r"biblatex" in tex_content
    assert r"backend=biber" in tex_content
    assert r"\addbibresource{references.bib}" in tex_content
    assert "Phân tích Kiến trúc Transformer" in tex_content
    assert "../assets/" not in tex_content
    assert "assets/extracted/attention_diagram.png" in tex_content
    assert "assets/generated/scaling_chart.png" in tex_content
    assert "Vaswani2017Attention" in tex_content
    assert "Dao2022FlashAttention" in tex_content

    # Inspect Overleaf bundle contents and verify every referenced image exists in zip
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "main.tex" in names
        assert "references.bib" in names
        assert "assets/extracted/attention_diagram.png" in names
        assert "assets/generated/scaling_chart.png" in names

        main_tex = zf.read("main.tex").decode("utf-8")
        assert "../assets/" not in main_tex
        referenced_imgs = re.findall(
            r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", main_tex
        )
        assert len(referenced_imgs) == 2
        for img_ref in referenced_imgs:
            assert img_ref in names, f"Image path '{img_ref}' missing from Overleaf zip"

        bib_inside = zf.read("references.bib").decode("utf-8")
        assert "@inproceedings{Vaswani2017Attention," in bib_inside

    # Pure-Python fallback flow (when pandoc is missing)
    res_fallback = export_latex(
        project=project,
        workspace=workspace,
        settings=settings,
        compile_pdf=False,
        force_fallback=True,
    )
    assert res_fallback.engine == "python_fallback"
    fb_tex = Path(res_fallback.tex_path).read_text(encoding="utf-8")
    assert r"\section{1. Giới thiệu và Bối cảnh Nghiên cứu}" in fb_tex
    assert r"\textbf{Transformer}" in fb_tex
    assert r"\textit{bước ngoặt}" in fb_tex
    assert r"\begin{itemize}" in fb_tex
    assert r"\cite{Vaswani2017Attention}" in fb_tex
    assert r"\cite{Dao2022FlashAttention}" in fb_tex
    assert r"\begin{figure}[htbp]" in fb_tex
    assert (
        r"\includegraphics[width=0.82\textwidth]{assets/extracted/attention_diagram.png}"
        in fb_tex
    )
    assert r"\begin{tabular}" in fb_tex
    assert "../assets/" not in fb_tex

    # Optional XeLaTeX compile must never crash even if local TeX lacks packages
    res_xelatex = export_latex(
        project=project,
        workspace=workspace,
        settings=settings,
        compile_pdf=True,
        force_fallback=True,
    )
    assert Path(res_xelatex.tex_path).is_file()
    assert Path(res_xelatex.bundle_zip_path).is_file()
    if not res_xelatex.pdf_compiled:
        assert len(res_xelatex.warnings) >= 1


# ---------------------------------------------------------------------------
# 2. Word (.docx) Verification (Primary Pandoc + python-docx Fallback)
# ---------------------------------------------------------------------------


def test_export_docx_pandoc_primary_and_python_docx_fallback(tmp_path: Path) -> None:
    settings, _db, project, workspace = _setup_phase6_workspace(tmp_path)

    # Ensure auto-creation of reference style document
    ref_doc = ensure_academic_reference_docx(
        tmp_path / "academic_reference.docx", settings=settings
    )
    assert ref_doc.is_file()
    ref_opened = Document(str(ref_doc))
    assert ref_opened.styles["Normal"].font.name == "Times New Roman"
    assert round(ref_opened.styles["Normal"].font.size.pt) == 12

    # A. Primary flow (Pandoc + citeproc + reference-doc + embedded assets)
    res_primary = export_docx(
        project=project,
        workspace=workspace,
        reference_doc_path=ref_doc,
        settings=settings,
        force_fallback=False,
    )
    docx_path = Path(res_primary.docx_path)
    assert docx_path.is_file()
    assert docx_path.stat().st_size > 1000
    if res_primary.pandoc_available:
        assert res_primary.engine == "pandoc"

    opened_primary = Document(str(docx_path))
    all_text_primary = "\n".join(p.text for p in opened_primary.paragraphs)
    heading_texts_primary = [
        p.text
        for p in opened_primary.paragraphs
        if p.style is not None
        and ("Heading" in p.style.name or p.style.name == "Title")
    ]
    assert any("Transformer" in h or "Giới thiệu" in h for h in heading_texts_primary)
    assert "FlashAttention" in all_text_primary
    assert "Vaswani" in all_text_primary
    assert len(opened_primary.inline_shapes) == 2
    assert res_primary.images_embedded == 2

    # B. Fallback flow (`python-docx` when pandoc binary is absent)
    res_fallback = export_docx(
        project=project,
        workspace=workspace,
        reference_doc_path=ref_doc,
        settings=settings,
        force_fallback=True,
    )
    assert res_fallback.engine == "python_docx_fallback"
    assert Path(res_fallback.docx_path).is_file()

    opened_fb = Document(str(res_fallback.docx_path))
    all_text_fb = "\n".join(p.text for p in opened_fb.paragraphs)
    heading_texts_fb = [
        p.text
        for p in opened_fb.paragraphs
        if p.style is not None
        and ("Heading" in p.style.name or p.style.name == "Title")
    ]
    assert any("Phân tích Kiến trúc Transformer" in h for h in heading_texts_fb)
    assert any("Tối ưu hóa Bộ nhớ với FlashAttention" in h for h in heading_texts_fb)
    assert "Vaswani & Shazeer, 2017" in all_text_fb
    assert "Dao & Fu, 2022" in all_text_fb
    assert len(opened_fb.inline_shapes) == 2
    assert res_fallback.images_embedded == 2
    assert len(opened_fb.tables) == 1


# ---------------------------------------------------------------------------
# 3. SQLite Migration & Export API Routes
# ---------------------------------------------------------------------------


def test_sqlite_auto_migrates_legacy_projects_table(tmp_path: Path) -> None:
    legacy_db_path = tmp_path / "legacy_phase5.db"
    conn = sqlite3.connect(str(legacy_db_path))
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

    db = Database(legacy_db_path)
    db.init_db()

    with db.connect() as c:
        cols = {
            row["name"] for row in c.execute("PRAGMA table_info(projects)").fetchall()
        }
    assert "initial_prompt" in cols
    assert "failed_stage" in cols
    assert "strict_local_only" in cols


def test_export_api_routes_and_toolbar_ui(tmp_path: Path) -> None:
    settings, db, project, _workspace = _setup_phase6_workspace(tmp_path)
    app = create_app(settings=settings, db=db)

    with TestClient(app) as client:
        # Check UI renders compact 1-row export toolbar without removed Google Docs controls
        index_res = client.get("/")
        assert index_res.status_code == 200
        html_body = index_res.text
        assert "Export PDF" in html_body
        assert "Word (.docx)" in html_body
        assert "LaTeX (.tex)" in html_body
        assert "Overleaf Bundle (.zip)" in html_body
        assert "Google Docs" not in html_body

        # Check export endpoints: tex, latex_zip, docx
        tex_res = client.get(f"/api/projects/{project.id}/export/tex")
        assert tex_res.status_code == 200
        assert (
            "text/plain" in tex_res.headers["content-type"]
            or "tex" in tex_res.headers["content-type"]
        )
        assert r"\documentclass" in tex_res.text

        overleaf_res = client.get(f"/api/projects/{project.id}/export/latex_zip")
        assert overleaf_res.status_code == 200
        assert overleaf_res.headers["content-type"] == "application/zip"
        with zipfile.ZipFile(io.BytesIO(overleaf_res.content), "r") as zf:
            assert "main.tex" in zf.namelist()
            assert "references.bib" in zf.namelist()

        docx_res = client.get(f"/api/projects/{project.id}/export/docx")
        assert docx_res.status_code == 200
        assert docx_res.headers["content-type"] == DOCX_MIME_TYPE
        doc_from_api = Document(io.BytesIO(docx_res.content))
        assert len(doc_from_api.inline_shapes) == 2
