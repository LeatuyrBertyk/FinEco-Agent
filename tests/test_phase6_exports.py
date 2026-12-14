"""Phase 6 Verification Tests: LaTeX/Overleaf Export, Word (.docx) Export, and Google Docs Sync."""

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
from app.main import create_app
from app.schemas.profile import ProfessorProfile
from app.schemas.project import Project, ProjectCreate, StageStatus
from app.services.exporters import (
    ensure_academic_reference_docx,
    export_docx,
    export_latex,
)
from app.services.google_docs import (
    DOCX_MIME_TYPE,
    GOOGLE_DOC_MIME_TYPE,
    GoogleDocsService,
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
        SECRETS_DIR=tmp_path / ".secrets",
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


class _MockDriveRequest:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def execute(self) -> dict[str, Any]:
        return self._payload


class _MockDriveFilesResource:
    def __init__(self) -> None:
        self.create_calls: list[dict[str, Any]] = []
        self.update_calls: list[dict[str, Any]] = []
        self._counter = 0

    def create(
        self,
        *,
        body: dict[str, Any],
        media_body: Any,
        fields: str = "",
    ) -> _MockDriveRequest:
        self._counter += 1
        doc_id = f"mock-gdoc-{self._counter:03d}"
        doc_url = f"https://docs.google.com/document/d/{doc_id}/edit"
        self.create_calls.append(
            {
                "body": body,
                "media_body": media_body,
                "fields": fields,
                "doc_id": doc_id,
            }
        )
        return _MockDriveRequest({"id": doc_id, "webViewLink": doc_url})

    def update(
        self,
        *,
        fileId: str,
        body: dict[str, Any] | None = None,
        media_body: Any = None,
        fields: str = "",
    ) -> _MockDriveRequest:
        doc_url = f"https://docs.google.com/document/d/{fileId}/edit"
        self.update_calls.append(
            {
                "fileId": fileId,
                "body": body,
                "media_body": media_body,
                "fields": fields,
            }
        )
        return _MockDriveRequest({"id": fileId, "webViewLink": doc_url})


class _MockDriveAboutResource:
    def __init__(self, email: str = "scholar.tester@example.com") -> None:
        self._email = email

    def get(self, *, fields: str = "") -> _MockDriveRequest:
        return _MockDriveRequest({"user": {"emailAddress": self._email}})


class _MockDriveService:
    def __init__(self, email: str = "scholar.tester@example.com") -> None:
        self.files_resource = _MockDriveFilesResource()
        self.about_resource = _MockDriveAboutResource(email=email)

    def files(self) -> _MockDriveFilesResource:
        return self.files_resource

    def about(self) -> _MockDriveAboutResource:
        return self.about_resource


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
# 3. Google Docs Service (OAuth Status, SQLite Migration, Mock Create & Update)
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
    assert "google_doc_id" in cols
    assert "google_doc_url" in cols


def test_google_docs_sync_create_then_update_and_api_routes(tmp_path: Path) -> None:
    settings, db, project, workspace = _setup_phase6_workspace(tmp_path)
    mock_drive = _MockDriveService(email="researcher@university.edu")

    # 1. Missing credentials must return clean status instead of crashing
    gdocs_unconfigured = GoogleDocsService(settings=settings)
    status_missing = gdocs_unconfigured.get_status()
    assert status_missing.configured is False
    assert status_missing.connected is False
    assert status_missing.setup_instructions is not None
    assert "google_credentials.json" in status_missing.setup_instructions

    # 2. Configure mock credentials + token and inject mock Drive API factory
    settings.google_credentials_path.parent.mkdir(parents=True, exist_ok=True)
    settings.google_credentials_path.write_text(
        json.dumps(
            {
                "installed": {
                    "client_id": "test-client-id.apps.googleusercontent.com",
                    "client_secret": "test-secret",
                    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                    "token_uri": "https://oauth2.googleapis.com/token",
                    "redirect_uris": ["http://localhost:8000/api/auth/google/callback"],
                }
            }
        ),
        encoding="utf-8",
    )
    settings.google_token_path.write_text(
        json.dumps(
            {
                "token": "mock-access-token",
                "refresh_token": "mock-refresh-token",
                "token_uri": "https://oauth2.googleapis.com/token",
                "client_id": "test-client-id.apps.googleusercontent.com",
                "client_secret": "test-secret",
                "scopes": ["https://www.googleapis.com/auth/drive.file"],
                "expiry": "2099-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    gdocs_service = GoogleDocsService(
        settings=settings,
        drive_service_factory=lambda _creds: mock_drive,
    )
    app = create_app(
        settings=settings,
        db=db,
        google_docs_service=gdocs_service,
    )

    with TestClient(app) as client:
        # Check UI renders compact 1-row toolbar with new controls
        index_res = client.get("/")
        assert index_res.status_code == 200
        html_body = index_res.text
        assert "Export PDF" in html_body
        assert "Word (.docx)" in html_body
        assert "LaTeX (.tex)" in html_body
        assert "Overleaf Bundle (.zip)" in html_body
        assert "Connect Google Docs" in html_body
        assert "Sync to Docs" in html_body
        assert "Open Docs" in html_body

        # Check new export endpoints: tex, latex_zip, docx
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

        # Check Google OAuth status endpoint (configured + connected with mock token)
        auth_status_res = client.get("/api/auth/google/status")
        assert auth_status_res.status_code == 200
        auth_json = auth_status_res.json()
        assert auth_json["configured"] is True
        assert auth_json["connected"] is True
        assert auth_json["email"] == "researcher@university.edu"

        # First sync -> calls Drive API `files().create(...)` and persists to SQLite
        sync_1 = client.post(f"/api/projects/{project.id}/export/google-docs")
        assert sync_1.status_code == 200
        body_1 = sync_1.json()
        assert body_1["doc_id"] == "mock-gdoc-001"
        assert (
            body_1["doc_url"] == "https://docs.google.com/document/d/mock-gdoc-001/edit"
        )
        assert body_1["updated"] is False
        assert len(mock_drive.files_resource.create_calls) == 1
        assert len(mock_drive.files_resource.update_calls) == 0
        assert (
            mock_drive.files_resource.create_calls[0]["body"]["mimeType"]
            == GOOGLE_DOC_MIME_TYPE
        )
        assert (
            mock_drive.files_resource.create_calls[0]["body"]["name"] == project.title
        )

        # Verify SQLite persistence
        refreshed = db.get_project(project.id)
        assert refreshed is not None
        assert refreshed.google_doc_id == "mock-gdoc-001"
        assert (
            refreshed.google_doc_url
            == "https://docs.google.com/document/d/mock-gdoc-001/edit"
        )

        # Second sync -> calls Drive API `files().update(fileId=...)` (NO duplicate create!)
        sync_2 = client.post(f"/api/projects/{project.id}/export/google-docs")
        assert sync_2.status_code == 200
        body_2 = sync_2.json()
        assert body_2["doc_id"] == "mock-gdoc-001"
        assert (
            body_2["doc_url"] == "https://docs.google.com/document/d/mock-gdoc-001/edit"
        )
        assert body_2["updated"] is True
        assert len(mock_drive.files_resource.create_calls) == 1
        assert len(mock_drive.files_resource.update_calls) == 1
        assert mock_drive.files_resource.update_calls[0]["fileId"] == "mock-gdoc-001"

        # Explicit `create_new=true` -> creates a new Google Doc and updates SQLite pointer
        sync_3 = client.post(
            f"/api/projects/{project.id}/export/google-docs",
            json={"create_new": True},
        )
        assert sync_3.status_code == 200
        body_3 = sync_3.json()
        assert body_3["doc_id"] == "mock-gdoc-002"
        assert body_3["updated"] is False
        assert len(mock_drive.files_resource.create_calls) == 2

        # Disconnect removes local token
        disc = client.post("/api/auth/google/disconnect")
        assert disc.status_code == 200
        assert disc.json()["removed"] is True
        assert not settings.google_token_path.exists()
