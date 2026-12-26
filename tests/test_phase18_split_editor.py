"""Phase 18 Tests: Fullscreen 2-Column Split Editor APIs, Auto-Skill Hook, Citation-Safe AI Refinement & UI."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

import app.main as main_module
from app.agents.outliner import save_outline
from app.agents.writer import save_draft_section
from app.config import Settings, init_project_workspace
from app.database import Database
from app.main import create_app
from app.schemas.pipeline import Outline, OutlineSection
from app.schemas.profile import ProfessorProfile
from app.schemas.project import AssetCatalog, AssetItem, ProjectCreate
from app.services.visual_agent import save_asset_catalog


def _make_png_bytes(width: int = 120, height: int = 80, color: tuple[int, int, int] = (40, 90, 160)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=color)
    img.save(buf, format="PNG")
    return buf.getvalue()


def _setup_editor_project(tmp_path: Path) -> tuple[Settings, Database, Any, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    ws_dir = tmp_path / "workspaces"
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        base_dir=repo_root,
        workspaces_dir=ws_dir,
        runs_dir=tmp_path / "runs",
        skills_dir=skills_dir,
        database_path=tmp_path / "test_phase18.db",
        gemini_api_key="test-key",
    )
    db = Database(settings.resolved_database_path)
    db.init_db()
    project = db.create_project(
        ProjectCreate(
            title="Phân tích đường Phillips và chính sách tiền tệ",
            topic="Đánh đổi giữa lạm phát và thất nghiệp theo đường Phillips",
            initial_prompt="Phân tích đường Phillips và tác động chính sách tiền tệ Việt Nam",
            language="vi",
            target_word_count=1500,
        )
    )
    workspace = init_project_workspace(project.slug, workspaces_dir=ws_dir)

    profile = ProfessorProfile(
        profile_name="Kinh tế học vĩ mô (APA 7th)",
        domain_mode="economics_business",
        citation_style="APA 7th",
        voice_sample="Phân tích cần ngắn gọn, lập luận nhân quả chặt chẽ và tránh sáo ngữ.",
    )
    workspace.professor_profile_json.write_text(
        profile.model_dump_json(indent=2),
        encoding="utf-8",
    )

    workspace.references_bib.write_text(
        "@book{Mankiw2021,\n"
        "  author = {N. Gregory Mankiw},\n"
        "  title = {Principles of Macroeconomics},\n"
        "  year = {2021},\n"
        "  publisher = {Cengage Learning}\n"
        "}\n\n"
        "@report{SBV2024Report,\n"
        "  author = {Ngân hàng Nhà nước Việt Nam},\n"
        "  title = {Báo cáo thường niên 2024},\n"
        "  year = {2024},\n"
        "  institution = {SBV}\n"
        "}\n",
        encoding="utf-8",
    )

    outline = Outline(
        title="Phân tích đường Phillips và chính sách tiền tệ",
        sections=[
            OutlineSection(
                id="sec_01",
                title="Đường Phillips và chính sách tiền tệ",
                target_words=60,
                key_arguments=["Mối quan hệ nghịch biến giữa lạm phát và thất nghiệp ngắn hạn"],
                assigned_cite_keys=["Mankiw2021"],
            ),
            OutlineSection(
                id="sec_02",
                title="Thực tiễn điều hành chính sách tại Việt Nam",
                target_words=60,
                key_arguments=["Tác động lãi suất điều hành tới CPI"],
                assigned_cite_keys=["SBV2024Report"],
            ),
        ],
    )
    save_outline(workspace, outline)

    save_draft_section(
        workspace,
        "sec_01",
        (
            "## Đường Phillips và chính sách tiền tệ\n\n"
            "Trong ngắn hạn, chính sách tiền tệ mở rộng làm giảm tỷ lệ thất nghiệp — "
            "nhưng đồng thời đẩy áp lực lạm phát tăng lên [@Mankiw2021, tr. 18]."
        ),
    )
    save_draft_section(
        workspace,
        "sec_02",
        (
            "## Thực tiễn điều hành chính sách tại Việt Nam\n\n"
            "Ngân hàng Nhà nước kiểm soát lạm phát bình quân dưới ngưỡng mục tiêu [@SBV2024Report]."
        ),
    )

    # Seed one figure in assets/generated/
    fig_path = workspace.assets_generated / "phillips_curve.png"
    fig_path.write_bytes(_make_png_bytes())
    save_asset_catalog(
        workspace,
        AssetCatalog(
            project_id=project.id,
            assets=[
                AssetItem(
                    filename="phillips_curve.png",
                    source_file="quant_chart",
                    location_label="Figure 1",
                    description="Biểu đồ Đường Phillips ngắn hạn",
                    category="generated",
                    relative_path="assets/generated/phillips_curve.png",
                    width=120,
                    height=80,
                )
            ],
        ),
    )

    return settings, db, project, workspace


def test_editor_state_returns_sections_citations_and_figures(tmp_path: Path) -> None:
    """1. GET /api/projects/{id}/editor-state returns all sections, citations from references.bib, and figures."""
    settings, db, project, _workspace = _setup_editor_project(tmp_path)
    app = create_app(settings=settings, db=db)

    with TestClient(app) as client:
        resp = client.get(f"/api/projects/{project.id}/editor-state")
        assert resp.status_code == 200
        data = resp.json()

        assert data["project_id"] == project.id
        assert len(data["sections"]) == 2

        sec1 = data["sections"][0]
        assert sec1["section_id"] == "sec_01"
        assert sec1["title"] == "Đường Phillips và chính sách tiền tệ"
        assert "[@Mankiw2021, tr. 18]" in sec1["markdown_content"]
        assert sec1["target_words"] == 60
        assert sec1["actual_words"] > 10

        sec2 = data["sections"][1]
        assert sec2["section_id"] == "sec_02"
        assert "[@SBV2024Report]" in sec2["markdown_content"]

        cite_keys = {c["cite_key"] for c in data["citations"]}
        assert cite_keys == {"Mankiw2021", "SBV2024Report"}
        mankiw = next(c for c in data["citations"] if c["cite_key"] == "Mankiw2021")
        assert mankiw["year"] == "2021"
        assert "Mankiw" in mankiw["author"]
        assert "Macroeconomics" in mankiw["title"]

        assert len(data["figures"]) == 1
        assert data["figures"][0]["relative_path"] == "assets/generated/phillips_curve.png"
        assert data["figures"][0]["url"].startswith(f"/api/projects/{project.id}/assets/")


def test_editor_save_section_persists_verifies_recompiles_and_triggers_skill_extraction(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """2. POST /api/projects/{id}/editor/save-section writes drafts/{id}.md, updates actual_words,
    recompiles output/final_essay.md, and triggers background extract_skill_from_edit."""
    settings, db, project, workspace = _setup_editor_project(tmp_path)

    captured_calls: list[dict[str, Any]] = []
    real_extract = main_module.extract_skill_from_edit

    def _spy_extract_skill_from_edit(
        before_text: str,
        after_text: str,
        context: dict[str, Any] | None = None,
    ) -> Any:
        captured_calls.append(
            {
                "before_text": before_text,
                "after_text": after_text,
                "context": context,
            }
        )
        return real_extract(before_text, after_text, context)

    monkeypatch.setattr(
        main_module, "extract_skill_from_edit", _spy_extract_skill_from_edit
    )

    app = create_app(settings=settings, db=db)

    # Edited text removes the em-dash (`—`) and fits strictly inside 92%-112% of target_words=60 (55..67 words)
    edited_md = (
        "## Đường Phillips và chính sách tiền tệ\n\n"
        "Trong ngắn hạn, chính sách tiền tệ mở rộng giúp giảm tỷ lệ thất nghiệp - "
        "nhưng đồng thời đẩy áp lực lạm phát tăng rõ rệt [@Mankiw2021, tr. 18]. "
        "Sự đánh đổi này tạo nền tảng điều hành vĩ mô thận trọng hơn trong điều kiện kỳ vọng giá cả thay đổi liên tục."
    )

    with TestClient(app) as client:
        resp = client.post(
            f"/api/projects/{project.id}/editor/save-section",
            json={
                "section_id": "sec_01",
                "markdown_content": edited_md,
            },
        )
        assert resp.status_code == 200
        payload = resp.json()

        assert payload["ok"] is True
        assert payload["section_id"] == "sec_01"
        assert payload["target_words"] == 60
        assert 55 <= payload["actual_words"] <= 67
        assert payload["verifier_passed"] is True
        assert payload["issues"] == []
        assert "pdf_url" in payload

        # 1. Disk draft file updated
        disk_draft = (workspace.drafts / "sec_01.md").read_text(encoding="utf-8")
        assert "tạo nền tảng điều hành vĩ mô thận trọng hơn" in disk_draft
        assert "—" not in disk_draft

        # 2. Final essay markdown recompiled with edited prose
        assert workspace.final_essay_md.is_file()
        final_md = workspace.final_essay_md.read_text(encoding="utf-8")
        assert "tạo nền tảng điều hành vĩ mô thận trọng hơn" in final_md
        assert workspace.final_essay_docx.is_file()

        # 3. Background extract_skill_from_edit was called and emitted a draft learned skill
        assert len(captured_calls) == 1
        assert "—" in captured_calls[0]["before_text"]
        assert "—" not in captured_calls[0]["after_text"]
        assert captured_calls[0]["context"]["section_id"] == "sec_01"

        learned_files = list((settings.resolved_skills_dir / "learned").rglob("SKILL.md"))
        assert len(learned_files) >= 1
        learned_text = learned_files[0].read_text(encoding="utf-8")
        assert "status: draft" in learned_text


def test_editor_refine_selection_preserves_citations_and_routes_to_prose_writer(
    tmp_path: Path,
) -> None:
    """3. POST /api/projects/{id}/editor/refine-selection routes to MODEL_PROSE_WRITER (Hermes/fallback)
    and guarantees every [@CiteKey, tr. X] token survives verbatim even if the LLM drops page locators."""
    settings, db, project, _workspace = _setup_editor_project(tmp_path)

    captured_llm_calls: list[dict[str, Any]] = []

    class _StubProseLLM:
        def resolve_model(self, tier: str) -> str:
            return "nousresearch/hermes-3-llama-3.1-70b"

        async def generate_structured(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError

        async def generate_text(
            self,
            contents: Any,
            *,
            tier: str = "fast",
            task_role: str | None = None,
            system_instruction: str | None = None,
            temperature: float | None = None,
            max_output_tokens: int | None = None,
        ) -> str:
            captured_llm_calls.append(
                {
                    "contents": str(contents),
                    "tier": tier,
                    "task_role": task_role,
                    "system_instruction": system_instruction or "",
                }
            )
            # Simulate Hermes returning <think> block, an em-dash, and dropping `, tr. 18` + 2nd citation
            return (
                "<think>Internal reasoning to strip</think>\n"
                "Lãi suất điều hành tác động trực tiếp đến cầu tín dụng — "
                "làm dịu áp lực tăng giá trong ngắn hạn [@Mankiw2021]."
            )

    app = create_app(settings=settings, db=db, llm_client=_StubProseLLM())  # type: ignore[arg-type]

    selected_excerpt = (
        "Trong bối cảnh hiện nay, không chỉ dừng lại ở lãi suất điều hành, "
        "mà còn là kênh truyền dẫn tín dụng [@Mankiw2021, tr. 18] và kỳ vọng lạm phát [@SBV2024Report, tr. 42]."
    )

    with TestClient(app) as client:
        resp = client.post(
            f"/api/projects/{project.id}/editor/refine-selection",
            json={
                "section_id": "sec_01",
                "selected_text": selected_excerpt,
                "instruction": "Giảm giọng AI và viết súc tích hơn",
            },
        )
        assert resp.status_code == 200
        data = resp.json()

        assert data["ok"] is True
        revised = data["revised_text"]
        assert "<think>" not in revised
        assert "—" not in revised
        # Exact citations with page locators must be preserved verbatim!
        assert "[@Mankiw2021, tr. 18]" in revised
        assert "[@SBV2024Report, tr. 42]" in revised
        assert data["preserved_citations"] == [
            "[@Mankiw2021, tr. 18]",
            "[@SBV2024Report, tr. 42]",
        ]

        # Verify task_role="prose_writer", humanizer guidance, and voice_sample reached the model
        assert len(captured_llm_calls) == 1
        call = captured_llm_calls[0]
        assert call["task_role"] == "prose_writer"
        assert call["tier"] == "prose_writer"
        assert "anti-ai-humanizer" in call["system_instruction"].lower()
        assert "lập luận nhân quả chặt chẽ" in call["contents"]


def test_editor_normalize_text_upload_figure_and_split_editor_ui_markup(tmp_path: Path) -> None:
    """Verify 1-click text normalization, custom figure upload to assets/custom/, and Split Editor HTML invariants."""
    settings, db, project, workspace = _setup_editor_project(tmp_path)
    app = create_app(settings=settings, db=db)

    with TestClient(app) as client:
        # 1. Normalize text: Sentence case headings preserving Đường Phillips & (PPF), split `;` chain, replace `—`
        raw_text = (
            "## Đường Phillips Và Đường Giới Hạn Sản Xuất (PPF) Tại Việt Nam\n\n"
            "Lạm phát tăng mạnh trong quý 1; lãi suất điều hành duy trì ở mức cao; "
            "tín dụng chậm lại rõ rệt — theo dữ liệu [@Mankiw2021; @SBV2024Report]."
        )
        norm_resp = client.post(
            f"/api/projects/{project.id}/editor/normalize-text",
            json={"markdown_content": raw_text},
        )
        assert norm_resp.status_code == 200
        norm_md = norm_resp.json()["markdown_content"]
        assert "## Đường Phillips và đường giới hạn sản xuất (PPF) tại Việt Nam" in norm_md
        assert "—" not in norm_md
        assert " - " in norm_md
        # Citations with semicolon inside brackets remain intact, while prose semicolon chain is split
        assert "[@Mankiw2021; @SBV2024Report]" in norm_md
        assert "quý 1. Lãi suất" in norm_md

        # 2. Upload custom figure into assets/custom/
        png_bytes = _make_png_bytes(160, 100)
        up_resp = client.post(
            f"/api/projects/{project.id}/editor/upload-figure",
            data={"caption": "Biểu đồ CPI thực tế"},
            files={"file": ("cpi_custom.png", png_bytes, "image/png")},
        )
        assert up_resp.status_code == 200
        up_data = up_resp.json()
        assert up_data["ok"] is True
        assert up_data["relative_path"].startswith("assets/custom/")
        assert (workspace.root / up_data["relative_path"]).is_file()
        assert "![Biểu đồ CPI thực tế](assets/custom/" in up_data["markdown"]

        # 3. Verify index.html PDF toolbar, Split Editor overlay & flat dark slate invariants
        html_doc = client.get("/").text
        assert "PDF PREVIEW" not in html_doc
        assert "pdf-preview-toolbar" in html_doc
        assert "pdf-toolbar-edit-document-btn" in html_doc
        assert 'x-show="hasProjectContent"' in html_doc
        assert "pdf-toolbar-refresh-btn" in html_doc
        assert "isPdfCompiling ? 'animate-spin' : ''" in html_doc

        assert "split-editor-overlay" in html_doc
        assert "split-editor-section-dropdown" in html_doc
        assert "split-editor-textarea" in html_doc
        assert "split-editor-resizer" in html_doc
        assert "typst-preview-editor" in html_doc
        assert "split-editor-pdf-iframe" not in html_doc
        assert "<iframe" not in html_doc
        assert "split-editor-export-docx-btn" not in html_doc
        assert "Save &amp; Compile PDF (Ctrl+S)" not in html_doc
        assert "'Save & Compile PDF'" in html_doc
        assert "Tab: thụt lề" not in html_doc
        assert "Ctrl+S: Lưu &amp; PDF" not in html_doc

        assert "+ Cite ([@])" in html_doc
        assert "+ Hình / Bảng" not in html_doc
        assert "split-editor-image-btn" in html_doc
        assert "+ Image" in html_doc
        assert "split-editor-table-btn" in html_doc
        assert "+ Table" in html_doc
        assert "split-editor-table-grid" in html_doc
        assert "split-editor-table-caption" in html_doc
        assert "split-editor-undo-btn" in html_doc
        assert "split-editor-redo-btn" in html_doc
        assert "↶" in html_doc
        assert "↷" in html_doc
        assert "Normalize Format" in html_doc
        assert "AI Refine Selection" in html_doc
        assert "Exit Editor" in html_doc
        assert "Thoát Edit" not in html_doc
        assert "linear-gradient" not in html_doc
        assert "radial-gradient" not in html_doc
        for tag in re.findall(r"<select\b[^>]*>", html_doc, flags=re.DOTALL):
            assert 'class="hidden"' in tag

        # 4. Verify app.js uses execCommand('insertText'), per-section undo/redo stacks, and does not block Tab
        app_js = client.get("/static/js/app.js").text
        assert 'document.execCommand("insertText"' in app_js
        assert "historyBySection" in app_js
        assert "undoStack" in app_js
        assert "redoStack" in app_js
        assert "undoSplitEditor()" in app_js
        assert "redoSplitEditor()" in app_js
        assert 'event.key === "Tab"' not in app_js
