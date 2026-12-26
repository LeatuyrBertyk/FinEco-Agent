"""Phase 8 tests: Economics/Business Domain Mode, Excel/CSV ingestion & charting,
Web UI API Key onboarding (SQLite -> .env fallback, hot reload), and Word (.docx)
export with Markdown tables and embedded charts.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from docx import Document
from fastapi.testclient import TestClient

from app.agents.critic import build_critic_system_instruction
from app.agents.outliner import build_outliner_system_instruction
from app.agents.writer import build_writer_system_instruction
from app.config import Settings, init_project_workspace
from app.database import Database
from app.main import create_app
from app.schemas.pipeline import Outline, OutlineSection
from app.schemas.profile import ProfessorProfile
from app.schemas.project import AssetCatalog, ProjectCreate
from app.services.exporters import export_docx
from app.services.ingestion import ingest_project, load_tabular_summaries
from app.services.llm_client import LLMClient
from app.services.validators import validate_markdown_draft
from app.services.visual_agent import generate_economic_charts_from_tabular_summaries


def _make_settings(tmp_path: Path, **overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "gemini_api_key": "",
        "gemini_api_keys": "",
        "openai_compat_base_url": "",
        "openai_compat_api_key": "",
        "openai_compat_model": "",
        "workspaces_dir": str(tmp_path / "workspaces"),
        "database_path": str(tmp_path / "test_phase8.db"),
        "secrets_dir": str(tmp_path / "secrets"),
        "min_request_interval_sec": 0.0,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)  # type: ignore[arg-type]


def _build_sample_xlsx_bytes() -> bytes:
    df_rev = pd.DataFrame(
        {
            "Year": [2021, 2022, 2023, 2024],
            "Revenue_Billion_VND": [1200.0, 1450.0, 1740.0, 2100.0],
            "Net_Profit_Billion_VND": [180.0, 225.0, 270.0, 357.0],
        }
    )
    df_seg = pd.DataFrame(
        {
            "Segment": ["Retail", "Wholesale", "E-Commerce", "Export"],
            "Revenue_Share_Pct": [42.0, 25.0, 21.0, 12.0],
        }
    )
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df_rev.to_excel(writer, sheet_name="Financials_2021_2024", index=False)
        df_seg.to_excel(writer, sheet_name="Revenue_Mix", index=False)
    return buf.getvalue()


def _build_sample_csv_bytes() -> bytes:
    csv_text = (
        "Quarter,Inflation_Pct,Policy_Rate_Pct,GDP_Growth_Pct\n"
        "2023-Q1,3.15,4.50,3.32\n"
        "2023-Q2,2.41,4.50,4.14\n"
        "2023-Q3,3.66,4.50,5.33\n"
        "2023-Q4,3.58,4.50,6.72\n"
    )
    return csv_text.encode("utf-8")


# ---------------------------------------------------------------------------
# 1. Excel (.xlsx) & CSV Upload, Tabular Summaries, FTS5 Indexing & Charting
# ---------------------------------------------------------------------------


def test_excel_and_csv_ingestion_fts5_and_chart_generation(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    db = Database(settings.resolved_database_path)
    app = create_app(settings=settings, db=db)
    client = TestClient(app)

    # Create project via API
    create_resp = client.post(
        "/api/projects",
        json={
            "title": "Phân tích tăng trưởng tài chính doanh nghiệp bán lẻ",
            "topic": "Đánh giá doanh thu, biên lợi nhuận và tác động vĩ mô 2021-2024",
            "target_word_count": 2500,
            "language": "vi",
        },
    )
    assert create_resp.status_code == 201
    project = create_resp.json()
    project_id = project["id"]
    workspace = init_project_workspace(
        project["slug"], workspaces_dir=settings.resolved_workspaces_dir
    )

    # Upload .xlsx and .csv via API endpoint
    upload_resp = client.post(
        f"/api/projects/{project_id}/files",
        files=[
            (
                "files",
                (
                    "financials.xlsx",
                    _build_sample_xlsx_bytes(),
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                ),
            ),
            (
                "files",
                ("macro_indicators.csv", _build_sample_csv_bytes(), "text/csv"),
            ),
        ],
    )
    assert upload_resp.status_code == 201, upload_resp.text
    uploaded = upload_resp.json()
    file_types = {item["filename"]: item["file_type"] for item in uploaded}
    assert file_types["financials.xlsx"] == "xlsx"
    assert file_types["macro_indicators.csv"] == "csv"

    # Run Stage 1 ingestion
    ingestion_res = ingest_project(project_id=project_id, project_slug=project['slug'], db=db, workspaces_dir=settings.resolved_workspaces_dir, settings=settings)
    assert ingestion_res.tables_extracted == 3  # 2 Excel sheets + 1 CSV table
    assert ingestion_res.tabular_summaries_path is not None
    assert workspace.tabular_summaries_json.is_file()

    # Verify state/tabular_summaries.json content & quantitative stats
    summaries = load_tabular_summaries(workspace)
    assert len(summaries) == 3
    fin_summary = next(
        s for s in summaries if s["sheet_name"] == "Financials_2021_2024"
    )
    assert fin_summary["row_count"] == 4
    assert "Revenue_Billion_VND" in fin_summary["columns"]
    assert fin_summary["time_column"] == "Year"

    rev_stats = fin_summary["numeric_stats"]["Revenue_Billion_VND"]
    assert rev_stats["sum"] == pytest.approx(6490.0)
    assert rev_stats["min"] == pytest.approx(1200.0)
    assert rev_stats["max"] == pytest.approx(2100.0)
    assert rev_stats["mean"] == pytest.approx(1622.5)
    assert rev_stats["growth_rate_pct"] == pytest.approx(75.0, rel=1e-3)
    assert rev_stats["cagr_pct"] is not None

    # Verify FTS5 full-text search retrieves exact figures from Excel & CSV
    excel_hits = db.search_document_chunks(project_id, "Revenue_Billion_VND 2100", limit=5)
    assert excel_hits, "Expected FTS5 to index Excel tabular statistics and rows"
    assert any("financials.xlsx" in hit.source_file for hit in excel_hits)

    csv_hits = db.search_document_chunks(project_id, "GDP_Growth_Pct 6.72", limit=5)
    assert csv_hits, "Expected FTS5 to index CSV rows and summary stats"
    assert any("macro_indicators.csv" in hit.source_file for hit in csv_hits)

    # Verify automatic economic Matplotlib chart generation (300 DPI PNGs in assets/generated/)
    chart_assets = generate_economic_charts_from_tabular_summaries(
        workspace=workspace,
        project_id=project_id,
        max_charts=3,
    )
    assert len(chart_assets) >= 2
    for asset in chart_assets:
        out_path = workspace.root / asset.relative_path
        assert out_path.is_file()
        assert out_path.parent == workspace.assets_generated
        assert out_path.stat().st_size > 5_000

    # Verify project state API exposes tabular_summaries
    state_resp = client.get(f"/api/projects/{project_id}/state")
    assert state_resp.status_code == 200
    assert len(state_resp.json()["tabular_summaries"]) == 3


# ---------------------------------------------------------------------------
# 2. Domain Mode (`economics_business` vs `stem_math`) & Built-in Presets
# ---------------------------------------------------------------------------


def test_economics_domain_mode_loads_skill_and_passes_validator(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    db = Database(settings.resolved_database_path)
    db.init_db()
    project = db.create_project(
        ProjectCreate(
            title="Phân tích biên lợi nhuận ngành bán lẻ",
            topic="Tác động của chuyển đổi số đến ROE và biên lợi nhuận ròng",
            target_word_count=2000,
            language="vi",
        )
    )
    workspace = init_project_workspace(
        project.slug, workspaces_dir=settings.resolved_workspaces_dir
    )
    workspace.references_bib.write_text(
        "@article{Porter2008FiveForces,\n"
        "  author = {Porter, Michael E.},\n"
        "  title = {The Five Competitive Forces That Shape Strategy},\n"
        "  journal = {Harvard Business Review},\n"
        "  year = {2008}\n"
        "}\n",
        encoding="utf-8",
    )

    econ_profile = ProfessorProfile()
    assert econ_profile.domain_mode == "economics_business"

    # Outliner, Writer, and Critic load templates/economics_skill.md (not theorem/proof STEM rules)
    outliner_sys = build_outliner_system_instruction(econ_profile, settings=settings)
    writer_sys = build_writer_system_instruction(econ_profile, settings=settings)
    critic_sys = build_critic_system_instruction(econ_profile, settings=settings)

    for sys_prompt in (outliner_sys, writer_sys, critic_sys):
        assert "templates/economics_skill.md" in sys_prompt
        assert "PESTEL" in sys_prompt or "SWOT" in sys_prompt
        assert "Mandatory Proof-Rigor" not in sys_prompt
        assert "academic-markdown-authoring" not in sys_prompt

    # STEM mode continues to load templates/authoring_skill.md intact
    stem_profile = ProfessorProfile(domain_mode="stem_math", citation_style="IEEE")
    stem_writer_sys = build_writer_system_instruction(stem_profile, settings=settings)
    assert "::: {.theorem #thm-name}" in stem_writer_sys
    assert "Pandoc" in stem_writer_sys

    # Economics prose with currency, tables, arrows (→), ratios (≥), and NO theorem blocks PASSES validator
    econ_draft = (
        "## Phân tích kết quả kinh doanh 2021-2024 {#sec-financial-performance}\n\n"
        "Theo khung phân tích lợi thế cạnh tranh [@Porter2008FiveForces], doanh thu thuần "
        "tăng từ $120 triệu lên $210 triệu (+75%), trong khi ROE duy trì ở mức ≥ 18% "
        "và tỷ lệ chi phí bán hàng giảm từ 14% → 11%.\n\n"
        "| Năm | Doanh thu (tỷ VND) | Lợi nhuận ròng (tỷ VND) | Biên LN ròng (%) |\n"
        "| --- | ---: | ---: | ---: |\n"
        "| 2021 | 1,200 | 180 | 15.0% |\n"
        "| 2024 | 2,100 | 357 | 17.0% |\n\n"
        "Bảng 1 cho thấy hiệu quả đòn bẩy hoạt động cải thiện rõ rệt nhờ mở rộng kênh thương mại điện tử.\n"
    )
    econ_res = validate_markdown_draft(
        econ_draft, workspace=workspace, profile=econ_profile
    )
    assert econ_res.passed is True, f"Economics draft should pass: {econ_res.errors}"
    assert econ_res.math_errors == []

    # Same draft in stem_math mode flags Unicode math symbols (≥, →)
    stem_res = validate_markdown_draft(
        econ_draft, workspace=workspace, profile=stem_profile
    )
    assert stem_res.passed is False
    assert stem_res.math_errors

    # Economics mode STILL catches missing blank lines around tables, clichés, and hallucinated citations
    bad_econ_draft = (
        "## Nhận định chung {#sec-overview}\n\n"
        "Trong thế giới hiện đại ngày nay, doanh nghiệp gặp nhiều thách thức [@HallucinatedKey2099].\n"
        "| Năm | Doanh thu |\n"
        "| --- | --- |\n"
        "| 2024 | 2100 |\n"
        "Đoạn văn dính sát ngay dưới bảng.\n"
    )
    bad_res = validate_markdown_draft(
        bad_econ_draft, workspace=workspace, profile=econ_profile
    )
    assert bad_res.passed is False
    assert "HallucinatedKey2099" in bad_res.missing_cite_keys
    assert bad_res.found_banned_phrases
    assert any("blank line" in err.lower() for err in bad_res.markdown_spacing_errors)

    # Verify OutlineSection supports assigned_tables
    sec = OutlineSection(
        id="sec_02",
        title="Phân tích tỷ số tài chính",
        target_words=600,
        key_arguments=["So sánh tăng trưởng doanh thu và lợi nhuận 2021-2024"],
        assigned_cite_keys=["Porter2008FiveForces"],
        assigned_tables=[
            {
                "table_title": "Table 1: Tăng trưởng doanh thu 2021-2024",
                "source_file": "financials.xlsx",
                "sheet_name": "Financials_2021_2024",
            }
        ],
    )
    outline = Outline(title=project.title, sections=[sec])
    assert len(outline.sections[0].assigned_tables) == 1

    # Verify API endpoints for built-in presets and domain skill preview
    app = create_app(settings=settings, db=db)
    client = TestClient(app)

    presets_resp = client.get("/api/profiles/builtin-presets")
    assert presets_resp.status_code == 200
    presets = presets_resp.json()
    assert len(presets) == 4
    preset_modes = [p["profile"]["domain_mode"] for p in presets]
    preset_styles = [p["profile"]["citation_style"] for p in presets]
    assert preset_modes == [
        "economics_business",
        "economics_business",
        "economics_business",
        "economics_business",
    ]
    assert preset_styles == ["APA 7th", "Harvard", "APA 7th", "APA 7th"]

    skill_resp = client.get(
        "/api/templates/authoring-skill", params={"domain_mode": "economics_business"}
    )
    assert skill_resp.status_code == 200
    assert skill_resp.json()["exists"] is True
    assert "economics_skill.md" in skill_resp.json()["path"]
    assert "economics-business-academic-authoring" in skill_resp.json()["content"]


# ---------------------------------------------------------------------------
# 3. API Key Settings in SQLite (Priority Over .env) & Live LLMClient Reload
# ---------------------------------------------------------------------------


def test_api_key_settings_sqlite_persistence_and_live_llm_reload(
    tmp_path: Path,
) -> None:
    # Start with NO keys in .env
    settings = _make_settings(tmp_path)
    db = Database(settings.resolved_database_path)
    live_llm = LLMClient(settings=settings)
    app = create_app(settings=settings, db=db, llm_client=live_llm)
    client = TestClient(app)

    # Initially unconfigured -> Onboarding Modal should trigger on frontend
    status_before = client.get("/api/settings/status")
    assert status_before.status_code == 200
    before_data = status_before.json()
    assert before_data["configured"] is False
    assert before_data["source"] == "none"
    assert live_llm._get_configured_api_keys() == []

    # Save Gemini + optional OpenAI-compat keys via POST /api/settings/api-keys
    save_resp = client.post(
        "/api/settings/api-keys",
        json={
            "gemini_api_keys": "AIzaSyLiveKeyAlpha99999, AIzaSyLiveKeyBeta88888",
            "openai_compat_base_url": "https://api.groq.com/openai/v1",
            "openai_compat_api_key": "gsk_live_fallback_secret_1234",
            "openai_compat_model": "llama-3.3-70b-versatile",
        },
    )
    assert save_resp.status_code == 200, save_resp.text
    saved_data = save_resp.json()
    assert saved_data["status"] == "saved"
    assert saved_data["configured"] is True
    assert saved_data["gemini_configured"] is True
    assert saved_data["gemini_key_count"] == 2
    assert saved_data["openai_compat_configured"] is True
    assert saved_data["source"] == "sqlite"
    # Raw secrets must never leak in status response
    assert "AIzaSyLiveKeyAlpha99999" not in json.dumps(saved_data)
    assert "gsk_live_fallback_secret_1234" not in json.dumps(saved_data)

    # Verify live LLMClient reads the new keys immediately without restart
    assert live_llm._get_configured_api_keys() == [
        "AIzaSyLiveKeyAlpha99999",
        "AIzaSyLiveKeyBeta88888",
    ]
    assert live_llm.settings.openai_compat_api_key == "gsk_live_fallback_secret_1234"
    assert live_llm.settings.openai_compat_model == "llama-3.3-70b-versatile"

    # Verify SQLite overrides .env on fresh app startup
    env_settings = _make_settings(
        tmp_path,
        gemini_api_keys="AIzaSyEnvFallbackKey00000",
    )
    app_restarted = create_app(settings=env_settings, db=db)
    restarted_client = TestClient(app_restarted)
    restarted_status = restarted_client.get("/api/settings/status").json()
    assert restarted_status["source"] == "sqlite"
    assert restarted_status["gemini_key_count"] == 2
    assert env_settings.resolved_gemini_api_keys == [
        "AIzaSyLiveKeyAlpha99999",
        "AIzaSyLiveKeyBeta88888",
    ]

    # Verify .env fallback works when SQLite has no keys stored
    fresh_db = Database(tmp_path / "empty_sqlite.db")
    fresh_db.init_db()
    env_only_settings = _make_settings(
        tmp_path,
        database_path=str(tmp_path / "empty_sqlite.db"),
        gemini_api_keys="AIzaSyEnvOnlyKey11111",
    )
    app_env_only = create_app(settings=env_only_settings, db=fresh_db)
    env_status = TestClient(app_env_only).get("/api/settings/status").json()
    assert env_status["configured"] is True
    assert env_status["source"] == "env"
    assert env_status["gemini_key_count"] == 1


# ---------------------------------------------------------------------------
# 4. Word (.docx) Export with Tables + Embedded Chart Images + Document View UI
# ---------------------------------------------------------------------------


def test_docx_export_contains_tables_embedded_charts_and_document_view_ui(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    db = Database(settings.resolved_database_path)
    db.init_db()
    project = db.create_project(
        ProjectCreate(
            title="Báo cáo phân tích tài chính doanh nghiệp 2021–2024",
            topic="Phân tích tăng trưởng doanh thu và tỷ số lợi nhuận",
            target_word_count=2000,
            language="vi",
        )
    )
    workspace = init_project_workspace(
        project.slug, workspaces_dir=settings.resolved_workspaces_dir
    )

    # Generate a real chart PNG from sample tabular data into assets/generated/
    (workspace.inputs / "financials.xlsx").write_bytes(_build_sample_xlsx_bytes())
    ingest_project(project_id=project.id, project_slug=project.slug, db=db, workspaces_dir=settings.resolved_workspaces_dir, settings=settings)
    charts = generate_economic_charts_from_tabular_summaries(
        workspace=workspace,
        project_id=project.id,
        max_charts=1,
    )
    assert charts
    chart_rel_path = charts[0].relative_path

    # Populate references.bib and final_essay.md with Markdown table + Pandoc-attributed chart + citation
    workspace.references_bib.write_text(
        "@article{Damodaran2023Valuation,\n"
        "  author = {Damodaran, Aswath},\n"
        "  title = {Equity Risk Premiums and Corporate Valuation},\n"
        "  journal = {Journal of Applied Finance},\n"
        "  year = {2023}\n"
        "}\n",
        encoding="utf-8",
    )
    essay_md = (
        "# Báo cáo phân tích tài chính doanh nghiệp 2021–2024\n\n"
        "## 1. Tổng quan kết quả kinh doanh {#sec-financial-overview}\n\n"
        "Theo phương pháp định giá hiện đại [@Damodaran2023Valuation], tốc độ tăng trưởng doanh thu "
        "và khả năng sinh lời là hai trụ cột quyết định giá trị doanh nghiệp.\n\n"
        "**Table 1.** Tổng hợp doanh thu và lợi nhuận ròng giai đoạn 2021–2024.\n\n"
        "| Năm | Doanh thu (tỷ VND) | Lợi nhuận ròng (tỷ VND) | Biên LN ròng (%) |\n"
        "| --- | ---: | ---: | ---: |\n"
        "| 2021 | 1,200 | 180 | 15.0% |\n"
        "| 2022 | 1,450 | 225 | 15.5% |\n"
        "| 2023 | 1,740 | 270 | 15.5% |\n"
        "| 2024 | 2,100 | 357 | 17.0% |\n\n"
        f"![Figure 1: Xu hướng doanh thu 2021-2024]({chart_rel_path}){{#fig-revenue-trend width=85%}}\n\n"
        "Nhìn chung, biên lợi nhuận ròng tăng thêm 2.0 điểm phần trăm trong 4 năm.\n"
    )
    workspace.final_essay_md.write_text(essay_md, encoding="utf-8")

    # Test pure-Python python-docx fallback explicitly (guarantees clean output without pandoc)
    docx_res = export_docx(
        project=project,
        workspace=workspace,
        profile=ProfessorProfile(citation_style="APA 7th"),
        settings=settings,
        force_fallback=True,
    )
    docx_path = Path(docx_res.docx_path)
    assert docx_res.engine == "python_docx_fallback"
    assert docx_path.is_file()

    # Inspect .docx tables, embedded media, and bibliography
    doc = Document(str(docx_path))
    assert len(doc.tables) >= 1, (
        "Expected Markdown pipe table to be rendered as a Word table"
    )
    tbl = doc.tables[0]
    header_cells = [cell.text.strip() for cell in tbl.rows[0].cells]
    assert header_cells == [
        "Năm",
        "Doanh thu (tỷ VND)",
        "Lợi nhuận ròng (tỷ VND)",
        "Biên LN ròng (%)",
    ]
    row_2024 = [cell.text.strip() for cell in tbl.rows[-1].cells]
    assert row_2024 == ["2024", "2,100", "357", "17.0%"]

    # Confirm chart PNG is embedded as an inline shape and present in word/media/
    assert len(doc.inline_shapes) >= 1, "Expected embedded chart image inside .docx"
    with zipfile.ZipFile(docx_path, "r") as zf:
        media_files = [n for n in zf.namelist() if n.startswith("word/media/")]
        assert media_files, "Expected embedded chart PNG inside word/media/"

    all_para_text = "\n".join(p.text for p in doc.paragraphs)
    assert "Damodaran" in all_para_text
    assert "Figure 1: Xu hướng doanh thu 2021-2024" in all_para_text
    assert "{#fig-revenue-trend" not in all_para_text

    # Also verify UI shell and A4 Document View HTML preview endpoint
    app = create_app(settings=settings, db=db)
    client = TestClient(app)

    index_html = client.get("/").text
    assert "Export Word (.docx)" in index_html
    assert "More Formats" in index_html
    assert "PDF PREVIEW" not in index_html
    assert "pdf-preview-toolbar" in index_html
    assert "typst-preview-main" in index_html
    assert "<iframe" not in index_html
    assert "api-key-setup-modal" in index_html
    assert ".xlsx,.csv" in index_html

    preview_html = client.get(f"/api/projects/{project.id}/preview-html").text
    assert "a4-paper-sheet" in preview_html
    assert "<table" in preview_html
    assert "1,200" in preview_html
    assert "<img" in preview_html
    assert "{#fig-revenue-trend" not in preview_html
