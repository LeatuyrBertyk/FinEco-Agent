"""Phase 12 Verification Tests — FinEcon ScholarAgent Redesign & Multi-LLM Architecture.

Verifies all 5 redesign pillars:
1. QuantAnalystAgent: reads simulated economic CSV, generates & executes sandboxed Python
   script (pandas + statsmodels OLS + scipy + matplotlib), outputs `state/quant_results.json`
   and 300-DPI PNG chart(s) in `assets/generated/`.
2. DialecticalAgent: produces balanced Bull vs. Bear (`bull_points`, `bear_risks`,
   `dialectical_synthesis`) perspectives attached to `OutlineSection`.
3. Multi-LLM Task Router (`LLMClient`): routes `data_code` tasks to `MODEL_DATA_CODE` (Gemini)
   and `prose_writer` tasks to `MODEL_PROSE_WRITER` (OpenAI-compatible endpoint), with automatic
   Gemini fallback when no external key is configured.
4. Stage 1 coordinate-anchored PDF table extraction (`pdfplumber`): exports Markdown tables
   tagged `[CiteKey, Bảng X, tr. Y]` into `state/extracted_tables.json` and SQLite FTS5.
5. 4 FinEcon presets, FinEcon ScholarAgent Web UI branding, SQLite Multi-LLM settings
   persistence, and deterministic guards (Vietnamese heading orthography, n-gram check,
   quantitative number grounding).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypeVar

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.agents.dialectical_agent import DialecticalAgent, DialecticalDebatePayload
from app.agents.quant_analyst import (
    QuantAnalystAgent,
    QuantScriptPayload,
    load_quant_results,
)
from app.agents.writer import WriterDraftPayload
from app.config import ModelTier, Settings, TaskRole, init_project_workspace
from app.database import Database
from app.main import create_app
from app.schemas.pipeline import Outline, OutlineSection
from app.schemas.profile import ProfessorProfile, default_builtin_profile_presets
from app.schemas.project import Project, ProjectCreate
from app.services.ingestion import ingest_project, load_extracted_tables
from app.services.llm_client import LLMClient
from app.services.validators import (
    check_ngram_duplication,
    check_quant_number_grounding,
    check_word_count_band,
    normalize_vietnamese_heading_case,
)

T = TypeVar("T", bound=BaseModel)


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "_env_file": None,
        "GEMINI_API_KEY": "test-gemini-key",
        "GEMINI_API_KEYS": "",
        "OPENAI_COMPAT_API_KEY": "",
        "OPENAI_COMPAT_BASE_URL": "",
        "OPENAI_COMPAT_MODEL": "",
        "MODEL_FAST": "gemini-2.5-flash",
        "MODEL_SMART": "gemini-2.5-flash",
        "MODEL_DATA_CODE": "gemini-2.5-flash",
        "MODEL_PROSE_WRITER": "",
        "PROSE_WRITER_BASE_URL": "",
        "PROSE_WRITER_API_KEY": "",
        "DATABASE_PATH": str(tmp_path / "finecon.db"),
        "WORKSPACES_DIR": str(tmp_path / "workspaces"),
    }
    defaults.update(overrides)
    return Settings(**defaults)


# ---------------------------------------------------------------------------
# 1. QuantAnalystAgent: CSV -> Python OLS & Descriptive Stats -> JSON + PNG
# ---------------------------------------------------------------------------


class _QuantMockLLM:
    """Mock LLM returning a realistic pandas + statsmodels OLS + matplotlib script."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def resolve_model(self, tier: ModelTier) -> str:
        return "gemini-2.5-flash"

    async def generate_structured(
        self,
        contents: str | Sequence[Any],
        response_schema: type[T],
        *,
        tier: ModelTier = "data_code",
        task_role: TaskRole | None = None,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> T:
        self.calls.append(
            {
                "schema": response_schema.__name__,
                "tier": tier,
                "task_role": task_role,
                "prompt": str(contents),
            }
        )
        assert response_schema is QuantScriptPayload
        script = """
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import matplotlib.pyplot as plt

df = pd.read_csv(INPUT_DIR / "macro_vietnam_2015_2024.csv")

desc = {}
for col in ["gdp_growth_pct", "cpi_inflation_pct", "policy_rate_pct", "credit_growth_pct"]:
    s = df[col].astype(float)
    desc[col] = {
        "count": int(s.count()),
        "mean": round(float(s.mean()), 4),
        "std": round(float(s.std(ddof=1)), 4),
        "min": round(float(s.min()), 4),
        "max": round(float(s.max()), 4),
    }

# OLS Regression: gdp_growth_pct ~ credit_growth_pct + policy_rate_pct
X = sm.add_constant(df[["credit_growth_pct", "policy_rate_pct"]].astype(float))
y = df["gdp_growth_pct"].astype(float)
ols_model = sm.OLS(y, X).fit()

r_val, p_corr = stats.pearsonr(df["credit_growth_pct"], df["gdp_growth_pct"])

chart_path = CHARTS_DIR / "macro_ols_gdp_credit.png"
fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)
ax.scatter(df["credit_growth_pct"], df["gdp_growth_pct"], color="#0d9488", label="Quan sát thực tế")
x_grid = np.linspace(df["credit_growth_pct"].min(), df["credit_growth_pct"].max(), 50)
slope, intercept = np.polyfit(df["credit_growth_pct"], df["gdp_growth_pct"], 1)
ax.plot(x_grid, slope * x_grid + intercept, color="#e11d48", linewidth=2, label="Đường hồi quy tuyến tính")
ax.set_title("Tương quan Tăng trưởng Tín dụng và Tăng trưởng GDP (2015-2024)")
ax.set_xlabel("Tăng trưởng tín dụng (%)")
ax.set_ylabel("Tăng trưởng GDP (%)")
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend()
fig.tight_layout()
fig.savefig(chart_path, dpi=300)
plt.close(fig)

results = {
    "descriptive_stats": desc,
    "correlation": {
        "credit_vs_gdp_pearson_r": round(float(r_val), 4),
        "credit_vs_gdp_p_value": round(float(p_corr), 6),
    },
    "regressions": [
        {
            "model": "OLS: gdp_growth_pct ~ const + credit_growth_pct + policy_rate_pct",
            "n_obs": int(ols_model.nobs),
            "r_squared": round(float(ols_model.rsquared), 4),
            "adj_r_squared": round(float(ols_model.rsquared_adj), 4),
            "f_pvalue": round(float(ols_model.f_pvalue), 6),
            "coefficients": {k: round(float(v), 4) for k, v in ols_model.params.items()},
            "p_values": {k: round(float(v), 6) for k, v in ols_model.pvalues.items()},
        }
    ],
    "key_findings": [
        f"Tăng trưởng GDP bình quân giai đoạn 2015-2024 đạt {desc['gdp_growth_pct']['mean']}%.",
        f"Mô hình hồi quy OLS giải thích R^2 = {round(float(ols_model.rsquared), 4)} biến thiên tăng trưởng GDP.",
    ],
    "charts": [
        {
            "filename": "macro_ols_gdp_credit.png",
            "title": "Tương quan Tăng trưởng Tín dụng và Tăng trưởng GDP (2015-2024)",
            "description": "Biểu đồ phân tán và đường hồi quy tuyến tính giữa tăng trưởng tín dụng và GDP.",
        }
    ],
}

with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
"""
        return QuantScriptPayload(
            analysis_plan="Tính thống kê mô tả, hệ số tương quan Pearson và ước lượng hồi quy OLS tác động của tín dụng và lãi suất điều hành đến GDP.",
            script_code=script,
        )  # type: ignore[return-value]

    async def generate_text(self, *args: Any, **kwargs: Any) -> str:
        return ""


@pytest.mark.asyncio
async def test_quant_analyst_agent_runs_csv_ols_and_exports_json_and_png(
    tmp_path: Path,
) -> None:
    """QuantAnalystAgent reads simulated macro CSV, runs OLS/descriptive stats, writes quant_results.json + PNG."""
    settings = _make_settings(tmp_path)
    workspace = init_project_workspace(
        "macro-ols-demo", workspaces_dir=settings.resolved_workspaces_dir
    )

    csv_content = (
        "year,gdp_growth_pct,cpi_inflation_pct,policy_rate_pct,credit_growth_pct\n"
        "2015,6.68,0.63,6.50,17.29\n"
        "2016,6.21,2.66,6.50,18.25\n"
        "2017,6.81,3.53,6.25,18.17\n"
        "2018,7.08,3.54,6.25,13.89\n"
        "2019,7.02,2.79,6.00,13.65\n"
        "2020,2.91,3.23,4.00,12.17\n"
        "2021,2.58,1.84,4.00,13.61\n"
        "2022,8.02,3.15,6.00,14.18\n"
        "2023,5.05,3.25,4.50,13.78\n"
        "2024,7.09,3.63,4.50,15.08\n"
    )
    (workspace.inputs / "macro_vietnam_2015_2024.csv").write_text(
        csv_content, encoding="utf-8"
    )

    project = Project(
        id="proj-quant-1",
        title="Tác động của chính sách tiền tệ và tăng trưởng tín dụng đến GDP Việt Nam",
        slug="macro-ols-demo",
        topic="Phân tích kinh tế lượng tác động của tín dụng và lãi suất điều hành đến tăng trưởng GDP Việt Nam 2015-2024",
        language="vi",
        target_word_count=2500,
    )

    mock_llm = _QuantMockLLM()
    agent = QuantAnalystAgent(mock_llm)
    result = await agent.analyze(project=project, workspace=workspace)

    assert result.script_executed is True
    assert result.used_deterministic_fallback is False
    assert len(mock_llm.calls) == 1
    assert mock_llm.calls[0]["task_role"] == "data_code"
    assert "macro_vietnam_2015_2024.csv" in mock_llm.calls[0]["prompt"]

    # Verify state/quant_results.json persisted and contains OLS + descriptive stats
    assert workspace.quant_results_json.is_file()
    persisted = load_quant_results(workspace)
    assert persisted is not None
    assert "gdp_growth_pct" in persisted.descriptive_stats
    regressions = persisted.regressions
    assert len(regressions) == 1
    assert "r_squared" in regressions[0]
    assert 0.0 <= regressions[0]["r_squared"] <= 1.0
    assert "credit_growth_pct" in regressions[0]["coefficients"]

    # Verify 300-DPI PNG chart exists in assets/generated/ and is registered in asset_catalog.json
    assert len(persisted.charts) >= 1
    chart_rel = persisted.charts[0].relative_path
    assert chart_rel.startswith("assets/generated/")
    chart_file = workspace.root / chart_rel
    assert chart_file.is_file()
    assert chart_file.stat().st_size > 1000

    catalog_data = json.loads(workspace.asset_catalog_json.read_text(encoding="utf-8"))
    catalog_paths = [a["relative_path"] for a in catalog_data.get("assets", [])]
    assert chart_rel in catalog_paths


# ---------------------------------------------------------------------------
# 2. DialecticalAgent: Bull vs. Bear attached to OutlineSection
# ---------------------------------------------------------------------------


class _DialecticalMockLLM:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def resolve_model(self, tier: ModelTier) -> str:
        return "anthropic/claude-3.7-sonnet"

    async def generate_structured(
        self,
        contents: str | Sequence[Any],
        response_schema: type[T],
        *,
        tier: ModelTier = "prose_writer",
        task_role: TaskRole | None = None,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> T:
        self.calls.append(
            {
                "schema": response_schema.__name__,
                "tier": tier,
                "task_role": task_role,
            }
        )
        assert response_schema is DialecticalDebatePayload
        return DialecticalDebatePayload(
            bull_points=[
                "Hạ lãi suất điều hành giúp giảm chi phí vốn bình quân (WACC), kích thích đầu tư tư nhân và mở rộng tăng trưởng tín dụng.",
                "Số liệu thực nghiệm cho thấy độ co giãn dương giữa tăng trưởng tín dụng và sản lượng thực trong chu kỳ phục hồi.",
            ],
            bear_risks=[
                "Độ trễ truyền dẫn chính sách tiền tệ (6-12 tháng) có thể khuếch đại áp lực lạm phát chi phí đẩy và chênh lệch tỷ giá USD/VND.",
                "Mô hình hồi quy OLS trên mẫu nhỏ (N=10 năm) đối mặt nguy cơ nội sinh hai chiều giữa tín dụng và GDP, thiếu biến ngoại sinh toàn cầu và thiên lệch mẫu giai đoạn COVID-19.",
            ],
            dialectical_synthesis="Hiệu quả nới lỏng tiền tệ phụ thuộc chặt chẽ vào chất lượng phân bổ tín dụng và ngưỡng kiểm soát lạm phát, đòi hỏi phối hợp chính sách tài khóa thận trọng.",
        )  # type: ignore[return-value]

    async def generate_text(self, *args: Any, **kwargs: Any) -> str:
        return ""


@pytest.mark.asyncio
async def test_dialectical_agent_attaches_bull_and_bear_arguments_to_outline_section() -> (
    None
):
    """DialecticalAgent generates opposing bull_points & bear_risks and attaches them to OutlineSection."""
    mock_llm = _DialecticalMockLLM()
    agent = DialecticalAgent(mock_llm)

    project = Project(
        id="proj-debate-1",
        title="Hiệu quả truyền dẫn chính sách tiền tệ tại Việt Nam",
        slug="monetary-transmission",
        topic="Đánh giá hiệu quả điều hành lãi suất và tăng trưởng tín dụng đối với ổn định vĩ mô",
        language="vi",
        target_word_count=2000,
    )
    profile = default_builtin_profile_presets()[1].profile  # Macro & Public Policy

    outline = Outline(
        title=project.title,
        sections=[
            OutlineSection(
                id="sec_01",
                title="Cơ chế truyền dẫn lãi suất và đánh đổi lạm phát",
                target_words=800,
                key_arguments=["Kênh lãi suất và kênh tín dụng"],
            ),
            OutlineSection(
                id="sec_02",
                title="Phân tích thực nghiệm mô hình hồi quy và rủi ro vĩ mô",
                target_words=1200,
                key_arguments=["Ước lượng OLS và kiểm định độ bền vững"],
            ),
        ],
    )

    enriched = await agent.enrich_outline(
        project=project,
        profile=profile,
        outline=outline,
    )

    assert len(mock_llm.calls) == 2
    assert all(c["task_role"] == "prose_writer" for c in mock_llm.calls)
    for sec in enriched.sections:
        assert len(sec.bull_points) >= 2
        assert len(sec.bear_risks) >= 2
        assert "nội sinh" in " ".join(sec.bear_risks).lower()
        assert sec.dialectical_synthesis.strip() != ""


# ---------------------------------------------------------------------------
# 3. Multi-LLM Task Router: data_code -> Gemini, prose_writer -> OpenAI-Compat
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_llm_client_multi_llm_task_router_routes_data_code_and_prose_writer(
    tmp_path: Path,
) -> None:
    """LLMClient routes data_code -> MODEL_DATA_CODE (Gemini) and prose_writer -> MODEL_PROSE_WRITER (OpenAI-compat)."""
    gemini_calls: list[dict[str, Any]] = []
    openai_calls: list[dict[str, Any]] = []

    class _FakeGeminiModels:
        def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
            gemini_calls.append({"model": model, "contents": str(contents)})
            if getattr(config, "response_mime_type", None) == "application/json":
                return SimpleNamespace(
                    text=QuantScriptPayload(
                        analysis_plan="Plan", script_code="print('ok')"
                    ).model_dump_json()
                )
            return SimpleNamespace(text="Gemini data/code output")

    fake_gemini_client = SimpleNamespace(models=_FakeGeminiModels())

    def openai_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        openai_calls.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("authorization"),
                "model": body.get("model"),
                "messages": body.get("messages"),
            }
        )
        # Check if structured WriterDraftPayload was requested
        sys_msg = body["messages"][0]["content"] if body.get("messages") else ""
        if "JSON" in sys_msg and "content_md" in sys_msg:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "content_md": "## Phân tích định giá\n\nNội dung kinh tế sắc sảo."
                                    },
                                    ensure_ascii=False,
                                )
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "Đoạn văn kinh tế đã tinh chỉnh tự nhiên bởi Claude."
                        }
                    }
                ]
            },
        )

    openai_http = httpx.AsyncClient(transport=httpx.MockTransport(openai_handler))
    try:
        settings = _make_settings(
            tmp_path,
            MODEL_DATA_CODE="gemini-3.8-flash",
            MODEL_PROSE_WRITER="anthropic/claude-3.7-sonnet",
            PROSE_WRITER_BASE_URL="https://openrouter.ai/api/v1",
            PROSE_WRITER_API_KEY="sk-or-test-key-123",
        )
        llm = LLMClient(
            settings=settings,
            client=fake_gemini_client,
            openai_http_client=openai_http,
        )

        # (A) Data/Code task -> MUST hit Gemini MODEL_DATA_CODE
        quant_payload = await llm.generate_structured(
            "Generate Python econometric script",
            response_schema=QuantScriptPayload,
            tier="data_code",
            task_role="data_code",
        )
        assert isinstance(quant_payload, QuantScriptPayload)
        assert len(gemini_calls) == 1
        assert gemini_calls[0]["model"] == "gemini-3.8-flash"
        assert len(openai_calls) == 0

        # (B) Prose Writer structured task -> MUST hit OpenAI-compatible MODEL_PROSE_WRITER
        draft_payload = await llm.generate_structured(
            "Write corporate valuation analysis section",
            response_schema=WriterDraftPayload,
            tier="smart",
            task_role="prose_writer",
        )
        assert isinstance(draft_payload, WriterDraftPayload)
        assert "Phân tích định giá" in draft_payload.content_md
        assert len(openai_calls) == 1
        assert openai_calls[0]["model"] == "anthropic/claude-3.7-sonnet"
        assert openai_calls[0]["url"] == "https://openrouter.ai/api/v1/chat/completions"
        assert openai_calls[0]["auth"] == "Bearer sk-or-test-key-123"

        # (C) Humanizer text task -> MUST hit OpenAI-compatible MODEL_PROSE_WRITER
        humanized = await llm.generate_text(
            "Humanize this economics paragraph",
            tier="fast",
            task_role="prose_writer",
        )
        assert "Claude" in humanized
        assert len(openai_calls) == 2
        assert len(gemini_calls) == 1

        # (D) Fallback to Gemini when no external prose key is configured
        fallback_settings = _make_settings(
            tmp_path,
            MODEL_DATA_CODE="gemini-3.8-flash",
            MODEL_SMART="gemini-2.5-pro",
            MODEL_PROSE_WRITER="",
            PROSE_WRITER_API_KEY="",
        )
        fallback_llm = LLMClient(settings=fallback_settings, client=fake_gemini_client)
        fallback_text = await fallback_llm.generate_text(
            "Write prose with Gemini fallback",
            tier="smart",
            task_role="prose_writer",
        )
        assert fallback_text == "Gemini data/code output"
        assert gemini_calls[-1]["model"] == "gemini-2.5-pro"
    finally:
        await openai_http.aclose()


# ---------------------------------------------------------------------------
# 4. Stage 1 Coordinate PDF Table Extraction (pdfplumber) -> extracted_tables.json + FTS5
# ---------------------------------------------------------------------------


def test_stage1_pdfplumber_coordinate_table_extraction_and_fts5_indexing(
    tmp_path: Path,
) -> None:
    """Ingesting a financial report PDF extracts coordinate-anchored Markdown tables tagged `[CiteKey, Bảng X, tr. Y]`."""
    import pymupdf

    settings = _make_settings(tmp_path)
    db = Database(settings.resolved_database_path)
    db.init_db()
    project = db.create_project(
        ProjectCreate(
            title="Phân tích BCTC Ngân hàng TMCP",
            topic="Đánh giá ROE, ROA và tỷ lệ nợ xấu NPL",
            language="vi",
        )
    )
    workspace = init_project_workspace(
        project.slug, workspaces_dir=settings.resolved_workspaces_dir
    )

    # Create a real bordered financial statement table PDF using PyMuPDF
    pdf_path = workspace.inputs / "BaoCaoTaiChinh_VCB_2024.pdf"
    doc = pymupdf.open()
    doc.set_metadata({"author": "Vietcombank", "title": "Báo cáo tài chính 2024"})
    page = doc.new_page(width=595, height=842)
    page.insert_text(
        (50, 50), "Báo cáo chỉ tiêu tài chính Vietcombank 2022-2024", fontsize=12
    )

    # Draw a crisp 4x4 table grid so pdfplumber extracts exact coordinates & cells
    x_cols = [50, 210, 320, 430, 540]
    y_rows = [90, 120, 150, 180, 210]
    for y in y_rows:
        page.draw_line((x_cols[0], y), (x_cols[-1], y))
    for x in x_cols:
        page.draw_line((x, y_rows[0]), (x, y_rows[-1]))

    grid = [
        ["Chi tieu", "2022", "2023", "2024"],
        ["ROE (%)", "24.25", "21.68", "20.14"],
        ["ROA (%)", "1.84", "1.79", "1.82"],
        ["NPL (%)", "0.68", "0.97", "0.96"],
    ]
    for r_idx, row in enumerate(grid):
        for c_idx, cell in enumerate(row):
            page.insert_text((x_cols[c_idx] + 8, y_rows[r_idx] + 20), cell, fontsize=10)

    doc.save(str(pdf_path))
    doc.close()

    res = ingest_project(
        project_id=project.id,
        project_slug=project.slug,
        db=db,
        workspaces_dir=settings.resolved_workspaces_dir,
        settings=settings,
    )

    assert res.pdf_tables_extracted >= 1
    assert workspace.extracted_tables_json.is_file()

    tables = load_extracted_tables(workspace)
    assert len(tables) >= 1
    first = tables[0]
    assert first["source_file"] == "BaoCaoTaiChinh_VCB_2024.pdf"
    assert first["page_number"] == 1
    assert first["table_index"] == 1
    assert first["source_label"].endswith(", Bảng 1, tr. 1]")
    assert first["bbox"] is not None and len(first["bbox"]) == 4
    assert "| ROE (%) | 24.25 | 21.68 | 20.14 |" in first["markdown_table"]

    # Verify table chunk is searchable in SQLite FTS5
    hits = db.search_document_chunks(project.id, "ROE 24.25 NPL", limit=5)
    assert any("Bảng 1, tr. 1" in h.location_label for h in hits)


# ---------------------------------------------------------------------------
# 5. FinEcon Presets, Branding, Multi-LLM API Settings & Deterministic Guards
# ---------------------------------------------------------------------------


def test_finecon_presets_branding_multi_llm_api_and_deterministic_guards(
    tmp_path: Path,
) -> None:
    """Verify 4 FinEcon presets, FinEcon ScholarAgent UI, Multi-LLM SQLite settings, and deterministic guards."""
    presets = default_builtin_profile_presets()
    assert len(presets) == 4
    names = [p.profile_name for p in presets]
    assert any("Corporate Finance" in n for n in names)
    assert any("Macroeconomics" in n for n in names)
    assert any("Econometrics" in n for n in names)
    assert any("Strategic Management" in n for n in names)
    assert all(p.profile.domain_mode == "economics_business" for p in presets)

    settings = _make_settings(tmp_path)
    db = Database(settings.resolved_database_path)
    app = create_app(settings=settings, db=db)
    client = TestClient(app)

    # Homepage branding, compact source upload bar, Activity Log & upload categories
    home = client.get("/")
    assert home.status_code == 200
    assert "FinEco Agent" in home.text
    assert "FinEcon Scholar" not in home.text
    assert "Data/Code Model (Gemini)" in home.text
    assert "Prose Writer Model" in home.text
    assert "Financial / Macro Report" in home.text
    assert "Drop PDF, CSV, XLSX here" in home.text
    assert "+ Add" in home.text
    assert "header-primary-run-btn" in home.text
    assert "Activity Log" in home.text
    assert "activity-log-raw-toggle" in home.text

    # Persist Multi-LLM router config to SQLite via PUT /api/settings/models
    put_resp = client.put(
        "/api/settings/models",
        json={
            "model_data_code": "gemini-3.8-flash",
            "model_prose_writer": "anthropic/claude-3.7-sonnet",
            "prose_writer_base_url": "https://openrouter.ai/api/v1",
            "prose_writer_api_key": "sk-or-persisted-key",
        },
    )
    assert put_resp.status_code == 200
    data = put_resp.json()
    assert data["model_data_code"] == "gemini-3.8-flash"
    assert data["model_prose_writer"] == "anthropic/claude-3.7-sonnet"
    assert data["prose_writer_api_key_configured"] is True
    assert data["prose_writer_active_provider"] == "openai_compat"

    # Verify persistence across fresh app restart
    app2 = create_app(settings=_make_settings(tmp_path), db=db)
    client2 = TestClient(app2)
    models_resp = client2.get("/api/models")
    assert models_resp.status_code == 200
    active_cfg = models_resp.json()["active"]
    assert active_cfg["model_data_code"] == "gemini-3.8-flash"
    assert active_cfg["model_prose_writer"] == "anthropic/claude-3.7-sonnet"
    assert active_cfg["prose_writer_active_provider"] == "openai_compat"

    # Deterministic Vietnamese heading capitalization preserves Đường Phillips, (PPF), CAPM, VAR
    assert (
        normalize_vietnamese_heading_case(
            "## Đường Phillips Và Đường Giới Hạn Sản Xuất (PPF) Trong Mô Hình CAPM Và VAR"
        )
        == "## Đường Phillips và đường giới hạn sản xuất (PPF) trong mô hình CAPM và VAR"
    )

    # Deterministic n-gram anti-plagiarism check
    src = "Chính sách tiền tệ thắt chặt làm tăng lãi suất liên ngân hàng và thu hẹp tổng cầu nhanh chóng."
    dup_warns = check_ngram_duplication(
        src + " " + src + " " + src, source_texts=[src], n=6
    )
    assert len(dup_warns) >= 1

    # Deterministic quantitative number grounding cross-check
    quant_fixture = {"metrics": {"ols": {"r_squared": 0.7842, "mean_gdp": 5.95}}}
    clean_warns = check_quant_number_grounding(
        "Mô hình đạt R^2 = 0.7842 với mức GDP bình quân 5.95%.",
        quant_results=quant_fixture,
    )
    assert clean_warns == []
    fabricated_warns = check_quant_number_grounding(
        "Mô hình đạt R^2 = 0.7842 nhưng tỷ lệ lạm phát bịa đặt là 47.83%.",
        quant_results=quant_fixture,
    )
    assert len(fabricated_warns) == 1
    assert "47.83%" in fabricated_warns[0]

    # Deterministic 92%-112% word-count band check
    _, _, band_warns = check_word_count_band(" ".join(["từ"] * 120), target_words=100)
    assert len(band_warns) == 1
