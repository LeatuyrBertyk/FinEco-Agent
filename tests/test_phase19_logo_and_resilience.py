"""Phase 19 Verification Tests — Minimalist Brand Logo, Hard Timeouts, Cross-Provider Failover,
Stage 3 Batched Checkpointing, 2-Phase Long-Form Outlining (>10,000 words), and Anti-Stuck FAILED/Resume State.
"""

from __future__ import annotations

import asyncio
import json
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypeVar

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from pydantic import BaseModel

from app.agents.outliner import (
    ChapterDecompositionPayload,
    ChapterSkeletonItem,
    ChapterSkeletonPlan,
    OutlinerAgent,
    OUTLINE_WORD_BUDGET_MULTIPLIER,
    TWO_PHASE_MAX_OUTPUT_TOKENS,
)
from app.agents.researcher import (
    STAGE3_BATCH_SIZE,
    STAGE3_MAX_CONCURRENT_BATCHES,
    ResearcherAgent,
    cap_research_queries,
    compute_max_research_queries,
    load_stage3_checkpoint,
)
from app.agents.writer import WriterDraftPayload
from app.config import PROJECT_ROOT, ModelTier, Settings, init_project_workspace
from app.database import Database
from app.main import SSE_HEARTBEAT_INTERVAL_SECONDS, create_app
from app.pipeline.orchestrator import PipelineOrchestrator
from app.schemas.pipeline import (
    CoreConcept,
    ExecutionPlan,
    Outline,
    OutlineSection,
)
from app.schemas.profile import ProfessorProfile
from app.schemas.project import ProjectCreate, StageStatus
from app.services.llm_client import (
    DEFAULT_HTTPX_TIMEOUT,
    DEFAULT_KEY_COOLDOWN_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    FAILOVER_BACKOFF_SCHEDULE,
    LLMClient,
    bind_llm_retry_logger,
)
from app.services.research import ReferenceRecord, format_bibtex_entry, save_research_notes
from app.services.visual_agent import VisualGatheringResult

T = TypeVar("T", bound=BaseModel)


class _StructuredCheckPayload(BaseModel):
    summary: str
    score: int


def _make_429_error(msg: str = "429 RESOURCE_EXHAUSTED peak hour") -> genai_errors.APIError:
    return genai_errors.APIError(
        429,
        {"error": {"code": 429, "message": msg, "status": "RESOURCE_EXHAUSTED"}},
    )


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "_env_file": None,
        "GEMINI_API_KEY": "AIzaSyPhase19PrimaryKey",
        "GEMINI_API_KEYS": "",
        "OPENAI_COMPAT_API_KEY": "",
        "OPENAI_COMPAT_BASE_URL": "",
        "OPENAI_COMPAT_MODEL": "",
        "MODEL_FAST": "gemini-2.5-flash",
        "MODEL_SMART": "gemini-2.5-flash",
        "MODEL_DATA_CODE": "gemini-2.5-flash",
        "MODEL_FALLBACKS": "gemini-2.5-flash-lite",
        "NINE_ROUTER_BASE_URL": "http://localhost:20128/v1",
        "NINE_ROUTER_API_KEY": "9router",
        "HERMES_PROSE_MODEL": "nousresearch/hermes-3-llama-3.1-70b",
        "USE_9ROUTER_FOR_PROSE": True,
        "MIN_REQUEST_INTERVAL_SEC": 0.0,
        "DATABASE_PATH": str(tmp_path / "phase19.db"),
        "WORKSPACES_DIR": str(tmp_path / "workspaces"),
    }
    defaults.update(overrides)
    return Settings(**defaults)


# ---------------------------------------------------------------------------
# 1. Minimalist Flat SVG Brand Logo & Favicon Verification
# ---------------------------------------------------------------------------


def test_favicon_svg_and_homepage_render_minimalist_flat_logo(tmp_path: Path) -> None:
    """`static/favicon.svg` exists, is valid flat Slate Charcoal SVG, and `GET /` embeds the 26x26px brand logo."""
    favicon_path = PROJECT_ROOT / "static" / "favicon.svg"
    assert favicon_path.is_file(), "static/favicon.svg must exist"

    svg_text = favicon_path.read_text(encoding="utf-8")
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    assert root.attrib.get("viewBox") == "0 0 32 32"

    # Flat Slate Charcoal geometry (no gradients, no glow filters)
    assert "linearGradient" not in svg_text
    assert "radialGradient" not in svg_text
    assert "<filter" not in svg_text
    assert "#20232b" in svg_text
    assert "#383e4c" in svg_text
    assert "#eceef2" in svg_text
    assert "#6b8afd" in svg_text
    assert 'x="3"' in svg_text and 'y="3"' in svg_text and 'rx="6"' in svg_text

    settings = _make_settings(tmp_path)
    db = Database(settings.resolved_database_path)
    app = create_app(settings=settings, db=db)

    with TestClient(app) as client:
        fav_resp = client.get("/static/favicon.svg")
        assert fav_resp.status_code == 200
        assert "svg" in fav_resp.headers.get("content-type", "").lower()
        assert 'viewBox="0 0 32 32"' in fav_resp.text

        home = client.get("/")
        assert home.status_code == 200
        html = home.text
        assert '<link rel="icon" type="image/svg+xml" href="/static/favicon.svg"' in html
        assert 'id="fineco-brand-logo"' in html
        assert 'width="26"' in html and 'height="26"' in html
        assert 'viewBox="0 0 32 32"' in html
        assert "#20232b" in html and "#383e4c" in html and "#6b8afd" in html
        assert "FinEco Agent" in html
        assert "bg-gradient-" not in html
        assert "linearGradient" not in html


# ---------------------------------------------------------------------------
# 2. LLMClient Hard Timeouts, Key Cooldown/Rotation & Cross-Provider Failover
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["timeout", "http_429"])
async def test_llm_client_cross_provider_failover_gemini_to_9router_on_timeout_and_429(
    tmp_path: Path,
    failure_kind: str,
) -> None:
    """When Gemini hits Timeout or 429 during peak hours, LLMClient rotates keys (30s cooldown), retries 2x (2s, 5s), and fails over to 9Router."""
    assert DEFAULT_TIMEOUT_SECONDS == 70.0
    assert DEFAULT_KEY_COOLDOWN_SECONDS == 30.0
    assert DEFAULT_HTTPX_TIMEOUT.connect == 10.0
    assert DEFAULT_HTTPX_TIMEOUT.read == 55.0
    assert DEFAULT_HTTPX_TIMEOUT.write == 15.0
    assert DEFAULT_HTTPX_TIMEOUT.pool == 10.0
    assert SSE_HEARTBEAT_INTERVAL_SECONDS == 10.0

    gemini_calls: list[tuple[str, str]] = []
    nine_router_calls: list[dict[str, Any]] = []
    recorded_sleeps: list[float] = []
    activity_logs: list[tuple[str, str]] = []

    def _failing_gemini_factory(api_key: str) -> Any:
        class _AsyncModels:
            async def generate_content(
                self, *, model: str, contents: Any, config: Any = None
            ) -> Any:
                gemini_calls.append((api_key, model))
                if failure_kind == "timeout":
                    raise asyncio.TimeoutError("Gemini peak-hour read timeout")
                raise _make_429_error("Gemini 429 quota exhausted")

        return SimpleNamespace(aio=SimpleNamespace(models=_AsyncModels()))

    def _mock_9router_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        nine_router_calls.append(
            {
                "url": str(request.url),
                "model": body.get("model"),
            }
        )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"summary": f"Recovered via 9Router after {failure_kind}", "score": 94}
                            )
                        }
                    }
                ]
            },
        )

    async def _fake_sleep(delay: float) -> None:
        recorded_sleeps.append(delay)

    # Case A: Single-key Gemini -> retries 2x with (2s, 5s) short backoff -> fails over to 9Router
    settings_single = _make_settings(
        tmp_path,
        GEMINI_API_KEY="AIzaKeySingle",
        GEMINI_API_KEYS="",
        USE_9ROUTER_FOR_PROSE=True,
        HERMES_PROSE_MODEL="nousresearch/hermes-3-llama-3.1-70b",
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_mock_9router_handler)
    ) as mock_http:
        llm = LLMClient(
            settings=settings_single,
            client_factory=_failing_gemini_factory,
            openai_http_client=mock_http,
            jitter=False,
            sleep_fn=_fake_sleep,
        )
        with bind_llm_retry_logger(lambda msg, lvl: activity_logs.append((lvl, msg))):
            res = await llm.generate_structured(
                "Plan macroeconomic structure",
                response_schema=_StructuredCheckPayload,
                tier="smart",
                task_role="data_code",
            )

    assert res == _StructuredCheckPayload(
        summary=f"Recovered via 9Router after {failure_kind}", score=94
    )
    assert len(gemini_calls) == 3  # 1 initial + 2 retries
    assert recorded_sleeps == list(FAILOVER_BACKOFF_SCHEDULE)  # [2.0, 5.0]
    assert len(nine_router_calls) == 1
    assert nine_router_calls[0]["model"] == "nousresearch/hermes-3-llama-3.1-70b"
    assert any("9Router" in msg and "failing over" in msg.lower() for _, msg in activity_logs)

    # Case B: Multi-key GEMINI_API_KEYS rotates immediately with 30s cooldown before cross-provider failover
    multi_calls: list[tuple[str, str]] = []
    multi_nr_calls: list[dict[str, Any]] = []

    def _multi_key_factory(api_key: str) -> Any:
        class _AsyncModels:
            async def generate_content(
                self, *, model: str, contents: Any, config: Any = None
            ) -> Any:
                multi_calls.append((api_key, model))
                if failure_kind == "timeout":
                    raise asyncio.TimeoutError("Gemini timeout")
                raise _make_429_error("Gemini 429")

        return SimpleNamespace(aio=SimpleNamespace(models=_AsyncModels()))

    def _multi_nr_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        multi_nr_calls.append({"model": body.get("model")})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps({"summary": "Multi-key failover ok", "score": 92})
                        }
                    }
                ]
            },
        )

    settings_multi = _make_settings(
        tmp_path,
        GEMINI_API_KEY="",
        GEMINI_API_KEYS="key_alpha_1,key_beta_2",
        MODEL_DATA_CODE="gemini-2.5-flash",
        MODEL_FALLBACKS="",
        USE_9ROUTER_FOR_PROSE=True,
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_multi_nr_handler)
    ) as mock_http_multi:
        llm_multi = LLMClient(
            settings=settings_multi,
            client_factory=_multi_key_factory,
            openai_http_client=mock_http_multi,
            jitter=False,
            sleep_fn=_fake_sleep,
        )
        res_multi = await llm_multi.generate_structured(
            "Multi-key test",
            response_schema=_StructuredCheckPayload,
            tier="smart",
            task_role="data_code",
        )

    assert res_multi.summary == "Multi-key failover ok"
    assert ("key_alpha_1", "gemini-2.5-flash") in multi_calls
    assert ("key_beta_2", "gemini-2.5-flash") in multi_calls
    assert len(multi_nr_calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["timeout", "http_429"])
async def test_llm_client_cross_provider_failover_9router_to_gemini_on_timeout_and_429(
    tmp_path: Path,
    failure_kind: str,
) -> None:
    """When 9Router hits Timeout or 429, LLMClient automatically fails over to Gemini with Activity Log warning."""
    gemini_models_called: list[str] = []
    activity_logs: list[tuple[str, str]] = []

    class _HealthyGeminiModels:
        async def generate_content(
            self, *, model: str, contents: Any, config: Any = None
        ) -> Any:
            gemini_models_called.append(model)
            return SimpleNamespace(
                text=WriterDraftPayload(
                    content_md="## Phân tích kinh tế\n\nHoàn thành mượt mà sau khi trượt dự phòng sang Gemini."
                ).model_dump_json()
            )

    def _failing_9router_handler(request: httpx.Request) -> httpx.Response:
        if failure_kind == "timeout":
            raise httpx.ReadTimeout("9Router read timeout", request=request)
        return httpx.Response(429, text="9Router rate limit exceeded")

    settings = _make_settings(
        tmp_path,
        MODEL_DATA_CODE="gemini-2.5-flash",
        USE_9ROUTER_FOR_PROSE=True,
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_failing_9router_handler)
    ) as mock_http:
        llm = LLMClient(
            settings=settings,
            client=SimpleNamespace(aio=SimpleNamespace(models=_HealthyGeminiModels())),
            openai_http_client=mock_http,
            jitter=False,
        )
        with bind_llm_retry_logger(lambda msg, lvl: activity_logs.append((lvl, msg))):
            result = await llm.generate_structured(
                "Draft Vietnamese macroeconomic prose",
                response_schema=WriterDraftPayload,
                tier="smart",
                task_role="prose_writer",
            )

    assert isinstance(result, WriterDraftPayload)
    assert "Gemini" in result.content_md
    assert gemini_models_called == ["gemini-2.5-flash"]
    assert any(
        "9Router" in msg and "Gemini" in msg and "falling back" in msg.lower()
        for lvl, msg in activity_logs
        if lvl == "warning"
    )


# ---------------------------------------------------------------------------
# 3. Two-Phase Outliner for Long Essays (`target_total_words = 20000`)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_outliner_activates_two_phase_mode_for_20000_word_essay(
    tmp_path: Path,
) -> None:
    """When `target_total_words = 20000`, OutlinerAgent runs Phase 1 (7-10 chapters) + Phase 2 (Semaphore(2) per chapter) with <=1500 max_output_tokens and exact 105% word budget."""
    workspaces_dir = tmp_path / "workspaces"
    db_path = tmp_path / "outliner_2phase.db"
    db = Database(db_path)
    db.init_db()

    project = db.create_project(
        ProjectCreate(
            title="Chính sách tiền tệ và ổn định tài chính Việt Nam giai đoạn 2015–2025",
            topic="Phân tích toàn diện cơ chế truyền dẫn lãi suất, tín dụng ngân hàng và rủi ro hệ thống tại Việt Nam",
            target_word_count=20000,
            language="vi",
        )
    )
    workspace = init_project_workspace(project.slug, workspaces_dir=workspaces_dir)

    records = [
        ReferenceRecord(
            cite_key=f"Author202{i}Macro",
            entry_type="article",
            title=f"Monetary Transmission Channel Study {i}",
            authors=[f"Nguyen Van {i}"],
            year=2020 + (i % 5),
            venue="Journal of Economic Studies",
            source_api="crossref",
            abstract=f"Empirical analysis of monetary transmission channel #{i} in emerging Asia.",
        )
        for i in range(1, 9)
    ]
    workspace.references_bib.write_text(
        "\n\n".join(format_bibtex_entry(r) for r in records) + "\n",
        encoding="utf-8",
    )
    save_research_notes(
        workspace.research_notes_json, [r.to_research_note() for r in records]
    )

    profile = ProfessorProfile()
    plan = ExecutionPlan(
        core_concepts_from_slides=[],
        external_research_queries=["monetary policy transmission vietnam"],
        visual_plan=[],
    )

    recorded_calls: list[dict[str, Any]] = []
    max_concurrent_phase2 = 0
    active_phase2 = 0

    class _TwoPhaseMockLLM:
        def resolve_model(self, tier: ModelTier) -> str:
            return "gemini-2.5-flash"

        async def generate_structured(
            self,
            contents: str | Sequence[Any],
            response_schema: type[T],
            *,
            tier: ModelTier = "smart",
            task_role: str | None = None,
            system_instruction: str | None = None,
            temperature: float | None = None,
            max_output_tokens: int | None = None,
        ) -> T:
            nonlocal active_phase2, max_concurrent_phase2
            recorded_calls.append(
                {
                    "schema": response_schema.__name__,
                    "max_output_tokens": max_output_tokens,
                }
            )
            if response_schema is ChapterSkeletonPlan:
                # Return 8 academic chapters (within 7-10 range) with slightly rough weights to verify exact 105% lock
                role_specs = [
                    ("1. Giới thiệu", "introduction"),
                    ("2. Cơ sở lý thuyết và khái niệm cốt lõi", "theoretical_concepts"),
                    ("3. Phân tích cấu trúc lãi suất điều hành", "analysis"),
                    ("4. Kênh truyền dẫn tín dụng ngân hàng", "analysis"),
                    ("5. Tác động tỷ giá và dòng vốn quốc tế", "analysis"),
                    ("6. Phân tích rủi ro hệ thống và nợ xấu", "analysis"),
                    ("7. Kiểm định thực nghiệm mô hình kinh tế lượng", "analysis"),
                    ("8. Kết luận và hàm ý chính sách", "conclusion"),
                ]
                chapters = [
                    ChapterSkeletonItem(
                        id=f"sec_{idx:02d}",
                        title=title,
                        section_role=role,  # type: ignore[arg-type]
                        target_words=2400,
                        focus_summary=f"Trọng tâm phân tích thực nghiệm chương {idx}.",
                    )
                    for idx, (title, role) in enumerate(role_specs, start=1)
                ]
                return ChapterSkeletonPlan(
                    title="Chính sách tiền tệ và ổn định tài chính tại Việt Nam",
                    chapters=chapters,
                )  # type: ignore[return-value]

            if response_schema is ChapterDecompositionPayload:
                active_phase2 += 1
                max_concurrent_phase2 = max(max_concurrent_phase2, active_phase2)
                try:
                    await asyncio.sleep(0.01)
                finally:
                    active_phase2 -= 1

                # Parse which chapter index is being decomposed to assign verified cite key
                prompt_text = str(contents)
                sec_num = 1
                for idx in range(1, 9):
                    if f"`sec_{idx:02d}`" in prompt_text:
                        sec_num = idx
                        break
                canon_rubric = [c.criterion for c in profile.rubric_criteria]
                return ChapterDecompositionPayload(
                    key_arguments=[
                        f"Lập luận trọng tâm số 1 của chương {sec_num}",
                        f"Lập luận trọng tâm số 2 của chương {sec_num}",
                    ],
                    sub_points=[
                        f"[420-480 từ] Cơ sở lý thuyết và kênh truyền dẫn trong chương {sec_num}",
                        f"[420-480 từ] Bối cảnh dữ liệu vĩ mô Việt Nam cho chương {sec_num}",
                        f"[420-480 từ] Đánh giá định lượng thực nghiệm của chương {sec_num}",
                        f"[420-480 từ] Phân tích độ nhạy và độ trễ chính sách ở chương {sec_num}",
                        f"[420-480 từ] So sánh quốc tế và bài học khu vực cho chương {sec_num}",
                        f"[420-480 từ] Phản biện rủi ro đánh đổi và hàm ý quản trị ở chương {sec_num}",
                    ],
                    assigned_cite_keys=[f"Author202{sec_num}Macro"],
                    assigned_figures=[],
                    rubric_criteria=[canon_rubric[(sec_num - 1) % len(canon_rubric)]],
                )  # type: ignore[return-value]

            raise AssertionError(
                f"Expected 2-phase schemas for 20,000-word essay, got {response_schema.__name__}"
            )

        async def generate_text(self, *args: Any, **kwargs: Any) -> str:
            return ""

    progress_msgs: list[str] = []
    outliner = OutlinerAgent(llm=_TwoPhaseMockLLM())  # type: ignore[arg-type]
    outline, validation, warnings = await outliner.generate_outline(
        project=project,
        profile=profile,
        execution_plan=plan,
        workspace=workspace,
        db=db,
        on_progress=progress_msgs.append,
    )

    assert outliner.last_generation_mode == "two_phase"
    assert outliner.last_phase1_calls == 1
    assert outliner.last_phase2_calls == 8
    assert max_concurrent_phase2 <= 2  # Strictly bounded by Semaphore(2)
    assert all(
        c["max_output_tokens"] is not None
        and c["max_output_tokens"] <= TWO_PHASE_MAX_OUTPUT_TOKENS
        for c in recorded_calls
    )
    assert outline.sections[0].section_role == "abstract"
    assert outline.sections[0].is_numbered is False
    assert outline.sections[0].target_words == 200
    numbered_sections = [sec for sec in outline.sections if sec.is_numbered]
    assert 7 <= len(numbered_sections) <= 10
    expected_buffered = int(round(20000 * OUTLINE_WORD_BUDGET_MULTIPLIER))
    assert sum(sec.target_words for sec in numbered_sections) == expected_buffered == 21000
    assert validation.passed, f"Validation failed: {validation.errors}"
    assert warnings == []

    # Every numbered section must have detailed 400-550 word sub_points and canonical rubric coverage
    for sec in numbered_sections:
        assert len(sec.sub_points) >= 5
        assert len(sec.rubric_criteria) >= 1
    covered_rubric = {
        crit for sec in outline.sections for crit in sec.rubric_criteria
    }
    for canon in profile.rubric_criteria:
        assert canon.criterion in covered_rubric
    assert any("two-phase" in m.lower() for m in progress_msgs)
    assert workspace.outline_json.is_file()


# ---------------------------------------------------------------------------
# 4. Stage 3 Mid-Run Failure -> Checkpoint Preserved, FAILED State & Resume
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stage3_midrun_failure_preserves_checkpoint_sets_failed_and_unlocks_resume(
    tmp_path: Path,
) -> None:
    """When Stage 3 fails midway across batches, `stage3_checkpoint.json` is preserved, project transitions to `FAILED` (unlocking Resume), and resuming finishes cleanly."""
    # First verify query budget cap scales cleanly for >15,000-word essays (max 16)
    assert compute_max_research_queries(20000) == 16
    raw_25_queries = [f"vietnam banking liquidity query {i}" for i in range(1, 26)]
    capped_queries = cap_research_queries(raw_25_queries, target_word_count=20000)
    assert len(capped_queries) == 16

    workspaces_dir = tmp_path / "workspaces"
    db_path = tmp_path / "stage3_resume.db"
    settings = _make_settings(
        tmp_path,
        WORKSPACES_DIR=workspaces_dir,
        DATABASE_PATH=db_path,
    )
    db = Database(db_path)
    db.init_db()

    project = db.create_project(
        ProjectCreate(
            title="Rủi ro thanh khoản ngân hàng thương mại Việt Nam",
            topic="Phân tích rủi ro thanh khoản và bộ đệm vốn Basel III tại các NHTM Việt Nam",
            target_word_count=18000,
            language="vi",
        )
    )
    workspace = init_project_workspace(project.slug, workspaces_dir=workspaces_dir)

    # Seed Stage 1 & Stage 2 outputs so pipeline enters Stage 3 directly
    (workspace.inputs / "notes.md").write_text(
        "# Basel III Liquidity\n\nLCR and NSFR ratios anchor bank liquidity buffers.\n",
        encoding="utf-8",
    )
    db.insert_document_chunks(
        [(project.id, "notes.md", "Section 1", "Basel III LCR and NSFR liquidity ratios.")]
    )
    plan = ExecutionPlan(
        core_concepts_from_slides=[
            CoreConcept(
                concept="Basel III LCR",
                source_file="notes.md",
                location_label="Section 1",
            )
        ],
        external_research_queries=[
            "basel iii liquidity vietnam banks",
            "bank capital adequacy systemic risk",
        ],
        visual_plan=[],
    )
    workspace.execution_plan_json.write_text(
        plan.model_dump_json(indent=2), encoding="utf-8"
    )
    db.update_project_stage(project.id, StageStatus.RESEARCH)

    # 15 candidate records -> 3 batches of batch_size=5 under Semaphore(2)
    candidates = [
        ReferenceRecord(
            cite_key=f"Bank2024Ref{idx:02d}",
            entry_type="article",
            title=f"Liquidity Risk and Capital Buffers in Banking Study {idx}",
            authors=[f"Tran Minh {idx}"],
            year=2024,
            venue="Asian Finance Review",
            doi=f"10.1234/fineco.2024.{idx:03d}",
            source_api="crossref",
            abstract=f"Empirical study {idx} showing LCR improvements reduce funding volatility.",
        )
        for idx in range(1, 16)
    ]

    # Mock HTTP transport returning the 15 Crossref candidates cleanly
    crossref_items = [
        {
            "title": [rec.title],
            "author": [{"given": "Tran", "family": f"Minh{idx}"}],
            "issued": {"date-parts": [[2024]]},
            "container-title": ["Asian Finance Review"],
            "DOI": rec.doi,
            "type": "journal-article",
            "abstract": rec.abstract,
        }
        for idx, rec in enumerate(candidates, start=1)
    ]

    def _academic_api_handler(request: httpx.Request) -> httpx.Response:
        if "crossref.org" in str(request.url):
            return httpx.Response(200, json={"message": {"items": crossref_items}})
        if "semanticscholar.org" in str(request.url):
            return httpx.Response(200, json={"data": []})
        return httpx.Response(
            200,
            text='<?xml version="1.0" encoding="UTF-8"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>',
        )

    class _MinimalOutlineLLM:
        def resolve_model(self, tier: ModelTier) -> str:
            return "gemini-2.5-flash"

        async def generate_structured(
            self,
            contents: str | Sequence[Any],
            response_schema: type[T],
            *,
            tier: ModelTier = "smart",
            **kwargs: Any,
        ) -> T:
            if response_schema is ChapterSkeletonPlan:
                return ChapterSkeletonPlan(
                    title="Rủi ro thanh khoản ngân hàng thương mại Việt Nam",
                    chapters=[
                        ChapterSkeletonItem(
                            id=f"sec_{i:02d}",
                            title=f"Chương {i}: Khung phân tích thanh khoản phần {i}",
                            target_words=2700,
                            focus_summary=f"Phân tích phần {i}",
                        )
                        for i in range(1, 8)
                    ],
                )  # type: ignore[return-value]
            if response_schema is ChapterDecompositionPayload:
                return ChapterDecompositionPayload(
                    key_arguments=["Phân tích bộ đệm vốn và LCR"],
                    sub_points=[
                        "[450-500 từ] Cơ sở lý thuyết LCR và NSFR",
                        "[450-500 từ] Thực trạng thanh khoản hệ thống ngân hàng",
                        "[450-500 từ] Kiểm định áp lực vốn theo Basel III",
                        "[450-500 từ] So sánh nhóm ngân hàng quốc doanh và cổ phần",
                        "[450-500 từ] Hàm ý chính sách điều hành thanh khoản",
                    ],
                    assigned_cite_keys=[],
                    assigned_figures=[],
                    rubric_criteria=["Conceptual Accuracy & Slide Grounding"],
                )  # type: ignore[return-value]
            raise AssertionError(f"Unexpected schema {response_schema}")

        async def generate_text(self, *args: Any, **kwargs: Any) -> str:
            return ""

    async def _empty_visuals(*args: Any, **kwargs: Any) -> VisualGatheringResult:
        return VisualGatheringResult(catalog_path=str(workspace.asset_catalog_json))

    # --- Phase A: Batch 0 succeeds (checkpoint saved), Batch 1 raises peak-hour error ---
    class _FailingMidStage3Researcher(ResearcherAgent):
        async def research(self, **kwargs: Any) -> Any:
            async def _flaky_batch_verifier(
                batch: Sequence[ReferenceRecord], batch_idx: int
            ) -> list[ReferenceRecord]:
                if batch_idx == 0:
                    return list(batch)
                # Ensure batch 0 completes and writes checkpoint before batch 1 fails
                await asyncio.sleep(0.05)
                raise RuntimeError("Simulated peak-hour failure on Stage 3 batch #2")

            kwargs["batch_verifier"] = _flaky_batch_verifier
            return await super().research(**kwargs)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_academic_api_handler)
    ) as mock_http:
        orch_fail = PipelineOrchestrator(
            db=db,
            settings=settings,
            llm=_MinimalOutlineLLM(),  # type: ignore[arg-type]
            workspaces_dir=workspaces_dir,
            researcher=_FailingMidStage3Researcher(
                batch_size=STAGE3_BATCH_SIZE,
                max_concurrent_batches=STAGE3_MAX_CONCURRENT_BATCHES,
                enable_llm_curation=False,
            ),
            http_client=mock_http,
            visual_runner=_empty_visuals,
        )
        queue = orch_fail.event_bus.register_queue(project.id)
        with pytest.raises(RuntimeError, match="Stage 3 batch #2"):
            await orch_fail.run_until_outline_gate(project.id)

        emitted_events = []
        while not queue.empty():
            emitted_events.append(queue.get_nowait())
        orch_fail.event_bus.unregister_queue(project.id, queue)

        # 1) Lock MUST be released so user is never stuck
        assert not orch_fail._get_lock(project.id).locked()

        # 2) Project state MUST be FAILED at Stage 3 (RESEARCH)
        failed_proj = db.get_project(project.id)
        assert failed_proj is not None
        assert failed_proj.stage == StageStatus.FAILED
        assert failed_proj.failed_stage == StageStatus.RESEARCH

        # 3) state/stage3_checkpoint.json MUST exist and preserve batch #1 verified records!
        ckpt = load_stage3_checkpoint(workspace)
        assert ckpt is not None
        assert ckpt.completed is False
        assert ckpt.total_candidates == 15
        assert ckpt.processed_candidates >= 5
        assert len(ckpt.verified_records) >= 5

        # 4) Activity Log received batch progress + English failure guidance mentioning Resume
        log_messages = [
            ev.payload.get("message", "")
            for ev in emitted_events
            if ev.event_type == "log_message"
        ]
        assert any("Stage 3 · Verified" in m for m in log_messages)
        assert any("Paused at Stage 3" in m and "Resume" in m for m in log_messages)
        error_events = [ev for ev in emitted_events if ev.event_type == "error"]
        assert len(error_events) == 1
        assert error_events[0].payload["stage"] == "FAILED"
        assert error_events[0].payload["failed_stage"] == "RESEARCH"

        # 5) REST state snapshot reports running=False and stage=FAILED (unlocks Header Resume button)
        app = create_app(settings=settings, db=db, orchestrator=orch_fail)
        with TestClient(app) as client:
            state_resp = client.get(f"/api/projects/{project.id}/state")
            assert state_resp.status_code == 200
            state_body = state_resp.json()
            assert state_body["running"] is False
            assert state_body["project"]["stage"] == "FAILED"
            assert state_body["stage3_checkpoint"]["completed"] is False
            assert state_body["stage3_checkpoint"]["processed_candidates"] >= 5

        # --- Phase B: Resume from checkpoint -> skips already-verified batch #1, completes Stage 3 & Stage 4 ---
        resumed_batch_sizes: list[int] = []

        class _TrackingResumeResearcher(ResearcherAgent):
            async def research(self, **kwargs: Any) -> Any:
                async def _ok_verifier(
                    batch: Sequence[ReferenceRecord], batch_idx: int
                ) -> list[ReferenceRecord]:
                    resumed_batch_sizes.append(len(batch))
                    return list(batch)

                kwargs["batch_verifier"] = _ok_verifier
                return await super().research(**kwargs)

        orch_resume = PipelineOrchestrator(
            db=db,
            settings=settings,
            llm=_MinimalOutlineLLM(),  # type: ignore[arg-type]
            workspaces_dir=workspaces_dir,
            researcher=_TrackingResumeResearcher(
                batch_size=STAGE3_BATCH_SIZE,
                max_concurrent_batches=STAGE3_MAX_CONCURRENT_BATCHES,
                enable_llm_curation=False,
            ),
            http_client=mock_http,
            visual_runner=_empty_visuals,
        )
        resumed_outline = await orch_resume.resume_pipeline(project.id)
        assert isinstance(resumed_outline, Outline)
        # Only remaining unverified candidates were processed (<= 10 instead of all 15)
        assert sum(resumed_batch_sizes) <= 10
        assert sum(resumed_batch_sizes) > 0

        final_ckpt = load_stage3_checkpoint(workspace)
        assert final_ckpt is not None
        assert final_ckpt.completed is True
        assert final_ckpt.processed_candidates == 15

        resumed_proj = db.get_project(project.id)
        assert resumed_proj is not None
        assert resumed_proj.stage == StageStatus.AWAITING_OUTLINE_APPROVAL
