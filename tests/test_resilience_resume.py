"""Unit & integration tests for LLM retry/backoff/fallback resilience and Stage 5 checkpoint resume."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from pydantic import BaseModel

from app.agents.critic import CriticAuditPayload
from app.agents.writer import WriterDraftPayload
from app.config import ModelTier, Settings, WorkspacePaths, init_project_workspace
from app.database import Database
from app.main import create_app
from app.pipeline.orchestrator import (
    ChartScriptPayload,
    PipelineEvent,
    PipelineExportResult,
    PipelineOrchestrator,
)
from app.schemas.pipeline import (
    CoreConcept,
    DraftSection,
    ExecutionPlan,
    Outline,
    OutlineSection,
    ResearchNote,
    VisualPlanItem,
)
from app.schemas.profile import ProfessorProfile
from app.schemas.project import Project, ProjectCreate, StageStatus
from app.services.llm_client import (
    LLMClient,
    LLMStructuredOutputError,
    LLMTransientError,
    bind_llm_retry_logger,
)
from app.services.research import (
    ReferenceRecord,
    ResearchResult,
    format_bibtex_entry,
    save_research_notes,
)
from app.services.visual_agent import VisualGatheringResult, load_asset_catalog

T = TypeVar("T", bound=BaseModel)


class _SamplePayload(BaseModel):
    topic: str
    score: int


class _FakeResponse:
    def __init__(self, *, text: str = "", parsed: Any = None) -> None:
        self.text = text
        self.parsed = parsed


def _make_503_error(
    message: str = "This model is currently experiencing high demand.",
) -> genai_errors.APIError:
    return genai_errors.APIError(
        503,
        {"error": {"code": 503, "message": message, "status": "UNAVAILABLE"}},
    )


def _make_429_error(
    message: str = "Resource has been exhausted (e.g. check quota).",
) -> genai_errors.APIError:
    return genai_errors.APIError(
        429,
        {"error": {"code": 429, "message": message, "status": "RESOURCE_EXHAUSTED"}},
    )


def _make_fake_genai_client(outcomes: list[Any], recorded_models: list[str]) -> Any:
    class _FakeAsyncModels:
        async def generate_content(
            self, *, model: str, contents: Any, config: Any = None
        ) -> Any:
            recorded_models.append(model)
            outcome = outcomes.pop(0)
            if callable(outcome):
                return outcome(model=model, contents=contents, config=config)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    class _FakeGenAIClient:
        def __init__(self) -> None:
            self.aio = type("Aio", (), {"models": _FakeAsyncModels()})()

    return _FakeGenAIClient()


# ---------------------------------------------------------------------------
# 1. LLMClient Retry, Backoff, Jitter, Fallback & SSE Retry Log Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_llm_client_503_unavailable_twice_then_succeeds_on_third_attempt() -> (
    None
):
    """Mock 503 UNAVAILABLE twice, then succeed on attempt 3 with 4s -> 8s backoff and SSE retry logs."""
    recorded_models: list[str] = []
    recorded_sleeps: list[float] = []
    retry_logs: list[tuple[str, str]] = []

    outcomes: list[Any] = [
        _make_503_error(),
        _make_503_error(),
        _FakeResponse(text='{"topic": "Resilience", "score": 97}'),
    ]

    async def fake_sleep(delay: float) -> None:
        recorded_sleeps.append(delay)

    settings = Settings(
        GEMINI_API_KEY="unit-test-key",
        MODEL_FAST="gemini-2.5-flash",
        MODEL_SMART="gemini-2.5-flash",
        MODEL_FALLBACK="gemini-2.5-pro",
    )
    llm = LLMClient(
        settings=settings,
        client=_make_fake_genai_client(outcomes, recorded_models),
        jitter=False,
        sleep_fn=fake_sleep,
    )

    with bind_llm_retry_logger(lambda msg, lvl: retry_logs.append((lvl, msg))):
        result = await llm.generate_structured(
            "Draft section 1", _SamplePayload, tier="smart"
        )

    assert result == _SamplePayload(topic="Resilience", score=97)
    assert recorded_models == ["gemini-2.5-flash"] * 3
    assert recorded_sleeps == [4.0, 8.0]
    assert len(retry_logs) == 2
    assert all(lvl == "warning" for lvl, _ in retry_logs)
    assert "attempt 1/6" in retry_logs[0][1]
    assert "attempt 2/6" in retry_logs[1][1]

    # Also verify bounded jitter when jitter=True
    jitter_sleeps: list[float] = []
    jitter_models: list[str] = []
    jitter_outcomes: list[Any] = [
        _make_503_error(),
        _make_503_error(),
        _FakeResponse(text='{"topic": "Jitter", "score": 95}'),
    ]

    async def capture_jitter(delay: float) -> None:
        jitter_sleeps.append(delay)

    llm_jitter = LLMClient(
        settings=settings,
        client=_make_fake_genai_client(jitter_outcomes, jitter_models),
        jitter=True,
        sleep_fn=capture_jitter,
    )
    parsed_jitter = await llm_jitter.generate_structured(
        "Draft with jitter", _SamplePayload, tier="smart"
    )
    assert parsed_jitter.topic == "Jitter"
    assert len(jitter_sleeps) == 2
    assert 3.0 <= jitter_sleeps[0] <= 5.0
    assert 6.0 <= jitter_sleeps[1] <= 10.0


@pytest.mark.asyncio
async def test_llm_client_switches_to_model_fallback_after_three_consecutive_overload_errors() -> (
    None
):
    """After 3 consecutive 503/429 responses on primary model, automatically switch to MODEL_FALLBACK."""
    recorded_models: list[str] = []
    recorded_sleeps: list[float] = []
    retry_logs: list[tuple[str, str]] = []

    outcomes: list[Any] = [
        _make_503_error(),
        _make_429_error(),
        _make_503_error(),
        _FakeResponse(text='{"topic": "Fallback Success", "score": 99}'),
    ]

    async def fake_sleep(delay: float) -> None:
        recorded_sleeps.append(delay)

    settings = Settings(
        GEMINI_API_KEY="unit-test-key",
        MODEL_FAST="gemini-2.5-flash",
        MODEL_SMART="gemini-2.5-flash",
        MODEL_FALLBACK="gemini-2.5-pro",
    )
    llm = LLMClient(
        settings=settings,
        client=_make_fake_genai_client(outcomes, recorded_models),
        jitter=False,
        sleep_fn=fake_sleep,
        on_retry_log=lambda msg, lvl: retry_logs.append((lvl, msg)),
    )

    result = await llm.generate_structured(
        "Draft section", _SamplePayload, tier="smart"
    )
    assert result == _SamplePayload(topic="Fallback Success", score=99)
    assert recorded_models == [
        "gemini-2.5-flash",
        "gemini-2.5-flash",
        "gemini-2.5-flash",
        "gemini-2.5-pro",
    ]
    assert recorded_sleeps == [4.0, 8.0, 16.0]
    assert len(retry_logs) == 3
    assert "switching to fallback model 'gemini-2.5-pro'" in retry_logs[2][1]


@pytest.mark.asyncio
async def test_llm_client_six_attempt_backoff_schedule_and_separate_schema_policy() -> (
    None
):
    """Verify full 6-attempt 4->8->16->30->45s transient schedule, timeout retries, and separate schema policy."""
    # 1) Exhaust all 6 transient attempts with 503 -> switches to fallback after 3rd and raises LLMTransientError
    recorded_models: list[str] = []
    recorded_sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        recorded_sleeps.append(delay)

    settings = Settings(
        GEMINI_API_KEY="unit-test-key",
        MODEL_FAST="gemini-2.5-flash",
        MODEL_SMART="gemini-2.5-flash",
        MODEL_FALLBACK="gemini-2.5-flash, gemini-2.5-pro",
    )
    assert settings.get_fallback_models("gemini-2.5-flash") == ["gemini-2.5-pro"]
    assert settings.get_fallback_model("gemini-2.5-pro") == "gemini-2.5-flash"

    llm_exhaust = LLMClient(
        settings=settings,
        client=_make_fake_genai_client(
            [_make_503_error() for _ in range(6)], recorded_models
        ),
        jitter=False,
        sleep_fn=fake_sleep,
    )
    with pytest.raises(LLMTransientError):
        await llm_exhaust.generate_text("Draft summary", tier="fast")

    assert recorded_models == [
        "gemini-2.5-flash",
        "gemini-2.5-flash",
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemini-2.5-pro",
        "gemini-2.5-pro",
    ]
    assert recorded_sleeps == [4.0, 8.0, 16.0, 30.0, 45.0]

    # 2) Timeout uses transient backoff schedule
    timeout_models: list[str] = []
    timeout_sleeps: list[float] = []

    async def timeout_sleep(delay: float) -> None:
        timeout_sleeps.append(delay)

    llm_timeout = LLMClient(
        settings=settings,
        client=_make_fake_genai_client(
            [asyncio.TimeoutError(), _FakeResponse(text="Recovered after timeout")],
            timeout_models,
        ),
        jitter=False,
        sleep_fn=timeout_sleep,
    )
    assert (
        await llm_timeout.generate_text("Ping", tier="fast")
        == "Recovered after timeout"
    )
    assert timeout_sleeps == [4.0]

    # 3) Schema validation errors use separate shorter backoff (1s -> 2s -> 4s, max 4 attempts) and do NOT switch fallback
    schema_models: list[str] = []
    schema_sleeps: list[float] = []

    async def schema_sleep(delay: float) -> None:
        schema_sleeps.append(delay)

    llm_schema = LLMClient(
        settings=settings,
        client=_make_fake_genai_client(
            [_FakeResponse(text="invalid-json") for _ in range(4)],
            schema_models,
        ),
        jitter=False,
        sleep_fn=schema_sleep,
    )
    with pytest.raises(LLMStructuredOutputError):
        await llm_schema.generate_structured(
            "Schema test", _SamplePayload, tier="smart"
        )

    assert schema_models == ["gemini-2.5-flash"] * 4
    assert schema_sleeps == [1.0, 2.0, 4.0]


# ---------------------------------------------------------------------------
# 2. Database `failed_stage` Migration & Persistence Test
# ---------------------------------------------------------------------------


def test_database_failed_stage_migration_and_persistence(tmp_path: Path) -> None:
    """Verify legacy DBs auto-migrate `failed_stage` and stage transitions persist/clear it cleanly."""
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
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

    db = Database(db_path)
    db.init_db()

    project = db.create_project(
        ProjectCreate(
            title="Checkpoint Migration Test",
            topic="Testing failed_stage SQLite migration",
            target_word_count=1200,
            language="en",
        )
    )
    assert project.stage == StageStatus.INPUT
    assert project.failed_stage is None

    db.update_project_stage(
        project.id, StageStatus.FAILED, failed_stage=StageStatus.DRAFTING
    )
    failed_proj = db.get_project(project.id)
    assert failed_proj is not None
    assert failed_proj.stage == StageStatus.FAILED
    assert failed_proj.failed_stage == StageStatus.DRAFTING

    # Transitioning back to an active stage automatically clears `failed_stage`
    db.update_project_stage(project.id, StageStatus.DRAFTING)
    resumed_proj = db.get_project(project.id)
    assert resumed_proj is not None
    assert resumed_proj.stage == StageStatus.DRAFTING
    assert resumed_proj.failed_stage is None


# ---------------------------------------------------------------------------
# 3. Stage 5 Failure Checkpoint + SSE Retry Logs + Resume Without Stages 1–4
# ---------------------------------------------------------------------------


def _seed_stage4_completed_workspace(
    db: Database,
    settings: Settings,
    *,
    title: str = "Resumable Stage 5 Essay",
) -> tuple[Project, WorkspacePaths, Outline]:
    """Seed a project whose Stages 1–4 have already completed cleanly on disk and in SQLite."""
    project = db.create_project(
        ProjectCreate(
            title=title,
            topic="Evaluating distributed fault tolerance and checkpoint resumption",
            target_word_count=800,
            language="en",
        )
    )
    workspace = init_project_workspace(
        project.slug, workspaces_dir=settings.resolved_workspaces_dir
    )
    (workspace.inputs / "slides.md").write_text(
        "# Fault Tolerance\n\nCheckpointing prevents recomputing completed stages.\n",
        encoding="utf-8",
    )
    db.insert_document_chunks(
        [
            (
                project.id,
                "slides.md",
                "Slide 1",
                "Checkpointing prevents recomputing completed stages in multi-step pipelines.",
            )
        ]
    )

    plan = ExecutionPlan(
        core_concepts_from_slides=[
            CoreConcept(
                concept="Checkpointing",
                source_file="slides.md",
                location_label="Slide 1",
            )
        ],
        external_research_queries=["distributed checkpoint recovery"],
        visual_plan=[],
    )
    workspace.execution_plan_json.write_text(
        plan.model_dump_json(indent=2), encoding="utf-8"
    )

    records = [
        ReferenceRecord(
            cite_key="Lamport1978Time",
            entry_type="article",
            title="Time, Clocks, and the Ordering of Events in a Distributed System",
            authors=["Leslie Lamport"],
            year=1978,
            venue="Communications of the ACM",
            doi="10.1145/359545.359563",
            url="https://doi.org/10.1145/359545.359563",
            source_api="crossref",
            abstract="Logical clocks define partial event ordering in distributed systems.",
            key_takeaways=[
                "Logical clocks enable consistent distributed state tracking."
            ],
        ),
        ReferenceRecord(
            cite_key="Chandy1985Snapshots",
            entry_type="article",
            title="Distributed Snapshots: Determining Global States of Distributed Systems",
            authors=["K. Mani Chandy", "Leslie Lamport"],
            year=1985,
            venue="ACM TOCS",
            doi="10.1145/214451.214456",
            url="https://doi.org/10.1145/214451.214456",
            source_api="crossref",
            abstract="Global snapshots enable reliable checkpoint recovery without stopping execution.",
            key_takeaways=[
                "Global snapshots allow resuming distributed workflows safely."
            ],
        ),
    ]
    workspace.references_bib.write_text(
        "\n\n".join(format_bibtex_entry(r) for r in records) + "\n",
        encoding="utf-8",
    )
    save_research_notes(
        workspace.research_notes_json, [r.to_research_note() for r in records]
    )

    outline = Outline(
        title="Fault-Tolerant Pipeline Resumption",
        sections=[
            OutlineSection(
                id="sec_01",
                title="Foundations of Checkpointing",
                target_words=400,
                key_arguments=[
                    "Checkpoints isolate failures without full recomputation"
                ],
                assigned_cite_keys=["Lamport1978Time", "Slide 1"],
                assigned_figures=[],
                rubric_mapping=["Conceptual Accuracy & Slide Grounding"],
            ),
            OutlineSection(
                id="sec_02",
                title="Snapshot Recovery and Resilience",
                target_words=400,
                key_arguments=[
                    "Distributed snapshots enable deterministic mid-stage resume"
                ],
                assigned_cite_keys=["Chandy1985Snapshots"],
                assigned_figures=[],
                rubric_mapping=["Critical Analysis & Evidence Depth"],
            ),
        ],
    )
    workspace.outline_json.write_text(
        outline.model_dump_json(indent=2), encoding="utf-8"
    )
    db.update_project_stage(project.id, StageStatus.AWAITING_OUTLINE_APPROVAL)
    return project, workspace, outline


async def _mock_compiler_hook(
    project: Project,
    outline: Outline,
    profile: ProfessorProfile,
    workspace: WorkspacePaths,
    drafts: Sequence[DraftSection],
) -> dict[str, Any]:
    workspace.output.mkdir(parents=True, exist_ok=True)
    workspace.final_essay_typ.write_text(f"= {outline.title}\n", encoding="utf-8")
    return {
        "pdf_compiled": False,
        "final_essay_md_path": str(workspace.final_essay_md),
        "final_essay_typ_path": str(workspace.final_essay_typ),
        "final_essay_pdf_path": "",
        "warnings": [],
    }


@pytest.mark.asyncio
async def test_stage5_failure_emits_sse_retry_logs_sets_failed_stage_and_resumes_skipping_completed_drafts(
    tmp_path: Path,
) -> None:
    """Fail mid-Stage-5 on sec_02 after sec_01 completes; verify failed_stage=DRAFTING, SSE retry logs, and Resume skipping Stages 1-4 and sec_01."""
    workspaces_dir = tmp_path / "workspaces"
    db_path = tmp_path / "resilience.db"
    settings = Settings(
        GEMINI_API_KEY="unit-test-key",
        MODEL_FAST="gemini-2.5-flash",
        MODEL_SMART="gemini-2.5-flash",
        MODEL_FALLBACK="gemini-2.5-pro",
        WORKSPACES_DIR=workspaces_dir,
        DATABASE_PATH=db_path,
    )
    db = Database(db_path)
    db.init_db()

    project, workspace, _outline = _seed_stage4_completed_workspace(db, settings)

    # --- Phase A: Stage 5 drafts sec_01 cleanly, then sec_02 exhausts 6 x 503 UNAVAILABLE ---
    sec1_pad = " ".join(
        [
            "Durable checkpointing writes validated intermediate artifacts to local storage after each pipeline boundary so unexpected network outages or process restarts never erase finished upstream work.",
            "By pairing immutable stage outputs with explicit state transitions in SQLite, a resumable orchestrator determines precisely which artifacts remain valid and skips redundant model calls upon restart.",
            "Logical timestamps and causal ordering clarify which events occurred before a failure boundary, ensuring that downstream sections observe a coherent history of prior drafts and verified references.",
            "Separating deterministic validation from model generation guarantees that only clean drafts earn approval markers on disk, preventing corrupted partial files from poisoning subsequent recovery runs.",
            "Operational telemetry emitted through server-sent events gives users transparent visibility into transient retries, fallback model switches, and exact recovery points without requiring manual log inspection.",
            "In long multi-stage research workflows, isolating each completed section protects both latency budgets and API quotas while keeping final document assembly strictly reproducible across interruptions.",
        ]
        * 3
    )
    sec2_pad = " ".join(
        [
            "Consistent global snapshots capture both local state and in-flight dependencies so a distributed or multi-stage pipeline restarts from an exact consistent cut rather than replaying completed computation from scratch.",
            "When a transient service overload halts execution midway through drafting, persisted outline specifications, reference bibliographies, and approved section files provide all context needed to resume immediately on the unfinished section.",
            "Deterministic resume logic checks both disk artifacts and critic approval logs before skipping a section, ensuring that unapproved or missing drafts are safely regenerated without duplicating already approved work.",
            "Passing a compact rolling summary extracted directly from prior approved drafts maintains narrative continuity across section boundaries with zero extra model overhead during recovery.",
            "Fallback routing across backup models complements local checkpointing by absorbing temporary provider congestion before escalating a clean failed stage marker to the user interface.",
            "Together, snapshot recovery and stage-level persistence convert fragile end-to-end generation runs into resilient workflows capable of completing long academic manuscripts reliably under real-world API instability.",
        ]
        * 3
    )
    sec1_md = (
        "## Foundations of Checkpointing\n\n"
        "Course slides establish that checkpointing prevents recomputing completed stages [Slide 1]. "
        "Logical event ordering further anchors fault recovery guarantees [@Lamport1978Time]. "
        f"{sec1_pad}\n\n"
        "- Preserves completed artifacts on disk\n"
        "- Isolates transient API failures"
    )
    sec2_md = (
        "## Snapshot Recovery and Resilience\n\n"
        "Distributed snapshots allow pipelines to recover deterministically from the exact point of interruption [@Chandy1985Snapshots]. "
        f"{sec2_pad}\n\n"
        "- Avoids redundant upstream stages\n"
        "- Resumes directly from unfinished sections"
    )

    phase_a_models: list[str] = []
    phase_a_sleeps: list[float] = []
    phase_a_outcomes: list[Any] = [
        # sec_01 writer succeeds after 1 transient 503 (tests live SSE retry log!)
        _make_503_error(),
        _FakeResponse(text=WriterDraftPayload(content_md=sec1_md).model_dump_json()),
        # sec_01 humanize pass (MODEL_FAST)
        _FakeResponse(text=sec1_md),
        # sec_01 critic passes
        _FakeResponse(
            text=CriticAuditPayload(
                rubric_score=96, style_passed=True, issues=[]
            ).model_dump_json()
        ),
        # sec_01 rolling summary is pure-Python (0 LLM calls)
        # sec_02 writer fails 6 times with 503 -> switches to fallback after 3rd, then raises LLMTransientError
        _make_503_error(),
        _make_503_error(),
        _make_503_error(),
        _make_503_error(),
        _make_503_error(),
        _make_503_error(),
    ]

    async def fast_sleep(delay: float) -> None:
        phase_a_sleeps.append(delay)

    llm_fail = LLMClient(
        settings=settings,
        client=_make_fake_genai_client(phase_a_outcomes, phase_a_models),
        jitter=False,
        sleep_fn=fast_sleep,
    )
    orch_fail = PipelineOrchestrator(
        db=db,
        settings=settings,
        llm=llm_fail,
        workspaces_dir=workspaces_dir,
        compiler_hook=_mock_compiler_hook,
        use_vision_captioning=False,
    )

    queue_fail = orch_fail.event_bus.register_queue(project.id)
    with pytest.raises(LLMTransientError):
        await orch_fail.approve_outline_and_resume(project.id)

    events_fail: list[PipelineEvent] = []
    while not queue_fail.empty():
        events_fail.append(queue_fail.get_nowait())
    orch_fail.event_bus.unregister_queue(project.id, queue_fail)

    # Verify DB persisted stage=FAILED and failed_stage=DRAFTING
    failed_proj = db.get_project(project.id)
    assert failed_proj is not None
    assert failed_proj.stage == StageStatus.FAILED
    assert failed_proj.failed_stage == StageStatus.DRAFTING
    assert (workspace.drafts / "sec_01.md").is_file()
    assert not (workspace.drafts / "sec_02.md").is_file()

    # Verify SSE emitted log_message events during retry waits AND error event with failed_stage=DRAFTING
    retry_sse_logs = [
        ev
        for ev in events_fail
        if ev.event_type == "log_message"
        and ev.payload.get("level") == "warning"
        and "Retrying in" in ev.payload.get("message", "")
    ]
    # 1 retry wait on sec_01 + 5 retry waits on sec_02 (one of which mentions switching to fallback)
    assert len(retry_sse_logs) >= 5
    assert any(
        "switching to fallback model 'gemini-2.5-pro'" in ev.payload.get("message", "")
        for ev in events_fail
        if ev.event_type == "log_message"
    )
    error_events = [ev for ev in events_fail if ev.event_type == "error"]
    assert len(error_events) == 1
    assert error_events[0].payload["stage"] == StageStatus.FAILED.value
    assert error_events[0].payload["failed_stage"] == StageStatus.DRAFTING.value

    # --- Phase B: Resume Pipeline from FAILED (failed_stage=DRAFTING) ---
    # Stages 1-4 spies must NEVER be called!
    resume_models: list[str] = []
    resume_prompts: list[str] = []

    def _resume_responder(*, model: str, contents: Any, config: Any = None) -> Any:
        prompt_str = str(contents)
        resume_prompts.append(prompt_str)
        schema = getattr(config, "response_schema", None)
        props = schema.get("properties", {}) if isinstance(schema, dict) else {}
        if (
            schema is ExecutionPlan
            or schema is Outline
            or schema is ChartScriptPayload
            or any(
                k in props
                for k in ("core_concepts_from_slides", "sections", "script_code")
            )
        ):
            raise AssertionError(
                f"Stage 1-4 agent schema {schema} must NOT run during Stage 5 resume!"
            )
        if schema is WriterDraftPayload or "content_md" in props:
            assert "Section ID: sec_02" in prompt_str, (
                "sec_01 was already completed and must be skipped on resume!"
            )
            return _FakeResponse(
                text=WriterDraftPayload(content_md=sec2_md).model_dump_json()
            )
        if schema is CriticAuditPayload or "rubric_score" in props:
            return _FakeResponse(
                text=CriticAuditPayload(
                    rubric_score=95, style_passed=True, issues=[]
                ).model_dump_json()
            )
        if "# Original Draft Markdown\n" in prompt_str:
            return _FakeResponse(text=sec2_md)
        # Rolling summary for sec_01 passed into sec_02
        return _FakeResponse(text="Resumed summary of sec_01 checkpoint foundations.")

    async def forbid_research(*args: Any, **kwargs: Any) -> ResearchResult:
        raise AssertionError("Stage 3 research must NOT re-run on Stage 5 resume!")

    async def forbid_visuals(*args: Any, **kwargs: Any) -> VisualGatheringResult:
        raise AssertionError("Stage 3 visuals must NOT re-run on Stage 5 resume!")

    llm_resume = LLMClient(
        settings=settings,
        client=_make_fake_genai_client(
            [_resume_responder for _ in range(10)], resume_models
        ),
        jitter=False,
        sleep_fn=fast_sleep,
    )
    orch_resume = PipelineOrchestrator(
        db=db,
        settings=settings,
        llm=llm_resume,
        workspaces_dir=workspaces_dir,
        research_runner=forbid_research,
        visual_runner=forbid_visuals,
        compiler_hook=_mock_compiler_hook,
        use_vision_captioning=False,
    )

    result = await orch_resume.resume_pipeline(project.id)
    assert isinstance(result, PipelineExportResult)
    assert result.stage == StageStatus.EXPORTED
    assert len(result.drafts) == 2
    assert (workspace.drafts / "sec_01.md").is_file()
    assert (workspace.drafts / "sec_02.md").is_file()
    assert workspace.final_essay_md.is_file()

    # Verify only 3 LLM calls happened on resume: writer(sec_02) + humanize(sec_02) + critic(sec_02) (rolling summary is pure-Python)
    assert len(resume_models) == 3

    final_proj = db.get_project(project.id)
    assert final_proj is not None
    assert final_proj.stage == StageStatus.EXPORTED
    assert final_proj.failed_stage is None


def test_resume_api_from_stage5_failed_sec01_skips_stages_1_to_4_and_ui_wiring(
    tmp_path: Path,
) -> None:
    """Verify REST `/resume` (and `/run` without force_restart) resumes FAILED at Stage 5 sec_01 without re-running Stages 1-4."""
    workspaces_dir = tmp_path / "workspaces"
    db_path = tmp_path / "api_resume.db"
    settings = Settings(
        GEMINI_API_KEY="unit-test-key",
        MODEL_FAST="gemini-2.5-flash",
        MODEL_SMART="gemini-2.5-pro",
        MODEL_FALLBACK="gemini-2.5-pro",
        WORKSPACES_DIR=workspaces_dir,
        DATABASE_PATH=db_path,
    )
    db = Database(db_path)
    db.init_db()

    project, workspace, _outline = _seed_stage4_completed_workspace(
        db, settings, title="Stage 5 Sec01 API Resume"
    )
    # Simulate failure right on sec_01 before any draft finished
    db.update_project_stage(
        project.id, StageStatus.FAILED, failed_stage=StageStatus.DRAFTING
    )

    drafted_sections: list[str] = []

    class _Stage5OnlyLLM:
        def resolve_model(self, tier: ModelTier) -> str:
            return settings.get_model_name(tier)

        async def generate_structured(
            self,
            contents: str | Sequence[Any],
            response_schema: type[T],
            *,
            tier: ModelTier = "smart",
            system_instruction: str | None = None,
            temperature: float | None = None,
            max_output_tokens: int | None = None,
        ) -> T:
            prompt = str(contents)
            if response_schema in (ExecutionPlan, Outline, ChartScriptPayload):
                raise AssertionError(
                    f"Stage 1-4 schema {response_schema.__name__} must NOT execute on Stage 5 resume!"
                )
            if response_schema is WriterDraftPayload:
                sec_pad = " ".join(
                    [
                        "Durable checkpointing persists validated stage artifacts and SQLite state markers so pipeline resumption skips finished stages cleanly.",
                        "Separating deterministic validation from generation ensures only verified sections advance while protecting API quotas and latency budgets.",
                        "Logical event ordering and consistent snapshots guarantee coherent recovery across transient service failures without duplicating prior drafts.",
                        "Passing rolling summaries across sections preserves argumentative continuity with zero extra model overhead during Stage 5 recovery.",
                    ]
                    * 6
                )
                if "Section ID: sec_01" in prompt:
                    drafted_sections.append("sec_01")
                    return WriterDraftPayload(
                        content_md=(
                            "## Foundations of Checkpointing\n\n"
                            "Checkpointing prevents recomputing completed stages [Slide 1] [@Lamport1978Time]. "
                            f"{sec_pad}\n\n"
                            "- Fast recovery"
                        )
                    )  # type: ignore[return-value]
                drafted_sections.append("sec_02")
                return WriterDraftPayload(
                    content_md=(
                        "## Snapshot Recovery and Resilience\n\n"
                        "Global snapshots allow deterministic resumption [@Chandy1985Snapshots]. "
                        f"{sec_pad}\n\n"
                        "- Preserves prior drafts"
                    )
                )  # type: ignore[return-value]
            if response_schema is CriticAuditPayload:
                return CriticAuditPayload(rubric_score=96, style_passed=True, issues=[])  # type: ignore[return-value]
            raise AssertionError(f"Unexpected schema {response_schema}")

        async def generate_text(
            self,
            contents: str | Sequence[Any],
            *,
            tier: ModelTier = "fast",
            system_instruction: str | None = None,
            temperature: float | None = None,
            max_output_tokens: int | None = None,
        ) -> str:
            prompt_text = str(contents)
            if "# Original Draft Markdown\n" in prompt_text:
                return prompt_text.split("# Original Draft Markdown\n", 1)[1].strip()
            return "Section 1 summary for section 2."

    async def forbid_research(*args: Any, **kwargs: Any) -> ResearchResult:
        raise AssertionError("Research must NOT run when resuming Stage 5!")

    async def forbid_visuals(*args: Any, **kwargs: Any) -> VisualGatheringResult:
        raise AssertionError("Visuals must NOT run when resuming Stage 5!")

    orchestrator = PipelineOrchestrator(
        db=db,
        settings=settings,
        llm=_Stage5OnlyLLM(),
        workspaces_dir=workspaces_dir,
        research_runner=forbid_research,
        visual_runner=forbid_visuals,
        compiler_hook=_mock_compiler_hook,
        use_vision_captioning=False,
    )
    app = create_app(settings=settings, db=db, orchestrator=orchestrator)

    with TestClient(app) as client:
        # 1) State snapshot exposes `failed_stage: "DRAFTING"` so the UI highlights Step 5 red
        state_res = client.get(f"/api/projects/{project.id}/state")
        assert state_res.status_code == 200
        state_data = state_res.json()
        assert state_data["project"]["stage"] == "FAILED"
        assert state_data["project"]["failed_stage"] == "DRAFTING"

        # 2) UI assets include Resume action wiring and `failed_stage` stepper handling
        index_html = client.get("/").text
        app_js = client.get("/static/js/app.js").text
        assert "header-primary-run-btn" in index_html
        assert "resumePipeline()" in index_html
        assert "Resume" in app_js
        assert "/resume" in app_js
        assert "failed_stage" in app_js

        # 3) Clicking Resume Pipeline calls POST /api/projects/{id}/resume -> drafts sec_01 & sec_02 directly
        resume_res = client.post(
            f"/api/projects/{project.id}/resume",
            params={"background": "false"},
        )
        assert resume_res.status_code == 200
        body = resume_res.json()
        assert body["status"] == "exported"
        assert body["stage"] == "EXPORTED"

        assert drafted_sections == ["sec_01", "sec_02"]
        assert (workspace.drafts / "sec_01.md").is_file()
        assert (workspace.drafts / "sec_02.md").is_file()
        assert workspace.final_essay_md.is_file()

        after_state = client.get(f"/api/projects/{project.id}/state").json()
        assert after_state["project"]["stage"] == "EXPORTED"
        assert after_state["project"]["failed_stage"] is None
