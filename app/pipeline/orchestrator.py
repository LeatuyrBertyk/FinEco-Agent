"""Async 6-stage resumable pipeline state machine and real-time SSE event broker."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from app.agents.critic import (
    DEFAULT_MIN_RUBRIC_SCORE,
    CriticAgent,
    load_critic_logs,
    needs_revision,
    save_critic_logs,
)
from app.agents.dialectical_agent import DialecticalAgent
from app.agents.outliner import OutlinerAgent, load_outline, save_outline
from app.agents.planner import PlannerAgent, load_execution_plan
from app.agents.quant_analyst import (
    QuantAnalystAgent,
    discover_tabular_files,
    load_quant_results,
)
from app.agents.researcher import (
    ResearcherAgent,
    load_stage3_checkpoint,
)
from app.agents.writer import (
    WriterAgent,
    count_words,
    load_draft_section,
    save_draft_section,
)
from app.config import Settings, WorkspacePaths, get_settings, init_project_workspace
from app.database import Database
from app.pipeline.section_writer import SectionWriterAgent
from app.pipeline.state import SectionDraftWriteGuard, WorkflowState
from app.schemas.pipeline import (
    ChunkSearchResult,
    CriticReport,
    DraftSection,
    ExecutionPlan,
    Outline,
    OutlineSection,
    ResearchNote,
    VisualPlanItem,
)
from app.schemas.profile import ProfessorProfile
from app.schemas.project import AssetCatalog, IngestionResult, Project, StageStatus
from app.services.compiler import EssayCompiler, assemble_markdown_essay
from app.services.ingestion import (
    ImageCaptioner,
    ingest_project,
    load_extracted_tables,
    load_source_metadata,
    load_tabular_summaries,
)
from app.services.llm_client import (
    LLMClient,
    LLMClientProtocol,
    bind_llm_retry_logger,
    call_llm_structured,
)
from app.services.memory_manager import MemoryManager
from app.services.rag_engine import HybridRAGEngine
from app.services.research import (
    ResearchResult,
    load_research_notes,
    run_research_queries,
)
from app.services.security import SecurityGuard
from app.services.skill_manager import SkillManager
from app.services.trace import TraceLogger
from app.services.validators import (
    extract_citations_from_markdown,
    extract_declared_cross_ref_ids,
    extract_image_paths_from_markdown,
    validate_markdown_draft,
    validate_outline,
)
from app.services.verifier import ProgrammaticVerifier
from app.services.visual_agent import (
    VisualGatheringResult,
    execute_visual_plan,
    load_asset_catalog,
    validate_matplotlib_script,
)

logger = logging.getLogger(__name__)

MAX_REVISIONS_PER_SECTION = 2
MAX_REVISION_ITERATIONS = MAX_REVISIONS_PER_SECTION + 1

PipelineEventType = Literal[
    "stage_started",
    "log_message",
    "section_updated",
    "critic_result",
    "awaiting_approval",
    "pdf_compiled",
    "error",
]

ResearchRunner = Callable[[Sequence[str], WorkspacePaths], Awaitable[ResearchResult]]
VisualRunner = Callable[
    [Sequence[VisualPlanItem], WorkspacePaths, str, dict[int, str]],
    Awaitable[VisualGatheringResult],
]
CompilerHook = Callable[
    [Project, Outline, ProfessorProfile, WorkspacePaths, Sequence[DraftSection]],
    Awaitable[dict[str, Any]],
]

_STAGE_ORDER: dict[StageStatus, int] = {
    StageStatus.INPUT: 0,
    StageStatus.INGESTING: 1,
    StageStatus.PLANNING: 2,
    StageStatus.RESEARCH: 3,
    StageStatus.AWAITING_OUTLINE_APPROVAL: 4,
    StageStatus.DRAFTING: 5,
    StageStatus.EXPORTING: 6,
    StageStatus.EXPORTED: 7,
    StageStatus.FAILED: -1,
}


class PipelineError(RuntimeError):
    """Base error for pipeline orchestration failures."""


class ProjectNotFoundError(PipelineError):
    """Raised when a requested project ID does not exist in SQLite."""


class PipelineStateError(PipelineError):
    """Raised when a pipeline action is invoked in an incompatible project state."""


class OutlineValidationError(PipelineError):
    """Raised when a user-submitted or persisted outline fails deterministic validation."""

    def __init__(self, message: str, errors: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.errors = list(errors)


class ChartScriptPayload(BaseModel):
    """Structured output returned by `MODEL_FAST` when synthesizing a Matplotlib chart script."""

    script_code: str = Field(min_length=1)


class PipelineEvent(BaseModel):
    """Single real-time SSE event emitted by the 6-stage orchestrator."""

    id: int = 0
    project_id: str
    event_type: PipelineEventType
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_sse_string(self) -> str:
        """Serialize into standard W3C Server-Sent Events wire format."""
        data_json = json.dumps(
            {
                "id": self.id,
                "project_id": self.project_id,
                "event_type": self.event_type,
                "timestamp": self.timestamp,
                **self.payload,
            },
            ensure_ascii=False,
        )
        return f"id: {self.id}\nevent: {self.event_type}\ndata: {data_json}\n\n"


class PipelineExportResult(BaseModel):
    """Structured outcome returned after Stage 5 Drafting and Stage 6 Export complete."""

    project_id: str
    stage: StageStatus
    outline: Outline
    drafts: list[DraftSection] = Field(default_factory=list)
    critic_reports: list[CriticReport] = Field(default_factory=list)
    final_essay_md_path: str = ""
    final_essay_typ_path: str = ""
    final_essay_pdf_path: str = ""
    pdf_compiled: bool = False
    warnings: list[str] = Field(default_factory=list)


class SSEEventBus:
    """In-memory pub/sub event bus backed by SQLite `stage_events` persistence."""

    def __init__(self, db: Database) -> None:
        self._db = db
        self._subscribers: dict[str, set[asyncio.Queue[PipelineEvent]]] = {}

    def publish(
        self,
        project_id: str,
        event_type: PipelineEventType,
        payload: dict[str, Any] | None = None,
    ) -> PipelineEvent:
        """Persist an event to SQLite and broadcast it to all active project subscribers."""
        body = dict(payload or {})
        event_id = self._db.record_stage_event(
            project_id=project_id,
            event_type=event_type,
            payload=body,
        )
        event = PipelineEvent(
            id=event_id,
            project_id=project_id,
            event_type=event_type,
            payload=body,
        )
        for queue in list(self._subscribers.get(project_id, set())):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                logger.warning(
                    "Dropping SSE event %d for slow subscriber on project %s.",
                    event_id,
                    project_id,
                )
        return event

    def register_queue(
        self, project_id: str, maxsize: int = 256
    ) -> asyncio.Queue[PipelineEvent]:
        """Attach a new async queue subscriber for `project_id`."""
        queue: asyncio.Queue[PipelineEvent] = asyncio.Queue(maxsize=maxsize)
        self._subscribers.setdefault(project_id, set()).add(queue)
        return queue

    def unregister_queue(
        self, project_id: str, queue: asyncio.Queue[PipelineEvent]
    ) -> None:
        """Detach an async queue subscriber."""
        subs = self._subscribers.get(project_id)
        if not subs:
            return
        subs.discard(queue)
        if not subs:
            self._subscribers.pop(project_id, None)

    async def subscribe(
        self,
        project_id: str,
        *,
        replay_after_id: int | None = None,
    ) -> AsyncIterator[PipelineEvent]:
        """Yield optional historical events followed by live SSE events for `project_id`."""
        queue = self.register_queue(project_id)
        seen_ids: set[int] = set()
        try:
            if replay_after_id is not None:
                history = self._db.list_stage_events(
                    project_id=project_id, after_id=replay_after_id
                )
                for row in history:
                    ev = PipelineEvent(
                        id=row["id"],
                        project_id=row["project_id"],
                        event_type=row["event_type"],
                        payload=row["payload"],
                        timestamp=row["created_at"],
                    )
                    seen_ids.add(ev.id)
                    yield ev

            while True:
                event = await queue.get()
                if event.id in seen_ids:
                    continue
                seen_ids.add(event.id)
                yield event
        finally:
            self.unregister_queue(project_id, queue)


def load_or_init_professor_profile(workspace: WorkspacePaths) -> ProfessorProfile:
    """Load `state/professor_profile.json`, initializing a default profile if absent.

    Legacy project profiles missing `enforce_academic_markdown_skill` (or storing `null`)
    automatically fall back to `True`.
    """
    if workspace.professor_profile_json.is_file():
        raw = workspace.professor_profile_json.read_text(encoding="utf-8").strip()
        if raw:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                if parsed.get("enforce_academic_markdown_skill") is None:
                    parsed["enforce_academic_markdown_skill"] = True
                return ProfessorProfile.model_validate(parsed)
            return ProfessorProfile.model_validate_json(raw)

    profile = ProfessorProfile()
    workspace.state.mkdir(parents=True, exist_ok=True)
    workspace.professor_profile_json.write_text(
        profile.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return profile


def assemble_final_markdown(
    *,
    project: Project,
    outline: Outline,
    drafts: Sequence[DraftSection],
    research_notes: Sequence[ResearchNote],
    workspace: WorkspacePaths,
) -> Path:
    """Assemble approved section drafts and references into `output/final_essay.md`."""
    return assemble_markdown_essay(
        project=project,
        outline=outline,
        drafts=drafts,
        research_notes=research_notes,
        workspace=workspace,
    )


class PipelineOrchestrator:
    """Resumable async 6-stage state machine managing Ingestion -> Planning -> Research -> Outline Gate -> Drafting -> Export."""

    def __init__(
        self,
        *,
        db: Database,
        settings: Settings | None = None,
        llm: LLMClientProtocol | None = None,
        workspaces_dir: Path | None = None,
        event_bus: SSEEventBus | None = None,
        planner: PlannerAgent | None = None,
        outliner: OutlinerAgent | None = None,
        writer: WriterAgent | None = None,
        critic: CriticAgent | None = None,
        quant_analyst: QuantAnalystAgent | None = None,
        researcher: ResearcherAgent | None = None,
        dialectical_agent: DialecticalAgent | None = None,
        http_client: httpx.AsyncClient | None = None,
        research_runner: ResearchRunner | None = None,
        visual_runner: VisualRunner | None = None,
        compiler: EssayCompiler | None = None,
        compiler_hook: CompilerHook | None = None,
        use_vision_captioning: bool = False,
        image_captioner: ImageCaptioner | None = None,
        max_revisions: int | None = None,
        max_revision_iterations: int | None = None,
        min_rubric_score: int = DEFAULT_MIN_RUBRIC_SCORE,
        use_react_section_writer: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db
        self.workspaces_dir = (
            workspaces_dir
            if workspaces_dir is not None
            else self.settings.resolved_workspaces_dir
        )
        self.llm: LLMClientProtocol = llm or LLMClient(settings=self.settings)
        self.event_bus = event_bus or SSEEventBus(db=self.db)

        self.planner = planner or PlannerAgent(self.llm)
        self.outliner = outliner or OutlinerAgent(self.llm, settings=self.settings)
        self.writer = writer or WriterAgent(self.llm, settings=self.settings)
        self.critic = critic or CriticAgent(self.llm, settings=self.settings)
        self.quant_analyst = quant_analyst or QuantAnalystAgent(self.llm)
        self.researcher = researcher or ResearcherAgent(llm=self.llm)
        self.dialectical_agent = dialectical_agent or DialecticalAgent(
            self.llm, settings=self.settings
        )
        self.rag_engine = HybridRAGEngine(self.db)
        self.memory_manager = MemoryManager(self.db)
        self.skill_manager = SkillManager(
            skills_dir=self.settings.resolved_skills_dir,
            agents_md_path=self.settings.agents_md_path,
        )
        self.section_writer = SectionWriterAgent(
            llm=self.llm,
            db=self.db,
            settings=self.settings,
            rag_engine=self.rag_engine,
            skill_manager=self.skill_manager,
            memory_manager=self.memory_manager,
            fallback_writer=self.writer,
        )
        self.verifier = ProgrammaticVerifier()

        self.http_client = http_client
        self.research_runner = research_runner
        self.visual_runner = visual_runner
        self.compiler = compiler or EssayCompiler(llm=self.llm, settings=self.settings)
        self.compiler_hook = compiler_hook
        self.use_vision_captioning = False  # Stage 1 Vision LLM is disabled (0 LLM calls).
        self.image_captioner = image_captioner
        if max_revisions is not None:
            self.max_revisions = max(0, max_revisions)
            self.max_revision_iterations = self.max_revisions + 1
        elif max_revision_iterations is not None:
            self.max_revision_iterations = max(1, max_revision_iterations)
            self.max_revisions = max(0, self.max_revision_iterations - 1)
        else:
            self.max_revisions = MAX_REVISIONS_PER_SECTION
            self.max_revision_iterations = MAX_REVISION_ITERATIONS
        self.min_rubric_score = min_rubric_score
        self.use_react_section_writer = bool(use_react_section_writer)

        self._project_locks: dict[str, asyncio.Lock] = {}

    def _get_lock(self, project_id: str) -> asyncio.Lock:
        lock = self._project_locks.get(project_id)
        if lock is None:
            lock = asyncio.Lock()
            self._project_locks[project_id] = lock
        return lock

    def _require_project(self, project_id: str) -> tuple[Project, WorkspacePaths]:
        project = self.db.get_project(project_id)
        if project is None:
            raise ProjectNotFoundError(f"Project '{project_id}' was not found.")
        workspace = init_project_workspace(
            project.slug, workspaces_dir=self.workspaces_dir
        )
        return project, workspace

    def resolve_resume_stage(
        self,
        project: Project,
        workspace: WorkspacePaths,
    ) -> StageStatus:
        """Determine the exact checkpoint stage to resume from using SQLite `failed_stage` and workspace artifacts."""
        if project.stage != StageStatus.FAILED:
            return project.stage
        if (
            project.failed_stage is not None
            and project.failed_stage != StageStatus.FAILED
        ):
            return project.failed_stage

        # Fallback inference for legacy FAILED projects created before `failed_stage` existed.
        if load_outline(workspace) is not None:
            has_drafts = workspace.drafts.is_dir() and any(
                workspace.drafts.glob("*.md")
            )
            has_critic = bool(load_critic_logs(workspace))
            if workspace.final_essay_md.is_file() or has_drafts or has_critic:
                return StageStatus.DRAFTING
            return StageStatus.AWAITING_OUTLINE_APPROVAL
        stage3_ckpt = load_stage3_checkpoint(workspace)
        if stage3_ckpt is not None and not stage3_ckpt.completed:
            return StageStatus.RESEARCH
        if workspace.research_notes_json.is_file():
            return StageStatus.AWAITING_OUTLINE_APPROVAL
        if load_execution_plan(workspace) is not None:
            return StageStatus.RESEARCH
        if self.db.list_project_chunks(project.id):
            return StageStatus.PLANNING
        return StageStatus.INPUT

    def should_resume_from_drafting(
        self,
        project: Project,
        workspace: WorkspacePaths,
    ) -> bool:
        """Return True if resuming this project should jump straight to Stage 5/6 without re-running Stages 1–4."""
        resume_stage = self.resolve_resume_stage(project, workspace)
        return (
            resume_stage in {StageStatus.DRAFTING, StageStatus.EXPORTING}
            and load_outline(workspace) is not None
        )

    def _enforce_strict_local_input_guard(
        self,
        project: Project,
        workspace: WorkspacePaths,
    ) -> None:
        """Input Guard: block running in Local Sources Only mode when no source files exist."""
        if not project.strict_local_only:
            return
        disk_files = (
            [
                p
                for p in workspace.inputs.iterdir()
                if p.is_file() and not p.name.startswith(".")
            ]
            if workspace.inputs.is_dir()
            else []
        )
        source_count = max(len(project.files), len(disk_files))
        if source_count == 0:
            guard_msg = (
                "Local-only mode requires at least one uploaded source file. "
                "Upload a document or disable Local Sources Only."
            )
            self._log(project.id, guard_msg, level="error", stage=project.stage)
            raise PipelineError(guard_msg)

    async def resume_pipeline(
        self,
        project_id: str,
        *,
        force_restart: bool = False,
    ) -> Outline | PipelineExportResult:
        """Resume a project from its exact last checkpoint (or restart from Stage 1 when `force_restart=True`)."""
        project, workspace = self._require_project(project_id)
        self._enforce_strict_local_input_guard(project, workspace)
        if not force_restart and self.should_resume_from_drafting(project, workspace):
            resume_stage = self.resolve_resume_stage(project, workspace)
            self._log(
                project.id,
                f"Resuming pipeline directly from checkpoint stage '{resume_stage.value}' "
                "(skipping Stages 1–4 and reusing completed section drafts).",
                stage=resume_stage,
            )
            return await self.approve_outline_and_resume(
                project_id,
                updated_outline=None,
                force_redraft=False,
            )
        return await self.run_until_outline_gate(
            project_id,
            force_restart=force_restart,
        )

    def _transition(
        self,
        project_id: str,
        stage: StageStatus,
        message: str = "",
        extra: dict[str, Any] | None = None,
    ) -> PipelineEvent:
        """Persist stage transition in SQLite and emit a `stage_started` SSE event."""
        self.db.update_project_stage(project_id, stage)
        payload: dict[str, Any] = {"stage": stage.value}
        if message:
            payload["message"] = message
        if extra:
            payload.update(extra)
        return self.event_bus.publish(project_id, "stage_started", payload)

    def _stage_label(self, stage: StageStatus) -> str:
        mapping = {
            StageStatus.INPUT: "Stage 1 (Input)",
            StageStatus.INGESTING: "Stage 1 (Ingestion & Indexing)",
            StageStatus.PLANNING: "Stage 2 (Planning & Quant Analysis)",
            StageStatus.RESEARCH: "Stage 3 (Academic Research & Verification)",
            StageStatus.AWAITING_OUTLINE_APPROVAL: "Stage 4 (Outlining)",
            StageStatus.DRAFTING: "Stage 5 (Drafting & Critique)",
            StageStatus.EXPORTING: "Stage 6 (Compilation & Export)",
            StageStatus.EXPORTED: "Stage 6 (Completed)",
            StageStatus.FAILED: "Pipeline",
        }
        return mapping.get(stage, stage.value)

    def _describe_saved_checkpoint_progress(
        self,
        workspace: WorkspacePaths | None,
        failed_at: StageStatus,
    ) -> str:
        """Summarize the latest persisted checkpoint artifacts on disk."""
        if workspace is None:
            return "no disk checkpoint saved yet"
        parts: list[str] = []
        stage3_ckpt = load_stage3_checkpoint(workspace)
        if stage3_ckpt is not None and stage3_ckpt.total_candidates > 0:
            parts.append(
                f"Stage 3 saved {stage3_ckpt.processed_candidates}/{stage3_ckpt.total_candidates} academic sources"
            )
        if workspace.drafts.is_dir():
            draft_files = list(workspace.drafts.glob("*.md"))
            if draft_files:
                parts.append(f"Stage 5 saved {len(draft_files)} drafted section(s)")
        if not parts:
            if workspace.outline_json.is_file():
                parts.append("saved Stage 4 outline (state/outline.json)")
            elif workspace.research_notes_json.is_file():
                parts.append("saved Stage 3 research results")
            elif workspace.execution_plan_json.is_file():
                parts.append("saved Stage 2 execution plan (state/execution_plan.json)")
            else:
                parts.append(f"stopped before completing {self._stage_label(failed_at)}")
        return "; ".join(parts)

    def _handle_pipeline_failure(
        self,
        *,
        project_id: str,
        workspace: WorkspacePaths | None,
        failed_at: StageStatus,
        exc: Exception,
    ) -> None:
        """Deterministically transition project to FAILED, log English checkpoint summary, and unlock Resume."""
        effective_failed = (
            failed_at if failed_at != StageStatus.FAILED else StageStatus.INPUT
        )
        try:
            self.db.update_project_stage(
                project_id, StageStatus.FAILED, failed_stage=effective_failed
            )
        except Exception:
            logger.exception("Failed updating DB stage to FAILED for %s.", project_id)

        stage_label = self._stage_label(effective_failed)
        progress_summary = self._describe_saved_checkpoint_progress(
            workspace, effective_failed
        )
        short_err = " ".join(str(exc).splitlines()).strip()[:260] or type(exc).__name__
        status_message = (
            f"Paused at {stage_label} due to error: {short_err}. "
            f"Progress saved: {progress_summary}. "
            'Click "Resume" in the header to continue from the latest checkpoint.'
        )
        try:
            self._log(
                project_id,
                status_message,
                level="error",
                stage=effective_failed,
            )
            self.event_bus.publish(
                project_id,
                "error",
                {
                    "stage": StageStatus.FAILED.value,
                    "failed_stage": effective_failed.value,
                    "message": str(exc),
                    "status_message": status_message,
                    "checkpoint_summary": progress_summary,
                },
            )
        except Exception:
            logger.exception("Failed emitting failure SSE event for %s.", project_id)

    def _log(
        self,
        project_id: str,
        message: str,
        *,
        level: Literal["info", "warning", "error"] = "info",
        stage: StageStatus | None = None,
    ) -> PipelineEvent:
        payload: dict[str, Any] = {"message": message, "level": level}
        if stage is not None:
            payload["stage"] = stage.value
        return self.event_bus.publish(project_id, "log_message", payload)

    async def _synthesize_chart_scripts(
        self,
        project: Project,
        visual_plan: Sequence[VisualPlanItem],
        tabular_summaries: Sequence[dict[str, Any]] = (),
    ) -> dict[int, str]:
        """Use `MODEL_FAST` to generate safe Matplotlib chart scripts for `generate_chart_matplotlib` items."""
        scripts: dict[int, str] = {}
        tabular_block = ""
        if tabular_summaries:
            snippets: list[str] = []
            for tbl in list(tabular_summaries)[:3]:
                src = tbl.get("source_file", "dataset")
                sheet = tbl.get("sheet_name", "")
                preview = tbl.get("markdown_preview", "")
                snippets.append(f"Dataset `{src}` ({sheet}):\n{preview}")
            tabular_block = (
                "\n- Uploaded Excel/CSV Exact Data (use these exact figures, never invent numbers):\n"
                + "\n\n".join(snippets)
                + "\n"
            )

        for idx, item in enumerate(visual_plan):
            if item.strategy != "generate_chart_matplotlib":
                continue

            prompt = (
                "Write a self-contained, publication-quality Python Matplotlib script for an academic essay.\n"
                f"- Essay Topic: {project.topic}\n"
                f"- Language: {project.language}\n"
                f"- Chart Purpose: {item.purpose}\n"
                f"- Chart Details / Data: {item.details}"
                f"{tabular_block}\n\n"
                "Rules:\n"
                "1. Use ONLY `matplotlib.pyplot as plt`, `numpy as np`, `math`, or `statistics`.\n"
                "2. Save the final figure to the pre-defined variable `OUTPUT_PATH` at `dpi=OUTPUT_DPI`.\n"
                "3. Do NOT import `os`, `sys`, `subprocess`, `pathlib`, or call `open()`, `eval()`, `exec()`.\n"
                "4. Return JSON matching `ChartScriptPayload(script_code=...)`."
            )
            try:
                payload = await call_llm_structured(
                    self.llm,
                    contents=prompt,
                    response_schema=ChartScriptPayload,
                    tier="fast",
                    task_role="data_code",
                    temperature=0.1,
                )
                safety_errors = validate_matplotlib_script(payload.script_code)
                if safety_errors:
                    logger.warning(
                        "Rejected unsafe generated chart script for visual #%d: %s",
                        idx + 1,
                        safety_errors,
                    )
                else:
                    scripts[idx] = payload.script_code
            except Exception as exc:
                logger.warning(
                    "Failed generating Matplotlib script for visual #%d (%s): %s",
                    idx + 1,
                    item.purpose,
                    exc,
                )
        return scripts

    async def _run_stage1_ingestion(
        self,
        project: Project,
        workspace: WorkspacePaths,
    ) -> IngestionResult:
        self._transition(
            project.id,
            StageStatus.INGESTING,
            "Stage 1 · Indexing uploaded sources and extracting tables",
        )
        result = await asyncio.to_thread(
            ingest_project,
            project_id=project.id,
            project_slug=project.slug,
            db=self.db,
            workspaces_dir=self.workspaces_dir,
            settings=self.settings,
            use_vision_captioning=self.use_vision_captioning,
            image_captioner=self.image_captioner,
        )
        notes_extra: list[str] = []
        if result.tables_extracted > 0:
            notes_extra.append(f"summarized {result.tables_extracted} Excel/CSV table(s)")
        if result.pdf_tables_extracted > 0:
            notes_extra.append(
                f"extracted {result.pdf_tables_extracted} coordinate-anchored PDF table(s)"
            )
        table_note = (", " + ", ".join(notes_extra)) if notes_extra else ""
        self._log(
            project.id,
            f"Ingested {len(result.files_processed)} file(s), indexed {result.chunks_indexed} FTS5 chunk(s), "
            f"extracted {len(result.assets_extracted)} figure(s){table_note}.",
            stage=StageStatus.INGESTING,
        )
        for warning in result.warnings:
            self._log(project.id, warning, level="warning", stage=StageStatus.INGESTING)
        return result

    async def _run_stage2_planning(
        self,
        project: Project,
        profile: ProfessorProfile,
        workspace: WorkspacePaths,
    ) -> ExecutionPlan:
        self._transition(
            project.id,
            StageStatus.PLANNING,
            "Stage 2 · Running quantitative analysis and building execution plan",
        )
        tabular_files = discover_tabular_files(workspace)
        if tabular_files:
            self._log(
                project.id,
                f"QuantAnalystAgent detected {len(tabular_files)} dataset file(s): "
                + ", ".join(p.name for p in tabular_files)
                + ". Executing econometric & financial Python analysis...",
                stage=StageStatus.PLANNING,
            )
            try:
                quant_res = await self.quant_analyst.analyze(
                    project=project,
                    workspace=workspace,
                )
                self._log(
                    project.id,
                    f"QuantAnalystAgent complete (script_executed={quant_res.script_executed}, fallback={quant_res.used_deterministic_fallback}): "
                    f"{len(quant_res.key_findings)} finding(s), {len(quant_res.charts)} chart(s) saved to state/quant_results.json.",
                    stage=StageStatus.PLANNING,
                )
                for qwarn in quant_res.warnings:
                    self._log(
                        project.id,
                        qwarn,
                        level="warning",
                        stage=StageStatus.PLANNING,
                    )
            except Exception as exc:
                logger.warning("QuantAnalystAgent failed cleanly (continuing Stage 2): %s", exc)
                self._log(
                    project.id,
                    f"QuantAnalystAgent warning (continuing planning): {exc}",
                    level="warning",
                    stage=StageStatus.PLANNING,
                )

        plan = await self.planner.plan(
            project=project,
            profile=profile,
            workspace=workspace,
            db=self.db,
        )
        self._log(
            project.id,
            f"Planned {len(plan.core_concepts_from_slides)} local concept(s), "
            f"{len(plan.external_research_queries)} external research querie(s), and "
            f"{len(plan.visual_plan)} visual item(s).",
            stage=StageStatus.PLANNING,
        )
        return plan

    async def _run_stage3_research_and_visuals(
        self,
        project: Project,
        plan: ExecutionPlan,
        workspace: WorkspacePaths,
        *,
        force_restart: bool = False,
    ) -> tuple[ResearchResult, VisualGatheringResult]:
        stage3_start_msg = (
            "Stage 3 · Local-only mode: mapping uploaded sources (external search disabled)"
            if project.strict_local_only
            else "Stage 3 · Searching academic sources and gathering visuals"
        )
        self._transition(
            project.id,
            StageStatus.RESEARCH,
            stage3_start_msg,
        )

        effective_visual_plan = (
            [v for v in plan.visual_plan if v.strategy != "fetch_open_image"]
            if project.strict_local_only
            else list(plan.visual_plan)
        )

        async def _citation_branch() -> ResearchResult:
            if project.strict_local_only:
                return await self.researcher.research(
                    queries=[],
                    workspace=workspace,
                    project=project,
                    db=self.db,
                    on_progress=lambda msg: self._log(
                        project.id, msg, stage=StageStatus.RESEARCH
                    ),
                    force_restart=force_restart,
                )
            if self.research_runner is not None:
                return await self.research_runner(
                    plan.external_research_queries, workspace
                )
            return await self.researcher.research(
                queries=plan.external_research_queries,
                workspace=workspace,
                project=project,
                db=self.db,
                http_client=self.http_client,
                on_progress=lambda msg: self._log(
                    project.id, msg, stage=StageStatus.RESEARCH
                ),
                force_restart=force_restart,
            )

        async def _visual_branch() -> VisualGatheringResult:
            tabular_summaries = load_tabular_summaries(workspace)
            chart_scripts = await self._synthesize_chart_scripts(
                project=project,
                visual_plan=effective_visual_plan,
                tabular_summaries=tabular_summaries,
            )
            if self.visual_runner is not None:
                return await self.visual_runner(
                    effective_visual_plan, workspace, project.id, chart_scripts
                )
            return await execute_visual_plan(
                visual_plan=effective_visual_plan,
                workspace=workspace,
                project_id=project.id,
                chart_scripts=chart_scripts,
                client=None if project.strict_local_only else self.http_client,
                strict_local_only=bool(project.strict_local_only),
            )

        research_res, visual_res = await asyncio.gather(
            _citation_branch(),
            _visual_branch(),
        )

        if not project.strict_local_only:
            self._log(
                project.id,
                f"Research complete: {len(research_res.records_added)} new BibTeX entry(ies) "
                f"({len(research_res.notes)} total notes); Visuals: "
                f"{len(visual_res.matched_local)} local matched, "
                f"{len(visual_res.downloaded)} downloaded, {len(visual_res.generated)} generated.",
                stage=StageStatus.RESEARCH,
            )
        for warning in (*research_res.warnings, *visual_res.warnings):
            self._log(project.id, warning, level="warning", stage=StageStatus.RESEARCH)

        return research_res, visual_res

    async def run_until_outline_gate(
        self,
        project_id: str,
        *,
        force_restart: bool = False,
    ) -> Outline:
        """Execute Stages 1–4 and pause deterministically at `AWAITING_OUTLINE_APPROVAL` (HITL Gate)."""
        async with self._get_lock(project_id):
            pre_project, pre_workspace = self._require_project(project_id)
            self._enforce_strict_local_input_guard(pre_project, pre_workspace)
            workspace: WorkspacePaths | None = None
            active_stage_ref: list[StageStatus] = [StageStatus.INPUT]
            try:
                project, workspace = pre_project, pre_workspace
                profile = load_or_init_professor_profile(workspace)
                current_stage = project.stage
                effective_stage = (
                    StageStatus.INPUT
                    if force_restart
                    else self.resolve_resume_stage(project, workspace)
                )
                active_stage_ref[0] = (
                    effective_stage
                    if effective_stage != StageStatus.FAILED
                    else StageStatus.INPUT
                )

                def _emit_llm_log(
                    message: str, level: Literal["info", "warning", "error"] = "warning"
                ) -> None:
                    self._log(project.id, message, level=level, stage=active_stage_ref[0])

                with bind_llm_retry_logger(_emit_llm_log):
                    # Resumable short-circuit: already paused at Stage 4 with a valid persisted outline.
                    if (
                        not force_restart
                        and current_stage == StageStatus.AWAITING_OUTLINE_APPROVAL
                    ):
                        persisted_outline = load_outline(workspace)
                        if persisted_outline is not None:
                            check = validate_outline(
                                persisted_outline,
                                workspace=workspace,
                                db=self.db,
                                project_id=project.id,
                            )
                            if check.passed:
                                self.event_bus.publish(
                                    project.id,
                                    "awaiting_approval",
                                    {
                                        "stage": StageStatus.AWAITING_OUTLINE_APPROVAL.value,
                                        "title": persisted_outline.title,
                                        "section_count": len(
                                            persisted_outline.sections
                                        ),
                                        "resumed": True,
                                    },
                                )
                                return persisted_outline

                    stage_rank = _STAGE_ORDER.get(effective_stage, 0)
                    wf_state_pre = (
                        WorkflowState(
                            project_id=project.id,
                            max_section_attempts=self.max_revision_iterations,
                        )
                        if force_restart
                        else (
                            WorkflowState.load_latest(self.db, project.id)
                            or WorkflowState(
                                project_id=project.id,
                                max_section_attempts=self.max_revision_iterations,
                            )
                        )
                    )

                    # Stage 1: Ingestion
                    has_local_inputs = any(
                        p.is_file() for p in workspace.inputs.iterdir()
                    )
                    has_chunks = bool(self.db.list_project_chunks(project.id))
                    should_run_stage1 = (
                        force_restart
                        or stage_rank <= _STAGE_ORDER[StageStatus.INGESTING]
                        or (has_local_inputs and not has_chunks)
                    )
                    if should_run_stage1:
                        active_stage_ref[0] = StageStatus.INGESTING
                        await self._run_stage1_ingestion(project, workspace)
                        wf_state_pre.save_checkpoint(self.db, node_name="ingestion")

                    # Stage 2: Planning
                    existing_plan = (
                        None if force_restart else load_execution_plan(workspace)
                    )
                    should_run_stage2 = (
                        force_restart
                        or existing_plan is None
                        or stage_rank <= _STAGE_ORDER[StageStatus.PLANNING]
                    )
                    if should_run_stage2:
                        active_stage_ref[0] = StageStatus.PLANNING
                        plan = await self._run_stage2_planning(
                            project, profile, workspace
                        )
                        wf_state_pre.save_checkpoint(self.db, node_name="planning")
                    else:
                        assert existing_plan is not None
                        plan = existing_plan
                        self._log(
                            project.id,
                            "Resuming from persisted Stage 2 execution_plan.json.",
                            stage=StageStatus.PLANNING,
                        )

                    # Stage 3: Parallel Research & Visual Gathering (with per-batch checkpoint resumption)
                    stage3_ckpt = (
                        None if force_restart else load_stage3_checkpoint(workspace)
                    )
                    stage3_incomplete = (
                        stage3_ckpt is not None and not stage3_ckpt.completed
                    )
                    has_research_artifacts = (not stage3_incomplete) and (
                        workspace.research_notes_json.is_file()
                        or not plan.external_research_queries
                    )
                    should_run_stage3 = (
                        force_restart
                        or stage3_incomplete
                        or stage_rank <= _STAGE_ORDER[StageStatus.RESEARCH]
                        or not has_research_artifacts
                    )
                    if should_run_stage3:
                        active_stage_ref[0] = StageStatus.RESEARCH
                        await self._run_stage3_research_and_visuals(
                            project, plan, workspace, force_restart=force_restart
                        )
                        wf_state_pre.save_checkpoint(self.db, node_name="research")
                    else:
                        self._log(
                            project.id,
                            "Resuming from persisted Stage 3 research and visual artifacts.",
                            stage=StageStatus.RESEARCH,
                        )

                    # Stage 4: Outline Generation & Validation -> Mandatory HITL Pause
                    active_stage_ref[0] = StageStatus.AWAITING_OUTLINE_APPROVAL
                    self._log(
                        project.id,
                        "Stage 4 · Generating and validating outline before approval",
                        stage=StageStatus.AWAITING_OUTLINE_APPROVAL,
                    )
                    outliner_kwargs: dict[str, Any] = {
                        "project": project,
                        "profile": profile,
                        "execution_plan": plan,
                        "workspace": workspace,
                        "db": self.db,
                    }
                    try:
                        outliner_sig = inspect.signature(self.outliner.generate_outline)
                        if "on_progress" in outliner_sig.parameters:
                            outliner_kwargs["on_progress"] = lambda msg: self._log(
                                project.id,
                                msg,
                                stage=StageStatus.AWAITING_OUTLINE_APPROVAL,
                            )
                    except (TypeError, ValueError):
                        pass
                    (
                        outline,
                        validation,
                        warnings,
                    ) = await self.outliner.generate_outline(**outliner_kwargs)
                    for warning in warnings:
                        self._log(
                            project.id,
                            warning,
                            level="warning",
                            stage=StageStatus.AWAITING_OUTLINE_APPROVAL,
                        )
                    if not validation.passed:
                        raise OutlineValidationError(
                            "Stage 4 outline failed validation before HITL pause.",
                            errors=validation.errors,
                        )

                    # Stage 4b: Dialectical Bull vs. Bear pre-analysis attached to OutlineSection
                    try:
                        quant_results_s4 = load_quant_results(workspace)
                        extracted_tables_s4 = load_extracted_tables(workspace)
                        research_notes_s4 = load_research_notes(workspace.research_notes_json)
                        chunks_by_sec = {
                            sec.id: self._retrieve_section_local_chunks(project.id, sec, limit=3)
                            for sec in outline.sections
                        }
                        outline = await self.dialectical_agent.enrich_outline(
                            project=project,
                            profile=profile,
                            outline=outline,
                            research_notes=research_notes_s4,
                            chunks_by_section=chunks_by_sec,
                            quant_results=quant_results_s4,
                            extracted_tables=extracted_tables_s4,
                        )
                        save_outline(workspace, outline)
                        enriched_cnt = sum(
                            1 for s in outline.sections if s.bull_points or s.bear_risks
                        )
                        if enriched_cnt > 0:
                            self._log(
                                project.id,
                                f"Stage 4b Dialectical Bull vs. Bear analysis enriched {enriched_cnt}/{len(outline.sections)} section(s).",
                                stage=StageStatus.AWAITING_OUTLINE_APPROVAL,
                            )
                    except Exception as exc:
                        logger.warning(
                            "DialecticalAgent skipped/fallback for project %s: %s",
                            project.id,
                            exc,
                        )

                    wf_state_pre.save_checkpoint(self.db, node_name="outline_gate")
                    self._transition(
                        project.id,
                        StageStatus.AWAITING_OUTLINE_APPROVAL,
                        "Stage 4 · Outline validated and awaiting approval",
                        extra={"section_count": len(outline.sections)},
                    )
                    self.event_bus.publish(
                        project.id,
                        "awaiting_approval",
                        {
                            "stage": StageStatus.AWAITING_OUTLINE_APPROVAL.value,
                            "title": outline.title,
                            "section_count": len(outline.sections),
                            "outline_path": str(workspace.outline_json),
                        },
                    )
                    return outline

            except Exception as exc:
                self._handle_pipeline_failure(
                    project_id=project_id,
                    workspace=workspace,
                    failed_at=active_stage_ref[0],
                    exc=exc,
                )
                raise

    def _select_section_research_notes(
        self,
        section: OutlineSection,
        all_notes: Sequence[ResearchNote],
    ) -> list[ResearchNote]:
        """Select ResearchNotes assigned to this section (preserving assigned order, max 2 for framing roles)."""
        notes_by_key = {note.cite_key: note for note in all_notes}
        selected: list[ResearchNote] = []
        seen: set[str] = set()
        section_role = getattr(section, "section_role", "analysis")
        max_notes = 2 if section_role in {"abstract", "introduction", "conclusion"} else None

        for raw_key in section.assigned_cite_keys:
            key = raw_key.strip().lstrip("@")
            note = notes_by_key.get(key)
            if note is not None and key not in seen:
                seen.add(key)
                selected.append(note)
                if max_notes is not None and len(selected) >= max_notes:
                    break

        if not selected and all_notes:
            fallback_cap = 2 if max_notes is not None else 5
            selected = list(all_notes[:fallback_cap])
        return selected

    def _retrieve_section_local_chunks(
        self,
        project_id: str,
        section: OutlineSection,
        limit: int = 4,
    ) -> list[ChunkSearchResult]:
        """Query Hybrid RAG (BM25 + Dense Cosine + RRF k=60 + Reranker) with FTS5 fallback."""
        query_terms = " ".join([section.title, *section.key_arguments[:3], *section.sub_points[:3]]).strip()
        if query_terms:
            try:
                rag_resp = self.rag_engine.search(
                    project_id=project_id,
                    query=query_terms,
                    top_k=limit,
                )
                if rag_resp.results:
                    return [
                        ChunkSearchResult(
                            project_id=project_id,
                            source_file=h.source_file,
                            location_label=h.page or h.heading_path or "Section",
                            content=h.content,
                            snippet=h.content[:200],
                            bm25_score=h.bm25_score,
                        )
                        for h in rag_resp.results
                    ]
            except Exception as exc:
                logger.debug("Hybrid RAG fallback to FTS5 for %s: %s", project_id, exc)

        hits = (
            self.db.search_document_chunks(project_id, query_terms, limit=limit)
            if query_terms
            else []
        )
        if hits:
            return hits

        # Fallback: include top local chunks if section title had no lexical overlap.
        raw_chunks = self.db.list_project_chunks(project_id)[:limit]
        return [
            ChunkSearchResult(
                project_id=c["project_id"],
                source_file=c["source_file"],
                location_label=c["location_label"],
                content=c["content"],
                snippet=c["content"][:180],
                bm25_score=0.0,
            )
            for c in raw_chunks
        ]

    def _section_already_approved(
        self,
        section_id: str,
        existing_reports: Sequence[CriticReport],
        workspace: WorkspacePaths,
    ) -> tuple[str, CriticReport] | None:
        """Check if a section already has a completed draft on disk for mid-Stage-5 resumption."""
        draft_md = load_draft_section(workspace, section_id)
        if not draft_md:
            return None
        sec_reports = [r for r in existing_reports if r.section_id == section_id]
        if not sec_reports:
            return None
        latest = max(sec_reports, key=lambda r: r.iteration)
        if not needs_revision(latest, min_rubric_score=self.min_rubric_score):
            return draft_md, latest
        if (
            latest.iteration >= self.max_revision_iterations
            and latest.deterministic_passed
        ):
            return draft_md, latest
        return None

    async def approve_outline_and_resume(
        self,
        project_id: str,
        *,
        updated_outline: Outline | None = None,
        force_redraft: bool = False,
    ) -> PipelineExportResult:
        """Approve (and optionally update) the Stage 4 outline, then execute Stage 5 Drafting & Stage 6 Export."""
        async with self._get_lock(project_id):
            workspace: WorkspacePaths | None = None
            active_stage_ref: list[StageStatus] = [
                StageStatus.AWAITING_OUTLINE_APPROVAL
            ]
            try:
                project, workspace = self._require_project(project_id)
                profile = load_or_init_professor_profile(workspace)

                def _emit_llm_log(
                    message: str, level: Literal["info", "warning", "error"] = "warning"
                ) -> None:
                    self._log(project.id, message, level=level, stage=active_stage_ref[0])

                with bind_llm_retry_logger(_emit_llm_log):
                    persisted_outline = load_outline(workspace)
                    if updated_outline is not None:
                        outline = updated_outline
                    else:
                        if persisted_outline is None:
                            raise PipelineStateError(
                                f"Cannot resume project '{project_id}': state/outline.json does not exist."
                            )
                        outline = persisted_outline

                    if not outline.sections:
                        raise OutlineValidationError(
                            "Outline must contain at least one section.",
                            errors=["Outline has 0 sections."],
                        )

                    outline_check = validate_outline(
                        outline,
                        workspace=workspace,
                        db=self.db,
                        project_id=project.id,
                    )
                    if not outline_check.passed:
                        raise OutlineValidationError(
                            "Outline failed deterministic validation before Stage 5.",
                            errors=outline_check.errors,
                        )

                    outline_changed = (
                        updated_outline is not None
                        and persisted_outline is not None
                        and updated_outline.model_dump()
                        != persisted_outline.model_dump()
                    )

                    if updated_outline is not None:
                        save_outline(workspace, outline)

                    # Stage 5: Rolling Drafting + Deterministic Verifier + Critic Audit + SQLite Checkpoints
                    active_stage_ref[0] = StageStatus.DRAFTING
                    self._transition(
                        project.id,
                        StageStatus.DRAFTING,
                        f"Stage 5 · Drafting {len(outline.sections)} approved section(s)",
                    )
                    wf_state = WorkflowState.load_latest(self.db, project.id) or WorkflowState(
                        project_id=project.id,
                        max_section_attempts=self.max_revision_iterations,
                    )
                    wf_state.save_checkpoint(self.db, node_name="section_drafting")
                    run_trace = TraceLogger(
                        project_id=project.id,
                        runs_dir=self.settings.resolved_runs_dir,
                        run_id=wf_state.run_id,
                    )
                    run_security = SecurityGuard(
                        project_id=project.id,
                        run_id=wf_state.run_id,
                        audit_log_path=run_trace.audit_path,
                    )

                    research_notes = load_research_notes(workspace.research_notes_json)
                    asset_catalog = load_asset_catalog(workspace, project_id=project.id)
                    tabular_summaries = load_tabular_summaries(workspace)
                    source_metadata = load_source_metadata(workspace)
                    quant_results = load_quant_results(workspace)
                    extracted_tables = load_extracted_tables(workspace)
                    local_cite_keys = {
                        m.cite_key for m in source_metadata.values() if m.cite_key
                    }
                    if project.strict_local_only:
                        research_notes = [
                            n
                            for n in research_notes
                            if n.cite_key in local_cite_keys
                            or n.source_api == "local_upload"
                        ]

                    allow_section_resume = (
                        not outline_changed
                        and not force_redraft
                        and project.stage
                        in {
                            StageStatus.DRAFTING,
                            StageStatus.EXPORTING,
                            StageStatus.FAILED,
                        }
                    )
                    critic_logs: list[CriticReport] = (
                        load_critic_logs(workspace) if allow_section_resume else []
                    )
                    if not allow_section_resume:
                        save_critic_logs(workspace, critic_logs)

                    # Pre-compute which sections are already completed on disk so we avoid
                    # unnecessary rolling-summary LLM calls for consecutive completed sections.
                    resumed_sections_map: dict[str, tuple[str, CriticReport]] = {}
                    if allow_section_resume:
                        for sec in outline.sections:
                            resumed = self._section_already_approved(
                                sec.id, critic_logs, workspace
                            )
                            if resumed is not None:
                                resumed_sections_map[sec.id] = resumed

                    completed_drafts: list[DraftSection] = []
                    rolling_summary = ""
                    export_warnings: list[str] = []
                    known_cross_ref_ids: set[str] = set()
                    for existing_md, _ in resumed_sections_map.values():
                        known_cross_ref_ids.update(extract_declared_cross_ref_ids(existing_md))

                    total_sections = len(outline.sections)
                    for sec_idx, section in enumerate(outline.sections):
                        # Resume check: skip already-approved sections after a mid-Stage-5 crash/failure.
                        resumed = resumed_sections_map.get(section.id)
                        if resumed is not None:
                            existing_md, latest_report = resumed
                            bib_keys, local_refs = extract_citations_from_markdown(
                                existing_md
                            )
                            figs = extract_image_paths_from_markdown(existing_md)
                            resumed_draft = DraftSection(
                                section_id=section.id,
                                title=section.title,
                                content_md=existing_md,
                                word_count=count_words(existing_md),
                                cite_keys_used=[*bib_keys, *local_refs],
                                figures_used=figs,
                                iteration=latest_report.iteration,
                                status="approved",
                            )
                            next_needs_drafting = (
                                sec_idx + 1 < total_sections
                                and outline.sections[sec_idx + 1].id
                                not in resumed_sections_map
                            )
                            if next_needs_drafting:
                                rolling_summary = await self.writer.summarize_section(
                                    section,
                                    existing_md,
                                    language=project.language,
                                )
                                resumed_draft = resumed_draft.model_copy(
                                    update={"rolling_summary": rolling_summary}
                                )
                            completed_drafts.append(resumed_draft)
                            self._log(
                                project.id,
                                f"Resumed already-approved section '{section.id}' from disk.",
                                stage=StageStatus.DRAFTING,
                            )
                            continue

                        # Clear any stale unapproved critic logs for this section before re-drafting
                        if allow_section_resume and any(
                            r.section_id == section.id for r in critic_logs
                        ):
                            critic_logs = [
                                r for r in critic_logs if r.section_id != section.id
                            ]
                            save_critic_logs(workspace, critic_logs)

                        local_chunks = self._retrieve_section_local_chunks(
                            project.id, section
                        )
                        section_notes = self._select_section_research_notes(
                            section, research_notes
                        )

                        # SecurityGuard taint tracking & indirect prompt injection inspection on external/uploaded sources
                        for chunk in local_chunks:
                            env = run_security.ingest_untrusted(
                                chunk.content,
                                source=f"local_chunk:{chunk.source_file}",
                            )
                            if env.injection_detected:
                                run_trace.emit(
                                    "security",
                                    case_id=section.id,
                                    tool="search_local_sources",
                                    result={
                                        "source": env.source,
                                        "injection_detected": True,
                                        "rules": [f.rule_id for f in env.findings],
                                    },
                                )
                        for note in section_notes:
                            takeaways = " ".join(note.key_takeaways) if note.key_takeaways else ""
                            note_blob = f"{note.title}\n{note.abstract}\n{takeaways}".strip()
                            env = run_security.ingest_untrusted(
                                note_blob,
                                source=f"research_note:{note.cite_key}",
                            )
                            if env.injection_detected:
                                run_trace.emit(
                                    "security",
                                    case_id=section.id,
                                    tool=(
                                        "search_local_sources"
                                        if project.strict_local_only
                                        else "search_academic_papers"
                                    ),
                                    result={
                                        "source": env.source,
                                        "injection_detected": True,
                                        "rules": [f.rule_id for f in env.findings],
                                    },
                                )
                        wf_state.tainted = run_security.is_tainted

                        self.event_bus.publish(
                            project.id,
                            "section_updated",
                            {
                                "section_id": section.id,
                                "title": section.title,
                                "status": "drafting",
                                "iteration": 1,
                            },
                        )

                        previous_draft_md: str | None = None
                        last_report: CriticReport | None = None
                        last_det_errors: list[str] = []
                        last_det_warnings: list[str] = []
                        last_rubric_gaps: list[str] = []
                        final_draft: DraftSection | None = None

                        for iteration in range(1, self.max_revision_iterations + 1):
                            wf_state.increment_section_attempt(section.id)
                            # Layer 0: One-Writer Drafting (record local source lookup in trace for D5 trajectory)
                            if self.use_react_section_writer:
                                sec_res = await self.section_writer.research_and_draft_section(
                                    project=project,
                                    profile=profile,
                                    outline=outline,
                                    section=section,
                                    workspace=workspace,
                                    local_chunks=local_chunks,
                                    research_notes=section_notes,
                                    asset_catalog=asset_catalog,
                                    previous_summary=rolling_summary,
                                    iteration=iteration,
                                    previous_draft_md=previous_draft_md,
                                    critic_report=last_report,
                                    deterministic_errors=last_det_errors,
                                    deterministic_warnings=last_det_warnings,
                                    rubric_gaps=last_rubric_gaps,
                                    tabular_summaries=tabular_summaries,
                                    source_metadata=source_metadata,
                                    quant_results=quant_results,
                                    extracted_tables=extracted_tables,
                                    trace_logger=run_trace,
                                    security_guard=run_security,
                                    run_id=wf_state.run_id,
                                    enable_react_loop=True,
                                )
                                draft = sec_res.draft
                            else:
                                if local_chunks:
                                    run_trace.emit(
                                        "tool_call",
                                        case_id=section.id,
                                        tool="search_local_sources",
                                        args={"query": section.title, "top_k": len(local_chunks)},
                                        result={"count": len(local_chunks)},
                                    )
                                draft = await self.writer.draft_section(
                                    project=project,
                                    profile=profile,
                                    outline=outline,
                                    section=section,
                                    local_chunks=local_chunks,
                                    research_notes=section_notes,
                                    asset_catalog=asset_catalog,
                                    previous_summary=rolling_summary,
                                    iteration=iteration,
                                    previous_draft_md=previous_draft_md,
                                    critic_report=last_report,
                                    deterministic_errors=last_det_errors,
                                    deterministic_warnings=last_det_warnings,
                                    rubric_gaps=last_rubric_gaps,
                                    tabular_summaries=tabular_summaries,
                                    source_metadata=source_metadata,
                                    quant_results=quant_results,
                                    extracted_tables=extracted_tables,
                                )
                                SectionDraftWriteGuard.write_draft(
                                    writer_role=SectionDraftWriteGuard.AUTHORIZED_WRITER,
                                    workspace=workspace,
                                    section_id=section.id,
                                    content_md=draft.content_md,
                                )

                            # Layer 1: Deterministic Validator + Programmatic DoD Verifier (D1-D6)
                            validation = validate_markdown_draft(
                                draft.content_md,
                                workspace=workspace,
                                profile=profile,
                                db=self.db,
                                project_id=project.id,
                                base_dir=workspace.drafts,
                                known_cross_ref_ids=known_cross_ref_ids,
                                assigned_figures=section.assigned_figures,
                                target_words=section.target_words,
                                quant_results=quant_results,
                                extracted_tables=extracted_tables,
                                tabular_summaries=tabular_summaries,
                                source_texts=[c.content for c in local_chunks],
                            )
                            dod_report = self.verifier.verify_section(
                                section_id=section.id,
                                target_words=section.target_words,
                                draft_md=draft.content_md,
                                workspace=workspace,
                                source_texts=[c.content for c in local_chunks],
                                trace_path=run_trace.trace_path,
                                run_id=wf_state.run_id,
                                case_id=section.id,
                                trace_logger=run_trace,
                                require_retrieval_for_numbers=bool(local_chunks),
                                language=project.language,
                                section_role=getattr(section, "section_role", None),
                                strict_local_only=bool(project.strict_local_only),
                                local_cite_keys=local_cite_keys if project.strict_local_only else None,
                            )
                            d2_check = next(
                                (c for c in dod_report.checks if c.id == "D2"),
                                None,
                            )
                            if d2_check is not None and not d2_check.passed:
                                if d2_check.details not in validation.errors:
                                    validation.errors.append(d2_check.details)
                                validation.passed = False
                            sec_ckpt = wf_state.sections[section.id]
                            sec_ckpt.word_count = draft.word_count
                            sec_ckpt.verifier_passed = validation.passed and dod_report.passed
                            sec_ckpt.draft_path = str(workspace.drafts / f"{section.id}.md")
                            wf_state.save_checkpoint(
                                self.db,
                                node_name="deterministic_verifier",
                                section_id=section.id,
                            )

                            # Layer 2: Critic Agent (`MODEL_PROSE_WRITER`, temp=0.0)
                            report = await self.critic.audit_section(
                                project=project,
                                profile=profile,
                                section=section,
                                draft_md=draft.content_md,
                                iteration=iteration,
                                validation=validation,
                                local_chunks=local_chunks,
                                research_notes=section_notes,
                                quant_results=quant_results,
                                extracted_tables=extracted_tables,
                            )

                            critic_logs.append(report)
                            save_critic_logs(workspace, critic_logs)

                            self.event_bus.publish(
                                project.id,
                                "critic_result",
                                report.model_dump(mode="json"),
                            )

                            # Layer 3: Auto-Revision Gate
                            must_revise = needs_revision(
                                report, min_rubric_score=self.min_rubric_score
                            )
                            if not must_revise:
                                SectionDraftWriteGuard.write_draft(
                                    writer_role=SectionDraftWriteGuard.AUTHORIZED_WRITER,
                                    workspace=workspace,
                                    section_id=section.id,
                                    content_md=draft.content_md,
                                )
                                final_draft = draft.model_copy(
                                    update={
                                        "status": "approved",
                                        "iteration": iteration,
                                    }
                                )
                                self.event_bus.publish(
                                    project.id,
                                    "section_updated",
                                    {
                                        "section_id": section.id,
                                        "title": section.title,
                                        "status": "approved",
                                        "iteration": iteration,
                                        "word_count": final_draft.word_count,
                                        "rubric_score": report.rubric_score,
                                        "cite_keys_used": final_draft.cite_keys_used,
                                        "figures_used": final_draft.figures_used,
                                    },
                                )
                                break

                            previous_draft_md = draft.content_md
                            last_report = report
                            last_det_errors = list(report.deterministic_errors)
                            last_det_warnings = list(validation.warnings)
                            last_rubric_gaps = list(report.rubric_gaps)

                            if iteration < self.max_revision_iterations:
                                SectionDraftWriteGuard.write_draft(
                                    writer_role=SectionDraftWriteGuard.AUTHORIZED_WRITER,
                                    workspace=workspace,
                                    section_id=section.id,
                                    content_md=draft.content_md,
                                )
                                self.event_bus.publish(
                                    project.id,
                                    "section_updated",
                                    {
                                        "section_id": section.id,
                                        "title": section.title,
                                        "status": "revising",
                                        "iteration": iteration,
                                        "rubric_score": report.rubric_score,
                                        "deterministic_passed": report.deterministic_passed,
                                    },
                                )
                                self._log(
                                    project.id,
                                    f"Section '{section.id}' iteration {iteration} requires revision "
                                    f"(deterministic_passed={report.deterministic_passed}, "
                                    f"rubric_score={report.rubric_score}, "
                                    f"rubric_gaps={len(report.rubric_gaps)}, "
                                    f"blockers={sum(1 for i in report.issues if i.severity == 'blocker')}).",
                                    level="warning",
                                    stage=StageStatus.DRAFTING,
                                )
                            else:
                                SectionDraftWriteGuard.write_draft(
                                    writer_role=SectionDraftWriteGuard.AUTHORIZED_WRITER,
                                    workspace=workspace,
                                    section_id=section.id,
                                    content_md=draft.content_md,
                                )
                                final_status: Literal["approved", "failed"] = (
                                    "approved"
                                    if report.deterministic_passed
                                    else "failed"
                                )
                                final_draft = draft.model_copy(
                                    update={
                                        "status": final_status,
                                        "iteration": iteration,
                                    }
                                )
                                warn_msg = (
                                    f"Section '{section.id}' reached max {self.max_revision_iterations} "
                                    f"iterations (rubric_score={report.rubric_score}, "
                                    f"deterministic_passed={report.deterministic_passed})."
                                )
                                export_warnings.append(warn_msg)
                                self._log(
                                    project.id,
                                    warn_msg,
                                    level="warning",
                                    stage=StageStatus.DRAFTING,
                                )
                                self.event_bus.publish(
                                    project.id,
                                    "section_updated",
                                    {
                                        "section_id": section.id,
                                        "title": section.title,
                                        "status": final_status,
                                        "iteration": iteration,
                                        "word_count": final_draft.word_count,
                                        "rubric_score": report.rubric_score,
                                    },
                                )

                        assert final_draft is not None
                        next_needs_drafting = (
                            sec_idx + 1 < total_sections
                            and outline.sections[sec_idx + 1].id
                            not in resumed_sections_map
                        )
                        if next_needs_drafting:
                            rolling_summary = await self.writer.summarize_section(
                                section,
                                final_draft.content_md,
                                language=project.language,
                            )
                            final_draft = final_draft.model_copy(
                                update={"rolling_summary": rolling_summary}
                            )
                        known_cross_ref_ids.update(
                            extract_declared_cross_ref_ids(final_draft.content_md)
                        )
                        completed_drafts.append(final_draft)

                    # Stage 6: Assembly & Export (`EXPORTING -> EXPORTED`)
                    wf_state.save_checkpoint(self.db, node_name="citation_compiler")
                    active_stage_ref[0] = StageStatus.EXPORTING
                    self._transition(
                        project.id,
                        StageStatus.EXPORTING,
                        "Stage 6 · Compiling essay and generating exports",
                    )

                    pdf_compiled = False
                    final_typ_path = ""
                    final_pdf_path = ""

                    if self.compiler_hook is not None:
                        final_md_path = assemble_final_markdown(
                            project=project,
                            outline=outline,
                            drafts=completed_drafts,
                            research_notes=research_notes,
                            workspace=workspace,
                        )
                        compile_meta = await self.compiler_hook(
                            project, outline, profile, workspace, completed_drafts
                        )
                        pdf_compiled = bool(compile_meta.get("pdf_compiled", False))
                        final_typ_path = str(
                            compile_meta.get("final_essay_typ_path", "")
                        )
                        final_pdf_path = str(
                            compile_meta.get("final_essay_pdf_path", "")
                        )
                        if compile_meta.get("final_essay_md_path"):
                            final_md_path = Path(
                                str(compile_meta["final_essay_md_path"])
                            )
                        for w in compile_meta.get("warnings") or []:
                            export_warnings.append(str(w))
                    else:
                        compile_res = await self.compiler.compile_essay(
                            project=project,
                            outline=outline,
                            profile=profile,
                            workspace=workspace,
                            drafts=completed_drafts,
                            research_notes=research_notes,
                        )
                        final_md_path = (
                            Path(compile_res.final_essay_md_path)
                            if compile_res.final_essay_md_path
                            else workspace.final_essay_md
                        )
                        final_typ_path = compile_res.final_essay_typ_path
                        final_pdf_path = compile_res.final_essay_pdf_path
                        pdf_compiled = compile_res.pdf_compiled
                        for w in compile_res.warnings:
                            export_warnings.append(w)
                            self._log(
                                project.id,
                                w,
                                level="warning",
                                stage=StageStatus.EXPORTING,
                            )

                    self.event_bus.publish(
                        project.id,
                        "pdf_compiled",
                        {
                            "stage": StageStatus.EXPORTING.value,
                            "pdf_compiled": pdf_compiled,
                            "final_essay_md_path": str(final_md_path),
                            "final_essay_typ_path": final_typ_path,
                            "final_essay_pdf_path": final_pdf_path,
                            "warnings": export_warnings,
                        },
                    )

                    active_stage_ref[0] = StageStatus.EXPORTED
                    wf_state.save_checkpoint(self.db, node_name="export")
                    self._transition(
                        project.id,
                        StageStatus.EXPORTED,
                        "Stage 6 · Essay compiled and exported",
                        extra={"final_essay_md_path": str(final_md_path)},
                    )

                    return PipelineExportResult(
                        project_id=project.id,
                        stage=StageStatus.EXPORTED,
                        outline=outline,
                        drafts=completed_drafts,
                        critic_reports=critic_logs,
                        final_essay_md_path=str(final_md_path),
                        final_essay_typ_path=final_typ_path,
                        final_essay_pdf_path=final_pdf_path,
                        pdf_compiled=pdf_compiled,
                        warnings=export_warnings,
                    )

            except Exception as exc:
                self._handle_pipeline_failure(
                    project_id=project_id,
                    workspace=workspace,
                    failed_at=active_stage_ref[0],
                    exc=exc,
                )
                raise
