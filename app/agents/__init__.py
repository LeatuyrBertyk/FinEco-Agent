"""Phase 3 AI agent modules: Planner, Outliner, Writer, and Critic."""

from app.agents.critic import (
    CRITIC_TEMPERATURE,
    DEFAULT_MIN_RUBRIC_SCORE,
    CriticAgent,
    CriticAuditPayload,
    load_critic_logs,
    needs_revision,
    save_critic_logs,
)
from app.agents.outliner import (
    OUTLINE_WORD_BUDGET_MULTIPLIER,
    OutlinerAgent,
    allocate_buffered_word_budget,
    load_outline,
    save_outline,
)
from app.agents.planner import (
    PlannerAgent,
    build_local_document_toc,
    load_execution_plan,
    save_execution_plan,
)
from app.agents.researcher import (
    STAGE3_BATCH_SIZE,
    STAGE3_MAX_CONCURRENT_BATCHES,
    ResearcherAgent,
    Stage3Checkpoint,
    cap_research_queries,
    compute_max_research_queries,
    load_stage3_checkpoint,
    save_stage3_checkpoint,
)
from app.agents.writer import (
    WRITER_TEMPERATURE,
    WriterAgent,
    WriterDraftPayload,
    count_words,
    humanize_academic_prose,
    humanize_prose,
    load_draft_section,
    save_draft_section,
)

__all__ = [
    "CRITIC_TEMPERATURE",
    "DEFAULT_MIN_RUBRIC_SCORE",
    "OUTLINE_WORD_BUDGET_MULTIPLIER",
    "WRITER_TEMPERATURE",
    "CriticAgent",
    "CriticAuditPayload",
    "OutlinerAgent",
    "PlannerAgent",
    "ResearcherAgent",
    "STAGE3_BATCH_SIZE",
    "STAGE3_MAX_CONCURRENT_BATCHES",
    "Stage3Checkpoint",
    "WriterAgent",
    "WriterDraftPayload",
    "allocate_buffered_word_budget",
    "build_local_document_toc",
    "cap_research_queries",
    "compute_max_research_queries",
    "count_words",
    "humanize_academic_prose",
    "humanize_prose",
    "load_critic_logs",
    "load_draft_section",
    "load_execution_plan",
    "load_outline",
    "load_stage3_checkpoint",
    "needs_revision",
    "save_critic_logs",
    "save_draft_section",
    "save_execution_plan",
    "save_outline",
    "save_stage3_checkpoint",
]
