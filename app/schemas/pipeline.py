"""Pipeline stage contracts: ExecutionPlan, Outline, DraftSection, CriticReport, and search results."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class CoreConcept(BaseModel):
    """Concept anchored directly to a local slide or textbook chunk."""

    concept: str
    source_file: str
    location_label: str


class VisualPlanItem(BaseModel):
    """Planned figure or chart assigned during Stage 2 Planning."""

    purpose: str
    strategy: Literal[
        "reuse_from_slide",
        "fetch_open_image",
        "generate_chart_matplotlib",
        "generate_diagram_mermaid",
        "generate_diagram_graphviz",
    ]
    details: str


class ExecutionPlan(BaseModel):
    """Stage 2 Planning artifact persisted to `state/execution_plan.json`."""

    core_concepts_from_slides: list[CoreConcept] = Field(default_factory=list)
    external_research_queries: list[str] = Field(default_factory=list)
    visual_plan: list[VisualPlanItem] = Field(default_factory=list)


class ResearchNote(BaseModel):
    """Verified external literature summary stored in `state/research_notes.json`."""

    cite_key: str
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    doi: str | None = None
    url: str | None = None
    source_api: str = ""
    abstract: str = ""
    key_takeaways: list[str] = Field(default_factory=list)


class AssignedTable(BaseModel):
    """Explicitly typed spreadsheet/dataset table assignment for an outline section."""

    title: str = ""
    source_file: str = ""
    sheet_name: str = ""
    columns: list[str] = Field(default_factory=list)
    purpose: str = ""

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_table_keys(cls, value: Any) -> Any:
        """Accept legacy `table_title` key seamlessly when loading persisted outline JSON."""
        if isinstance(value, dict):
            data = dict(value)
            if not data.get("title") and data.get("table_title"):
                data["title"] = str(data["table_title"])
            return data
        return value


SectionRole = Literal[
    "abstract",
    "introduction",
    "theoretical_concepts",
    "analysis",
    "conclusion",
]


class OutlineSection(BaseModel):
    """Single approved outline section locking role, numbering, citations, figures, tables, sub-points, dialectical points, and rubric targets."""

    id: str
    title: str
    section_role: SectionRole = Field(
        default="analysis",
        description=(
            "Structural academic paper role: 'abstract', 'introduction', "
            "'theoretical_concepts', 'analysis', or 'conclusion'."
        ),
    )
    is_numbered: bool = Field(
        default=True,
        description="Whether this section carries a chapter number (strictly False only for 'abstract').",
    )
    target_words: int = Field(ge=50)
    key_arguments: list[str] = Field(default_factory=list)
    sub_points: list[str] = Field(
        default_factory=list,
        description=(
            "3-4 detailed analytical sub-points for this section, each annotated with a concrete "
            "word-count budget (e.g., '350-450 từ') summing to `target_words`."
        ),
    )
    bull_points: list[str] = Field(
        default_factory=list,
        description=(
            "Proponent / Bull Analyst arguments: growth drivers, policy or strategy effectiveness, "
            "and supporting empirical evidence."
        ),
    )
    bear_risks: list[str] = Field(
        default_factory=list,
        description=(
            "Skeptic / Bear & Risk Analyst counter-arguments: macro risks, policy lags, "
            "econometric limitations (endogeneity, omitted variables, sample bias), and practical exceptions."
        ),
    )
    dialectical_synthesis: str = Field(
        default="",
        description="Concise balanced synthesis guiding the Writer to integrate Bull and Bear perspectives.",
    )
    assigned_cite_keys: list[str] = Field(default_factory=list)
    assigned_figures: list[str] = Field(default_factory=list)
    assigned_tables: list[AssignedTable] = Field(default_factory=list)
    rubric_criteria: list[str] = Field(
        default_factory=list,
        description="Exact rubric criterion names from the Professor Profile that this section must satisfy.",
    )
    rubric_mapping: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _sync_rubric_criteria_and_mapping(self) -> OutlineSection:
        """Keep `rubric_criteria`/`rubric_mapping` synced and lock `is_numbered` to False only for `abstract`."""
        if self.rubric_criteria and not self.rubric_mapping:
            self.rubric_mapping = list(self.rubric_criteria)
        elif self.rubric_mapping and not self.rubric_criteria:
            self.rubric_criteria = list(self.rubric_mapping)
        self.is_numbered = self.section_role != "abstract"
        return self


class Outline(BaseModel):
    """Stage 4 Outline Gate artifact persisted to `state/outline.json`."""

    title: str
    sections: list[OutlineSection] = Field(default_factory=list)


class DraftSection(BaseModel):
    """Section draft generated in Stage 5a and persisted to `drafts/sec_XX.md`."""

    section_id: str
    title: str
    content_md: str
    word_count: int = Field(default=0, ge=0)
    rolling_summary: str = ""
    cite_keys_used: list[str] = Field(default_factory=list)
    figures_used: list[str] = Field(default_factory=list)
    iteration: int = Field(default=1, ge=1)
    status: Literal["pending", "drafting", "revising", "approved", "failed"] = "pending"


class CriticIssue(BaseModel):
    """Specific actionable issue flagged by the Critic Agent."""

    severity: Literal["blocker", "warning"]
    quote: str
    reason: str
    fix_instruction: str


class CriticReport(BaseModel):
    """Stage 5b Critic audit report persisted to `state/critic_logs.json`."""

    section_id: str
    iteration: int = Field(ge=1)
    deterministic_passed: bool
    deterministic_errors: list[str] = Field(default_factory=list)
    rubric_score: int = Field(ge=0, le=100)
    rubric_gaps: list[str] = Field(
        default_factory=list,
        description="Specific rubric requirements or section `rubric_criteria` that are missing or superficially covered.",
    )
    style_passed: bool
    issues: list[CriticIssue] = Field(default_factory=list)


class ChunkSearchResult(BaseModel):
    """BM25-ranked snippet returned by SQLite FTS5 local document search."""

    project_id: str
    source_file: str
    location_label: str
    content: str
    snippet: str
    bm25_score: float
