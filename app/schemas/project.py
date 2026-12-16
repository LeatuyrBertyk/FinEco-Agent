"""Project, uploaded file, asset catalog, and pipeline stage status schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class StageStatus(str, Enum):
    """Deterministic 6-stage pipeline states defined in SPEC Section 7."""

    INPUT = "INPUT"
    INGESTING = "INGESTING"
    PLANNING = "PLANNING"
    RESEARCH = "RESEARCH"
    AWAITING_OUTLINE_APPROVAL = "AWAITING_OUTLINE_APPROVAL"
    DRAFTING = "DRAFTING"
    EXPORTING = "EXPORTING"
    EXPORTED = "EXPORTED"
    FAILED = "FAILED"


class FileItem(BaseModel):
    """Metadata for a source file uploaded into `workspaces/<slug>/inputs/`."""

    filename: str
    file_type: Literal["pdf", "pptx", "md", "txt", "xlsx", "csv", "other"]
    size_bytes: int = Field(ge=0)
    relative_path: str
    uploaded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AssetItem(BaseModel):
    """Single visual asset entry persisted in `state/asset_catalog.json`."""

    filename: str
    source_file: str
    location_label: str
    description: str
    page_context: str = ""
    category: Literal["extracted", "downloaded", "generated", "custom"] = "extracted"
    relative_path: str = ""
    width: int = Field(default=0, ge=0)
    height: int = Field(default=0, ge=0)
    attribution: str = ""


class AssetCatalog(BaseModel):
    """Collection of project visual assets stored in `state/asset_catalog.json`."""

    project_id: str
    assets: list[AssetItem] = Field(default_factory=list)


class ProjectCreate(BaseModel):
    """Payload for creating a new essay project."""

    title: str = Field(min_length=1, max_length=200)
    topic: str = Field(default="", max_length=4000)
    initial_prompt: str = Field(default="", max_length=4000)
    target_word_count: int = Field(default=2500, ge=200, le=50000)
    language: Literal["vi", "en"] = "vi"
    custom_instructions: str = ""
    strict_local_only: bool = False

    @model_validator(mode="after")
    def _sync_topic_and_initial_prompt(self) -> ProjectCreate:
        clean_topic = self.topic.strip()
        clean_prompt = self.initial_prompt.strip()
        resolved = clean_prompt or clean_topic
        if not resolved:
            raise ValueError("Either 'topic' or 'initial_prompt' must be non-empty.")
        self.topic = clean_topic or resolved
        self.initial_prompt = clean_prompt or resolved
        return self


class ProjectUpdate(BaseModel):
    """Payload for updating editable project context fields (prompt/topic, title, target words, language)."""

    title: str | None = Field(default=None, min_length=1, max_length=200)
    topic: str | None = Field(default=None, min_length=1, max_length=4000)
    initial_prompt: str | None = Field(default=None, min_length=1, max_length=4000)
    target_word_count: int | None = Field(default=None, ge=200, le=50000)
    language: Literal["vi", "en"] | None = None
    custom_instructions: str | None = None
    strict_local_only: bool | None = None


class Project(BaseModel):
    """Persisted essay project state."""

    id: str
    slug: str
    title: str
    topic: str
    initial_prompt: str = ""
    target_word_count: int = Field(default=2500, ge=200, le=50000)
    language: Literal["vi", "en"] = "vi"
    custom_instructions: str = ""
    strict_local_only: bool = False
    stage: StageStatus = StageStatus.INPUT
    failed_stage: StageStatus | None = None
    google_doc_id: str | None = None
    google_doc_url: str | None = None
    files: list[FileItem] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def _ensure_initial_prompt(self) -> Project:
        if not self.initial_prompt.strip() and self.topic.strip():
            self.initial_prompt = self.topic.strip()
        return self


class SourceMetadata(BaseModel):
    """Academic bibliographic metadata extracted or user-edited for a local source file."""

    filename: str
    cite_key: str
    authors: str = ""
    year: str = ""
    title: str = ""
    publisher_or_journal: str = ""
    source_type: Literal[
        "book",
        "article",
        "report",
        "slides",
        "dataset",
        "inproceedings",
        "techreport",
        "misc",
    ] = "misc"
    llm_extracted: bool = False

    @field_validator("authors", mode="before")
    @classmethod
    def _coerce_authors(cls, value: object) -> str:
        if value is None:
            return ""
        if isinstance(value, (list, tuple)):
            return "; ".join(str(v).strip() for v in value if str(v).strip())
        return str(value).strip()

    @field_validator("year", mode="before")
    @classmethod
    def _coerce_year(cls, value: object) -> str:
        if value is None:
            return ""
        return str(value).strip()


class IngestionResult(BaseModel):
    """Summary returned after running Stage 1 ingestion on a project."""

    project_id: str
    files_processed: list[str] = Field(default_factory=list)
    chunks_indexed: int = Field(default=0, ge=0)
    assets_extracted: list[AssetItem] = Field(default_factory=list)
    asset_catalog_path: str = ""
    tables_extracted: int = Field(default=0, ge=0)
    tabular_summaries_path: str = ""
    pdf_tables_extracted: int = Field(default=0, ge=0)
    extracted_tables_path: str = ""
    warnings: list[str] = Field(default_factory=list)
