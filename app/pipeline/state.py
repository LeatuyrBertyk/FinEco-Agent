"""Explicit Typed Workflow State (`TypedDict` + Pydantic) with SQLite Checkpointing & Attempt Counters.

Implements Part 1.1 of the Agentic Engineering architecture:
- Fixed deterministic Workflow Nodes (`ingestion`, `planning`, `research`, `outline_gate`,
  `section_drafting`, `deterministic_verifier`, `citation_compiler`, `export`) transition an
  explicit typed state persisted into SQLite `workflow_checkpoints` after every step.
- Tracks per-section `attempts` counter to prevent infinite revision loops.
- Enforces the **One-Writer Principle** via `SectionDraftWriterToken` so strictly ONLY
  `SectionWriterAgent` may write `drafts/sec_XX.md` during agent execution.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

from app.config import WorkspacePaths
from app.database import Database

WorkflowNodeName = Literal[
    "ingestion",
    "planning",
    "research",
    "outline_gate",
    "section_drafting",
    "deterministic_verifier",
    "citation_compiler",
    "export",
]

MAX_SECTION_ATTEMPTS = 3


class SectionStateDict(TypedDict, total=False):
    """TypedDict snapshot of a single section's drafting & verification state."""

    section_id: str
    attempts: int
    status: Literal["pending", "drafting", "verifying", "revising", "approved", "failed"]
    draft_path: str
    word_count: int
    verifier_passed: bool
    rubric_score: int
    stop_reason: str
    used_cite_keys: list[str]
    last_errors: list[str]


class WorkflowStateDict(TypedDict, total=False):
    """Explicit TypedDict state passed between deterministic workflow nodes."""

    project_id: str
    run_id: str
    current_node: WorkflowNodeName
    total_attempts: int
    max_section_attempts: int
    sections: dict[str, SectionStateDict]
    tainted: bool
    pending_approval_ids: list[str]
    warnings: list[str]


class SectionCheckpointModel(BaseModel):
    """Pydantic mirror of `SectionStateDict` for strict validation and SQLite serialization."""

    section_id: str
    attempts: int = Field(default=0, ge=0)
    status: Literal["pending", "drafting", "verifying", "revising", "approved", "failed"] = "pending"
    draft_path: str = ""
    word_count: int = Field(default=0, ge=0)
    verifier_passed: bool = False
    rubric_score: int = Field(default=0, ge=0, le=100)
    stop_reason: str = ""
    used_cite_keys: list[str] = Field(default_factory=list)
    last_errors: list[str] = Field(default_factory=list)


class WorkflowState(BaseModel):
    """Explicit validated workflow state checkpointed to SQLite after every node."""

    project_id: str
    run_id: str = Field(default_factory=lambda: f"wf-{uuid.uuid4().hex[:10]}")
    current_node: WorkflowNodeName = "ingestion"
    total_attempts: int = Field(default=0, ge=0)
    max_section_attempts: int = Field(default=MAX_SECTION_ATTEMPTS, ge=1, le=10)
    sections: dict[str, SectionCheckpointModel] = Field(default_factory=dict)
    tainted: bool = False
    pending_approval_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def to_typed_dict(self) -> WorkflowStateDict:
        return self.model_dump(mode="json")  # type: ignore[return-value]

    def increment_section_attempt(self, section_id: str) -> int:
        sec = self.sections.setdefault(
            section_id, SectionCheckpointModel(section_id=section_id)
        )
        sec.attempts += 1
        self.total_attempts += 1
        return sec.attempts

    def can_retry_section(self, section_id: str) -> bool:
        sec = self.sections.get(section_id)
        if sec is None:
            return True
        return sec.attempts < self.max_section_attempts

    def save_checkpoint(
        self,
        db: Database,
        *,
        node_name: WorkflowNodeName,
        section_id: str = "",
    ) -> int:
        """Persist current workflow state into SQLite `workflow_checkpoints`."""
        self.current_node = node_name
        sec_attempts = (
            self.sections[section_id].attempts
            if section_id and section_id in self.sections
            else self.total_attempts
        )
        return db.save_workflow_checkpoint(
            project_id=self.project_id,
            run_id=self.run_id,
            node_name=node_name,
            section_id=section_id,
            attempts=sec_attempts,
            state=self.model_dump(mode="json"),
        )

    @classmethod
    def load_latest(cls, db: Database, project_id: str) -> WorkflowState | None:
        """Restore the latest SQLite workflow checkpoint for `project_id`, if any."""
        row = db.get_latest_workflow_checkpoint(project_id)
        if row is None:
            return None
        return cls.model_validate(row["state"])


class OneWriterViolationError(PermissionError):
    """Raised if any non-SectionWriterAgent component attempts to write `drafts/sec_XX.md`."""


class SectionDraftWriteGuard:
    """Enforces the One-Writer Principle: ONLY `SectionWriterAgent` may write `drafts/<section_id>.md`."""

    AUTHORIZED_WRITER = "SectionWriterAgent"

    @classmethod
    def write_draft(
        cls,
        *,
        writer_role: str,
        workspace: WorkspacePaths,
        section_id: str,
        content_md: str,
    ) -> Path:
        if writer_role != cls.AUTHORIZED_WRITER:
            raise OneWriterViolationError(
                f"One-Writer Principle violation: '{writer_role}' is read-only and may NOT write "
                f"drafts/{section_id}.md. Only '{cls.AUTHORIZED_WRITER}' may write section drafts."
            )
        clean_section_id = (section_id or "").strip()
        if (
            not clean_section_id
            or "/" in clean_section_id
            or "\\" in clean_section_id
            or ".." in clean_section_id
        ):
            raise ValueError(f"Invalid section_id for draft write: '{section_id}'.")
        workspace.drafts.mkdir(parents=True, exist_ok=True)
        drafts_root = workspace.drafts.resolve()
        target = (workspace.drafts / f"{clean_section_id}.md").resolve()
        try:
            target.relative_to(drafts_root)
        except ValueError as exc:
            raise ValueError(
                f"Draft target path escapes workspace drafts directory: '{section_id}'."
            ) from exc
        target.write_text(content_md.rstrip() + "\n", encoding="utf-8")
        return target
