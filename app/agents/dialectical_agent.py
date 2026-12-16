"""Stage 4/5 Dialectical Debate Agent (`TradingAgents` / `ai-hedge-fund` Bull vs. Bear pattern).

Runs a concise two-sided analytical debate before drafting main Finance/Economics sections:
- Proponent / Bull Analyst: growth drivers, policy/strategy effectiveness, positive empirical mechanisms.
- Skeptic / Bear & Risk Analyst: macro risks, policy lags, econometric limitations (endogeneity,
  omitted variables, sample bias), financial risks, and practical counter-examples.
Attaches `bull_points`, `bear_risks`, and `dialectical_synthesis` directly onto each `OutlineSection`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field

from app.agents.outliner import save_outline
from app.agents.quant_analyst import (
    QuantAnalysisResult,
    format_quant_results_for_prompt,
)
from app.config import Settings, WorkspacePaths
from app.schemas.pipeline import (
    ChunkSearchResult,
    Outline,
    OutlineSection,
    ResearchNote,
)
from app.schemas.profile import ProfessorProfile
from app.schemas.project import Project
from app.services.llm_client import LLMClientProtocol, call_llm_structured

logger = logging.getLogger(__name__)

DIALECTICAL_TEMPERATURE = 0.3

DIALECTICAL_SYSTEM_INSTRUCTION = (
    "You are a Senior Finance & Economics Dialectical Debate Panel orchestrating a sharp, "
    "evidence-grounded two-sided review between two specialist analysts:\n"
    "1. **Proponent / Bull Analyst**: Identifies structural growth drivers, policy/strategy effectiveness, "
    "value creation channels, and supporting empirical evidence grounded strictly in the provided data and literature.\n"
    "2. **Skeptic / Bear & Risk Analyst**: Exposes macroeconomic risks, policy transmission lags, "
    "balance-sheet vulnerabilities, econometric limitations (endogeneity, omitted variable bias, sample selection bias, "
    "multicollinearity, structural breaks), and real-world counter-examples or exceptions.\n"
    "Hard constraints:\n"
    "- NEVER fabricate quantitative statistics, ratios, or citations. Cite ONLY verified numbers from the provided "
    "`quant_results.json`, extracted PDF financial/macro tables, or indexed chunks.\n"
    "- Keep each point concise, rigorous, and directly actionable for an academic Finance/Economics Writer.\n"
    "- Return strictly valid JSON matching the DialecticalDebatePayload schema."
)


class DialecticalDebatePayload(BaseModel):
    """Structured two-sided Bull vs. Bear analytical output attached to an `OutlineSection`."""

    bull_points: list[str] = Field(
        default_factory=list,
        min_length=1,
        description=(
            "2-4 concise Proponent / Bull Analyst arguments detailing growth drivers, "
            "policy/strategy effectiveness, and data-backed causal mechanisms."
        ),
    )
    bear_risks: list[str] = Field(
        default_factory=list,
        min_length=1,
        description=(
            "2-4 concise Skeptic / Bear & Risk Analyst counter-arguments detailing macro/financial risks, "
            "policy lags, econometric caveats (endogeneity, omitted variables, sample bias), and empirical exceptions."
        ),
    )
    dialectical_synthesis: str = Field(
        default="",
        description="1-2 sentence synthesis guiding the Writer to weigh Bull vs. Bear evidence objectively.",
    )


def _is_minor_boilerplate_section(section: OutlineSection) -> bool:
    """Return True for abstract/bibliography/appendix sections that don't require Bull/Bear debate."""
    if getattr(section, "section_role", "analysis") == "abstract":
        return True
    lower = section.title.strip().lower()
    return any(
        lower.startswith(prefix)
        for prefix in (
            "tóm tắt",
            "abstract",
            "tài liệu tham khảo",
            "references",
            "bibliography",
            "phụ lục",
            "appendix",
        )
    )


class DialecticalAgent:
    """Runs Bull vs. Bear two-sided dialectical analysis via `MODEL_PROSE_WRITER`."""

    def __init__(
        self,
        llm: LLMClientProtocol,
        *,
        temperature: float = DIALECTICAL_TEMPERATURE,
        settings: Settings | None = None,
    ) -> None:
        self.llm = llm
        self.temperature = temperature
        self.settings = settings

    def build_prompt(
        self,
        *,
        project: Project,
        profile: ProfessorProfile,
        section: OutlineSection,
        quant_results: QuantAnalysisResult | dict[str, Any] | None = None,
        extracted_tables: Sequence[dict[str, Any]] | None = None,
        local_chunks: Sequence[ChunkSearchResult] | None = None,
        research_notes: Sequence[ResearchNote] | None = None,
    ) -> str:
        """Build a focused Bull vs. Bear dialectical prompt grounded in project data."""
        language_label = (
            "Vietnamese (vi)" if project.language == "vi" else "English (en)"
        )
        quant_block = format_quant_results_for_prompt(quant_results, max_chars=2400)

        table_lines: list[str] = []
        for tbl in list(extracted_tables or [])[:4]:
            label = tbl.get("source_label") or tbl.get("location_label") or "Table"
            md = str(tbl.get("markdown_table") or "").strip()
            if md:
                table_lines.append(f"- {label}:\n{md[:600]}")
        tables_block = "\n".join(table_lines) if table_lines else "(None)"

        chunk_lines = [
            f"- [{c.source_file}, {c.location_label}]: {' '.join(c.content.split())[:240]}"
            for c in list(local_chunks or [])[:4]
        ]
        chunks_block = "\n".join(chunk_lines) if chunk_lines else "(None)"

        notes_lines = [
            f"- [@{n.cite_key}] {n.title} ({n.year or 'n.d.'}): {'; '.join(n.key_takeaways) or n.abstract[:200]}"
            for n in list(research_notes or [])[:5]
        ]
        notes_block = "\n".join(notes_lines) if notes_lines else "(None)"

        parts = [
            "# Essay & Section Context",
            f"- Essay Title: {project.title}",
            f"- Topic: {project.topic}",
            f"- Language (write all bull_points, bear_risks, and dialectical_synthesis in this language): {language_label}",
            f"- Professor Profile: {profile.profile_name} ({profile.citation_style}, tone={profile.tone})",
            f"- Section ID: {section.id}",
            f"- Section Title: {section.title}",
            f"- Key Arguments: {json.dumps(section.key_arguments, ensure_ascii=False)}",
            f"- Sub-Points: {json.dumps(section.sub_points, ensure_ascii=False)}",
            f"- Assigned Citation Keys: {section.assigned_cite_keys}",
            "",
            "# Ground-Truth Quantitative Results (`state/quant_results.json`)",
            quant_block,
            "",
            "# Extracted Financial / Macro PDF Tables (`state/extracted_tables.json`)",
            tables_block,
            "",
            "# Local Course / Report Excerpts",
            chunks_block,
            "",
            "# External Literature Notes",
            notes_block,
            "",
            "# Task Instructions",
            "Generate a rigorous two-sided dialectical debate for this section:",
            "1. `bull_points` (2-4 items): Proponent / Bull Analyst arguments highlighting growth drivers, "
            "policy/strategy effectiveness, and data-backed causal mechanisms.",
            "2. `bear_risks` (2-4 items): Skeptic / Bear & Risk Analyst arguments highlighting macroeconomic risks, "
            "policy transmission lags, econometric model limitations (endogeneity, omitted variables, sample bias), "
            "financial vulnerabilities, and empirical counter-examples.",
            "3. `dialectical_synthesis` (1-2 sentences): Balanced analytical synthesis showing how the Writer should "
            "reconcile both sides rather than writing a one-sided summary.",
        ]
        return "\n".join(parts)

    async def analyze_section(
        self,
        *,
        project: Project,
        profile: ProfessorProfile,
        section: OutlineSection,
        quant_results: QuantAnalysisResult | dict[str, Any] | None = None,
        extracted_tables: Sequence[dict[str, Any]] | None = None,
        local_chunks: Sequence[ChunkSearchResult] | None = None,
        research_notes: Sequence[ResearchNote] | None = None,
    ) -> DialecticalDebatePayload:
        """Run a Bull vs. Bear pass for one `OutlineSection` using `MODEL_PROSE_WRITER`."""
        prompt = self.build_prompt(
            project=project,
            profile=profile,
            section=section,
            quant_results=quant_results,
            extracted_tables=extracted_tables,
            local_chunks=local_chunks,
            research_notes=research_notes,
        )
        payload = await call_llm_structured(
            self.llm,
            contents=prompt,
            response_schema=DialecticalDebatePayload,
            tier="prose_writer",
            task_role="prose_writer",
            system_instruction=DIALECTICAL_SYSTEM_INSTRUCTION,
            temperature=self.temperature,
        )
        return DialecticalDebatePayload(
            bull_points=[p.strip() for p in payload.bull_points if p and p.strip()],
            bear_risks=[r.strip() for r in payload.bear_risks if r and r.strip()],
            dialectical_synthesis=payload.dialectical_synthesis.strip(),
        )

    async def enrich_section(
        self,
        *,
        project: Project,
        profile: ProfessorProfile,
        section: OutlineSection,
        quant_results: QuantAnalysisResult | dict[str, Any] | None = None,
        extracted_tables: Sequence[dict[str, Any]] | None = None,
        local_chunks: Sequence[ChunkSearchResult] | None = None,
        research_notes: Sequence[ResearchNote] | None = None,
    ) -> OutlineSection:
        """Run dialectical debate and return a copy of `section` populated with `bull_points` and `bear_risks`."""
        debate = await self.analyze_section(
            project=project,
            profile=profile,
            section=section,
            quant_results=quant_results,
            extracted_tables=extracted_tables,
            local_chunks=local_chunks,
            research_notes=research_notes,
        )
        return section.model_copy(
            update={
                "bull_points": debate.bull_points,
                "bear_risks": debate.bear_risks,
                "dialectical_synthesis": debate.dialectical_synthesis,
            }
        )

    async def enrich_outline(
        self,
        *,
        project: Project,
        profile: ProfessorProfile,
        outline: Outline,
        workspace: WorkspacePaths | None = None,
        quant_results: QuantAnalysisResult | dict[str, Any] | None = None,
        extracted_tables: Sequence[dict[str, Any]] | None = None,
        research_notes: Sequence[ResearchNote] | None = None,
        chunks_by_section: dict[str, Sequence[ChunkSearchResult]] | None = None,
        only_missing: bool = True,
    ) -> Outline:
        """Attach Bull vs. Bear points onto main analytical sections of `outline` and persist if `workspace` given."""
        updated_sections: list[OutlineSection] = []
        changed = False
        for section in outline.sections:
            if _is_minor_boilerplate_section(section) or (
                only_missing and section.bull_points and section.bear_risks
            ):
                updated_sections.append(section)
                continue

            sec_chunks = (chunks_by_section or {}).get(section.id)
            enriched = await self.enrich_section(
                project=project,
                profile=profile,
                section=section,
                quant_results=quant_results,
                extracted_tables=extracted_tables,
                local_chunks=sec_chunks,
                research_notes=research_notes,
            )
            updated_sections.append(enriched)
            changed = True

        result_outline = outline.model_copy(update={"sections": updated_sections})
        if workspace is not None and changed:
            save_outline(workspace, result_outline)
        return result_outline
