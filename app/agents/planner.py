"""Stage 2 Planning Agent: analyzes topic, ProfessorProfile, and local document TOC to produce `state/execution_plan.json`."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.config import WorkspacePaths
from app.database import Database
from app.schemas.pipeline import ExecutionPlan
from app.schemas.profile import ProfessorProfile
from app.schemas.project import AssetCatalog, Project
from app.services.ingestion import load_extracted_tables, load_tabular_summaries
from app.services.llm_client import LLMClientProtocol, call_llm_structured
from app.services.visual_agent import load_asset_catalog

PLANNER_SYSTEM_INSTRUCTION = (
    "You are an expert Academic Research Planner preparing an essay execution plan. "
    "Separate core concepts grounded directly in the user's local slides/textbooks/spreadsheets from "
    "knowledge gaps that require external peer-reviewed literature queries and visual evidence. "
    "Return strictly valid JSON matching the ExecutionPlan schema. "
    "Never invent local source filenames or location labels that do not appear in the provided local document index."
)


def build_local_document_toc(
    chunks: Sequence[dict[str, str]],
    max_chunks: int = 40,
    excerpt_chars: int = 240,
) -> str:
    """Summarize indexed local document chunks into a compact TOC for Stage 2 Planning."""
    if not chunks:
        return "(No local course slides, textbooks, or rubric notes were uploaded.)"

    lines: list[str] = []
    for chunk in list(chunks)[:max_chunks]:
        source = chunk.get("source_file", "unknown")
        loc = chunk.get("location_label", "Section 1")
        raw_content = " ".join((chunk.get("content") or "").split())
        excerpt = raw_content[:excerpt_chars]
        if len(raw_content) > excerpt_chars:
            excerpt += "..."
        lines.append(f"- [{source} | {loc}]: {excerpt}")

    if len(chunks) > max_chunks:
        lines.append(f"- ... ({len(chunks) - max_chunks} additional chunks indexed)")

    return "\n".join(lines)


def _format_asset_catalog_summary(catalog: AssetCatalog) -> str:
    """Format existing extracted/local visual assets for the Planner prompt."""
    if not catalog.assets:
        return "(No local figures extracted yet.)"

    lines = [
        f"- {asset.relative_path} ({asset.source_file}, {asset.location_label}): {asset.description}"
        for asset in catalog.assets
    ]
    return "\n".join(lines)


def _format_tabular_summaries(tabular_summaries: Sequence[dict[str, Any]]) -> str:
    """Format uploaded Excel/CSV dataset summaries for Stage 2 Planning."""
    if not tabular_summaries:
        return "(No Excel/CSV quantitative datasets were uploaded.)"

    lines: list[str] = []
    for idx, tbl in enumerate(tabular_summaries, start=1):
        src = str(tbl.get("source_file", "dataset"))
        sheet = str(tbl.get("sheet_name", ""))
        loc = str(tbl.get("location_label", f"Table {idx}"))
        row_count = tbl.get("row_count", 0)
        cols = [str(c) for c in (tbl.get("columns") or [])]
        time_col = tbl.get("time_column")
        num_stats = tbl.get("numeric_stats") or {}

        stat_bits: list[str] = []
        for col, st in list(num_stats.items())[:5]:
            if not isinstance(st, dict):
                continue
            piece = f"{col} (sum={st.get('sum')}, mean={st.get('mean')}, min={st.get('min')}, max={st.get('max')}"
            if "growth_rate_pct" in st:
                piece += f", growth={st['growth_rate_pct']:+.2f}%"
            piece += ")"
            stat_bits.append(piece)

        lines.append(
            f"- Dataset #{idx}: {src} ({loc}, sheet='{sheet}', rows={row_count}, "
            f"columns={cols}, time_col={time_col or 'none'})"
        )
        if stat_bits:
            lines.append("  Stats: " + "; ".join(stat_bits))
    return "\n".join(lines)


def _read_optional_input_notes(workspace: WorkspacePaths) -> str:
    """Read optional `rubric.md` or `prompt.txt` files directly from `inputs/` if present."""
    snippets: list[str] = []
    for name in ("rubric.md", "prompt.txt"):
        candidate = workspace.inputs / name
        if candidate.is_file():
            content = candidate.read_text(encoding="utf-8", errors="replace").strip()
            if content:
                snippets.append(f"### {name}\n{content[:2000]}")
    return "\n\n".join(snippets)


def save_execution_plan(workspace: WorkspacePaths, plan: ExecutionPlan) -> Path:
    """Persist `ExecutionPlan` to `state/execution_plan.json`."""
    workspace.state.mkdir(parents=True, exist_ok=True)
    workspace.execution_plan_json.write_text(
        plan.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return workspace.execution_plan_json


def load_execution_plan(workspace: WorkspacePaths) -> ExecutionPlan | None:
    """Load `ExecutionPlan` from `state/execution_plan.json` if present."""
    if not workspace.execution_plan_json.is_file():
        return None
    raw = workspace.execution_plan_json.read_text(encoding="utf-8").strip()
    if not raw:
        return None
    return ExecutionPlan.model_validate_json(raw)


def _sanitize_execution_plan(plan: ExecutionPlan) -> ExecutionPlan:
    """Deduplicate research queries and strip empty whitespace entries."""
    seen_queries: set[str] = set()
    clean_queries: list[str] = []
    for query in plan.external_research_queries:
        cleaned = " ".join(query.split()).strip()
        if cleaned and cleaned.lower() not in seen_queries:
            seen_queries.add(cleaned.lower())
            clean_queries.append(cleaned)

    return plan.model_copy(update={"external_research_queries": clean_queries})


class PlannerAgent:
    """Stage 2 Planning Agent using `MODEL_SMART` and Pydantic Structured Outputs."""

    def __init__(self, llm: LLMClientProtocol, temperature: float = 0.2) -> None:
        self.llm = llm
        self.temperature = temperature

    def build_prompt(
        self,
        project: Project,
        profile: ProfessorProfile,
        local_chunks: Sequence[dict[str, str]],
        asset_catalog: AssetCatalog,
        extra_input_notes: str = "",
        tabular_summaries: Sequence[dict[str, Any]] = (),
        extracted_tables: Sequence[dict[str, Any]] = (),
    ) -> str:
        """Assemble the structured Stage 2 planning prompt."""
        rubric_json = json.dumps(
            [c.model_dump(mode="json") for c in profile.rubric_criteria],
            indent=2,
            ensure_ascii=False,
        )
        source_priority_json = json.dumps(
            profile.source_priority.model_dump(mode="json"),
            indent=2,
            ensure_ascii=False,
        )
        structural_json = json.dumps(
            profile.structural_preferences.model_dump(mode="json"),
            indent=2,
            ensure_ascii=False,
        )
        toc_text = build_local_document_toc(local_chunks)
        assets_text = _format_asset_catalog_summary(asset_catalog)
        tabular_text = _format_tabular_summaries(tabular_summaries)

        language_label = (
            "Vietnamese (vi)" if project.language == "vi" else "English (en)"
        )

        parts: list[str] = [
            "# Essay Assignment",
            f"- Title: {project.title}",
            f"- Topic / Prompt: {project.topic}",
            f"- Language: {language_label}",
            f"- Target Word Count: {project.target_word_count}",
            f"- Custom Instructions: {project.custom_instructions or '(none)'}",
            "",
            "# Professor Profile & Grading Contract",
            f"- Profile Name: {profile.profile_name}",
            f"- Domain Mode: {profile.domain_mode}",
            f"- Citation Style: {profile.citation_style}",
            f"- Academic Tone: {profile.tone}",
            f"- Source Priority:\n{source_priority_json}",
            f"- Structural Preferences:\n{structural_json}",
            f"- Rubric Criteria:\n{rubric_json}",
            "",
            "# Indexed Local Course Materials (TOC & Excerpts)",
            toc_text,
            "",
            "# Extracted Local Visual Assets",
            assets_text,
        ]
        if tabular_summaries:
            parts.extend(
                [
                    "",
                    "# Uploaded Excel/CSV Datasets (Tabular Summaries)",
                    tabular_text,
                ]
            )
        if extracted_tables:
            pdf_tbl_lines = [
                f"- {t.get('source_label', '[Bảng]')}: file `{t.get('source_file', '')}` "
                f"({t.get('row_count', 0)} rows x {t.get('col_count', 0)} cols, p.{t.get('page_number', '?')})"
                for t in list(extracted_tables)[:15]
            ]
            parts.extend(
                [
                    "",
                    "# Extracted Financial/Macro PDF Tables (`state/extracted_tables.json`)",
                    "\n".join(pdf_tbl_lines),
                ]
            )
        if extra_input_notes:
            parts.extend(["", "# Additional Prompt / Rubric Files", extra_input_notes])

        if project.strict_local_only:
            visual_guidance = (
                "3. Propose a `visual_plan` choosing ONLY from `reuse_from_slide` (matching extracted local figures above) "
                "or `generate_chart_matplotlib` (quantitative comparison chart built strictly from uploaded local datasets). "
                "NEVER propose `fetch_open_image` because Local Sources Only mode is enabled."
            )
        else:
            visual_guidance = (
                "3. Propose a `visual_plan` choosing from `reuse_from_slide` (matching extracted local figures above), "
                "`fetch_open_image` (Wikimedia Commons search query), or `generate_chart_matplotlib` "
                "(quantitative comparison chart with clear metrics/axes)."
            )
        if tabular_summaries:
            visual_guidance += (
                " PRIORITIZE `generate_chart_matplotlib` for the uploaded Excel/CSV datasets "
                "(e.g., time-series trend line by year/quarter, grouped bar comparison, or composition/share chart) "
                "using exact column names and values from the Tabular Summaries above."
            )

        if project.target_word_count > 15000:
            query_budget_hint = "12-16 focused queries (strict maximum 16)"
        elif project.target_word_count > 10000:
            query_budget_hint = "8-12 focused queries (strict maximum 12)"
        elif project.target_word_count > 5000:
            query_budget_hint = "6-10 focused queries"
        else:
            query_budget_hint = "2-5 queries"

        research_query_instruction = (
            "2. LOCAL SOURCES ONLY MODE IS ENABLED: Leave `external_research_queries` as an empty list `[]` — do NOT propose any external web or academic API search queries."
            if project.strict_local_only
            else f"2. Propose focused, English academic search strings in `external_research_queries` ({query_budget_hint}) suitable for Crossref, Semantic Scholar, and arXiv to satisfy peer-reviewed evidence and recent-year requirements."
        )

        parts.extend(
            [
                "",
                "# Planning Instructions",
                "1. Identify `core_concepts_from_slides` anchored strictly to exact `source_file` and `location_label` values listed above.",
                research_query_instruction,
                visual_guidance,
                "4. Never suggest inline Mermaid diagrams; every figure must be a static pre-rendered image.",
            ]
        )
        return "\n".join(parts)

    async def plan(
        self,
        *,
        project: Project,
        profile: ProfessorProfile,
        workspace: WorkspacePaths,
        db: Database,
    ) -> ExecutionPlan:
        """Run Stage 2 Planning and persist `state/execution_plan.json`."""
        local_chunks = await asyncio.to_thread(db.list_project_chunks, project.id)
        asset_catalog = await asyncio.to_thread(
            load_asset_catalog, workspace, project_id=project.id
        )
        extra_notes = await asyncio.to_thread(_read_optional_input_notes, workspace)
        tabular_summaries = await asyncio.to_thread(load_tabular_summaries, workspace)
        extracted_tables = await asyncio.to_thread(load_extracted_tables, workspace)

        prompt = self.build_prompt(
            project=project,
            profile=profile,
            local_chunks=local_chunks,
            asset_catalog=asset_catalog,
            extra_input_notes=extra_notes,
            tabular_summaries=tabular_summaries,
            extracted_tables=extracted_tables,
        )

        raw_plan = await call_llm_structured(
            self.llm,
            contents=prompt,
            response_schema=ExecutionPlan,
            tier="smart",
            task_role="data_code",
            system_instruction=PLANNER_SYSTEM_INSTRUCTION,
            temperature=self.temperature,
        )
        cleaned_plan = _sanitize_execution_plan(raw_plan)
        if project.strict_local_only:
            cleaned_plan = cleaned_plan.model_copy(
                update={
                    "external_research_queries": [],
                    "visual_plan": [
                        v
                        for v in cleaned_plan.visual_plan
                        if v.strategy != "fetch_open_image"
                    ],
                }
            )
        save_execution_plan(workspace, cleaned_plan)
        return cleaned_plan
