"""Stage 5b Professor-Persona Critic Agent (`MODEL_SMART`, temp=0.0) and `state/critic_logs.json` persistence."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from app.config import Settings, WorkspacePaths, load_domain_skill
from app.schemas.pipeline import (
    ChunkSearchResult,
    CriticIssue,
    CriticReport,
    OutlineSection,
    ResearchNote,
)
from app.schemas.profile import ProfessorProfile
from app.schemas.project import Project
from typing import Any
from app.agents.quant_analyst import format_quant_results_for_prompt
from app.services.ingestion import format_extracted_tables_for_prompt
from app.services.llm_client import LLMClientProtocol, call_llm_structured
from app.services.validators import ValidationResult

CRITIC_TEMPERATURE = 0.0
DEFAULT_MIN_RUBRIC_SCORE = 85

CRITIC_SYSTEM_INSTRUCTION = (
    "You are a strict, thorough Academic Professor grading a student's essay section against your "
    "Professor Profile and Grading Rubric. Evaluate conceptual accuracy, alignment with local slides/textbooks/datasets, "
    "coverage of every assigned `sub_point` and `rubric_criteria`, depth of critical analysis and counter-arguments, "
    "citation usage, visual/table integration, and natural anti-AI academic tone. "
    "Be uncompromising: populate `rubric_gaps` with every specific item from the grading rubric or `section.rubric_criteria` "
    "that is missing, superficial, or lacks concrete evidence/counter-arguments, and flag serious flaws with "
    "severity='blocker' and concrete, actionable `fix_instruction` values. "
    "Return strictly valid JSON matching the CriticAuditPayload schema."
)

CRITIC_ACADEMIC_SKILL_ADDENDUM = (
    "\n\n# Mandatory Proof-Rigor & Academic Prose Audit Criteria (`templates/authoring_skill.md`)\n"
    "In addition to rubric grading, rigorously audit EVERY mathematical, logical, and stylistic requirement below:\n"
    "1. **Mathematical & Logical Proof Rigor (flag as `severity='blocker'` if violated):**\n"
    "   - Verify all variables, domains, spaces, and quantifiers are explicitly declared before use.\n"
    "   - Catch missing hypotheses, unstated regularity/boundary assumptions, skipped inferential steps, "
    "circular reasoning, or conflation of necessary vs. sufficient conditions.\n"
    "   - Ensure Definitions, Lemmas, Theorems, Corollaries, and Proofs are clearly delineated "
    "(e.g., via `::: {.definition}`, `::: {.theorem #thm-...}`, `::: {.proof}`) rather than blended into informal prose.\n"
    "   - Flag ANY raw Unicode math symbols (`×`, `÷`, `·`, `±`, `∈`, `∉`, `⊂`, `⊆`, `∪`, `∩`, `→`, `←`, `↔`, "
    "`⇒`, `⇔`, `≤`, `≥`, `≠`, `≈`, `≡`, `∀`, `∃`, `∑`, `∏`, `∫`, `∞`) as `severity='blocker'`.\n"
    "2. **Academic Prose, Vietnamese Orthography & Pandoc/XeLaTeX Hygiene (flag as `severity='blocker'` and set `style_passed=false`):**\n"
    "   - Flag English-style Title Case on Vietnamese headings/phrases, ALL CAPS Vietnamese words, "
    "repetitive bold lead-in lists (`- **Label:** ...`), redundant English parenthetical translations "
    "after established Vietnamese terms, conversational meta-transitions, AI clichés, filler horizontal rules (`---`), "
    "decorative emojis, and invalid non-English/non-kebab-case heading slugs.\n\n"
)

CRITIC_ECONOMICS_SKILL_ADDENDUM = (
    "\n\n# Mandatory Economics, Finance & Business Audit Criteria (`templates/economics_skill.md`)\n"
    "In addition to rubric grading, rigorously audit the section for Economics/Finance/Management rigor:\n"
    "1. **Quantitative Evidence, Analytical Frameworks & Managerial Depth (flag as `severity='blocker'` if violated):**\n"
    "   - Verify that every numerical figure, growth rate (YoY/CAGR), ratio (ROE/ROA/margin/D/E), and table cell matches the provided Excel/CSV datasets or literature accurately.\n"
    "   - Verify that assigned Markdown tables and charts are both present AND analytically interpreted (explaining trends, drivers, outliers, and strategic/policy implications — not merely restating numbers).\n"
    "   - Check for balanced counter-arguments, risks, and real-world case-study grounding.\n"
    "   - DO NOT penalize the essay for lacking mathematical `::: {.theorem}` / `::: {.lemma}` / `::: {.proof}` blocks.\n"
    "2. **Markdown Hygiene & Formal Academic Prose (flag as `severity='blocker'` and set `style_passed=false`):**\n"
    "   - Flag missing blank lines around lists/tables, fabricated citations, AI clichés (negative parallelism, formulaic wrap-ups, vague authority without citations), Vietnamese English-style Title Case or ALL-CAPS shouting, "
    "repetitive bold lead-in bullet lists (`- **Label:** ...`), filler horizontal rules (`---`), and decorative emojis.\n\n"
)

CRITIC_GENERAL_SKILL_ADDENDUM = (
    "\n\n# General Academic Prose & Hygiene Audit Criteria\n"
    "- Verify citation grounding, critical depth, balanced counter-arguments, Markdown spacing around lists/tables, "
    "Vietnamese sentence-case orthography, zero AI clichés, zero emojis, and zero filler horizontal rules.\n\n"
)


def build_critic_system_instruction(
    profile: ProfessorProfile,
    settings: Settings | None = None,
) -> str:
    """Build the Critic system prompt, injecting the domain-appropriate authoring skill when enabled."""
    if not profile.enforce_academic_markdown_skill:
        return CRITIC_SYSTEM_INSTRUCTION
    domain_mode = profile.domain_mode
    skill_text = load_domain_skill(
        domain_mode=domain_mode, settings=settings, strip_frontmatter=True
    )
    if domain_mode == "stem_math":
        addendum = CRITIC_ACADEMIC_SKILL_ADDENDUM
    elif domain_mode == "economics_business":
        addendum = CRITIC_ECONOMICS_SKILL_ADDENDUM
    else:
        addendum = CRITIC_GENERAL_SKILL_ADDENDUM
    if not skill_text:
        return CRITIC_SYSTEM_INSTRUCTION + addendum.rstrip()
    return CRITIC_SYSTEM_INSTRUCTION + addendum + skill_text


class CriticAuditPayload(BaseModel):
    """Structured Layer 2 LLM audit response combined with Layer 1 deterministic checks."""

    rubric_score: int = Field(ge=0, le=100)
    rubric_gaps: list[str] = Field(
        default_factory=list,
        description=(
            "Explicit list of every item in the Professor Profile rubric or `section.rubric_criteria` "
            "that is missing, under-argued, or lacks required empirical evidence/counter-arguments."
        ),
    )
    style_passed: bool
    issues: list[CriticIssue] = Field(default_factory=list)


def needs_revision(
    report: CriticReport,
    min_rubric_score: int = DEFAULT_MIN_RUBRIC_SCORE,
) -> bool:
    """Stage 5 Layer 3 rule: trigger revision when deterministic checks fail (incl. word-count floor) or `rubric_score < 85`."""
    if not report.deterministic_passed:
        return True
    if report.rubric_score < min_rubric_score:
        return True
    return False


def load_critic_logs(workspace: WorkspacePaths) -> list[CriticReport]:
    """Load persisted `CriticReport` history from `state/critic_logs.json`."""
    if not workspace.critic_logs_json.is_file():
        return []
    raw = workspace.critic_logs_json.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    data = json.loads(raw)
    if isinstance(data, dict) and isinstance(data.get("reports"), list):
        items = data["reports"]
    elif isinstance(data, list):
        items = data
    else:
        return []
    return [CriticReport.model_validate(item) for item in items]


def save_critic_logs(
    workspace: WorkspacePaths,
    reports: Sequence[CriticReport],
) -> Path:
    """Persist `CriticReport` list to `state/critic_logs.json`."""
    workspace.state.mkdir(parents=True, exist_ok=True)
    serialized = [report.model_dump(mode="json") for report in reports]
    workspace.critic_logs_json.write_text(
        json.dumps(serialized, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return workspace.critic_logs_json


class CriticAgent:
    """Stage 5b Professor-Persona Critic Agent (`MODEL_SMART`, `temperature=0.0`)."""

    def __init__(
        self,
        llm: LLMClientProtocol,
        temperature: float = CRITIC_TEMPERATURE,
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
        draft_md: str,
        iteration: int,
        validation: ValidationResult,
        local_chunks: Sequence[ChunkSearchResult] | None = None,
        research_notes: Sequence[ResearchNote] | None = None,
        quant_results: Any | None = None,
        extracted_tables: Sequence[dict[str, Any]] | None = None,
    ) -> str:
        """Assemble the strict professor-persona auditing prompt."""
        language_label = (
            "Vietnamese (vi)" if project.language == "vi" else "English (en)"
        )
        rubric_json = json.dumps(
            [c.model_dump(mode="json") for c in profile.rubric_criteria],
            indent=2,
            ensure_ascii=False,
        )
        assigned_tables_json = json.dumps(
            [
                t.model_dump(mode="json") if isinstance(t, BaseModel) else t
                for t in section.assigned_tables
            ],
            ensure_ascii=False,
        )
        section_rubric_criteria = section.rubric_criteria or section.rubric_mapping

        local_block = (
            "\n".join(
                f"- [{c.source_file}, {c.location_label}]: {' '.join(c.content.split())[:300]}"
                for c in (local_chunks or [])
            )
            or "(None)"
        )
        notes_block = (
            "\n".join(
                f"- [@{n.cite_key}] {n.title}: {'; '.join(n.key_takeaways) or n.abstract[:200]}"
                for n in (research_notes or [])
            )
            or "(None)"
        )

        det_summary = (
            "PASSED (0 errors)"
            if validation.passed
            else "FAILED:\n" + "\n".join(f"- {err}" for err in validation.errors)
        )
        warnings_summary = (
            "\n".join(f"- {warn}" for warn in validation.warnings)
            if validation.warnings
            else "(None)"
        )

        if profile.domain_mode == "stem_math":
            audit_instructions = [
                f"1. Score `rubric_score` strictly from 0 to 100. Award >= {DEFAULT_MIN_RUBRIC_SCORE} ONLY if the draft thoroughly satisfies every assigned rubric criterion and `sub_point`, "
                "meets word-count depth without fluff, cites assigned evidence accurately, embeds and analyzes all assigned figures, has sound mathematical/logical steps, and maintains strong anti-AI academic prose.",
                "2. Populate `rubric_gaps` explicitly with EVERY specific point from `profile.rubric_criteria` and `section.rubric_criteria` that is missing, shallow, or lacks required evidence/counter-arguments (empty list ONLY if all rubric criteria are fully satisfied).",
                "3. Set `style_passed` to false if the prose violates tone, perspective, academic rigor, contains AI clichés, or violates academic Markdown prose standards (Vietnamese Title Case/ALL CAPS, bold lead-in bullet spam, raw Unicode math, redundant English glosses, meta-transitions).",
                "4. List every concrete flaw (including missing assigned figures, missing proof hypotheses, skipped inferential steps, capitalization/bold lead-in/Unicode math violations) in `issues` with exact `quote`, `reason`, `fix_instruction`, and `severity` ('blocker' or 'warning').",
            ]
        else:
            audit_instructions = [
                f"1. Score `rubric_score` strictly from 0 to 100. Award >= {DEFAULT_MIN_RUBRIC_SCORE} ONLY if the draft thoroughly satisfies every assigned rubric criterion and `sub_point`, "
                "meets word-count depth without fluff, cites assigned evidence and quantitative spreadsheet data accurately, embeds and analytically interprets all assigned tables and figures, includes balanced counter-arguments/implications, and has natural anti-AI academic prose.",
                "2. Populate `rubric_gaps` explicitly with EVERY specific point from `profile.rubric_criteria` and `section.rubric_criteria` that is missing, shallow, or lacks required evidence/counter-arguments (empty list ONLY if all rubric criteria are fully satisfied).",
                "3. Set `style_passed` to false if the prose violates tone, contains AI clichés (negative parallelism, formulaic wrap-ups, vague authority without citations), or violates Markdown/academic prose standards (missing blank lines around lists/tables, Vietnamese Title Case/ALL CAPS, bold lead-in bullet spam, emojis, filler horizontal rules).",
                "4. List every concrete flaw (including missing assigned tables/figures, unsupported numbers, shallow commentary, capitalization/bold lead-in violations) in `issues` with exact `quote`, `reason`, `fix_instruction`, and `severity` ('blocker' or 'warning'). Do NOT ask for mathematical theorem/proof blocks.",
            ]

        parts = [
            "# Professor Persona & Grading Standards",
            f"- Professor Profile: {profile.profile_name}",
            f"- Domain Mode: {profile.domain_mode}",
            f"- Citation Style: {profile.citation_style}",
            f"- Required Tone: {profile.tone}",
            f"- Enforce Domain Authoring Skill: {profile.enforce_academic_markdown_skill}",
            f"- Source Priority: {json.dumps(profile.source_priority.model_dump(mode='json'), ensure_ascii=False)}",
            f"- Structural Preferences: {json.dumps(profile.structural_preferences.model_dump(mode='json'), ensure_ascii=False)}",
            f"- Banned Phrases: {json.dumps(profile.banned_phrases, ensure_ascii=False)}",
            f"- Rubric Criteria:\n{rubric_json}",
            "",
            "# Section Assignment & Target Contract",
            f"- Essay Topic: {project.topic}",
            f"- Language: {language_label}",
            f"- Section ID: {section.id} (Iteration {iteration})",
            f"- Section Title: {section.title}",
            f"- Target Word Count: {section.target_words} (Actual Prose Words: {validation.actual_word_count}, Minimum Floor 90%: {int(section.target_words * 0.90)})",
            f"- Expected Key Arguments: {json.dumps(section.key_arguments, ensure_ascii=False)}",
            f"- Mandatory Analytical Sub-Points: {json.dumps(section.sub_points, ensure_ascii=False)}",
            f"- Assigned Citation Keys: {section.assigned_cite_keys}",
            f"- Assigned Figures: {section.assigned_figures}",
            f"- Assigned Tables: {assigned_tables_json}",
            f"- Mapped Rubric Criteria (`rubric_criteria`): {section_rubric_criteria}",
            "",
            "# Layer 1 Deterministic Validator Summary",
            det_summary,
            "",
            "# Layer 1 Academic Style Warnings",
            warnings_summary,
            "",
            "# Ground-Truth Reference Evidence",
            "## Local Course Materials & Spreadsheet Data",
            local_block,
            "",
            "## Verified External Papers",
            notes_block,
            *(
                [
                    "",
                    "## Dialectical Bull vs. Bear Expectations",
                    f"- Bull points: {json.dumps(section.bull_points, ensure_ascii=False)}",
                    f"- Bear / Risk points: {json.dumps(section.bear_risks, ensure_ascii=False)}",
                ]
                if (section.bull_points or section.bear_risks)
                else []
            ),
            *(
                [
                    "",
                    "## Verified Quantitative Execution Results (`state/quant_results.json`)",
                    format_quant_results_for_prompt(quant_results, max_chars=2500),
                ]
                if quant_results
                else []
            ),
            *(
                [
                    "",
                    "## Verified Coordinate PDF Tables (`state/extracted_tables.json`)",
                    format_extracted_tables_for_prompt(list(extracted_tables), max_tables=6, max_chars=2500),
                ]
                if extracted_tables
                else []
            ),
            "",
            "# Candidate Section Draft (Markdown)",
            draft_md,
            "",
            "# Audit Instructions",
            *audit_instructions,
        ]
        return "\n".join(parts)

    async def audit_section(
        self,
        *,
        project: Project,
        profile: ProfessorProfile,
        section: OutlineSection,
        draft_md: str,
        iteration: int,
        validation: ValidationResult,
        local_chunks: Sequence[ChunkSearchResult] | None = None,
        research_notes: Sequence[ResearchNote] | None = None,
        quant_results: Any | None = None,
        extracted_tables: Sequence[dict[str, Any]] | None = None,
    ) -> CriticReport:
        """Run Layer 2 Professor-Persona Critic audit (`MODEL_PROSE_WRITER`, `temperature=0.0`) and merge Layer 1 checks."""
        prompt = self.build_prompt(
            project=project,
            profile=profile,
            section=section,
            draft_md=draft_md,
            iteration=iteration,
            validation=validation,
            local_chunks=local_chunks,
            research_notes=research_notes,
            quant_results=quant_results,
            extracted_tables=extracted_tables,
        )
        system_instruction = build_critic_system_instruction(
            profile, settings=self.settings
        )
        payload = await call_llm_structured(
            self.llm,
            contents=prompt,
            response_schema=CriticAuditPayload,
            tier="smart",
            task_role="prose_writer",
            system_instruction=system_instruction,
            temperature=self.temperature,
        )

        # Layer 1 deterministic checks are always authoritative and cannot be overridden by the LLM.
        style_passed = (
            payload.style_passed
            and not bool(validation.found_banned_phrases)
            and not bool(validation.hygiene_errors)
        )
        return CriticReport(
            section_id=section.id,
            iteration=iteration,
            deterministic_passed=validation.passed,
            deterministic_errors=list(validation.errors),
            rubric_score=payload.rubric_score,
            rubric_gaps=[g.strip() for g in payload.rubric_gaps if g and g.strip()],
            style_passed=style_passed,
            issues=list(payload.issues),
        )
