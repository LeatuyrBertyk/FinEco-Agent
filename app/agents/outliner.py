"""Stage 4 Outline Generator Agent: produces and validates `state/outline.json` before the HITL gate."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.config import Settings, WorkspacePaths, load_domain_skill
from app.database import Database
from app.schemas.pipeline import (
    AssignedTable,
    ExecutionPlan,
    Outline,
    OutlineSection,
    ResearchNote,
)
from app.schemas.profile import ProfessorProfile
from app.schemas.project import AssetCatalog, Project
from app.agents.quant_analyst import format_quant_results_for_prompt, load_quant_results
from app.services.ingestion import load_extracted_tables
from app.services.llm_client import LLMClientProtocol, call_llm_structured
from app.services.research import load_research_notes
from app.services.validators import (
    ValidationResult,
    load_valid_bibtex_keys,
    load_valid_local_citations,
    normalize_vietnamese_heading_case,
    resolve_workspace_asset_path,
    sanitize_academic_markdown,
    validate_outline,
)
from app.services.visual_agent import load_asset_catalog

logger = logging.getLogger(__name__)

OUTLINE_WORD_BUDGET_MULTIPLIER = 1.05

OUTLINER_SYSTEM_INSTRUCTION = (
    "You are an expert Academic Essay Architect creating a structured essay outline for human review. "
    "You MUST bind each section strictly to verified BibTeX citation keys from references.bib (including "
    "uploaded local textbooks/PDFs whose BibTeX cite_key is listed below — NEVER use raw filenames like 'main.pdf, Page 18') "
    "and verified pre-rendered figure paths (relative to workspace root, e.g., "
    "'assets/extracted/...' or 'assets/generated/...'). "
    "When multiple relevant extracted textbook/slide/chart figures exist, assign 2-3 distinct relevant figures per section "
    "without repeating the same figure across different sections. "
    "Allocate the total word budget across sections to EQUAL 105% of the requested target word count "
    "(buffer for post-humanization tightening). For EVERY section, populate `sub_points` with 3-4 detailed "
    "analytical sub-points (each carrying an explicit word budget such as '350-450 từ' or '350-450 words' "
    "summing to `section.target_words`) and populate `rubric_criteria` (and `rubric_mapping`) with exact "
    "criterion names from the Professor Profile rubric. "
    "NEVER invent or hallucinate citation keys or image filenames. "
    "Treat the user's initial prompt (`topic`/`initial_prompt`) strictly as research scope and assignment instructions; "
    "craft a clean, standalone academic essay `title` and NEVER turn the raw prompt into a document subtitle. "
    "Return strictly valid JSON matching the Outline schema."
)

OUTLINER_ACADEMIC_SKILL_ADDENDUM = (
    "\n\n# Mandatory Academic Markdown & Orthography Standard (`templates/authoring_skill.md`)\n"
    "You MUST enforce EVERY title, orthography, and mathematical notation standard below when creating the outline:\n"
    "- Follow strict Vietnamese sentence-case orthography for essay and section titles: capitalize ONLY "
    "the first letter of the heading, proper nouns, and uppercase acronyms. "
    "Standard examples: `Đường giới hạn sản xuất (PPF)`, `Đường cong Phillips`, `Kinh tế vĩ mô Việt Nam`. "
    "NEVER use English-style Title Case (`Đường Giới Hạn Sản Xuất`), NEVER use ALL CAPS Vietnamese words, "
    "and NEVER lowercase proper nouns or acronyms (`đường phillips`, `(ppf)`).\n"
    "- Use standard LaTeX math notation (`$x \\in A$`, `$m \\times n$`, `$n \\le 10$`) in titles and "
    "`key_arguments` — NEVER raw Unicode math symbols (`×`, `÷`, `·`, `±`, `∈`, `∉`, `⊂`, `⊆`, `∪`, `∩`, "
    "`→`, `←`, `↔`, `⇒`, `⇔`, `≤`, `≥`, `≠`, `≈`, `≡`, `∀`, `∃`, `∑`, `∏`, `∫`, `∞`).\n"
    "- Never suggest inline Mermaid code blocks; every assigned figure must be a verified static asset.\n\n"
)

OUTLINER_ECONOMICS_SKILL_ADDENDUM = (
    "\n\n# Mandatory Economics, Finance & Business Authoring Standard (`templates/economics_skill.md`)\n"
    "You are structuring a publication-grade Economics, Finance, or Business Management academic essay:\n"
    "- Organize sections around sharp economic/managerial arguments, empirical data evidence, relevant frameworks "
    "(e.g., PESTEL, SWOT, financial ratio analysis, time-series comparison when appropriate), case studies, "
    "critical trade-offs, and actionable strategic/policy implications.\n"
    "- DO NOT force mathematical Definition–Lemma–Theorem–Proof section structures.\n"
    "- When Excel/CSV tabular datasets are provided, explicitly populate `assigned_tables` on the sections "
    "that should present a summary Markdown table from those spreadsheets (each `AssignedTable` item including `title`, "
    "`source_file`, `sheet_name`, `columns`, and `purpose`).\n"
    "- Follow strict Vietnamese sentence-case orthography for Vietnamese titles: capitalize ONLY the first letter of the heading, proper nouns, and uppercase acronyms. "
    "Standard examples: `Đường giới hạn sản xuất (PPF)`, `Đường cong Phillips`, `Kinh tế vĩ mô Việt Nam`. "
    "NEVER use English-style Title Case (`Đường Giới Hạn Sản Xuất`) and NEVER lowercase proper nouns or acronyms (`đường phillips`, `(ppf)`).\n"
    "- Never suggest inline Mermaid code blocks; assign verified static charts/figures from `assets/`.\n\n"
)

OUTLINER_GENERAL_SKILL_ADDENDUM = (
    "\n\n# General Academic Authoring Standard\n"
    "- Structure clear, evidence-grounded academic sections using Vietnamese sentence case for Vietnamese headings "
    "(e.g., `Đường giới hạn sản xuất (PPF)`, `Đường cong Phillips`, `Kinh tế vĩ mô Việt Nam` — NEVER English Title Case `Đường Giới Hạn Sản Xuất` and NEVER lowercase proper nouns/acronyms).\n"
    "- Never suggest inline Mermaid code blocks; assign only verified citations and static figures.\n\n"
)

_SECTION_ID_RE = re.compile(r"^sec_\d{2,}$")
_SUB_POINT_BUDGET_RE = re.compile(
    r"\b\d{2,4}\s*(?:[-–]\s*\d{2,4}\s*)?(?:từ|words?)\b",
    flags=re.IGNORECASE,
)


def build_outliner_system_instruction(
    profile: ProfessorProfile,
    settings: Settings | None = None,
) -> str:
    """Build the Outliner system prompt, injecting the domain-appropriate authoring skill when enabled."""
    if not profile.enforce_academic_markdown_skill:
        return OUTLINER_SYSTEM_INSTRUCTION
    domain_mode = profile.domain_mode
    skill_text = load_domain_skill(
        domain_mode=domain_mode, settings=settings, strip_frontmatter=True
    )
    if domain_mode == "stem_math":
        addendum = OUTLINER_ACADEMIC_SKILL_ADDENDUM
    elif domain_mode == "economics_business":
        addendum = OUTLINER_ECONOMICS_SKILL_ADDENDUM
    else:
        addendum = OUTLINER_GENERAL_SKILL_ADDENDUM
    if not skill_text:
        return OUTLINER_SYSTEM_INSTRUCTION + addendum.rstrip()
    return OUTLINER_SYSTEM_INSTRUCTION + addendum + skill_text


def _load_tabular_summaries_safe(workspace: WorkspacePaths) -> list[dict[str, Any]]:
    """Load `state/tabular_summaries.json` if present (empty list otherwise)."""
    path = workspace.tabular_summaries_json
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(raw, dict) and isinstance(raw.get("tables"), list):
        return [t for t in raw["tables"] if isinstance(t, dict)]
    if isinstance(raw, list):
        return [t for t in raw if isinstance(t, dict)]
    return []


def save_outline(workspace: WorkspacePaths, outline: Outline) -> Path:
    """Persist `Outline` to `state/outline.json`."""
    workspace.state.mkdir(parents=True, exist_ok=True)
    workspace.outline_json.write_text(
        outline.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return workspace.outline_json


def load_outline(workspace: WorkspacePaths) -> Outline | None:
    """Load `Outline` from `state/outline.json` if present."""
    if not workspace.outline_json.is_file():
        return None
    raw = workspace.outline_json.read_text(encoding="utf-8").strip()
    if not raw:
        return None
    return Outline.model_validate_json(raw)


def allocate_buffered_word_budget(
    sections: Sequence[OutlineSection],
    target_total_words: int,
    *,
    multiplier: float = OUTLINE_WORD_BUDGET_MULTIPLIER,
) -> list[int]:
    """Ensure the sum of section `target_words` reaches at least `105%` of `target_total_words`."""
    if not sections:
        return []
    current = [max(50, int(sec.target_words)) for sec in sections]
    if target_total_words <= 0:
        return current

    buffered_target = max(
        50 * len(sections),
        int(round(target_total_words * multiplier)),
    )
    current_total = sum(current)
    if current_total >= buffered_target:
        return current

    # Scale each section proportionally to hit exact buffered_target (105% of requested words).
    scale = buffered_target / max(1, current_total)
    scaled = [max(50, int(round(w * scale))) for w in current]
    diff = buffered_target - sum(scaled)

    # Distribute any rounding remainder onto the largest sections first (or smallest when trimming).
    if diff > 0:
        order = sorted(range(len(scaled)), key=lambda i: scaled[i], reverse=True)
        for step in range(diff):
            scaled[order[step % len(order)]] += 1
    elif diff < 0:
        order = sorted(range(len(scaled)), key=lambda i: scaled[i], reverse=True)
        remaining = -diff
        idx_cursor = 0
        guard = 0
        while remaining > 0 and guard < len(scaled) * 20:
            pos = order[idx_cursor % len(order)]
            if scaled[pos] > 50:
                scaled[pos] -= 1
                remaining -= 1
            idx_cursor += 1
            guard += 1

    return scaled


def _format_budget_range(avg_words: int, *, language: str) -> str:
    """Format a realistic per-sub-point word-count budget range (e.g. `350-450 từ`)."""
    low = max(50, int(round(avg_words * 0.90 / 10.0) * 10))
    high = max(low + 20, int(round(avg_words * 1.10 / 10.0) * 10))
    unit = "từ" if language == "vi" else "words"
    return f"{low}-{high} {unit}"


def _ensure_section_sub_points(
    section: OutlineSection,
    *,
    target_words: int,
    language: str,
) -> list[str]:
    """Guarantee 3-4 detailed analytical `sub_points` with explicit word budgets for a section."""
    cleaned = [sp.strip() for sp in (section.sub_points or []) if sp and sp.strip()]
    desired_count = 4 if target_words >= 900 else 3

    if len(cleaned) < 3:
        # Seed from key_arguments before adding analytical dimensions.
        for arg in section.key_arguments or []:
            arg_clean = arg.strip()
            if arg_clean and arg_clean not in cleaned:
                cleaned.append(arg_clean)
            if len(cleaned) >= desired_count:
                break

    if len(cleaned) < desired_count:
        if language == "vi":
            fallback_dims = [
                f"Phân tích cơ chế cốt lõi và khung lý thuyết gắn với {section.title}",
                f"Dẫn chứng số liệu định lượng, nguồn trích dẫn và bối cảnh thực tiễn cho {section.title}",
                f"Phân tích chiều sâu tác động đa chiều và đối chiếu so sánh trong {section.title}",
                f"Phản biện giới hạn, rủi ro đánh đổi và hàm ý quản trị/chính sách của {section.title}",
            ]
        else:
            fallback_dims = [
                f"Analyze the core causal mechanism and theoretical framework for {section.title}",
                f"Substantiate {section.title} with empirical data, verified citations, and concrete examples",
                f"Compare structural channels and sensitivity conditions within {section.title}",
                f"Evaluate counter-arguments, limitations, and strategic or policy implications for {section.title}",
            ]
        for dim in fallback_dims:
            if len(cleaned) >= desired_count:
                break
            if dim not in cleaned:
                cleaned.append(dim)

    per_point_avg = max(60, target_words // max(1, len(cleaned)))
    budget_label = _format_budget_range(per_point_avg, language=language)

    annotated: list[str] = []
    for sp in cleaned:
        if _SUB_POINT_BUDGET_RE.search(sp):
            annotated.append(sp)
        else:
            annotated.append(f"[{budget_label}] {sp}")
    return annotated


def _ensure_outline_rubric_criteria(
    sections: Sequence[OutlineSection],
    profile: ProfessorProfile,
) -> list[list[str]]:
    """Map exact `ProfessorProfile.rubric_criteria` onto every section and guarantee full rubric coverage."""
    canonical = [
        c.criterion.strip() for c in profile.rubric_criteria if c.criterion.strip()
    ]
    canonical_by_lower = {name.lower(): name for name in canonical}

    mapped_per_section: list[list[str]] = []
    for sec in sections:
        raw_items = [
            item.strip()
            for item in (*(sec.rubric_criteria or []), *(sec.rubric_mapping or []))
            if item and item.strip()
        ]
        resolved: list[str] = []
        seen: set[str] = set()
        for item in raw_items:
            matched = canonical_by_lower.get(item.lower())
            if matched is None and canonical:
                # Partial substring match fallback against canonical rubric criterion names
                item_low = item.lower()
                for canon_low, canon_name in canonical_by_lower.items():
                    if item_low in canon_low or canon_low in item_low:
                        matched = canon_name
                        break
            final_name = matched or item
            if final_name not in seen:
                seen.add(final_name)
                resolved.append(final_name)
        mapped_per_section.append(resolved)

    if not canonical or not sections:
        return mapped_per_section

    # Ensure every section maps to at least one canonical criterion.
    for idx, items in enumerate(mapped_per_section):
        if not items:
            items.append(canonical[idx % len(canonical)])

    # Ensure every canonical criterion in the rubric is covered by at least one section.
    covered = {name for items in mapped_per_section for name in items}
    uncovered = [name for name in canonical if name not in covered]
    for offset, crit_name in enumerate(uncovered):
        # Assign to analytical sections with the fewest mapped criteria first.
        target_idx = min(
            range(len(mapped_per_section)),
            key=lambda i: (
                len(mapped_per_section[i]),
                (i + offset) % len(mapped_per_section),
            ),
        )
        if crit_name not in mapped_per_section[target_idx]:
            mapped_per_section[target_idx].append(crit_name)

    return mapped_per_section


def _enforce_outline_word_budget_and_rubric(
    outline: Outline,
    *,
    target_total_words: int,
    profile: ProfessorProfile,
    language: str = "vi",
) -> Outline:
    """Apply deterministic 105% word-budget allocation, 3-4 `sub_points`, and `rubric_criteria` mapping."""
    if not outline.sections:
        return outline

    budgets = allocate_buffered_word_budget(
        outline.sections,
        target_total_words=target_total_words,
        multiplier=OUTLINE_WORD_BUDGET_MULTIPLIER,
    )
    rubric_assignments = _ensure_outline_rubric_criteria(outline.sections, profile)

    updated_sections: list[OutlineSection] = []
    for sec, budget, assigned_rubric in zip(
        outline.sections, budgets, rubric_assignments, strict=True
    ):
        sub_points = _ensure_section_sub_points(
            sec,
            target_words=budget,
            language=language,
        )
        updated_sections.append(
            sec.model_copy(
                update={
                    "target_words": budget,
                    "sub_points": sub_points,
                    "rubric_criteria": assigned_rubric,
                    "rubric_mapping": list(assigned_rubric),
                }
            )
        )

    return outline.model_copy(update={"sections": updated_sections})


def _normalize_outline_structure(
    outline: Outline,
    *,
    enforce_academic_markdown_skill: bool = True,
    domain_mode: str = "economics_business",
) -> Outline:
    """Ensure unique clean section IDs (`sec_01`, `sec_02`, ...), sanitized titles, normalized figure paths & tables."""
    seen_ids: set[str] = set()
    normalized_sections: list[OutlineSection] = []

    for idx, section in enumerate(outline.sections, start=1):
        sec_id = section.id.strip()
        if not sec_id or sec_id in seen_ids or not _SECTION_ID_RE.match(sec_id):
            sec_id = f"sec_{idx:02d}"
            while sec_id in seen_ids:
                idx += 1
                sec_id = f"sec_{idx:02d}"
        seen_ids.add(sec_id)

        clean_cites: list[str] = []
        seen_cites: set[str] = set()
        for raw_key in section.assigned_cite_keys:
            key = raw_key.strip().lstrip("@")
            if key and key not in seen_cites:
                seen_cites.add(key)
                clean_cites.append(key)

        clean_figs: list[str] = []
        seen_figs: set[str] = set()
        for raw_fig in section.assigned_figures:
            fig = raw_fig.strip()
            if fig.startswith("../assets/"):
                fig = fig[len("../") :]
            elif fig.startswith("./assets/"):
                fig = fig[len("./") :]
            if fig and fig not in seen_figs:
                seen_figs.add(fig)
                clean_figs.append(fig)

        clean_tables: list[AssignedTable] = []
        for tbl in section.assigned_tables or []:
            item = (
                tbl
                if isinstance(tbl, AssignedTable)
                else AssignedTable.model_validate(tbl)
            )
            clean_tables.append(
                item.model_copy(
                    update={
                        "title": item.title.strip(),
                        "source_file": item.source_file.strip(),
                        "sheet_name": item.sheet_name.strip(),
                        "columns": [
                            str(col).strip() for col in item.columns if str(col).strip()
                        ],
                        "purpose": item.purpose.strip(),
                    }
                )
            )

        clean_title = normalize_vietnamese_heading_case(section.title.strip())
        clean_args = [arg.strip() for arg in section.key_arguments if arg.strip()]
        clean_sub_points = [
            sp.strip() for sp in (section.sub_points or []) if sp.strip()
        ]
        clean_rubric = [
            item.strip()
            for item in dict.fromkeys(
                [*(section.rubric_criteria or []), *(section.rubric_mapping or [])]
            )
            if item and item.strip()
        ]
        if enforce_academic_markdown_skill:
            clean_title = sanitize_academic_markdown(
                clean_title, treat_as_title=True, domain_mode=domain_mode
            )
            clean_args = [
                sanitize_academic_markdown(arg, domain_mode=domain_mode)
                for arg in clean_args
            ]
            clean_sub_points = [
                sanitize_academic_markdown(sp, domain_mode=domain_mode)
                for sp in clean_sub_points
            ]

        normalized_sections.append(
            section.model_copy(
                update={
                    "id": sec_id,
                    "title": clean_title,
                    "key_arguments": clean_args,
                    "sub_points": clean_sub_points,
                    "assigned_cite_keys": clean_cites,
                    "assigned_figures": clean_figs,
                    "assigned_tables": clean_tables,
                    "rubric_criteria": clean_rubric,
                    "rubric_mapping": list(clean_rubric),
                }
            )
        )

    clean_outline_title = normalize_vietnamese_heading_case(
        outline.title.strip() or "Academic Essay"
    )
    if enforce_academic_markdown_skill:
        clean_outline_title = sanitize_academic_markdown(
            clean_outline_title, treat_as_title=True, domain_mode=domain_mode
        )

    return outline.model_copy(
        update={
            "title": clean_outline_title,
            "sections": normalized_sections,
        }
    )


def _prune_invalid_references(
    outline: Outline,
    workspace: WorkspacePaths,
    valid_bib_keys: set[str],
    valid_local_refs: set[str],
) -> tuple[Outline, list[str]]:
    """Deterministically remove any remaining unverified cite keys or missing figures before HITL pause."""
    warnings: list[str] = []
    normalized_local = {" ".join(r.strip().split()).lower() for r in valid_local_refs}
    cleaned_sections: list[OutlineSection] = []

    for section in outline.sections:
        valid_cites: list[str] = []
        for key in section.assigned_cite_keys:
            cleaned_key = key.strip().lstrip("@")
            norm_local = " ".join(cleaned_key.split()).lower()
            loc_only = norm_local.split(",", 1)[-1].strip()
            if (
                cleaned_key in valid_bib_keys
                or norm_local in normalized_local
                or loc_only in normalized_local
            ):
                valid_cites.append(cleaned_key)
            else:
                warnings.append(
                    f"Pruned unverified citation key '{key}' from section '{section.id}'."
                )

        valid_figs: list[str] = []
        for fig in section.assigned_figures:
            resolved, err = resolve_workspace_asset_path(
                fig, workspace=workspace, base_dir=workspace.root
            )
            if resolved is not None and err is None:
                valid_figs.append(fig)
            else:
                warnings.append(
                    f"Pruned invalid figure path '{fig}' from section '{section.id}': {err}"
                )

        cleaned_sections.append(
            section.model_copy(
                update={
                    "assigned_cite_keys": valid_cites,
                    "assigned_figures": valid_figs,
                }
            )
        )

    return outline.model_copy(update={"sections": cleaned_sections}), warnings


class OutlinerAgent:
    """Stage 4 Outline Generator Agent using `MODEL_SMART` and deterministic validation."""

    def __init__(
        self,
        llm: LLMClientProtocol,
        temperature: float = 0.2,
        max_repair_attempts: int = 1,
        settings: Settings | None = None,
    ) -> None:
        self.llm = llm
        self.temperature = temperature
        self.max_repair_attempts = max(0, max_repair_attempts)
        self.settings = settings

    def build_prompt(
        self,
        *,
        project: Project,
        profile: ProfessorProfile,
        execution_plan: ExecutionPlan,
        research_notes: Sequence[ResearchNote],
        asset_catalog: AssetCatalog,
        valid_bib_keys: set[str],
        valid_local_refs: set[str],
        tabular_summaries: Sequence[dict[str, Any]] | None = None,
        quant_results: Any | None = None,
        extracted_tables: Sequence[dict[str, Any]] | None = None,
        repair_errors: Sequence[str] | None = None,
    ) -> str:
        """Assemble the Stage 4 Outlining prompt listing all verified citations, visual assets, and Excel/CSV tables."""
        language_label = (
            "Vietnamese (vi)" if project.language == "vi" else "English (en)"
        )
        buffered_word_budget = int(
            round(project.target_word_count * OUTLINE_WORD_BUDGET_MULTIPLIER)
        )

        notes_by_key = {n.cite_key: n for n in research_notes}
        bib_lines: list[str] = []
        for key in sorted(valid_bib_keys):
            note = notes_by_key.get(key)
            if note is not None:
                year_str = str(note.year) if note.year else "n.d."
                takeaway = note.key_takeaways[0] if note.key_takeaways else note.title
                bib_lines.append(
                    f"- {key} ({year_str}): {note.title} — Key point: {takeaway[:180]}"
                )
            else:
                bib_lines.append(f"- {key}")
        bib_block = "\n".join(bib_lines) if bib_lines else "(None)"

        local_lines = [f"- {ref}" for ref in sorted(valid_local_refs)]
        local_block = "\n".join(local_lines[:60]) if local_lines else "(None)"

        fig_lines: list[str] = []
        for asset in asset_catalog.assets:
            if not asset.relative_path:
                continue
            ctx_snippet = (
                f" | Page context: {' '.join(asset.page_context.split())[:200]}"
                if asset.page_context
                else ""
            )
            fig_lines.append(
                f"- {asset.relative_path} [{asset.category}]: {asset.description}{ctx_snippet}"
            )
        fig_block = "\n".join(fig_lines) if fig_lines else "(None)"

        table_lines: list[str] = []
        for tbl in tabular_summaries or []:
            src = tbl.get("source_file", "")
            sheet = tbl.get("sheet_name", "Sheet1")
            rows = tbl.get("row_count", 0)
            cols = tbl.get("columns") or []
            time_col = tbl.get("time_column") or ""
            stats_brief = []
            for col_name, st in list((tbl.get("numeric_stats") or {}).items())[:5]:
                if isinstance(st, dict):
                    g = st.get("growth_rate_pct")
                    g_txt = f", growth={g:+.1f}%" if isinstance(g, (int, float)) else ""
                    stats_brief.append(
                        f"{col_name}(sum={st.get('sum')}, mean={st.get('mean')}{g_txt})"
                    )
            table_lines.append(
                f"- File `{src}` | Sheet `{sheet}` ({rows} rows, columns={cols}"
                + (f", time_col=`{time_col}`" if time_col else "")
                + "): "
                + (
                    "; ".join(stats_brief)
                    if stats_brief
                    else "categorical/tabular dataset"
                )
            )
        tables_block = "\n".join(table_lines) if table_lines else "(None)"

        rubric_json = json.dumps(
            [c.model_dump(mode="json") for c in profile.rubric_criteria],
            indent=2,
            ensure_ascii=False,
        )
        plan_json = execution_plan.model_dump_json(indent=2)

        initial_prompt = (project.initial_prompt or project.topic).strip()
        parts: list[str] = [
            "# Essay Assignment",
            f"- Project Title: {project.title}",
            f"- Initial Prompt / Research Requirements (do NOT reuse verbatim as a subtitle): {initial_prompt}",
            f"- Language: {language_label}",
            f"- Requested Total Target Word Count: {project.target_word_count}",
            f"- MANDATORY Allocated Outline Word Budget (105% buffer for humanization): {buffered_word_budget} words",
            f"- Custom Instructions: {project.custom_instructions or '(none)'}",
            "",
            "# Professor Profile",
            f"- Profile: {profile.profile_name}",
            f"- Domain Mode: {profile.domain_mode}",
            f"- Citation Style: {profile.citation_style}",
            f"- Tone: {profile.tone}",
            f"- Enforce Domain Authoring Skill: {profile.enforce_academic_markdown_skill}",
            f"- Structural Preferences: {json.dumps(profile.structural_preferences.model_dump(mode='json'), ensure_ascii=False)}",
            f"- Rubric Criteria:\n{rubric_json}",
            "",
            "# Stage 2 Execution Plan",
            plan_json,
            "",
            "# Verified External BibTeX Keys (ONLY cite keys from this list)",
            bib_block,
            "",
            "# Verified Local Course References (ONLY local refs from this list)",
            local_block,
            "",
            "# Verified Pre-rendered Figures on Disk (ONLY paths from this list)",
            fig_block,
            "",
            "# Uploaded Excel/CSV Tabular Datasets (Assign via `assigned_tables`)",
            tables_block,
            *(
                [
                    "",
                    "# Stage 2 Quantitative & Econometric Analysis Outputs (`state/quant_results.json`)",
                    format_quant_results_for_prompt(quant_results, max_chars=2500),
                ]
                if quant_results
                else []
            ),
            *(
                [
                    "",
                    "# Extracted Financial/Macro PDF Tables (`state/extracted_tables.json`)",
                    "\n".join(
                        f"- {t.get('source_label', '[Bảng]')}: `{t.get('source_file', '')}` (p.{t.get('page_number', '?')}, {t.get('row_count', 0)}x{t.get('col_count', 0)})"
                        for t in list(extracted_tables)[:15]
                    ),
                ]
                if extracted_tables
                else []
            ),
            "",
            "# Outline Requirements",
            f"1. WORD BUDGET LOCK (105%): Create a coherent sequence of academic sections with IDs `sec_01`, `sec_02`, ..., whose `target_words` SUM TO EXACTLY `{buffered_word_budget}` words (105% of the requested {project.target_word_count} words) to prevent post-humanization word shrinkage.",
            "2. MANDATORY SUB-POINT DECOMPOSITION (`sub_points`): Every section MUST populate `sub_points` with 3-4 detailed analytical sub-points, each annotated with a concrete word budget (e.g., `[350-450 từ] Phân tích cơ chế truyền dẫn...` or `[350-450 words] ...`) summing to `section.target_words`.",
            "3. Write section titles, `key_arguments`, and `sub_points` in the essay's target language.",
            "4. Every entry in `assigned_cite_keys` MUST exactly match one of the verified BibTeX keys or local course references listed above.",
            "5. Every entry in `assigned_figures` MUST exactly match one of the verified pre-rendered figure paths (`assets/...`) listed above. When multiple relevant figures/charts are available, assign 1-3 distinct relevant figures per analytical section without duplicating a figure across multiple sections.",
            "6. MANDATORY RUBRIC MAPPING (`rubric_criteria` & `rubric_mapping`): Populate BOTH `rubric_criteria` and `rubric_mapping` on EVERY section with exact criterion names from the Professor Profile rubric above, ensuring 100% of rubric criteria are explicitly assigned across the outline.",
        ]
        if tabular_summaries:
            parts.append(
                "7. TABULAR DATA ASSIGNMENT: Because Excel/CSV datasets are available, populate `assigned_tables` on the relevant analytical sections with structured objects: "
                '`{"title": "Table 1: ...", "source_file": "<filename>", "sheet_name": "<sheet>", "columns": [...], "purpose": "..."}` so the Writer renders exact summary Markdown tables.'
            )
        if profile.enforce_academic_markdown_skill:
            if profile.domain_mode == "stem_math":
                parts.append(
                    "8. For Vietnamese titles, strictly use sentence case (never English-style Title Case or ALL CAPS) and use LaTeX `$ ... $` instead of raw Unicode math symbols."
                )
            else:
                parts.append(
                    "8. For Vietnamese titles, strictly use sentence case (never English-style Title Case or ALL CAPS), and do NOT impose mathematical theorem/proof section templates."
                )

        if repair_errors:
            parts.extend(
                [
                    "",
                    "# PREVIOUS VALIDATION ERRORS (FIX ALL OF THESE)",
                    *[f"- {err}" for err in repair_errors],
                ]
            )

        return "\n".join(parts)

    async def generate_outline(
        self,
        *,
        project: Project,
        profile: ProfessorProfile,
        execution_plan: ExecutionPlan,
        workspace: WorkspacePaths,
        db: Database,
    ) -> tuple[Outline, ValidationResult, list[str]]:
        """Generate, sanitize, validate, repair if needed, and persist `state/outline.json`."""
        valid_bib_keys = load_valid_bibtex_keys(workspace.references_bib)
        valid_local_refs = load_valid_local_citations(db, project.id)
        research_notes = load_research_notes(workspace.research_notes_json)
        asset_catalog = load_asset_catalog(workspace, project_id=project.id)
        tabular_summaries = _load_tabular_summaries_safe(workspace)
        quant_results = load_quant_results(workspace)
        extracted_tables = load_extracted_tables(workspace)
        system_instruction = build_outliner_system_instruction(
            profile, settings=self.settings
        )

        repair_errors: list[str] | None = None
        outline: Outline | None = None
        validation: ValidationResult | None = None

        for attempt in range(self.max_repair_attempts + 1):
            prompt = self.build_prompt(
                project=project,
                profile=profile,
                execution_plan=execution_plan,
                research_notes=research_notes,
                asset_catalog=asset_catalog,
                valid_bib_keys=valid_bib_keys,
                valid_local_refs=valid_local_refs,
                tabular_summaries=tabular_summaries,
                quant_results=quant_results,
                extracted_tables=extracted_tables,
                repair_errors=repair_errors,
            )
            raw_outline = await call_llm_structured(
                self.llm,
                contents=prompt,
                response_schema=Outline,
                tier="smart",
                task_role="data_code",
                system_instruction=system_instruction,
                temperature=self.temperature,
            )
            outline = _normalize_outline_structure(
                raw_outline,
                enforce_academic_markdown_skill=profile.enforce_academic_markdown_skill,
                domain_mode=profile.domain_mode,
            )
            outline = _enforce_outline_word_budget_and_rubric(
                outline,
                target_total_words=project.target_word_count,
                profile=profile,
                language=project.language,
            )
            validation = validate_outline(
                outline,
                workspace=workspace,
                valid_bib_keys=valid_bib_keys,
                valid_local_refs=valid_local_refs,
            )
            if validation.passed:
                break
            repair_errors = validation.errors
            logger.warning(
                "Outline validation failed on attempt %d: %s",
                attempt + 1,
                "; ".join(validation.errors[:3]),
            )

        assert outline is not None and validation is not None
        warnings: list[str] = []
        if not validation.passed:
            outline, warnings = _prune_invalid_references(
                outline,
                workspace=workspace,
                valid_bib_keys=valid_bib_keys,
                valid_local_refs=valid_local_refs,
            )
            validation = validate_outline(
                outline,
                workspace=workspace,
                valid_bib_keys=valid_bib_keys,
                valid_local_refs=valid_local_refs,
            )

        save_outline(workspace, outline)
        return outline, validation, warnings
