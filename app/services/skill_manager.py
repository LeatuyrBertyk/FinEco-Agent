"""3-Tier Progressive Disclosure Skill Manager & Auto-Skill Extractor (`skills/`).

Organizes domain knowledge in 3 progressive disclosure tiers:
- Tier 1 (Metadata Index): YAML frontmatter (`name`, `description`, `status`) kept lightweight in prompt.
- Tier 2 (`SKILL.md` < 150 lines): Workflow instructions loaded on demand via `load_skill`.
- Tier 3 (`references/` & `scripts/`): Detailed rulebooks and deterministic Python verification scripts
  loaded/executed only when needed.

Also provides `AutoSkillExtractor`, which runs asynchronously when a user edits text via `Edit Text`
(`PUT /api/projects/{id}/drafts/{section_id}`), diffing original vs edited prose to extract a new
reusable convention into `skills/learned/<slug>/SKILL.md` with `status: draft` pending user approval.
"""

from __future__ import annotations

import difflib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from app.config import PROJECT_ROOT, slugify

_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n?", flags=re.DOTALL)
_MAX_SKILL_LINES = 150


class SkillMetadata(BaseModel):
    """Tier-1 Progressive Disclosure metadata summary (always lightweight)."""

    name: str
    description: str
    status: Literal["active", "draft"] = "active"
    is_learned: bool = False
    path: str
    references: list[str] = Field(default_factory=list)
    scripts: list[str] = Field(default_factory=list)
    line_count: int = 0


class SkillDocument(SkillMetadata):
    """Tier-2 full `SKILL.md` body loaded on demand."""

    body: str


def _parse_skill_file(skill_md: Path, *, is_learned: bool = False) -> SkillDocument:
    raw = skill_md.read_text(encoding="utf-8")
    lines = raw.splitlines()
    frontmatter: dict[str, Any] = {}
    body = raw

    match = _FRONTMATTER_RE.match(raw)
    if match:
        try:
            loaded = yaml.safe_load(match.group(1)) or {}
            if isinstance(loaded, dict):
                frontmatter = loaded
        except Exception:
            frontmatter = {}
        body = raw[match.end() :].strip()

    skill_dir = skill_md.parent
    refs_dir = skill_dir / "references"
    scripts_dir = skill_dir / "scripts"
    refs = sorted(p.name for p in refs_dir.iterdir() if p.is_file()) if refs_dir.is_dir() else []
    scripts = (
        sorted(p.name for p in scripts_dir.iterdir() if p.is_file() and p.suffix == ".py")
        if scripts_dir.is_dir()
        else []
    )
    raw_status = str(frontmatter.get("status", "draft" if is_learned else "active")).strip().lower()
    status_val: Literal["active", "draft"] = "draft" if raw_status == "draft" else "active"

    return SkillDocument(
        name=str(frontmatter.get("name") or skill_dir.name).strip(),
        description=str(frontmatter.get("description") or "").strip(),
        status=status_val,
        is_learned=is_learned,
        path=str(skill_md),
        references=refs,
        scripts=scripts,
        line_count=len(lines),
        body=body,
    )


class SkillManager:
    """Discovers and progressively discloses 3-tier skills under `skills/` and `skills/learned/`."""

    def __init__(self, skills_dir: Path | None = None, agents_md_path: Path | None = None) -> None:
        self.skills_dir = Path(skills_dir) if skills_dir is not None else (PROJECT_ROOT / "skills")
        self.learned_dir = self.skills_dir / "learned"
        self.agents_md_path = (
            Path(agents_md_path) if agents_md_path is not None else (PROJECT_ROOT / "AGENTS.md")
        )

    def load_agents_md(self) -> str:
        """Load root `AGENTS.md` invariant conventions for the Static Prefix."""
        if not self.agents_md_path.is_file():
            return ""
        return self.agents_md_path.read_text(encoding="utf-8").strip()

    def _iter_skill_files(self, *, include_drafts: bool = False) -> list[tuple[Path, bool]]:
        found: list[tuple[Path, bool]] = []
        if not self.skills_dir.is_dir():
            return found

        for child in sorted(self.skills_dir.iterdir()):
            if not child.is_dir() or child.name in {"learned", "system", "core"}:
                continue
            skill_md = child / "SKILL.md"
            if skill_md.is_file():
                found.append((skill_md, False))

        core_dir = self.skills_dir / "core"
        if core_dir.is_dir():
            for child in sorted(core_dir.iterdir()):
                if not child.is_dir():
                    continue
                skill_md = child / "SKILL.md"
                if skill_md.is_file():
                    found.append((skill_md, False))

        if self.learned_dir.is_dir():
            for child in sorted(self.learned_dir.iterdir()):
                if not child.is_dir():
                    continue
                skill_md = child / "SKILL.md"
                if skill_md.is_file():
                    doc = _parse_skill_file(skill_md, is_learned=True)
                    if include_drafts or doc.status == "active":
                        found.append((skill_md, True))
        return found

    def list_skills_metadata(self, *, include_drafts: bool = False) -> list[SkillMetadata]:
        """Tier-1: Return lightweight metadata catalog for all skills."""
        items: list[SkillMetadata] = []
        for skill_md, is_learned in self._iter_skill_files(include_drafts=include_drafts):
            doc = _parse_skill_file(skill_md, is_learned=is_learned)
            items.append(SkillMetadata(**doc.model_dump(exclude={"body"})))
        return items

    def load_skill(self, skill_name: str, *, include_drafts: bool = False) -> SkillDocument:
        """Tier-2: Load full `SKILL.md` workflow on demand."""
        target = skill_name.strip().lower()
        for skill_md, is_learned in self._iter_skill_files(include_drafts=include_drafts):
            doc = _parse_skill_file(skill_md, is_learned=is_learned)
            if doc.name.lower() == target or skill_md.parent.name.lower() == target:
                return doc
        raise ValueError(f"Skill '{skill_name}' not found (or still in draft status).")

    def load_reference(self, skill_name: str, reference_file: str) -> str:
        """Tier-3: Load a detailed reference document from `skills/<skill>/references/`."""
        clean_ref = Path(reference_file).name
        if not clean_ref or clean_ref in {".", ".."}:
            raise ValueError(f"Invalid reference filename: '{reference_file}'.")
        doc = self.load_skill(skill_name, include_drafts=True)
        skill_dir = Path(doc.path).parent
        ref_path = (skill_dir / "references" / clean_ref).resolve()
        refs_root = (skill_dir / "references").resolve()
        try:
            ref_path.relative_to(refs_root)
        except ValueError as exc:
            raise ValueError("Reference path escapes skill references directory.") from exc
        if not ref_path.is_file():
            raise ValueError(
                f"Reference '{clean_ref}' not found in skill '{skill_name}'. Available: {doc.references}"
            )
        return ref_path.read_text(encoding="utf-8").strip()

    def approve_learned_skill(self, slug: str) -> SkillDocument:
        """Promote a draft learned skill under `skills/learned/<slug>/SKILL.md` to `status: active`."""
        clean_slug = slugify(slug, max_length=60)
        skill_md = self.learned_dir / clean_slug / "SKILL.md"
        if not skill_md.is_file():
            raise FileNotFoundError(f"Learned skill '{clean_slug}' not found.")
        raw = skill_md.read_text(encoding="utf-8")
        if re.search(r"^status:\s*draft\b", raw, flags=re.MULTILINE):
            updated = re.sub(
                r"^status:\s*draft\b",
                "status: active",
                raw,
                count=1,
                flags=re.MULTILINE,
            )
        else:
            updated = raw
        skill_md.write_text(updated, encoding="utf-8")
        return _parse_skill_file(skill_md, is_learned=True)

    def render_tier1_index_prompt(self) -> str:
        """Render concise Tier-1 skill catalog suitable for the Static Prefix."""
        skills = self.list_skills_metadata(include_drafts=False)
        if not skills:
            return ""
        lines = ["# AVAILABLE SKILLS (PROGRESSIVE DISCLOSURE - CALL `load_skill` ON DEMAND)"]
        for sk in skills:
            refs_txt = f" | refs: {', '.join(sk.references)}" if sk.references else ""
            lines.append(f"- `{sk.name}`: {sk.description}{refs_txt}")
        return "\n".join(lines)


class AutoSkillExtractor:
    """Extracts reusable style/domain conventions from user `Edit Text` diffs into `skills/learned/<slug>/SKILL.md` (draft)."""

    def __init__(self, skills_dir: Path | None = None) -> None:
        self.skills_dir = Path(skills_dir) if skills_dir is not None else (PROJECT_ROOT / "skills")
        self.learned_dir = self.skills_dir / "learned"

    def extract_from_edit(
        self,
        *,
        section_id: str,
        original_md: str,
        edited_md: str,
        project_title: str = "",
    ) -> SkillDocument | None:
        """Analyze a user edit diff and emit a `status: draft` learned skill if meaningful patterns changed."""
        orig = (original_md or "").strip()
        edited = (edited_md or "").strip()
        if not orig or not edited or orig == edited:
            return None

        ratio = difflib.SequenceMatcher(None, orig, edited).ratio()
        if ratio > 0.995:
            return None

        detected_rules: list[str] = []
        rule_topic = "custom-edit-preference"

        # Pattern 1: User removed long dashes
        if re.search(r"[—–]", orig) and not re.search(r"[—–]", edited):
            detected_rules.append(
                "Remove em-dashes (`—`) and en-dashes (`–`) from prose; replace with commas or short hyphens (` - `)."
            )
            rule_topic = "no-long-dashes-preference"

        # Pattern 2: User converted bold lead-in bullets to prose
        if re.search(r"^\s*[-*]\s+\*\*[^*]+:\*\*", orig, flags=re.MULTILINE) and not re.search(
            r"^\s*[-*]\s+\*\*[^*]+:\*\*", edited, flags=re.MULTILINE
        ):
            detected_rules.append(
                "Convert bold lead-in bullet points (`- **Label:** ...`) into cohesive analytical prose paragraphs."
            )
            rule_topic = "cohesive-prose-over-bullets"

        # Pattern 3: Terminology substitution diff
        orig_lines = [ln.strip() for ln in orig.splitlines() if ln.strip()]
        edit_lines = [ln.strip() for ln in edited.splitlines() if ln.strip()]
        diff_snippets: list[str] = []
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, orig_lines, edit_lines).get_opcodes():
            if tag == "replace":
                before = " ".join(orig_lines[i1:i2])[:140]
                after = " ".join(edit_lines[j1:j2])[:140]
                if before != after:
                    diff_snippets.append(f"Prefer `{after}` instead of `{before}`.")
        if diff_snippets:
            detected_rules.extend(diff_snippets[:3])
            if rule_topic == "custom-edit-preference":
                rule_topic = f"user-style-{slugify(section_id, max_length=24)}"

        if not detected_rules:
            return None

        slug = slugify(f"learned-{rule_topic}", max_length=56)
        target_dir = self.learned_dir / slug
        target_dir.mkdir(parents=True, exist_ok=True)
        skill_md = target_dir / "SKILL.md"
        created_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        rules_md = "\n".join(f"{idx}. {rule}" for idx, rule in enumerate(detected_rules, start=1))
        content = (
            "---\n"
            f"name: {slug}\n"
            f"description: Use when drafting sections matching user editing preferences extracted from {section_id}. "
            "Do NOT use when conflicting with explicit Professor Profile rubric constraints.\n"
            "status: draft\n"
            f"extracted_on: \"{created_ts}\"\n"
            f"source_project: \"{project_title[:80]}\"\n"
            "---\n\n"
            f"# Learned Authoring Preference: {slug}\n\n"
            "## Workflow\n"
            f"{rules_md}\n"
            f"{len(detected_rules) + 1}. Verify compliance via the deterministic Verifier before approving the section.\n"
        )
        skill_md.write_text(content, encoding="utf-8")
        return _parse_skill_file(skill_md, is_learned=True)


def extract_skill_from_edit(
    before_text: str,
    after_text: str,
    context: dict[str, Any] | None = None,
) -> SkillDocument | None:
    """Extract a reusable learned style skill (`status: draft`) from a manual editor diff.

    Intended for background execution after `POST /api/projects/{id}/editor/save-section`.
    """
    ctx = context or {}
    skills_dir_raw = ctx.get("skills_dir")
    skills_dir = Path(skills_dir_raw) if skills_dir_raw is not None else None
    section_id = str(ctx.get("section_id") or "section").strip() or "section"
    project_title = str(ctx.get("project_title") or "").strip()

    extractor = AutoSkillExtractor(skills_dir=skills_dir)
    return extractor.extract_from_edit(
        section_id=section_id,
        original_md=before_text,
        edited_md=after_text,
        project_title=project_title,
    )
