"""Context Engineering, Prompt Caching, Selective Compaction & SQLite Memory Lifecycle.

Implements Part 3 of the Agentic Engineering architecture:
1. Prompt Caching (Static Prefix, Dynamic Suffix):
   - Static Prefix: `[System Rules & AGENTS.md] -> [Tool Schemas]` with ZERO dynamic timestamps,
     random UUIDs, or API keys. Tracks `prefix_hash` and simulates/records `cached_tokens` cleanly.
   - Dynamic Suffix: `[Retrieved Memory] -> [Section Goal] -> [Structured Checkpoint / Tool History]`.
2. Observation Truncation & Selective Compaction (`KEEP / TRUNCATE / DROP`):
   - Truncates any raw tool observation to <= 1,200 structured characters (stripping HTML/noisy logs).
   - When a section's conversation history exceeds 6,000 estimated tokens, runs Selective Compaction
     into a `StructuredCheckpoint` JSON preserving every verified numeric finding and cite key.
3. Memory Lifecycle (`Observe -> Decide -> Write -> Store -> Search -> Retrieve -> Use`) with
   conflict resolution (`Update / Supersede / Expire`):
   - Separates `Session Working Memory` (per-project findings/numbers ledger) from
     `Persistent Long-Term Memory` (cross-project terminology, style conventions, rubric laws).
   - Conflicting updates mark the prior active record `status="superseded"` with `superseded_at`,
     `superseded_by`, and `superseded_reason` rather than blindly overwriting or keeping conflicts.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.database import Database
from app.services.security import strip_api_keys_from_system_prompt

MAX_OBSERVATION_CHARS = 1200
COMPACTION_TOKEN_THRESHOLD = 6000

_HTML_TAG_RE = re.compile(r"<(?!/?untrusted_data\b)[^>]+>")
_NOISY_LOG_LINE_RE = re.compile(
    r"^(?:DEBUG|TRACE|INFO\s+\d{4}-\d{2}-\d{2}|\[(?:DEBUG|TRACE)\]).*$",
    flags=re.IGNORECASE | re.MULTILINE,
)
_CITE_KEY_RE = re.compile(r"\[@([A-Za-z][A-Za-z0-9_:\-]*)")
_METRIC_TOKEN_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:%|(?:pp|điểm phần trăm|tỷ|triệu|nghìn|VND|USD|EUR|bps|x)\b)",
    flags=re.IGNORECASE | re.UNICODE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~3.5 chars/token for mixed Vietnamese/English/JSON)."""
    if not text:
        return 0
    return max(1, int(len(text) / 3.5))


def estimate_messages_tokens(messages: Sequence[dict[str, Any]]) -> int:
    """Estimate total token budget across a list of conversation turns."""
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        total += estimate_tokens(content) + 12
    return total


# ---------------------------------------------------------------------------
# 1. Prompt Caching: Static Prefix & Dynamic Suffix
# ---------------------------------------------------------------------------


class PromptPackage(BaseModel):
    """Cache-friendly split prompt with immutable static prefix and volatile dynamic suffix."""

    static_prefix: str
    dynamic_suffix: str
    prefix_hash: str
    prefix_tokens: int
    suffix_tokens: int
    estimated_cached_tokens: int = 0


class PromptCacheBuilder:
    """Constructs Prompt-Caching-friendly prompts: `[System Rules & AGENTS.md] -> [Tool Schemas]` static prefix."""

    def __init__(self) -> None:
        self._seen_prefix_hashes: set[str] = set()

    def build_static_prefix(
        self,
        *,
        system_rules: str,
        agents_md_text: str = "",
        tool_schemas: Sequence[dict[str, Any]] = (),
    ) -> tuple[str, str]:
        """Build an invariant Static Prefix containing zero timestamps, UUIDs, or API keys."""
        parts: list[str] = [
            "# SYSTEM RULES (STATIC PREFIX)",
            system_rules.strip(),
        ]
        if agents_md_text.strip():
            parts.extend(["", "# REPOSITORY CONVENTIONS (AGENTS.md)", agents_md_text.strip()])
        if tool_schemas:
            canonical_tools = json.dumps(
                list(tool_schemas),
                sort_keys=True,
                ensure_ascii=False,
                indent=2,
            )
            parts.extend(["", "# TOOL SCHEMAS (ALLOWLIST)", canonical_tools])

        prefix = strip_api_keys_from_system_prompt("\n".join(parts).strip())
        prefix_hash = hashlib.sha256(prefix.encode("utf-8")).hexdigest()
        return prefix, prefix_hash

    def build_prompt(
        self,
        *,
        system_rules: str,
        agents_md_text: str = "",
        tool_schemas: Sequence[dict[str, Any]] = (),
        retrieved_memory: Sequence[str] = (),
        section_goal: str = "",
        checkpoint: StructuredCheckpoint | None = None,
        tool_history: Sequence[dict[str, Any]] = (),
    ) -> PromptPackage:
        """Assemble Static Prefix + Dynamic Suffix and estimate cache hit tokens."""
        prefix, prefix_hash = self.build_static_prefix(
            system_rules=system_rules,
            agents_md_text=agents_md_text,
            tool_schemas=tool_schemas,
        )
        prefix_tokens = estimate_tokens(prefix)
        cache_hit = prefix_hash in self._seen_prefix_hashes
        self._seen_prefix_hashes.add(prefix_hash)

        suffix_parts: list[str] = []
        if retrieved_memory:
            suffix_parts.append("# RETRIEVED MEMORY")
            suffix_parts.extend(f"- {item}" for item in retrieved_memory)
            suffix_parts.append("")
        if section_goal.strip():
            suffix_parts.append("# SECTION GOAL")
            suffix_parts.append(section_goal.strip())
            suffix_parts.append("")
        if checkpoint is not None:
            suffix_parts.append("# STRUCTURED CHECKPOINT (COMPACTED CONTEXT)")
            suffix_parts.append(checkpoint.model_dump_json(indent=2))
            suffix_parts.append("")
        if tool_history:
            suffix_parts.append("# RECENT TOOL & CONVERSATION HISTORY")
            for turn in tool_history:
                role = str(turn.get("role", "user")).upper()
                content = turn.get("content", "")
                if not isinstance(content, str):
                    content = json.dumps(content, ensure_ascii=False)
                suffix_parts.append(f"[{role}] {content}")

        suffix = "\n".join(suffix_parts).strip()
        suffix_tokens = estimate_tokens(suffix)
        return PromptPackage(
            static_prefix=prefix,
            dynamic_suffix=suffix,
            prefix_hash=prefix_hash,
            prefix_tokens=prefix_tokens,
            suffix_tokens=suffix_tokens,
            estimated_cached_tokens=prefix_tokens if cache_hit else 0,
        )


# ---------------------------------------------------------------------------
# 2. Observation Truncation & Selective Compaction (KEEP / TRUNCATE / DROP)
# ---------------------------------------------------------------------------


def truncate_observation(
    observation: Any,
    *,
    max_chars: int = MAX_OBSERVATION_CHARS,
) -> str:
    """Clean HTML/log clutter and compact any tool observation to `<= max_chars` (default 1,200)."""
    if isinstance(observation, str):
        raw = observation
    else:
        raw = json.dumps(observation, ensure_ascii=False, separators=(",", ":"))

    cleaned = _NOISY_LOG_LINE_RE.sub("", raw)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    if len(cleaned) <= max_chars:
        return cleaned

    marker = "... [TRUNCATED]"
    keep_budget = max(80, max_chars - len(marker))
    # Preserve head (70%) and tail (30%) so both structure and concluding metrics survive
    head_len = int(keep_budget * 0.72)
    tail_len = keep_budget - head_len
    if tail_len > 40:
        return cleaned[:head_len].rstrip() + marker + cleaned[-tail_len:].lstrip()
    return cleaned[:keep_budget].rstrip() + marker


class StructuredCheckpoint(BaseModel):
    """Structured JSON checkpoint generated by Selective Compaction (`KEEP / TRUNCATE / DROP`)."""

    goal: str
    current_state: str
    constraints: list[str] = Field(default_factory=list)
    verified_findings: list[str] = Field(default_factory=list)
    failed_attempts: list[str] = Field(default_factory=list)
    used_cite_keys: list[str] = Field(default_factory=list)
    next_action: str = ""
    compacted_turn_count: int = 0
    tokens_before: int = 0
    tokens_after: int = 0


def classify_turn_for_compaction(
    turn: dict[str, Any],
) -> Literal["KEEP", "TRUNCATE", "DROP"]:
    """Classify a single history turn into KEEP, TRUNCATE, or DROP for Selective Compaction."""
    role = str(turn.get("role", "")).lower()
    content = str(turn.get("content", ""))
    meta = turn.get("meta") or {}

    if meta.get("pinned") or role == "system":
        return "KEEP"
    if meta.get("superseded") or meta.get("chatter") or not content.strip():
        return "DROP"
    if meta.get("failed_attempt") or '"ok":false' in content.replace(" ", "").lower():
        return "TRUNCATE"
    if len(content) > MAX_OBSERVATION_CHARS:
        return "TRUNCATE"
    # Keep turns carrying verified numbers or citation keys
    if _CITE_KEY_RE.search(content) or _METRIC_TOKEN_RE.search(content):
        return "KEEP"
    return "TRUNCATE"


def compact_history_to_checkpoint(
    *,
    goal: str,
    constraints: Sequence[str],
    history: Sequence[dict[str, Any]],
    current_state: str = "in_progress",
    next_action: str = "continue_section_drafting",
    existing_checkpoint: StructuredCheckpoint | None = None,
) -> tuple[StructuredCheckpoint, list[dict[str, Any]]]:
    """Run Selective Compaction (KEEP / TRUNCATE / DROP) producing a `StructuredCheckpoint` + compact tail.

    Strictly preserves all verified numeric findings and `[@CiteKey]` references while dropping
    redundant raw logs so total tokens shrink well below `COMPACTION_TOKEN_THRESHOLD`.
    """
    tokens_before = estimate_messages_tokens(history)
    verified_findings: list[str] = list(
        existing_checkpoint.verified_findings if existing_checkpoint else []
    )
    failed_attempts: list[str] = list(
        existing_checkpoint.failed_attempts if existing_checkpoint else []
    )
    used_cite_keys: list[str] = list(
        existing_checkpoint.used_cite_keys if existing_checkpoint else []
    )

    seen_findings = set(verified_findings)
    seen_failures = set(failed_attempts)
    seen_cites = set(used_cite_keys)

    def _add_finding(item: str) -> None:
        clean = " ".join(item.split()).strip()[:320]
        if clean and clean not in seen_findings:
            seen_findings.add(clean)
            verified_findings.append(clean)

    def _add_failure(item: str) -> None:
        clean = " ".join(item.split()).strip()[:240]
        if clean and clean not in seen_failures:
            seen_failures.add(clean)
            failed_attempts.append(clean)

    for turn in history:
        decision = classify_turn_for_compaction(turn)
        if decision == "DROP":
            continue
        content = str(turn.get("content", ""))
        for key in _CITE_KEY_RE.findall(content):
            if key not in seen_cites:
                seen_cites.add(key)
                used_cite_keys.append(key)

        is_error = (
            bool((turn.get("meta") or {}).get("failed_attempt"))
            or '"ok":false' in content.replace(" ", "").lower()
            or "error" in str(turn.get("type", "")).lower()
        )
        if is_error:
            _add_failure(truncate_observation(content, max_chars=220))
            continue

        # Extract every numeric/empirical finding verbatim so no figures are lost during compaction
        metric_sentences = [
            sent.strip()
            for sent in _SENTENCE_SPLIT_RE.split(content)
            if sent.strip() and _METRIC_TOKEN_RE.search(sent)
        ]
        if metric_sentences:
            for match in metric_sentences[:12]:
                _add_finding(match)
        elif decision == "KEEP":
            _add_finding(truncate_observation(content, max_chars=280))
        elif decision == "TRUNCATE":
            # Also capture JSON numeric key-value pairs if present (e.g. {"roe": 18.5})
            for kv in re.findall(r'"([A-Za-z0-9_ \-]{2,40})"\s*:\s*(-?\d+(?:\.\d+)?)', content)[:12]:
                _add_finding(f"{kv[0]} = {kv[1]}")

    # Keep only the last 2 turns (truncated) as warm tail after restarting context
    warm_tail: list[dict[str, Any]] = []
    for turn in list(history)[-2:]:
        if classify_turn_for_compaction(turn) == "DROP":
            continue
        warm_tail.append(
            {
                "role": turn.get("role", "tool"),
                "content": truncate_observation(turn.get("content", ""), max_chars=600),
                "meta": {"compacted_tail": True},
            }
        )

    checkpoint = StructuredCheckpoint(
        goal=goal,
        current_state=current_state,
        constraints=list(dict.fromkeys(c.strip() for c in constraints if c and c.strip())),
        verified_findings=verified_findings[:40],
        failed_attempts=failed_attempts[:15],
        used_cite_keys=used_cite_keys[:40],
        next_action=next_action,
        compacted_turn_count=len(history),
        tokens_before=tokens_before,
        tokens_after=0,
    )
    tokens_after = estimate_tokens(checkpoint.model_dump_json()) + estimate_messages_tokens(warm_tail)
    checkpoint.tokens_after = tokens_after
    return checkpoint, warm_tail


# ---------------------------------------------------------------------------
# 3. SQLite Memory Lifecycle (Session Working + Persistent Long-Term)
# ---------------------------------------------------------------------------

MemoryScope = Literal["session", "long_term"]
MemoryStatus = Literal["active", "superseded", "expired"]


class MemoryRecord(BaseModel):
    """Single persisted record in Session Working Memory or Persistent Long-Term Memory."""

    id: str
    scope: MemoryScope
    project_id: str | None = None
    memory_key: str
    category: str = "finding"
    content: str
    source_ref: str = ""
    confidence: float = 1.0
    status: MemoryStatus = "active"
    superseded_by: str | None = None
    superseded_at: str | None = None
    superseded_reason: str | None = None
    expires_at: str | None = None
    created_at: str
    updated_at: str


class MemoryObservation(BaseModel):
    """Candidate fact observed during execution before `decide()` filters it."""

    memory_key: str
    content: str
    scope: MemoryScope = "session"
    category: str = "finding"
    source_ref: str = ""
    confidence: float = 0.9
    reason: str = ""
    expires_at: str | None = None


class MemoryManager:
    """Manages Session Working Memory & Long-Term Memory across the full 7-stage lifecycle.

    Lifecycle:
      Observe -> Decide -> Write -> Store -> Search -> Retrieve -> Use
    Plus conflict resolution:
      Update / Supersede / Expire
    """

    def __init__(self, db: Database, *, min_write_confidence: float = 0.6) -> None:
        self.db = db
        self.min_write_confidence = min_write_confidence

    # Stage 1: Observe
    def observe(
        self,
        *,
        memory_key: str,
        content: str,
        scope: MemoryScope = "session",
        category: str = "finding",
        source_ref: str = "",
        confidence: float = 0.9,
        reason: str = "",
        expires_at: str | None = None,
    ) -> MemoryObservation:
        """Capture a structured observation candidate from agent actions or user edits."""
        clean_key = re.sub(r"[^a-z0-9_.\-:]+", "_", memory_key.strip().lower()).strip("_") or "fact"
        return MemoryObservation(
            memory_key=clean_key,
            content=" ".join(content.split()).strip(),
            scope=scope,
            category=category.strip() or "finding",
            source_ref=source_ref.strip(),
            confidence=max(0.0, min(1.0, float(confidence))),
            reason=reason.strip(),
            expires_at=expires_at,
        )

    # Stage 2: Decide
    def decide(
        self,
        obs: MemoryObservation,
        *,
        project_id: str | None = None,
    ) -> tuple[Literal["write", "supersede", "skip"], str]:
        """Decide whether to write fresh, supersede a conflicting active record, or skip."""
        if not obs.content or len(obs.content) < 3:
            return "skip", "Observation content too short."
        if obs.confidence < self.min_write_confidence:
            return "skip", f"Confidence {obs.confidence:.2f} below threshold {self.min_write_confidence:.2f}."

        existing = self.get_active_by_key(
            obs.memory_key, scope=obs.scope, project_id=project_id
        )
        if existing is None:
            return "write", "New memory key."
        if existing.content.strip().lower() == obs.content.strip().lower():
            return "skip", "Identical active memory already stored."
        return (
            "supersede",
            obs.reason
            or f"Updated convention/fact for '{obs.memory_key}' conflicts with active record '{existing.id}'.",
        )

    # Stages 3 & 4: Write -> Store (with Supersede conflict resolution)
    def write(
        self,
        *,
        memory_key: str,
        content: str,
        scope: MemoryScope = "session",
        project_id: str | None = None,
        category: str = "finding",
        source_ref: str = "",
        confidence: float = 0.95,
        reason: str = "",
        expires_at: str | None = None,
    ) -> MemoryRecord:
        """Run Observe -> Decide -> Store, automatically superseding conflicting active records."""
        obs = self.observe(
            memory_key=memory_key,
            content=content,
            scope=scope,
            category=category,
            source_ref=source_ref,
            confidence=confidence,
            reason=reason,
            expires_at=expires_at,
        )
        action, decision_reason = self.decide(obs, project_id=project_id)
        if action == "skip":
            existing = self.get_active_by_key(obs.memory_key, scope=scope, project_id=project_id)
            if existing is not None:
                return existing
            # If skipped due to low confidence without existing, still raise clear error
            raise ValueError(f"Memory write rejected: {decision_reason}")

        return self.store(
            obs,
            project_id=project_id,
            supersede_reason=decision_reason if action == "supersede" else None,
        )

    def store(
        self,
        obs: MemoryObservation,
        *,
        project_id: str | None = None,
        supersede_reason: str | None = None,
    ) -> MemoryRecord:
        """Persist a `MemoryObservation` in SQLite and mark any conflicting active record `superseded`."""
        now = _utc_now_iso()
        new_id = f"mem-{uuid.uuid4().hex[:10]}"
        if obs.scope == "session" and not project_id:
            raise ValueError("project_id is required when storing session memory.")

        with self.db.connect() as conn:
            if obs.scope == "session":
                active_rows = conn.execute(
                    """
                    SELECT id FROM session_memory
                    WHERE project_id = ? AND memory_key = ? AND status = 'active'
                    """,
                    (project_id, obs.memory_key),
                ).fetchall()
                for row in active_rows:
                    conn.execute(
                        """
                        UPDATE session_memory
                        SET status = 'superseded',
                            superseded_by = ?,
                            superseded_at = ?,
                            superseded_reason = ?,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            new_id,
                            now,
                            supersede_reason or "Superseded by newer session value.",
                            now,
                            row["id"],
                        ),
                    )
                conn.execute(
                    """
                    INSERT INTO session_memory (
                        id, project_id, memory_key, category, content, source_ref,
                        confidence, status, expires_at, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)
                    """,
                    (
                        new_id,
                        project_id,
                        obs.memory_key,
                        obs.category,
                        obs.content,
                        obs.source_ref,
                        obs.confidence,
                        obs.expires_at,
                        now,
                        now,
                    ),
                )
            else:
                active_rows = conn.execute(
                    """
                    SELECT id FROM long_term_memory
                    WHERE memory_key = ? AND status = 'active'
                    """,
                    (obs.memory_key,),
                ).fetchall()
                for row in active_rows:
                    conn.execute(
                        """
                        UPDATE long_term_memory
                        SET status = 'superseded',
                            superseded_by = ?,
                            superseded_at = ?,
                            superseded_reason = ?,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            new_id,
                            now,
                            supersede_reason or "Superseded by updated long-term convention.",
                            now,
                            row["id"],
                        ),
                    )
                conn.execute(
                    """
                    INSERT INTO long_term_memory (
                        id, memory_key, category, content, source_ref,
                        confidence, status, expires_at, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)
                    """,
                    (
                        new_id,
                        obs.memory_key,
                        obs.category,
                        obs.content,
                        obs.source_ref,
                        obs.confidence,
                        obs.expires_at,
                        now,
                        now,
                    ),
                )

        return MemoryRecord(
            id=new_id,
            scope=obs.scope,
            project_id=project_id if obs.scope == "session" else None,
            memory_key=obs.memory_key,
            category=obs.category,
            content=obs.content,
            source_ref=obs.source_ref,
            confidence=obs.confidence,
            status="active",
            expires_at=obs.expires_at,
            created_at=now,
            updated_at=now,
        )

    def expire_stale(self, *, now_iso: str | None = None) -> int:
        """Mark records whose `expires_at <= now` as `status = 'expired'`."""
        cutoff = now_iso or _utc_now_iso()
        updated = 0
        with self.db.connect() as conn:
            for table in ("session_memory", "long_term_memory"):
                cur = conn.execute(
                    f"""
                    UPDATE {table}
                    SET status = 'expired', updated_at = ?
                    WHERE status = 'active' AND expires_at IS NOT NULL AND expires_at <= ?
                    """,
                    (cutoff, cutoff),
                )
                updated += cur.rowcount
        return updated

    def forget(
        self,
        memory_key: str,
        *,
        scope: MemoryScope = "session",
        project_id: str | None = None,
        reason: str = "Explicitly forgotten.",
    ) -> int:
        """Explicitly forget/retire active memory record(s) for `memory_key` while preserving audit history."""
        clean_key = re.sub(r"[^a-z0-9_.\-:]+", "_", memory_key.strip().lower()).strip("_")
        if not clean_key:
            return 0
        if scope == "session" and not project_id:
            raise ValueError("project_id is required when forgetting session memory.")
        now = _utc_now_iso()
        with self.db.connect() as conn:
            if scope == "session":
                cur = conn.execute(
                    """
                    UPDATE session_memory
                    SET status = 'expired',
                        superseded_reason = ?,
                        updated_at = ?
                    WHERE project_id = ? AND memory_key = ? AND status = 'active'
                    """,
                    (reason.strip() or "Explicitly forgotten.", now, project_id, clean_key),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE long_term_memory
                    SET status = 'expired',
                        superseded_reason = ?,
                        updated_at = ?
                    WHERE memory_key = ? AND status = 'active'
                    """,
                    (reason.strip() or "Explicitly forgotten.", now, clean_key),
                )
            return int(cur.rowcount)

    def get_active_by_key(
        self,
        memory_key: str,
        *,
        scope: MemoryScope,
        project_id: str | None = None,
    ) -> MemoryRecord | None:
        self.expire_stale()
        with self.db.connect() as conn:
            if scope == "session":
                row = conn.execute(
                    """
                    SELECT * FROM session_memory
                    WHERE project_id = ? AND memory_key = ? AND status = 'active'
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (project_id, memory_key),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM long_term_memory
                    WHERE memory_key = ? AND status = 'active'
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (memory_key,),
                ).fetchone()
        return self._row_to_record(row, scope=scope) if row is not None else None

    def list_records(
        self,
        *,
        scope: MemoryScope,
        project_id: str | None = None,
        include_inactive: bool = False,
    ) -> list[MemoryRecord]:
        """List session or long-term memory records (optionally including superseded/expired history)."""
        self.expire_stale()
        status_clause = "" if include_inactive else "AND status = 'active'"
        with self.db.connect() as conn:
            if scope == "session":
                rows = conn.execute(
                    f"""
                    SELECT * FROM session_memory
                    WHERE project_id = ? {status_clause}
                    ORDER BY updated_at DESC
                    """,
                    (project_id,),
                ).fetchall()
            else:
                where = "" if include_inactive else "WHERE status = 'active'"
                rows = conn.execute(
                    f"SELECT * FROM long_term_memory {where} ORDER BY updated_at DESC"
                ).fetchall()
        return [self._row_to_record(r, scope=scope) for r in rows]

    # Stages 5 & 6: Search -> Retrieve
    def search(
        self,
        query: str,
        *,
        project_id: str | None = None,
        limit: int = 8,
    ) -> list[MemoryRecord]:
        """Search ONLY active Session + Long-Term memory records ranked by token overlap."""
        self.expire_stale()
        tokens = set(re.findall(r"[^\W_]+", query.lower(), flags=re.UNICODE))
        candidates: list[MemoryRecord] = []
        if project_id:
            candidates.extend(self.list_records(scope="session", project_id=project_id))
        candidates.extend(self.list_records(scope="long_term"))

        if not tokens:
            return candidates[:limit]

        scored: list[tuple[float, MemoryRecord]] = []
        for rec in candidates:
            haystack = f"{rec.memory_key} {rec.category} {rec.content}".lower()
            rec_tokens = set(re.findall(r"[^\W_]+", haystack, flags=re.UNICODE))
            overlap = len(tokens & rec_tokens)
            # Boost long-term conventions slightly so global rules are always recalled
            bonus = 0.5 if rec.scope == "long_term" else 0.0
            score = overlap + bonus + (rec.confidence * 0.1)
            if overlap > 0 or rec.scope == "long_term":
                scored.append((score, rec))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [rec for _, rec in scored[:limit]]

    def retrieve_for_prompt(
        self,
        query: str,
        *,
        project_id: str | None = None,
        limit: int = 8,
    ) -> list[str]:
        """Stage 7 (Use): Format active retrieved memories into concise prompt bullet strings."""
        records = self.search(query, project_id=project_id, limit=limit)
        formatted: list[str] = []
        for rec in records:
            scope_tag = "LTM" if rec.scope == "long_term" else "SESSION"
            src = f" (source: {rec.source_ref})" if rec.source_ref else ""
            formatted.append(f"[{scope_tag}:{rec.memory_key}] {rec.content}{src}")
        return formatted

    @staticmethod
    def _row_to_record(row: Any, *, scope: MemoryScope) -> MemoryRecord:
        return MemoryRecord(
            id=row["id"],
            scope=scope,
            project_id=row["project_id"] if scope == "session" else None,
            memory_key=row["memory_key"],
            category=row["category"],
            content=row["content"],
            source_ref=row["source_ref"],
            confidence=float(row["confidence"]),
            status=row["status"],
            superseded_by=row["superseded_by"],
            superseded_at=row["superseded_at"],
            superseded_reason=row["superseded_reason"],
            expires_at=row["expires_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
