"""SQLite persistence layer and SQLite FTS5 (BM25) full-text search index."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from collections.abc import Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.config import (
    format_model_fallbacks,
    is_gemini_model_name,
    normalize_model_name,
    parse_api_keys,
    parse_bool_setting,
    slugify,
)
from app.schemas.pipeline import ChunkSearchResult
from app.schemas.profile import ProfessorProfile, ProfessorProfilePreset
from app.schemas.project import FileItem, Project, ProjectCreate, StageStatus

MODEL_SETTING_KEYS: tuple[str, ...] = (
    "model_fast",
    "model_smart",
    "model_data_code",
    "model_prose_writer",
    "prose_writer_base_url",
    "prose_writer_api_key",
    "nine_router_base_url",
    "nine_router_api_key",
    "hermes_prose_model",
    "use_9router_for_prose",
    "model_fallbacks",
)

API_SETTING_KEYS: tuple[str, ...] = (
    "gemini_api_keys",
    "openai_compat_base_url",
    "openai_compat_api_key",
    "openai_compat_model",
    "prose_writer_base_url",
    "prose_writer_api_key",
    "nine_router_base_url",
    "nine_router_api_key",
    "hermes_prose_model",
    "use_9router_for_prose",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_dt(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _build_fts5_match_expression(query: str, operator: str = "AND") -> str:
    """Safely tokenize Unicode/Vietnamese/English text into an FTS5 MATCH expression."""
    tokens = re.findall(r"[^\W_]+", query.strip(), flags=re.UNICODE)
    if not tokens:
        return ""
    escaped = [f'"{tok.replace(chr(34), "")}"' for tok in tokens if tok]
    if not escaped:
        return ""
    if operator == "OR":
        return " OR ".join(escaped)
    return " ".join(escaped)


class Database:
    """Lightweight local SQLite + FTS5 database manager."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection with WAL mode, foreign keys, and dict-like rows."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _migrate_projects_table(self, conn: sqlite3.Connection) -> None:
        """Safely add newly introduced nullable columns to pre-existing `projects` tables."""
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(projects)").fetchall()
        }
        migrations = (
            ("initial_prompt", "TEXT NOT NULL DEFAULT ''"),
            ("failed_stage", "TEXT DEFAULT NULL"),
            ("google_doc_id", "TEXT DEFAULT NULL"),
            ("google_doc_url", "TEXT DEFAULT NULL"),
            ("strict_local_only", "INTEGER DEFAULT 0"),
        )
        for col_name, col_def in migrations:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE projects ADD COLUMN {col_name} {col_def};")

    def init_db(self) -> None:
        """Create relational tables, apply safe column migrations, and initialize FTS5."""
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    slug TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    initial_prompt TEXT NOT NULL DEFAULT '',
                    target_word_count INTEGER NOT NULL DEFAULT 2500,
                    language TEXT NOT NULL DEFAULT 'vi',
                    custom_instructions TEXT NOT NULL DEFAULT '',
                    strict_local_only INTEGER NOT NULL DEFAULT 0,
                    stage TEXT NOT NULL DEFAULT 'INPUT',
                    failed_stage TEXT DEFAULT NULL,
                    google_doc_id TEXT DEFAULT NULL,
                    google_doc_url TEXT DEFAULT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS project_files (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    relative_path TEXT NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    UNIQUE(project_id, filename)
                );

                CREATE TABLE IF NOT EXISTS profile_presets (
                    id TEXT PRIMARY KEY,
                    profile_name TEXT UNIQUE NOT NULL,
                    profile_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS stage_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS document_chunks USING fts5(
                    project_id UNINDEXED,
                    source_file,
                    location_label,
                    content,
                    tokenize = 'unicode61 remove_diacritics 2'
                );

                CREATE TABLE IF NOT EXISTS workflow_checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    node_name TEXT NOT NULL,
                    section_id TEXT NOT NULL DEFAULT '',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    state_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_wf_ckpt_project
                    ON workflow_checkpoints(project_id, id DESC);

                CREATE TABLE IF NOT EXISTS session_memory (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    memory_key TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'finding',
                    content TEXT NOT NULL,
                    source_ref TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 1.0,
                    status TEXT NOT NULL DEFAULT 'active',
                    superseded_by TEXT DEFAULT NULL,
                    superseded_at TEXT DEFAULT NULL,
                    superseded_reason TEXT DEFAULT NULL,
                    expires_at TEXT DEFAULT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_session_mem_proj_key
                    ON session_memory(project_id, memory_key, status);

                CREATE TABLE IF NOT EXISTS long_term_memory (
                    id TEXT PRIMARY KEY,
                    memory_key TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'convention',
                    content TEXT NOT NULL,
                    source_ref TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 1.0,
                    status TEXT NOT NULL DEFAULT 'active',
                    superseded_by TEXT DEFAULT NULL,
                    superseded_at TEXT DEFAULT NULL,
                    superseded_reason TEXT DEFAULT NULL,
                    expires_at TEXT DEFAULT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_ltm_key_status
                    ON long_term_memory(memory_key, status);

                CREATE TABLE IF NOT EXISTS approval_gates (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    run_id TEXT NOT NULL DEFAULT '',
                    tool_name TEXT NOT NULL,
                    side_effect_level INTEGER NOT NULL DEFAULT 3,
                    args_json TEXT NOT NULL,
                    args_hash TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    decision_note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    decided_at TEXT DEFAULT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_approval_proj_status
                    ON approval_gates(project_id, status);

                CREATE TABLE IF NOT EXISTS rag_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    source_file TEXT NOT NULL,
                    cite_key TEXT NOT NULL DEFAULT '',
                    page TEXT NOT NULL DEFAULT '',
                    heading_path TEXT NOT NULL DEFAULT '',
                    context_prefix TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    contextual_content TEXT NOT NULL,
                    embed_model TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_rag_chunks_proj_doc
                    ON rag_chunks(project_id, doc_id, status);

                CREATE VIRTUAL TABLE IF NOT EXISTS rag_chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    project_id UNINDEXED,
                    doc_id UNINDEXED,
                    heading_path,
                    contextual_content,
                    tokenize = 'unicode61 remove_diacritics 2'
                );
                """
            )
            self._migrate_projects_table(conn)

    # ------------------------------------------------------------------
    # App Settings (Runtime Overrides)
    # ------------------------------------------------------------------

    def get_app_setting(self, key: str) -> str | None:
        """Fetch a single persisted runtime setting value by key."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT value FROM app_settings WHERE key = ?",
                (key,),
            ).fetchone()
            return str(row["value"]) if row is not None else None

    def set_app_setting(self, key: str, value: str) -> None:
        """Upsert a single persisted runtime setting in `app_settings`."""
        now = _utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (key, value, now),
            )

    def get_app_settings(self, keys: Sequence[str] | None = None) -> dict[str, str]:
        """Fetch all (or a subset of) persisted runtime settings from `app_settings`."""
        with self.connect() as conn:
            if keys:
                placeholders = ",".join("?" for _ in keys)
                rows = conn.execute(
                    f"SELECT key, value FROM app_settings WHERE key IN ({placeholders})",
                    tuple(keys),
                ).fetchall()
            else:
                rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
        return {str(row["key"]): str(row["value"]) for row in rows}

    def get_model_overrides(self) -> dict[str, str]:
        """Return persisted runtime model overrides (`model_fast`, `model_smart`, `model_fallbacks`)."""
        return self.get_app_settings(MODEL_SETTING_KEYS)

    def save_model_overrides(
        self,
        *,
        model_fast: str | None = None,
        model_smart: str | None = None,
        model_data_code: str | None = None,
        model_prose_writer: str | None = None,
        prose_writer_base_url: str | None = None,
        prose_writer_api_key: str | None = None,
        nine_router_base_url: str | None = None,
        nine_router_api_key: str | None = None,
        hermes_prose_model: str | None = None,
        use_9router_for_prose: bool | str | None = None,
        model_fallbacks: str | Sequence[str] | None = None,
    ) -> dict[str, str]:
        """Persist non-None runtime model overrides into `app_settings` atomically."""
        updates: dict[str, str] = {}
        if model_data_code is not None:
            cleaned_dc = normalize_model_name(model_data_code)
            if cleaned_dc:
                updates["model_data_code"] = cleaned_dc
                if model_fast is None:
                    updates["model_fast"] = cleaned_dc
        if model_fast is not None:
            cleaned_fast = normalize_model_name(model_fast)
            if cleaned_fast:
                updates["model_fast"] = cleaned_fast
        if model_smart is not None:
            cleaned_smart = normalize_model_name(model_smart)
            if cleaned_smart:
                updates["model_smart"] = cleaned_smart
        if model_prose_writer is not None:
            cleaned_pw = model_prose_writer.strip()
            updates["model_prose_writer"] = (
                normalize_model_name(cleaned_pw)
                if cleaned_pw and is_gemini_model_name(cleaned_pw)
                else cleaned_pw
            )
        if prose_writer_base_url is not None:
            updates["prose_writer_base_url"] = prose_writer_base_url.strip()
        if prose_writer_api_key is not None:
            cleaned_pw_key = prose_writer_api_key.strip()
            if cleaned_pw_key:
                updates["prose_writer_api_key"] = cleaned_pw_key
        if nine_router_base_url is not None:
            cleaned_nr_url = nine_router_base_url.strip().rstrip("/")
            if cleaned_nr_url:
                updates["nine_router_base_url"] = cleaned_nr_url
        if nine_router_api_key is not None:
            cleaned_nr_key = nine_router_api_key.strip()
            if cleaned_nr_key:
                updates["nine_router_api_key"] = cleaned_nr_key
        if hermes_prose_model is not None:
            cleaned_hermes = hermes_prose_model.strip()
            if cleaned_hermes:
                updates["hermes_prose_model"] = cleaned_hermes
        if use_9router_for_prose is not None:
            updates["use_9router_for_prose"] = (
                "true" if parse_bool_setting(use_9router_for_prose, default=True) else "false"
            )
        if model_fallbacks is not None:
            updates["model_fallbacks"] = format_model_fallbacks(model_fallbacks)

        if updates:
            now = _utc_now_iso()
            with self.connect() as conn:
                conn.executemany(
                    """
                    INSERT INTO app_settings (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = excluded.updated_at
                    """,
                    [(k, v, now) for k, v in updates.items()],
                )
        return self.get_model_overrides()

    def get_api_key_settings(self) -> dict[str, str]:
        """Return persisted API key settings from `app_settings`."""
        return self.get_app_settings(API_SETTING_KEYS)

    def save_api_key_settings(
        self,
        *,
        gemini_api_keys: str | Sequence[str] | None = None,
        openai_compat_base_url: str | None = None,
        openai_compat_api_key: str | None = None,
        openai_compat_model: str | None = None,
        prose_writer_base_url: str | None = None,
        prose_writer_api_key: str | None = None,
        nine_router_base_url: str | None = None,
        nine_router_api_key: str | None = None,
        hermes_prose_model: str | None = None,
        use_9router_for_prose: bool | str | None = None,
    ) -> dict[str, str]:
        """Persist API key and 9Router configuration into `app_settings` atomically."""
        updates: dict[str, str] = {}
        if gemini_api_keys is not None:
            updates["gemini_api_keys"] = ",".join(parse_api_keys(gemini_api_keys))
        if openai_compat_base_url is not None:
            updates["openai_compat_base_url"] = openai_compat_base_url.strip()
        if openai_compat_api_key is not None:
            updates["openai_compat_api_key"] = openai_compat_api_key.strip()
        if openai_compat_model is not None:
            updates["openai_compat_model"] = openai_compat_model.strip()
        if prose_writer_base_url is not None:
            updates["prose_writer_base_url"] = prose_writer_base_url.strip()
        if prose_writer_api_key is not None:
            updates["prose_writer_api_key"] = prose_writer_api_key.strip()
        if nine_router_base_url is not None:
            cleaned_nr_url = nine_router_base_url.strip().rstrip("/")
            if cleaned_nr_url:
                updates["nine_router_base_url"] = cleaned_nr_url
        if nine_router_api_key is not None:
            cleaned_nr_key = nine_router_api_key.strip()
            if cleaned_nr_key:
                updates["nine_router_api_key"] = cleaned_nr_key
        if hermes_prose_model is not None:
            cleaned_hermes = hermes_prose_model.strip()
            if cleaned_hermes:
                updates["hermes_prose_model"] = cleaned_hermes
        if use_9router_for_prose is not None:
            updates["use_9router_for_prose"] = (
                "true" if parse_bool_setting(use_9router_for_prose, default=True) else "false"
            )

        if updates:
            now = _utc_now_iso()
            with self.connect() as conn:
                conn.executemany(
                    """
                    INSERT INTO app_settings (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = excluded.updated_at
                    """,
                    [(k, v, now) for k, v in updates.items()],
                )
        return self.get_api_key_settings()

    # ------------------------------------------------------------------
    # Project CRUD
    # ------------------------------------------------------------------

    def _generate_unique_slug(self, conn: sqlite3.Connection, title: str) -> str:
        base_slug = slugify(title)
        candidate = base_slug
        suffix = 2
        while conn.execute(
            "SELECT 1 FROM projects WHERE slug = ?", (candidate,)
        ).fetchone():
            candidate = f"{base_slug}-{suffix}"
            suffix += 1
        return candidate

    def create_project(self, payload: ProjectCreate) -> Project:
        """Insert a new essay project and return the persisted `Project` model."""
        now = _utc_now_iso()
        project_id = uuid.uuid4().hex[:12]
        resolved_prompt = (payload.initial_prompt or payload.topic).strip()
        resolved_topic = (payload.topic or resolved_prompt).strip()
        with self.connect() as conn:
            slug = self._generate_unique_slug(conn, payload.title)
            conn.execute(
                """
                INSERT INTO projects (
                    id, slug, title, topic, initial_prompt, target_word_count, language,
                    custom_instructions, strict_local_only, stage, failed_stage, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    slug,
                    payload.title.strip(),
                    resolved_topic,
                    resolved_prompt,
                    payload.target_word_count,
                    payload.language,
                    payload.custom_instructions,
                    1 if payload.strict_local_only else 0,
                    StageStatus.INPUT.value,
                    None,
                    now,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            return self._row_to_project(conn, row)

    def update_project(
        self,
        project_id: str,
        *,
        title: str | None = None,
        topic: str | None = None,
        initial_prompt: str | None = None,
        target_word_count: int | None = None,
        language: str | None = None,
        custom_instructions: str | None = None,
        strict_local_only: bool | None = None,
    ) -> Project | None:
        """Update editable project fields (persisting `topic` and `initial_prompt` in sync)."""
        updates: dict[str, Any] = {}
        if title is not None and title.strip():
            updates["title"] = title.strip()
        resolved_prompt: str | None = None
        if initial_prompt is not None and initial_prompt.strip():
            resolved_prompt = initial_prompt.strip()
        elif topic is not None and topic.strip():
            resolved_prompt = topic.strip()
        if resolved_prompt is not None:
            updates["topic"] = resolved_prompt
            updates["initial_prompt"] = resolved_prompt
        if target_word_count is not None:
            updates["target_word_count"] = int(target_word_count)
        if language is not None and language in {"vi", "en"}:
            updates["language"] = language
        if custom_instructions is not None:
            updates["custom_instructions"] = custom_instructions
        if strict_local_only is not None:
            updates["strict_local_only"] = 1 if strict_local_only else 0

        with self.connect() as conn:
            existing = conn.execute(
                "SELECT * FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            if existing is None:
                return None
            if updates:
                updates["updated_at"] = _utc_now_iso()
                set_clause = ", ".join(f"{col} = ?" for col in updates.keys())
                conn.execute(
                    f"UPDATE projects SET {set_clause} WHERE id = ?",
                    (*updates.values(), project_id),
                )
            row = conn.execute(
                "SELECT * FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            return self._row_to_project(conn, row)

    def get_project(self, project_id: str) -> Project | None:
        """Fetch a single project by ID including its uploaded files."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            if row is None:
                return None
            return self._row_to_project(conn, row)

    def get_project_by_slug(self, slug: str) -> Project | None:
        """Fetch a single project by slug including its uploaded files."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM projects WHERE slug = ?", (slug,)
            ).fetchone()
            if row is None:
                return None
            return self._row_to_project(conn, row)

    def list_projects(self) -> list[Project]:
        """List all projects ordered by most recently updated first."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM projects ORDER BY updated_at DESC, created_at DESC"
            ).fetchall()
            return [self._row_to_project(conn, row) for row in rows]

    def reconcile_workspaces(self, workspaces_dir: Path) -> list[Project]:
        """Discover workspace folders on disk missing from SQLite and register them automatically."""
        root = Path(workspaces_dir)
        if not root.is_dir():
            return []

        candidate_dirs: list[Path] = []
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            if any(
                (child / marker).exists()
                for marker in ("state", "drafts", "output", "inputs", "references.bib")
            ):
                candidate_dirs.append(child)

        if not candidate_dirs:
            return []

        recovered: list[Project] = []
        with self.connect() as conn:
            existing_slugs = {
                str(r["slug"])
                for r in conn.execute("SELECT slug FROM projects").fetchall()
            }
            existing_ids = {
                str(r["id"])
                for r in conn.execute("SELECT id FROM projects").fetchall()
            }

            ext_map = {
                ".pdf": "pdf",
                ".pptx": "pptx",
                ".md": "md",
                ".txt": "txt",
                ".xlsx": "xlsx",
                ".csv": "csv",
            }

            for ws_dir in candidate_dirs:
                slug = ws_dir.name
                if slug in existing_slugs:
                    continue

                meta: dict[str, Any] = {}
                meta_path = ws_dir / "state" / "project_meta.json"
                if meta_path.is_file():
                    try:
                        loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        if isinstance(loaded_meta, dict):
                            meta = loaded_meta
                    except Exception:
                        meta = {}

                outline_data: dict[str, Any] = {}
                outline_path = ws_dir / "state" / "outline.json"
                if outline_path.is_file():
                    try:
                        loaded_outline = json.loads(outline_path.read_text(encoding="utf-8"))
                        if isinstance(loaded_outline, dict):
                            outline_data = loaded_outline
                    except Exception:
                        outline_data = {}

                human_slug = slug.replace("-", " ").replace("_", " ").strip().title() or slug
                title = (
                    str(meta.get("title") or "").strip()
                    or str(outline_data.get("title") or "").strip()
                    or human_slug
                )[:200]
                topic = (
                    str(meta.get("topic") or "").strip()
                    or str(meta.get("initial_prompt") or "").strip()
                    or title
                )[:4000]
                initial_prompt = (
                    str(meta.get("initial_prompt") or "").strip() or topic
                )[:4000]

                target_words = 2500
                raw_meta_words = meta.get("target_word_count")
                if isinstance(raw_meta_words, int) and 200 <= raw_meta_words <= 50000:
                    target_words = raw_meta_words
                elif isinstance(outline_data.get("sections"), list):
                    sec_sum = sum(
                        int(s.get("target_words", 0))
                        for s in outline_data["sections"]
                        if isinstance(s, dict) and isinstance(s.get("target_words"), (int, float))
                    )
                    if 200 <= sec_sum <= 50000:
                        target_words = sec_sum

                language = str(meta.get("language") or "vi").strip().lower()
                if language not in {"vi", "en"}:
                    language = "vi"
                custom_instructions = str(meta.get("custom_instructions") or "")
                strict_local_only = bool(meta.get("strict_local_only", False))

                # Infer pipeline stage from actual artifacts on disk
                output_dir = ws_dir / "output"
                drafts_dir = ws_dir / "drafts"
                has_final = any(
                    (output_dir / name).is_file()
                    for name in ("final_essay.md", "final_essay.pdf", "final_essay.docx")
                )
                has_drafts = drafts_dir.is_dir() and any(drafts_dir.glob("*.md"))
                if has_final:
                    stage = StageStatus.EXPORTED
                elif has_drafts:
                    stage = StageStatus.DRAFTING
                elif outline_path.is_file():
                    stage = StageStatus.AWAITING_OUTLINE_APPROVAL
                else:
                    raw_stage = str(meta.get("stage") or "").strip()
                    try:
                        stage = StageStatus(raw_stage) if raw_stage else StageStatus.INPUT
                    except ValueError:
                        stage = StageStatus.INPUT

                # Derive timestamps from filesystem so ordering reflects real activity
                mtimes: list[float] = []
                try:
                    mtimes.append(ws_dir.stat().st_mtime)
                    for sub in (ws_dir / "state", drafts_dir, output_dir, ws_dir / "inputs"):
                        if sub.is_dir():
                            mtimes.append(sub.stat().st_mtime)
                            for entry in sub.iterdir():
                                try:
                                    mtimes.append(entry.stat().st_mtime)
                                except OSError:
                                    pass
                except OSError:
                    pass

                if mtimes:
                    created_at = datetime.fromtimestamp(min(mtimes), tz=timezone.utc).isoformat()
                    updated_at = datetime.fromtimestamp(max(mtimes), tz=timezone.utc).isoformat()
                else:
                    created_at = updated_at = _utc_now_iso()

                raw_id = str(meta.get("id") or "").strip()
                project_id = (
                    raw_id
                    if (raw_id and len(raw_id) <= 32 and raw_id not in existing_ids)
                    else uuid.uuid4().hex[:12]
                )
                existing_ids.add(project_id)
                existing_slugs.add(slug)

                conn.execute(
                    """
                    INSERT INTO projects (
                        id, slug, title, topic, initial_prompt, target_word_count, language,
                        custom_instructions, strict_local_only, stage, failed_stage, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        project_id,
                        slug,
                        title,
                        topic,
                        initial_prompt,
                        target_words,
                        language,
                        custom_instructions,
                        1 if strict_local_only else 0,
                        stage.value,
                        None,
                        created_at,
                        updated_at,
                    ),
                )

                # Index any existing files inside `inputs/`
                inputs_dir = ws_dir / "inputs"
                if inputs_dir.is_dir():
                    for fpath in sorted(inputs_dir.iterdir()):
                        if not fpath.is_file() or fpath.name.startswith("."):
                            continue
                        try:
                            st = fpath.stat()
                            file_type = ext_map.get(fpath.suffix.lower(), "other")
                            uploaded_at = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO project_files (
                                    project_id, filename, file_type, size_bytes, relative_path, uploaded_at
                                )
                                VALUES (?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    project_id,
                                    fpath.name,
                                    file_type,
                                    int(st.st_size),
                                    f"inputs/{fpath.name}",
                                    uploaded_at,
                                ),
                            )
                        except OSError:
                            pass

                row = conn.execute(
                    "SELECT * FROM projects WHERE id = ?", (project_id,)
                ).fetchone()
                if row is not None:
                    recovered.append(self._row_to_project(conn, row))

        return recovered

    def update_project_stage(
        self,
        project_id: str,
        stage: StageStatus,
        *,
        failed_stage: StageStatus | None = None,
    ) -> bool:
        """Persist a pipeline stage transition (recording `failed_stage` on FAILED and clearing it otherwise)."""
        now = _utc_now_iso()
        persisted_failed_stage = (
            failed_stage.value
            if (stage == StageStatus.FAILED and failed_stage is not None)
            else None
        )
        with self.connect() as conn:
            cursor = conn.execute(
                "UPDATE projects SET stage = ?, failed_stage = ?, updated_at = ? WHERE id = ?",
                (stage.value, persisted_failed_stage, now, project_id),
            )
            return cursor.rowcount > 0

    def update_project_google_doc(
        self,
        project_id: str,
        google_doc_id: str | None,
        google_doc_url: str | None,
    ) -> bool:
        """Persist the synced Google Docs ID and webViewLink for a project."""
        now = _utc_now_iso()
        with self.connect() as conn:
            cursor = conn.execute(
                """
                UPDATE projects
                SET google_doc_id = ?, google_doc_url = ?, updated_at = ?
                WHERE id = ?
                """,
                (google_doc_id, google_doc_url, now, project_id),
            )
            return cursor.rowcount > 0

    def delete_project(self, project_id: str) -> bool:
        """Delete a project, its files, its events, checkpoints, memory, approvals, and indexed chunks."""
        with self.connect() as conn:
            conn.execute(
                "DELETE FROM document_chunks WHERE project_id = ?", (project_id,)
            )
            conn.execute(
                "DELETE FROM rag_chunks_fts WHERE project_id = ?", (project_id,)
            )
            conn.execute(
                "DELETE FROM rag_chunks WHERE project_id = ?", (project_id,)
            )
            conn.execute(
                "DELETE FROM workflow_checkpoints WHERE project_id = ?", (project_id,)
            )
            conn.execute(
                "DELETE FROM session_memory WHERE project_id = ?", (project_id,)
            )
            conn.execute(
                "DELETE FROM approval_gates WHERE project_id = ?", (project_id,)
            )
            cursor = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            return cursor.rowcount > 0

    def _row_to_project(self, conn: sqlite3.Connection, row: sqlite3.Row) -> Project:
        file_rows = conn.execute(
            """
            SELECT filename, file_type, size_bytes, relative_path, uploaded_at
            FROM project_files
            WHERE project_id = ?
            ORDER BY uploaded_at ASC, filename ASC
            """,
            (row["id"],),
        ).fetchall()
        files = [
            FileItem(
                filename=f["filename"],
                file_type=f["file_type"],
                size_bytes=f["size_bytes"],
                relative_path=f["relative_path"],
                uploaded_at=_parse_dt(f["uploaded_at"]),
            )
            for f in file_rows
        ]
        row_keys = set(row.keys())
        raw_failed_stage = row["failed_stage"] if "failed_stage" in row_keys else None
        failed_stage = StageStatus(raw_failed_stage) if raw_failed_stage else None
        raw_initial_prompt = (
            str(row["initial_prompt"] or "").strip()
            if "initial_prompt" in row_keys
            else ""
        )
        return Project(
            id=row["id"],
            slug=row["slug"],
            title=row["title"],
            topic=row["topic"],
            initial_prompt=raw_initial_prompt or row["topic"],
            target_word_count=row["target_word_count"],
            language=row["language"],
            custom_instructions=row["custom_instructions"],
            strict_local_only=(
                bool(row["strict_local_only"])
                if "strict_local_only" in row_keys and row["strict_local_only"] is not None
                else False
            ),
            stage=StageStatus(row["stage"]),
            failed_stage=failed_stage,
            google_doc_id=row["google_doc_id"] if "google_doc_id" in row_keys else None,
            google_doc_url=(
                row["google_doc_url"] if "google_doc_url" in row_keys else None
            ),
            files=files,
            created_at=_parse_dt(row["created_at"]),
            updated_at=_parse_dt(row["updated_at"]),
        )

    # ------------------------------------------------------------------
    # Project Files
    # ------------------------------------------------------------------

    def add_project_file(self, project_id: str, file_item: FileItem) -> FileItem:
        """Upsert an uploaded file record for a project."""
        now = _utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO project_files (
                    project_id, filename, file_type, size_bytes, relative_path, uploaded_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id, filename) DO UPDATE SET
                    file_type = excluded.file_type,
                    size_bytes = excluded.size_bytes,
                    relative_path = excluded.relative_path,
                    uploaded_at = excluded.uploaded_at
                """,
                (
                    project_id,
                    file_item.filename,
                    file_item.file_type,
                    file_item.size_bytes,
                    file_item.relative_path,
                    file_item.uploaded_at.isoformat(),
                ),
            )
            conn.execute(
                "UPDATE projects SET updated_at = ? WHERE id = ?", (now, project_id)
            )
        return file_item

    def delete_project_file(self, project_id: str, filename: str) -> bool:
        """Remove a project file record and its associated FTS5 & Hybrid RAG chunks."""
        now = _utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                "DELETE FROM document_chunks WHERE project_id = ? AND source_file = ?",
                (project_id, filename),
            )
            conn.execute(
                "DELETE FROM rag_chunks_fts WHERE project_id = ? AND doc_id = ?",
                (project_id, filename),
            )
            conn.execute(
                "DELETE FROM rag_chunks WHERE project_id = ? AND (doc_id = ? OR source_file = ?)",
                (project_id, filename, filename),
            )
            cursor = conn.execute(
                "DELETE FROM project_files WHERE project_id = ? AND filename = ?",
                (project_id, filename),
            )
            if cursor.rowcount > 0:
                conn.execute(
                    "UPDATE projects SET updated_at = ? WHERE id = ?", (now, project_id)
                )
                return True
            return False

    # ------------------------------------------------------------------
    # Professor Profile Presets
    # ------------------------------------------------------------------

    def save_profile_preset(self, profile: ProfessorProfile) -> ProfessorProfilePreset:
        """Create or update a reusable ProfessorProfile preset."""
        now = _utc_now_iso()
        profile_json = profile.model_dump_json()
        with self.connect() as conn:
            existing = conn.execute(
                "SELECT id, created_at FROM profile_presets WHERE profile_name = ?",
                (profile.profile_name,),
            ).fetchone()
            if existing is not None:
                preset_id = existing["id"]
                created_at = existing["created_at"]
                conn.execute(
                    """
                    UPDATE profile_presets
                    SET profile_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (profile_json, now, preset_id),
                )
            else:
                preset_id = uuid.uuid4().hex[:12]
                created_at = now
                conn.execute(
                    """
                    INSERT INTO profile_presets (id, profile_name, profile_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (preset_id, profile.profile_name, profile_json, created_at, now),
                )

        return ProfessorProfilePreset(
            id=preset_id,
            profile_name=profile.profile_name,
            profile=profile,
            created_at=_parse_dt(created_at),
            updated_at=_parse_dt(now),
        )

    def list_profile_presets(self) -> list[ProfessorProfilePreset]:
        """Return all saved professor profile presets."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM profile_presets ORDER BY profile_name ASC"
            ).fetchall()
        return [
            ProfessorProfilePreset(
                id=row["id"],
                profile_name=row["profile_name"],
                profile=ProfessorProfile.model_validate_json(row["profile_json"]),
                created_at=_parse_dt(row["created_at"]),
                updated_at=_parse_dt(row["updated_at"]),
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Stage Events
    # ------------------------------------------------------------------

    def record_stage_event(
        self,
        project_id: str,
        event_type: str,
        payload: dict[str, Any],
    ) -> int:
        """Persist an audit/SSE event for resumable inspection."""
        with self.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO stage_events (project_id, event_type, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    project_id,
                    event_type,
                    json.dumps(payload, ensure_ascii=False),
                    _utc_now_iso(),
                ),
            )
            return int(cursor.lastrowid or 0)

    def list_stage_events(
        self,
        project_id: str,
        after_id: int = 0,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        """Return persisted stage/SSE events for a project ordered chronologically."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, project_id, event_type, payload_json, created_at
                FROM stage_events
                WHERE project_id = ? AND id > ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (project_id, after_id, limit),
            ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "project_id": row["project_id"],
                "event_type": row["event_type"],
                "payload": json.loads(row["payload_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    # ------------------------------------------------------------------
    # SQLite FTS5 Document Chunks (BM25 Search)
    # ------------------------------------------------------------------

    def delete_project_chunks(self, project_id: str) -> int:
        """Delete all indexed FTS5 chunks belonging to a project."""
        with self.connect() as conn:
            cursor = conn.execute(
                "DELETE FROM document_chunks WHERE project_id = ?",
                (project_id,),
            )
            return cursor.rowcount

    def delete_source_chunks(self, project_id: str, source_file: str) -> int:
        """Delete all indexed FTS5 chunks for a specific source file in a project."""
        with self.connect() as conn:
            cursor = conn.execute(
                "DELETE FROM document_chunks WHERE project_id = ? AND source_file = ?",
                (project_id, source_file),
            )
            return cursor.rowcount

    def insert_document_chunks(
        self,
        chunks: Sequence[tuple[str, str, str, str]],
    ) -> int:
        """Batch-insert `(project_id, source_file, location_label, content)` rows into FTS5."""
        non_empty = [
            (project_id, source_file, location_label, content.strip())
            for project_id, source_file, location_label, content in chunks
            if content and content.strip()
        ]
        if not non_empty:
            return 0
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO document_chunks (project_id, source_file, location_label, content)
                VALUES (?, ?, ?, ?)
                """,
                non_empty,
            )
        return len(non_empty)

    def list_project_chunks(self, project_id: str) -> list[dict[str, str]]:
        """Return all indexed chunks for a project (used for TOC/summary inspection)."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT project_id, source_file, location_label, content
                FROM document_chunks
                WHERE project_id = ?
                """,
                (project_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def search_document_chunks(
        self,
        project_id: str,
        query: str,
        limit: int = 5,
    ) -> list[ChunkSearchResult]:
        """Run a project-scoped SQLite FTS5 BM25 search and return ranked snippets."""
        and_expr = _build_fts5_match_expression(query, operator="AND")
        if not and_expr:
            return []

        sql = """
            SELECT
                project_id,
                source_file,
                location_label,
                content,
                snippet(document_chunks, 3, '<<', '>>', '...', 24) AS snippet,
                bm25(document_chunks) AS bm25_score
            FROM document_chunks
            WHERE project_id = ? AND document_chunks MATCH ?
            ORDER BY bm25(document_chunks) ASC
            LIMIT ?
        """

        with self.connect() as conn:
            rows = conn.execute(sql, (project_id, and_expr, limit)).fetchall()
            if not rows:
                or_expr = _build_fts5_match_expression(query, operator="OR")
                if or_expr and or_expr != and_expr:
                    rows = conn.execute(sql, (project_id, or_expr, limit)).fetchall()

        return [
            ChunkSearchResult(
                project_id=row["project_id"],
                source_file=row["source_file"],
                location_label=row["location_label"],
                content=row["content"],
                snippet=row["snippet"],
                bm25_score=float(row["bm25_score"]),
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Workflow State Checkpoints & Level-3 Approval Gates
    # ------------------------------------------------------------------

    def save_workflow_checkpoint(
        self,
        *,
        project_id: str,
        run_id: str,
        node_name: str,
        state: dict[str, Any],
        section_id: str = "",
        attempts: int = 0,
    ) -> int:
        """Persist an explicit workflow state checkpoint into SQLite."""
        with self.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO workflow_checkpoints (
                    project_id, run_id, node_name, section_id, attempts, state_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    run_id,
                    node_name,
                    section_id,
                    int(attempts),
                    json.dumps(state, ensure_ascii=False),
                    _utc_now_iso(),
                ),
            )
            return int(cursor.lastrowid or 0)

    def get_latest_workflow_checkpoint(
        self,
        project_id: str,
        *,
        section_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Return the most recent persisted workflow checkpoint for `project_id`."""
        with self.connect() as conn:
            if section_id is not None:
                row = conn.execute(
                    """
                    SELECT * FROM workflow_checkpoints
                    WHERE project_id = ? AND section_id = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (project_id, section_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM workflow_checkpoints
                    WHERE project_id = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (project_id,),
                ).fetchone()
        if row is None:
            return None
        return {
            "id": int(row["id"]),
            "project_id": row["project_id"],
            "run_id": row["run_id"],
            "node_name": row["node_name"],
            "section_id": row["section_id"],
            "attempts": int(row["attempts"]),
            "state": json.loads(row["state_json"]),
            "created_at": row["created_at"],
        }

    def create_approval_gate(
        self,
        *,
        project_id: str,
        run_id: str,
        tool_name: str,
        side_effect_level: int,
        args: dict[str, Any],
        args_hash: str,
        reason: str = "",
    ) -> dict[str, Any]:
        """Create a pending human Approval Gate ticket for a Side-Effect Level 3 tool call."""
        approval_id = f"apr-{uuid.uuid4().hex[:10]}"
        now = _utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO approval_gates (
                    id, project_id, run_id, tool_name, side_effect_level,
                    args_json, args_hash, reason, status, decision_note, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', '', ?)
                """,
                (
                    approval_id,
                    project_id,
                    run_id,
                    tool_name,
                    int(side_effect_level),
                    json.dumps(args, ensure_ascii=False, sort_keys=True),
                    args_hash,
                    reason,
                    now,
                ),
            )
        return {
            "id": approval_id,
            "project_id": project_id,
            "run_id": run_id,
            "tool_name": tool_name,
            "side_effect_level": int(side_effect_level),
            "args": args,
            "args_hash": args_hash,
            "reason": reason,
            "status": "pending",
            "decision_note": "",
            "created_at": now,
            "decided_at": None,
        }

    def list_approval_gates(
        self,
        project_id: str,
        *,
        status_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """List Approval Gate tickets for a project."""
        with self.connect() as conn:
            if status_filter:
                rows = conn.execute(
                    """
                    SELECT * FROM approval_gates
                    WHERE project_id = ? AND status = ?
                    ORDER BY created_at DESC
                    """,
                    (project_id, status_filter),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM approval_gates
                    WHERE project_id = ?
                    ORDER BY created_at DESC
                    """,
                    (project_id,),
                ).fetchall()
        return [
            {
                "id": row["id"],
                "project_id": row["project_id"],
                "run_id": row["run_id"],
                "tool_name": row["tool_name"],
                "side_effect_level": int(row["side_effect_level"]),
                "args": json.loads(row["args_json"]),
                "args_hash": row["args_hash"],
                "reason": row["reason"],
                "status": row["status"],
                "decision_note": row["decision_note"],
                "created_at": row["created_at"],
                "decided_at": row["decided_at"],
            }
            for row in rows
        ]

    def decide_approval_gate(
        self,
        approval_id: str,
        *,
        decision: str,
        note: str = "",
        project_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Mark an Approval Gate ticket as `approved` or `rejected` (scoped to `project_id` when given)."""
        clean_decision = "approved" if decision.lower() == "approved" else "rejected"
        now = _utc_now_iso()
        with self.connect() as conn:
            if project_id is not None:
                cursor = conn.execute(
                    """
                    UPDATE approval_gates
                    SET status = ?, decision_note = ?, decided_at = ?
                    WHERE id = ? AND project_id = ?
                    """,
                    (clean_decision, note, now, approval_id, project_id),
                )
            else:
                cursor = conn.execute(
                    """
                    UPDATE approval_gates
                    SET status = ?, decision_note = ?, decided_at = ?
                    WHERE id = ?
                    """,
                    (clean_decision, note, now, approval_id),
                )
            if cursor.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT * FROM approval_gates WHERE id = ?", (approval_id,)
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "project_id": row["project_id"],
            "run_id": row["run_id"],
            "tool_name": row["tool_name"],
            "side_effect_level": int(row["side_effect_level"]),
            "args": json.loads(row["args_json"]),
            "args_hash": row["args_hash"],
            "reason": row["reason"],
            "status": row["status"],
            "decision_note": row["decision_note"],
            "created_at": row["created_at"],
            "decided_at": row["decided_at"],
        }

    def has_approved_gate(
        self,
        project_id: str,
        tool_name: str,
        args_hash: str,
    ) -> bool:
        """Check whether an exact `(project_id, tool_name, args_hash)` payload was already approved."""
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM approval_gates
                WHERE project_id = ? AND tool_name = ? AND args_hash = ? AND status = 'approved'
                LIMIT 1
                """,
                (project_id, tool_name, args_hash),
            ).fetchone()
        return row is not None
