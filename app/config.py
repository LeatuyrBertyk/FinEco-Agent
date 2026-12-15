"""Application configuration, multi-LLM task routing, and per-project workspace path helpers."""

from __future__ import annotations

import os
import re
import shutil
import sys
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, Field, PrivateAttr
from pydantic_settings import BaseSettings, SettingsConfigDict


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller frozen executable."""
    return bool(getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"))


def get_bundle_root() -> Path:
    """Return the root directory containing bundled read-only assets (templates, static, AGENTS.md)."""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS")).resolve()
    return Path(__file__).resolve().parent.parent


def get_executable_dir() -> Path:
    """Return the directory holding the frozen executable (or repository root in dev mode)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_default_data_dir() -> Path:
    """Return the writable runtime data directory for workspaces, runs, SQLite DB, and `.secrets`."""
    override = os.environ.get("FINECO_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if not is_frozen():
        return Path(__file__).resolve().parent.parent

    exe_dir = get_executable_dir()
    portable_flag = os.environ.get("FINECO_PORTABLE", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if (
        portable_flag
        or (exe_dir / ".fineco_portable").exists()
        or (exe_dir / "fineco_data").is_dir()
        or (exe_dir / "workspaces").is_dir()
    ):
        return (exe_dir / "fineco_data") if (exe_dir / "fineco_data").is_dir() else exe_dir

    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        base = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
        return (base / "FinEco-Agent").resolve()
    if sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" / "FinEco-Agent").resolve()

    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg_data) if xdg_data else (Path.home() / ".local" / "share")
    return (base / "FinEco-Agent").resolve()


def get_env_file_path() -> Path:
    """Return the active `.env` file path (checking beside the executable first in frozen mode)."""
    if is_frozen():
        exe_env = get_executable_dir() / ".env"
        if exe_env.is_file():
            return exe_env
        return get_default_data_dir() / ".env"
    return get_bundle_root() / ".env"


def build_python_script_cmd(script_path: Path | str, *, isolated: bool = False) -> list[str]:
    """Build a subprocess command to execute a Python script in both source and frozen modes."""
    target = str(script_path)
    if is_frozen():
        return [sys.executable, "--internal-exec-script", target]
    if isolated:
        return [sys.executable, "-I", target]
    return [sys.executable, target]


def sync_bundled_skills(bundle_skills_dir: Path, target_skills_dir: Path) -> None:
    """Copy bundled read-only skills into the writable runtime skills directory without touching `learned/`."""
    if not bundle_skills_dir.is_dir():
        return
    if bundle_skills_dir.resolve() == target_skills_dir.resolve():
        return
    target_skills_dir.mkdir(parents=True, exist_ok=True)
    (target_skills_dir / "learned").mkdir(parents=True, exist_ok=True)
    for child in bundle_skills_dir.iterdir():
        if not child.is_dir() or child.name in {"learned", "system"}:
            continue
        dest = target_skills_dir / child.name
        shutil.copytree(child, dest, dirs_exist_ok=True)


PROJECT_ROOT = get_bundle_root()
DATA_ROOT = get_default_data_dir()
APP_NAME = "FinEco Agent"

ModelTier = Literal["fast", "smart", "data_code", "prose_writer"]
TaskRole = Literal["data_code", "prose_writer"]
DomainMode = Literal["economics_business", "stem_math", "general_academic"]

DEFAULT_MODEL_FAST = "gemini-2.5-flash"
DEFAULT_MODEL_SMART = "gemini-2.5-flash"
DEFAULT_MODEL_DATA_CODE = "gemini-3.8-flash"
DEFAULT_MODEL_PROSE_WRITER = ""
DEFAULT_MODEL_FALLBACKS = "gemini-2.5-flash-lite"
DEFAULT_MIN_REQUEST_INTERVAL_SEC = 4.0
DEFAULT_OPENAI_COMPAT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_COMPAT_MODEL = "gpt-4o-mini"
DEFAULT_NINE_ROUTER_BASE_URL = "http://localhost:20128/v1"
DEFAULT_NINE_ROUTER_API_KEY = "9router"
DEFAULT_HERMES_PROSE_MODEL = "nousresearch/hermes-3-llama-3.1-70b"
DEFAULT_USE_9ROUTER_FOR_PROSE = True

_NINE_ROUTER_INIT_KEYS = frozenset(
    {
        "nine_router_base_url",
        "nine_router_api_key",
        "hermes_prose_model",
        "use_9router_for_prose",
    }
)

_PLACEHOLDER_API_KEYS = frozenset({"your_gemini_api_key_here"})

GENERAL_ACADEMIC_SKILL_TEXT = """# General Academic Authoring Standard

1. Write formal, evidence-grounded, third-person academic prose with clear thesis progression and objective analysis.
2. Keep strict Markdown hygiene: leave one blank line before and after every list, Markdown table, blockquote, and image block.
3. Ground every citation (`[@CiteKey]`) in `references.bib` and every local reference in indexed course materials. Never fabricate citations or data.
4. Embed only pre-rendered static images under `assets/` (no inline Mermaid blocks or external URLs).
5. Avoid decorative emojis, filler horizontal rules (`---`), AI clichés, repeated bold lead-in lists, and English-style Title Case or ALL-CAPS shouting in Vietnamese headings.
"""


def normalize_model_name(name: str) -> str:
    """Strip whitespace and leading `models/` (or Vertex `.../models/`) resource prefix."""
    cleaned = name.strip()
    if "/models/" in cleaned:
        cleaned = cleaned.rsplit("/models/", 1)[-1]
    elif cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :]
    return cleaned.strip()


def is_gemini_model_name(name: str) -> bool:
    """Return True if `name` refers to a native Google Gemini model identifier."""
    cleaned = normalize_model_name(name).lower()
    return cleaned.startswith("gemini")


def parse_api_keys(raw: str | Sequence[str] | None) -> list[str]:
    """Parse comma/newline-separated API keys into a clean, deduplicated ordered list."""
    if raw is None:
        return []
    if isinstance(raw, str):
        tokens = re.split(r"[,\n]+", raw)
    else:
        tokens = []
        for entry in raw:
            if isinstance(entry, str):
                tokens.extend(re.split(r"[,\n]+", entry))
            elif entry is not None:
                tokens.append(str(entry))

    seen: set[str] = set()
    keys: list[str] = []
    for token in tokens:
        cleaned = token.strip()
        if not cleaned or cleaned in _PLACEHOLDER_API_KEYS or cleaned in seen:
            continue
        seen.add(cleaned)
        keys.append(cleaned)
    return keys


def mask_api_key(key: str) -> str:
    """Return a non-sensitive masked preview of an API key for UI display."""
    cleaned = key.strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return cleaned[:2] + "..." + cleaned[-2:]
    return f"{cleaned[:4]}...{cleaned[-4:]}"


def parse_model_fallbacks(raw: str | Sequence[str] | None) -> list[str]:
    """Parse comma-separated or list fallback models into a clean, deduplicated ordered list."""
    if raw is None:
        return []
    if isinstance(raw, str):
        tokens = re.split(r"[,\n]+", raw)
    else:
        tokens = []
        for entry in raw:
            if isinstance(entry, str):
                tokens.extend(re.split(r"[,\n]+", entry))
            elif entry is not None:
                tokens.append(str(entry))

    seen: set[str] = set()
    models: list[str] = []
    for token in tokens:
        cleaned = normalize_model_name(token)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            models.append(cleaned)
    return models


def format_model_fallbacks(models: str | Sequence[str] | None) -> str:
    """Serialize ordered fallback models into a normalized comma-separated string."""
    return ",".join(parse_model_fallbacks(models))


def parse_bool_setting(value: Any, default: bool = False) -> bool:
    """Parse boolean runtime setting values from bool, int, or SQLite/env strings."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables, `.env`, and SQLite `app_settings`."""

    model_config = SettingsConfigDict(
        env_file=get_env_file_path(),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_api_keys: str = Field(
        default="",
        validation_alias=AliasChoices("GEMINI_API_KEYS", "gemini_api_keys"),
    )
    model_fast: str = Field(
        default=DEFAULT_MODEL_FAST,
        validation_alias=AliasChoices("MODEL_FAST", "model_fast"),
    )
    model_smart: str = Field(
        default=DEFAULT_MODEL_SMART,
        validation_alias=AliasChoices("MODEL_SMART", "model_smart"),
    )
    model_data_code: str = Field(
        default=DEFAULT_MODEL_DATA_CODE,
        validation_alias=AliasChoices("MODEL_DATA_CODE", "model_data_code"),
    )
    model_prose_writer: str = Field(
        default=DEFAULT_MODEL_PROSE_WRITER,
        validation_alias=AliasChoices("MODEL_PROSE_WRITER", "model_prose_writer"),
    )
    prose_writer_base_url: str = Field(
        default="",
        validation_alias=AliasChoices("PROSE_WRITER_BASE_URL", "prose_writer_base_url"),
    )
    prose_writer_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("PROSE_WRITER_API_KEY", "prose_writer_api_key"),
    )
    model_fallbacks: str = Field(
        default=DEFAULT_MODEL_FALLBACKS,
        validation_alias=AliasChoices(
            "MODEL_FALLBACKS", "MODEL_FALLBACK", "model_fallbacks"
        ),
    )

    min_request_interval_sec: float = Field(
        default=DEFAULT_MIN_REQUEST_INTERVAL_SEC,
        ge=0.0,
        validation_alias=AliasChoices(
            "MIN_REQUEST_INTERVAL_SEC", "min_request_interval_sec"
        ),
    )

    openai_compat_base_url: str = Field(
        default="",
        validation_alias=AliasChoices(
            "OPENAI_COMPAT_BASE_URL", "openai_compat_base_url"
        ),
    )
    openai_compat_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("OPENAI_COMPAT_API_KEY", "openai_compat_api_key"),
    )
    openai_compat_model: str = Field(
        default="",
        validation_alias=AliasChoices("OPENAI_COMPAT_MODEL", "openai_compat_model"),
    )

    nine_router_base_url: str = Field(
        default=DEFAULT_NINE_ROUTER_BASE_URL,
        validation_alias=AliasChoices("NINE_ROUTER_BASE_URL", "nine_router_base_url"),
    )
    nine_router_api_key: str = Field(
        default=DEFAULT_NINE_ROUTER_API_KEY,
        validation_alias=AliasChoices("NINE_ROUTER_API_KEY", "nine_router_api_key"),
    )
    hermes_prose_model: str = Field(
        default=DEFAULT_HERMES_PROSE_MODEL,
        validation_alias=AliasChoices("HERMES_PROSE_MODEL", "hermes_prose_model"),
    )
    use_9router_for_prose: bool = Field(
        default=DEFAULT_USE_9ROUTER_FOR_PROSE,
        validation_alias=AliasChoices(
            "USE_9ROUTER_FOR_PROSE", "use_9router_for_prose"
        ),
    )

    host: str = Field(default="127.0.0.1", alias="HOST")
    port: int = Field(default=8000, alias="PORT")

    base_dir: Path = Field(default_factory=get_default_data_dir)
    bundle_dir: Path = Field(default_factory=get_bundle_root)
    workspaces_dir: Path = Field(
        default_factory=lambda: get_default_data_dir() / "workspaces",
        alias="WORKSPACES_DIR",
    )
    runs_dir: Path = Field(
        default_factory=lambda: get_default_data_dir() / "runs",
        alias="RUNS_DIR",
    )
    skills_dir: Path = Field(
        default_factory=lambda: get_default_data_dir() / "skills",
        alias="SKILLS_DIR",
    )
    database_path: Path = Field(
        default_factory=lambda: get_default_data_dir() / "workspaces" / "scholar_agent.db",
        alias="DATABASE_PATH",
    )
    secrets_dir: Path = Field(
        default_factory=lambda: get_default_data_dir() / ".secrets",
        alias="SECRETS_DIR",
    )

    min_extracted_image_width: int = Field(default=150)
    min_extracted_image_height: int = Field(default=150)

    _explicit_init_keys: set[str] = PrivateAttr(default_factory=set)

    def __init__(self, **values: Any) -> None:
        super().__init__(**values)
        self._explicit_init_keys = {k.lower() for k in values.keys()}

    def resolve_path(self, path: Path) -> Path:
        """Resolve relative configuration paths against the repository root."""
        return path if path.is_absolute() else (self.base_dir / path).resolve()

    @property
    def resolved_gemini_api_keys(self) -> list[str]:
        """Return ordered, deduplicated Gemini API keys (`GEMINI_API_KEYS` + backward-compatible `GEMINI_API_KEY`)."""
        # If caller explicitly passed `GEMINI_API_KEY=""` without also passing `GEMINI_API_KEYS`,
        # treat Gemini as explicitly unconfigured instead of silently leaking `.env` keys.
        if (
            "gemini_api_key" in self._explicit_init_keys
            and not (self.gemini_api_key or "").strip()
            and "gemini_api_keys" not in self._explicit_init_keys
        ):
            return []
        combined = parse_api_keys(self.gemini_api_keys)
        for key in parse_api_keys(self.gemini_api_key):
            if key not in combined:
                combined.append(key)
        return combined

    def _is_explicitly_unconfigured_gemini_only(self) -> bool:
        return (
            "gemini_api_key" in self._explicit_init_keys
            and not (self.gemini_api_key or "").strip()
            and "gemini_api_keys" not in self._explicit_init_keys
            and "openai_compat_api_key" not in self._explicit_init_keys
            and "prose_writer_api_key" not in self._explicit_init_keys
        )

    @property
    def has_openai_compat_fallback(self) -> bool:
        """Return True when an optional OpenAI-compatible fallback API key is configured."""
        if self._is_explicitly_unconfigured_gemini_only():
            return False
        return bool(self.openai_compat_api_key.strip())

    @property
    def resolved_openai_compat_base_url(self) -> str:
        """Return normalized OpenAI-compatible base URL (no trailing slash)."""
        raw = self.openai_compat_base_url.strip() or DEFAULT_OPENAI_COMPAT_BASE_URL
        return raw.rstrip("/")

    @property
    def resolved_openai_compat_model(self) -> str:
        """Return OpenAI-compatible fallback model identifier."""
        return self.openai_compat_model.strip() or DEFAULT_OPENAI_COMPAT_MODEL

    @property
    def resolved_model_data_code(self) -> str:
        """Return the active Gemini model for data extraction, JSON planning, and Python quant code."""
        explicit = normalize_model_name(self.model_data_code)
        if "model_data_code" in self._explicit_init_keys and explicit:
            return explicit
        if explicit and explicit != DEFAULT_MODEL_DATA_CODE:
            return explicit
        fast = normalize_model_name(self.model_fast)
        if "model_fast" in self._explicit_init_keys and fast:
            return fast
        return explicit or fast or DEFAULT_MODEL_DATA_CODE

    @property
    def resolved_nine_router_base_url(self) -> str:
        """Return normalized 9Router OpenAI-compatible base URL (no trailing slash)."""
        raw = (self.nine_router_base_url or "").strip() or DEFAULT_NINE_ROUTER_BASE_URL
        return raw.rstrip("/")

    @property
    def resolved_nine_router_api_key(self) -> str:
        """Return active 9Router API key/token."""
        return (self.nine_router_api_key or "").strip() or DEFAULT_NINE_ROUTER_API_KEY

    @property
    def resolved_hermes_prose_model(self) -> str:
        """Return active Hermes model identifier routed through 9Router."""
        return (self.hermes_prose_model or "").strip() or DEFAULT_HERMES_PROSE_MODEL

    @property
    def has_explicit_9router_config(self) -> bool:
        """Return True when 9Router settings were explicitly provided via init, env, or SQLite override."""
        return bool(self._explicit_init_keys & _NINE_ROUTER_INIT_KEYS)

    @property
    def is_9router_prose_active(self) -> bool:
        """Return True when prose/debate/critic/humanizer tasks should route via 9Router (Hermes)."""
        if not bool(self.use_9router_for_prose):
            return False
        if not self.resolved_nine_router_base_url or not self.resolved_hermes_prose_model:
            return False
        # Preserve explicit legacy external prose_writer configs when 9Router was not explicitly toggled.
        if (
            self.has_external_prose_writer
            and not self.has_explicit_9router_config
        ):
            return False
        return True

    @property
    def resolved_prose_writer_api_key(self) -> str:
        """Return the API key used for external OpenAI-compatible Prose Writer routing."""
        if self._is_explicitly_unconfigured_gemini_only():
            return ""
        return (self.prose_writer_api_key or "").strip() or (
            self.openai_compat_api_key or ""
        ).strip()

    @property
    def resolved_prose_writer_base_url(self) -> str:
        """Return the normalized base URL for external OpenAI-compatible Prose Writer routing."""
        raw = (
            (self.prose_writer_base_url or "").strip()
            or (self.openai_compat_base_url or "").strip()
            or DEFAULT_OPENAI_COMPAT_BASE_URL
        )
        return raw.rstrip("/")

    @property
    def has_external_prose_writer(self) -> bool:
        """Return True when Prose Writer tasks should route to an external OpenAI-compatible LLM."""
        api_key = self.resolved_prose_writer_api_key
        if not api_key:
            return False
        explicit_prose = (self.model_prose_writer or "").strip()
        if explicit_prose:
            return not is_gemini_model_name(explicit_prose)
        if (self.prose_writer_api_key or "").strip():
            return True
        return False

    @property
    def resolved_model_prose_writer(self) -> str:
        """Return the active model name for prose writing, dialectical debate, critic, and humanizer."""
        explicit = (self.model_prose_writer or "").strip()
        if explicit:
            if is_gemini_model_name(explicit):
                return normalize_model_name(explicit)
            if self.resolved_prose_writer_api_key:
                return explicit
            # External model specified without an external key -> graceful fallback to Gemini
            return (
                normalize_model_name(self.model_smart) or self.resolved_model_data_code
            )
        if (self.prose_writer_api_key or "").strip():
            return self.resolved_openai_compat_model
        return normalize_model_name(self.model_smart) or self.resolved_model_data_code

    @property
    def prose_writer_active_provider(
        self,
    ) -> Literal["9router", "openai_compat", "gemini"]:
        """Return whether Prose Writer routes to 9Router (Hermes), external OpenAI-compat API, or Gemini."""
        if self.is_9router_prose_active:
            return "9router"
        return "openai_compat" if self.has_external_prose_writer else "gemini"

    @property
    def resolved_workspaces_dir(self) -> Path:
        return self.resolve_path(self.workspaces_dir)

    @property
    def resolved_runs_dir(self) -> Path:
        return self.resolve_path(self.runs_dir)

    @property
    def resolved_skills_dir(self) -> Path:
        return self.resolve_path(self.skills_dir)

    @property
    def _asset_root(self) -> Path:
        """Return root directory for static read-only assets (respecting explicit `base_dir` overrides in tests)."""
        if "bundle_dir" in self._explicit_init_keys:
            return self.bundle_dir
        if "base_dir" in self._explicit_init_keys:
            return self.base_dir
        return self.bundle_dir

    @property
    def agents_md_path(self) -> Path:
        return self._asset_root / "AGENTS.md"

    @property
    def resolved_database_path(self) -> Path:
        return self.resolve_path(self.database_path)

    @property
    def resolved_secrets_dir(self) -> Path:
        return self.resolve_path(self.secrets_dir)

    @property
    def google_credentials_path(self) -> Path:
        return self.resolved_secrets_dir / "google_credentials.json"

    @property
    def google_token_path(self) -> Path:
        return self.resolved_secrets_dir / "google_token.json"

    @property
    def templates_dir(self) -> Path:
        return self._asset_root / "templates"

    @property
    def authoring_skill_path(self) -> Path:
        return self.templates_dir / "authoring_skill.md"

    @property
    def economics_skill_path(self) -> Path:
        return self.templates_dir / "economics_skill.md"

    @property
    def humanizer_skill_path(self) -> Path:
        return self.templates_dir / "humanizer_skill.md"

    @property
    def theorems_lua_filter_path(self) -> Path:
        return self.templates_dir / "academic_theorems.lua"

    @property
    def csl_dir(self) -> Path:
        return self.templates_dir / "csl"

    @property
    def static_dir(self) -> Path:
        return self._asset_root / "static"

    @property
    def fallback_models(self) -> list[str]:
        """Return ordered fallback model names parsed from `MODEL_FALLBACKS`."""
        return parse_model_fallbacks(self.model_fallbacks)

    def get_model_name(self, tier: ModelTier) -> str:
        """Route tasks across `data_code` (`MODEL_DATA_CODE`), `prose_writer` (`MODEL_PROSE_WRITER`), `fast`, and `smart`."""
        if tier == "data_code":
            return self.resolved_model_data_code
        if tier == "prose_writer":
            return self.resolved_model_prose_writer
        raw = self.model_fast if tier == "fast" else self.model_smart
        return normalize_model_name(raw)

    def get_fallback_models(self, current_model: str | None = None) -> list[str]:
        """Return ordered fallback model names from `MODEL_FALLBACKS`, excluding `current_model`."""
        normalized_current = (
            normalize_model_name(current_model) if current_model else None
        )
        candidates: list[str] = []
        for name in parse_model_fallbacks(self.model_fallbacks):
            if normalized_current and name == normalized_current:
                continue
            candidates.append(name)
        return candidates

    def get_fallback_model(self, current_model: str) -> str | None:
        """Return the first configured `MODEL_FALLBACKS` entry distinct from `current_model`, or None."""
        candidates = self.get_fallback_models(current_model=current_model)
        return candidates[0] if candidates else None

    def get_model_config_dict(self) -> dict[str, Any]:
        """Return a clean JSON-serializable snapshot of active runtime model routing settings."""
        fast = normalize_model_name(self.model_fast)
        smart = normalize_model_name(self.model_smart)
        data_code = self.resolved_model_data_code
        prose_writer_raw = (self.model_prose_writer or "").strip()
        prose_writer_effective = (
            self.resolved_hermes_prose_model
            if self.is_9router_prose_active
            else self.resolved_model_prose_writer
        )
        fallbacks = parse_model_fallbacks(self.model_fallbacks)
        prose_api_key = self.resolved_prose_writer_api_key
        nine_router_key = self.resolved_nine_router_api_key
        return {
            "model_fast": fast,
            "model_smart": smart,
            "model_data_code": data_code,
            "model_prose_writer": prose_writer_raw,
            "model_prose_writer_effective": prose_writer_effective,
            "prose_writer_base_url": (
                (self.prose_writer_base_url or "").strip()
                or (self.openai_compat_base_url or "").strip()
            ),
            "prose_writer_api_key_configured": bool(prose_api_key),
            "prose_writer_api_key_masked": (
                mask_api_key(prose_api_key) if prose_api_key else ""
            ),
            "prose_writer_provider": self.prose_writer_active_provider,
            "prose_writer_active_provider": self.prose_writer_active_provider,
            "nine_router_base_url": self.resolved_nine_router_base_url,
            "nine_router_api_key": nine_router_key,
            "nine_router_api_key_configured": bool(nine_router_key),
            "nine_router_api_key_masked": (
                mask_api_key(nine_router_key) if nine_router_key else ""
            ),
            "hermes_prose_model": self.resolved_hermes_prose_model,
            "use_9router_for_prose": bool(self.use_9router_for_prose),
            "model_fallbacks": fallbacks,
            "model_fallbacks_csv": ",".join(fallbacks),
        }

    def apply_model_overrides(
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
    ) -> dict[str, Any]:
        """Mutate runtime model routing settings in-place so active services adopt them immediately."""
        if model_data_code is not None:
            cleaned_dc = normalize_model_name(model_data_code)
            if cleaned_dc:
                self.model_data_code = cleaned_dc
                self._explicit_init_keys.add("model_data_code")
                if model_fast is None:
                    self.model_fast = cleaned_dc
        if model_fast is not None:
            cleaned_fast = normalize_model_name(model_fast)
            if cleaned_fast:
                self.model_fast = cleaned_fast
                self._explicit_init_keys.add("model_fast")
                if model_data_code is None:
                    self.model_data_code = cleaned_fast
        if model_smart is not None:
            cleaned_smart = normalize_model_name(model_smart)
            if cleaned_smart:
                self.model_smart = cleaned_smart
        if model_prose_writer is not None:
            cleaned_pw = model_prose_writer.strip()
            self.model_prose_writer = (
                normalize_model_name(cleaned_pw)
                if cleaned_pw and is_gemini_model_name(cleaned_pw)
                else cleaned_pw
            )
        if prose_writer_base_url is not None:
            self.prose_writer_base_url = prose_writer_base_url.strip()
        if prose_writer_api_key is not None:
            cleaned_pw_key = prose_writer_api_key.strip()
            if cleaned_pw_key:
                self.prose_writer_api_key = cleaned_pw_key
                self._explicit_init_keys.add("prose_writer_api_key")
        if nine_router_base_url is not None:
            cleaned_nr_url = nine_router_base_url.strip()
            if cleaned_nr_url:
                self.nine_router_base_url = cleaned_nr_url.rstrip("/")
                self._explicit_init_keys.add("nine_router_base_url")
        if nine_router_api_key is not None:
            cleaned_nr_key = nine_router_api_key.strip()
            if cleaned_nr_key:
                self.nine_router_api_key = cleaned_nr_key
                self._explicit_init_keys.add("nine_router_api_key")
        if hermes_prose_model is not None:
            cleaned_hermes = hermes_prose_model.strip()
            if cleaned_hermes:
                self.hermes_prose_model = cleaned_hermes
                self._explicit_init_keys.add("hermes_prose_model")
        if use_9router_for_prose is not None:
            self.use_9router_for_prose = parse_bool_setting(
                use_9router_for_prose, default=self.use_9router_for_prose
            )
            self._explicit_init_keys.add("use_9router_for_prose")
        if model_fallbacks is not None:
            self.model_fallbacks = format_model_fallbacks(model_fallbacks)
        return self.get_model_config_dict()

    def apply_api_key_overrides(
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
        override_empty: bool = False,
    ) -> dict[str, Any]:
        """Mutate runtime API key and 9Router settings in-place (SQLite takes precedence over `.env`)."""
        preserved_non_key_flags = self._explicit_init_keys & (
            _NINE_ROUTER_INIT_KEYS | {"model_data_code", "model_fast"}
        )
        self._explicit_init_keys.clear()
        self._explicit_init_keys.update(preserved_non_key_flags)
        if gemini_api_keys is not None:
            parsed_keys = parse_api_keys(gemini_api_keys)
            if parsed_keys:
                self.gemini_api_keys = ",".join(parsed_keys)
                self.gemini_api_key = ""
            elif override_empty:
                self.gemini_api_keys = ""
                self.gemini_api_key = ""
        if openai_compat_base_url is not None:
            cleaned_url = openai_compat_base_url.strip()
            if cleaned_url or override_empty:
                self.openai_compat_base_url = cleaned_url
        if openai_compat_api_key is not None:
            cleaned_oa_key = openai_compat_api_key.strip()
            if cleaned_oa_key or override_empty:
                self.openai_compat_api_key = cleaned_oa_key
        if openai_compat_model is not None:
            cleaned_oa_model = openai_compat_model.strip()
            if cleaned_oa_model or override_empty:
                self.openai_compat_model = cleaned_oa_model
        if prose_writer_base_url is not None:
            cleaned_pw_url = prose_writer_base_url.strip()
            if cleaned_pw_url or override_empty:
                self.prose_writer_base_url = cleaned_pw_url
        if prose_writer_api_key is not None:
            cleaned_pw_key = prose_writer_api_key.strip()
            if cleaned_pw_key or override_empty:
                self.prose_writer_api_key = cleaned_pw_key
        if nine_router_base_url is not None:
            cleaned_nr_url = nine_router_base_url.strip()
            if cleaned_nr_url:
                self.nine_router_base_url = cleaned_nr_url.rstrip("/")
                self._explicit_init_keys.add("nine_router_base_url")
            elif override_empty:
                self.nine_router_base_url = DEFAULT_NINE_ROUTER_BASE_URL
        if nine_router_api_key is not None:
            cleaned_nr_key = nine_router_api_key.strip()
            if cleaned_nr_key:
                self.nine_router_api_key = cleaned_nr_key
                self._explicit_init_keys.add("nine_router_api_key")
            elif override_empty:
                self.nine_router_api_key = DEFAULT_NINE_ROUTER_API_KEY
        if hermes_prose_model is not None:
            cleaned_hermes = hermes_prose_model.strip()
            if cleaned_hermes:
                self.hermes_prose_model = cleaned_hermes
                self._explicit_init_keys.add("hermes_prose_model")
            elif override_empty:
                self.hermes_prose_model = DEFAULT_HERMES_PROSE_MODEL
        if use_9router_for_prose is not None:
            self.use_9router_for_prose = parse_bool_setting(
                use_9router_for_prose, default=self.use_9router_for_prose
            )
            self._explicit_init_keys.add("use_9router_for_prose")
        return self.get_api_key_status_dict()

    def get_api_key_status_dict(
        self,
        *,
        sqlite_overrides: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Return safe status metadata for configured API keys and 9Router settings (never exposing raw Gemini/OpenAI secrets)."""
        gemini_keys = self.resolved_gemini_api_keys
        has_gemini = bool(gemini_keys)
        has_openai = self.has_openai_compat_fallback
        has_prose_key = bool(self.resolved_prose_writer_api_key)
        configured = has_gemini or has_openai or has_prose_key

        sqlite_has_keys = bool(
            sqlite_overrides
            and (
                parse_api_keys(sqlite_overrides.get("gemini_api_keys"))
                or (sqlite_overrides.get("openai_compat_api_key") or "").strip()
                or (sqlite_overrides.get("prose_writer_api_key") or "").strip()
            )
        )
        if sqlite_has_keys:
            source = "sqlite"
        elif configured:
            source = "env"
        else:
            source = "none"

        nine_router_key = self.resolved_nine_router_api_key
        return {
            "configured": configured,
            "gemini_configured": has_gemini,
            "gemini_key_count": len(gemini_keys),
            "gemini_keys_masked": [mask_api_key(k) for k in gemini_keys],
            "model_data_code": self.resolved_model_data_code,
            "openai_compat_configured": has_openai,
            "openai_compat_base_url": self.openai_compat_base_url.strip(),
            "openai_compat_model": self.openai_compat_model.strip(),
            "openai_compat_api_key_masked": (
                mask_api_key(self.openai_compat_api_key) if has_openai else ""
            ),
            "prose_writer_configured": self.has_external_prose_writer
            or self.is_9router_prose_active,
            "prose_writer_provider": self.prose_writer_active_provider,
            "prose_writer_active_provider": self.prose_writer_active_provider,
            "prose_writer_base_url": (
                (self.prose_writer_base_url or "").strip()
                or (self.openai_compat_base_url or "").strip()
            ),
            "prose_writer_api_key_masked": (
                mask_api_key(self.resolved_prose_writer_api_key)
                if has_prose_key
                else ""
            ),
            "nine_router_base_url": self.resolved_nine_router_base_url,
            "nine_router_api_key": nine_router_key,
            "nine_router_api_key_configured": bool(nine_router_key),
            "nine_router_api_key_masked": (
                mask_api_key(nine_router_key) if nine_router_key else ""
            ),
            "hermes_prose_model": self.resolved_hermes_prose_model,
            "use_9router_for_prose": bool(self.use_9router_for_prose),
            "source": source,
        }


_YAML_FRONTMATTER_RE = re.compile(r"\A---\r?\n.*?\r?\n---\r?\n?", re.DOTALL)


def load_authoring_skill(
    skill_path: Path | None = None,
    settings: Settings | None = None,
    *,
    strip_frontmatter: bool = True,
) -> str:
    """Load `templates/authoring_skill.md` as UTF-8 text (empty string if missing)."""
    resolved = skill_path or (
        settings.authoring_skill_path
        if settings is not None
        else get_settings().authoring_skill_path
    )
    if not resolved.is_file():
        return ""
    raw = resolved.read_text(encoding="utf-8")
    if strip_frontmatter:
        raw = _YAML_FRONTMATTER_RE.sub("", raw, count=1)
    return raw.strip()


def load_economics_skill(
    skill_path: Path | None = None,
    settings: Settings | None = None,
    *,
    strip_frontmatter: bool = True,
) -> str:
    """Load `templates/economics_skill.md` as UTF-8 text (empty string if missing)."""
    resolved = skill_path or (
        settings.economics_skill_path
        if settings is not None
        else get_settings().economics_skill_path
    )
    if not resolved.is_file():
        return ""
    raw = resolved.read_text(encoding="utf-8")
    if strip_frontmatter:
        raw = _YAML_FRONTMATTER_RE.sub("", raw, count=1)
    return raw.strip()


def load_humanizer_skill(
    skill_path: Path | None = None,
    settings: Settings | None = None,
    *,
    strip_frontmatter: bool = True,
) -> str:
    """Load `templates/humanizer_skill.md` as UTF-8 text (empty string if missing)."""
    resolved = skill_path or (
        settings.humanizer_skill_path
        if settings is not None
        else get_settings().humanizer_skill_path
    )
    if not resolved.is_file():
        return ""
    raw = resolved.read_text(encoding="utf-8")
    if strip_frontmatter:
        raw = _YAML_FRONTMATTER_RE.sub("", raw, count=1)
    return raw.strip()


def load_domain_skill(
    domain_mode: str = "economics_business",
    settings: Settings | None = None,
    *,
    strip_frontmatter: bool = True,
) -> str:
    """Load the authoring skill ruleset matching `ProfessorProfile.domain_mode`."""
    normalized = (domain_mode or "economics_business").strip().lower()
    if normalized == "stem_math":
        return load_authoring_skill(
            settings=settings, strip_frontmatter=strip_frontmatter
        )
    if normalized == "economics_business":
        return load_economics_skill(
            settings=settings, strip_frontmatter=strip_frontmatter
        )
    return GENERAL_ACADEMIC_SKILL_TEXT.strip()


@dataclass(frozen=True, slots=True)
class WorkspacePaths:
    """Resolved directory and artifact paths for a single essay project."""

    root: Path
    inputs: Path
    assets: Path
    assets_extracted: Path
    assets_downloaded: Path
    assets_generated: Path
    assets_custom: Path
    state: Path
    drafts: Path
    output: Path
    references_bib: Path

    @property
    def professor_profile_json(self) -> Path:
        return self.state / "professor_profile.json"

    @property
    def asset_catalog_json(self) -> Path:
        return self.state / "asset_catalog.json"

    @property
    def tabular_summaries_json(self) -> Path:
        return self.state / "tabular_summaries.json"

    @property
    def extracted_tables_json(self) -> Path:
        return self.state / "extracted_tables.json"

    @property
    def quant_results_json(self) -> Path:
        return self.state / "quant_results.json"

    @property
    def source_metadata_json(self) -> Path:
        return self.state / "source_metadata.json"

    @property
    def execution_plan_json(self) -> Path:
        return self.state / "execution_plan.json"

    @property
    def research_notes_json(self) -> Path:
        return self.state / "research_notes.json"

    @property
    def outline_json(self) -> Path:
        return self.state / "outline.json"

    @property
    def critic_logs_json(self) -> Path:
        return self.state / "critic_logs.json"

    @property
    def final_essay_md(self) -> Path:
        return self.output / "final_essay.md"

    @property
    def final_essay_typ(self) -> Path:
        return self.output / "final_essay.typ"

    @property
    def final_essay_pdf(self) -> Path:
        return self.output / "final_essay.pdf"

    @property
    def final_essay_tex(self) -> Path:
        return self.output / "final_essay.tex"

    @property
    def latex_overleaf_zip(self) -> Path:
        return self.output / "latex_overleaf_bundle.zip"

    @property
    def final_essay_docx(self) -> Path:
        return self.output / "final_essay.docx"

    @property
    def final_essay_latex_pdf(self) -> Path:
        return self.output / "final_essay_latex.pdf"


def slugify(text: str, max_length: int = 64) -> str:
    """Convert Unicode/Vietnamese text into a safe lowercase filesystem slug."""
    normalized = text.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFKD", normalized)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text).strip("-")
    slug = slug[:max_length].strip("-")
    return slug or "essay-project"


def get_workspace_paths(
    project_slug: str,
    workspaces_dir: Path | None = None,
) -> WorkspacePaths:
    """Return all standard Section 5 paths for a project workspace."""
    base = (
        workspaces_dir
        if workspaces_dir is not None
        else get_settings().resolved_workspaces_dir
    )
    root = base / project_slug
    assets = root / "assets"
    return WorkspacePaths(
        root=root,
        inputs=root / "inputs",
        assets=assets,
        assets_extracted=assets / "extracted",
        assets_downloaded=assets / "downloaded",
        assets_generated=assets / "generated",
        assets_custom=assets / "custom",
        state=root / "state",
        drafts=root / "drafts",
        output=root / "output",
        references_bib=root / "references.bib",
    )


def init_project_workspace(
    project_slug: str,
    workspaces_dir: Path | None = None,
) -> WorkspacePaths:
    """Create the complete Section 5 workspace directory structure for a project."""
    paths = get_workspace_paths(project_slug, workspaces_dir=workspaces_dir)
    for directory in (
        paths.root,
        paths.inputs,
        paths.assets,
        paths.assets_extracted,
        paths.assets_downloaded,
        paths.assets_generated,
        paths.assets_custom,
        paths.state,
        paths.drafts,
        paths.output,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    if not paths.references_bib.exists():
        paths.references_bib.write_text("", encoding="utf-8")

    return paths


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton `Settings` instance."""
    return Settings()
