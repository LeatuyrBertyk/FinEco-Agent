"""Google GenAI LLM client wrapper with MODEL_FAST/MODEL_SMART/MODEL_FALLBACKS routing, multi-key rotation, request pacing, Gemini 3/4 compatibility, OpenAI-compatible fallback, dynamic model discovery, and Pydantic structured outputs."""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import logging
import random
import re
import time
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal, Protocol, TypeVar, runtime_checkable

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, ValidationError

from app.config import (
    ModelTier,
    Settings,
    TaskRole,
    get_settings,
    is_gemini_model_name,
    normalize_model_name,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

ThinkingLevelName = Literal["LOW", "MEDIUM", "HIGH"]

RETRYABLE_HTTP_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
OVERLOAD_HTTP_STATUS_CODES = frozenset({429, 503, 504})
MODEL_LIST_CACHE_TTL_SECONDS = 600.0
DEFAULT_KEY_COOLDOWN_SECONDS = 30.0
DEFAULT_HTTPX_TIMEOUT = httpx.Timeout(connect=10.0, read=55.0, write=15.0, pool=10.0)
FAILOVER_MAX_RETRIES = 2
FAILOVER_BACKOFF_SCHEDULE: tuple[float, ...] = (2.0, 5.0)

PROSE_WRITER_SCHEMA_NAMES = frozenset(
    {
        "WriterDraftPayload",
        "CriticAuditPayload",
        "DialecticalDebatePayload",
    }
)

DATA_CODE_SCHEMA_NAMES = frozenset(
    {
        "QuantScriptPayload",
        "ExecutionPlan",
        "Outline",
        "ChapterSkeletonPlan",
        "ChapterDecompositionPayload",
        "BatchSourceVerificationPayload",
    }
)

_PROSE_INSTRUCTION_HINTS = (
    "humanizer",
    "academic copy-editor",
    "academic essay writer",
    "dialectical",
    "bull analyst",
    "bear & risk analyst",
    "professor grading",
)

_MODEL_UNAVAILABLE_PHRASES: tuple[str, ...] = (
    "not_found",
    "is not found for api version",
    "not supported for generatecontent",
    "unsupported model",
    "model not found",
    "model is not available",
    "no longer available",
    "has been deprecated",
    "is deprecated",
    "deprecated model",
    "has been retired",
    "discontinued",
)

# Non-text / specialized / retired Gemini models that cannot run FinEco Agent's text+JSON pipeline
_NON_TEXT_GEMINI_TOKENS: tuple[str, ...] = (
    "image",
    "tts",
    "audio",
    "live",
    "robotics",
    "computer-use",
    "embedding",
    "aqa",
    "tuning",
    "learnlm",
    "veo",
    "imagen",
    "lyria",
    "chirp",
    "deep-research",
    "customtools",
    "vision",
    "bisociative",
)

_LEGACY_RETIRED_GEMINI_PREFIXES: tuple[str, ...] = (
    "gemini-1.0",
    "gemini-1.5",
)

_ZERO_QUOTA_PHRASES: tuple[str, ...] = (
    "limit: 0",
    "limit=0",
    "quota_limit_value: 0",
    "quota_limit_value=0",
    "not available on the free tier",
    "requires billing",
    "enable billing",
    "not enabled for your",
    "does not have access to",
)

_MODEL_PROBE_TIMEOUT_SECONDS = 8.0
_MODEL_PROBE_MAX_CONCURRENCY = 5

# Separate retry policies:
# 1) Transient network / API overload (503 UNAVAILABLE, 429 RESOURCE_EXHAUSTED, timeout)
DEFAULT_TRANSIENT_MAX_ATTEMPTS = 6
DEFAULT_TRANSIENT_BACKOFF_SCHEDULE: tuple[float, ...] = (4.0, 8.0, 16.0, 30.0, 45.0)
DEFAULT_FALLBACK_AFTER_FAILURES = 3

# 2) Schema / structured output parse errors
DEFAULT_SCHEMA_MAX_RETRIES = 3
DEFAULT_SCHEMA_BASE_DELAY_SECONDS = 1.0
DEFAULT_SCHEMA_MAX_DELAY_SECONDS = 10.0

DEFAULT_TIMEOUT_SECONDS = 70.0

# Legacy constants preserved for backward compatibility
DEFAULT_MAX_RETRIES = DEFAULT_SCHEMA_MAX_RETRIES
DEFAULT_BASE_DELAY_SECONDS = DEFAULT_SCHEMA_BASE_DELAY_SECONDS
DEFAULT_MAX_DELAY_SECONDS = DEFAULT_TRANSIENT_BACKOFF_SCHEDULE[-1]

_JSON_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n(.*?)\n\s*```\s*$",
    flags=re.IGNORECASE | re.DOTALL,
)
_GEMINI_VERSION_RE = re.compile(r"^gemini-(\d+)(?:\.(\d+))?", flags=re.IGNORECASE)

SleepFn = Callable[[float], Awaitable[None]]
ClockFn = Callable[[], float]
LogLevel = Literal["info", "warning", "error"]
RetryLogCallback = Callable[[str, LogLevel], None]
ClientFactory = Callable[[str], Any]

_retry_log_callback_var: ContextVar[RetryLogCallback | None] = ContextVar(
    "scholaragent_llm_retry_log_callback",
    default=None,
)


@contextmanager
def bind_llm_retry_logger(callback: RetryLogCallback | None) -> Iterator[None]:
    """Bind a task-scoped callback so `LLMClient` emits SSE `log_message` events while waiting on retries."""
    token = _retry_log_callback_var.set(callback)
    try:
        yield
    finally:
        _retry_log_callback_var.reset(token)


class LLMError(RuntimeError):
    """Base exception raised by `LLMClient`."""


class LLMConfigurationError(LLMError):
    """Raised when Gemini credentials or client configuration are missing/invalid."""


class LLMModelUnavailableError(LLMError):
    """Raised when a model (and all configured fallbacks) are 404/unsupported/discontinued."""


class LLMTransientError(LLMError):
    """Raised when transient network/API errors persist after exhausting retries."""


class LLMStructuredOutputError(LLMError):
    """Raised when the model output cannot be parsed into the requested Pydantic schema."""


@runtime_checkable
class LLMClientProtocol(Protocol):
    """Minimal async interface required by all FinEco Agent agents."""

    def resolve_model(self, tier: ModelTier) -> str:
        """Return the concrete Gemini model name configured for `tier`."""
        ...

    async def generate_structured(
        self,
        contents: str | Sequence[Any],
        response_schema: type[T],
        *,
        tier: ModelTier = "smart",
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> T:
        """Generate a validated Pydantic instance using Structured Outputs."""
        ...

    async def generate_text(
        self,
        contents: str | Sequence[Any],
        *,
        tier: ModelTier = "fast",
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        """Generate plain UTF-8 text output."""
        ...


def _supports_kwarg(fn: Any, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg_name:
            return True
    return False


async def call_llm_structured(
    llm: LLMClientProtocol,
    contents: str | Sequence[Any],
    response_schema: type[T],
    *,
    tier: ModelTier = "smart",
    task_role: TaskRole | None = None,
    system_instruction: str | None = None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
) -> T:
    """Invoke `llm.generate_structured` passing optional kwargs only when supported by the target client."""
    target = llm.generate_structured
    kwargs: dict[str, Any] = {"tier": tier}
    if system_instruction is not None or _supports_kwarg(target, "system_instruction"):
        if _supports_kwarg(target, "system_instruction"):
            kwargs["system_instruction"] = system_instruction
    if temperature is not None and _supports_kwarg(target, "temperature"):
        kwargs["temperature"] = temperature
    if max_output_tokens is not None and _supports_kwarg(target, "max_output_tokens"):
        kwargs["max_output_tokens"] = max_output_tokens
    if task_role is not None and _supports_kwarg(target, "task_role"):
        kwargs["task_role"] = task_role
    return await target(
        contents=contents,
        response_schema=response_schema,
        **kwargs,
    )


async def call_llm_text(
    llm: LLMClientProtocol,
    contents: str | Sequence[Any],
    *,
    tier: ModelTier = "fast",
    task_role: TaskRole | None = None,
    system_instruction: str | None = None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
) -> str:
    """Invoke `llm.generate_text` passing optional kwargs only when supported by the target client."""
    target = llm.generate_text
    kwargs: dict[str, Any] = {"tier": tier}
    if system_instruction is not None and _supports_kwarg(target, "system_instruction"):
        kwargs["system_instruction"] = system_instruction
    if temperature is not None and _supports_kwarg(target, "temperature"):
        kwargs["temperature"] = temperature
    if max_output_tokens is not None and _supports_kwarg(target, "max_output_tokens"):
        kwargs["max_output_tokens"] = max_output_tokens
    if task_role is not None and _supports_kwarg(target, "task_role"):
        kwargs["task_role"] = task_role
    return await target(contents, **kwargs)


def is_gemini_3_or_4_model(model_name: str) -> bool:
    """Return True if `model_name` belongs to the Gemini 3 or Gemini 4 family (e.g. `gemini-3.8-flash`, `gemini-4-hydrogen`)."""
    cleaned = normalize_model_name(model_name).lower()
    match = _GEMINI_VERSION_RE.match(cleaned)
    if not match:
        return False
    major = int(match.group(1))
    return major >= 3


def resolve_thinking_level(
    *,
    tier: ModelTier,
    response_schema: type[BaseModel] | None = None,
    explicit: ThinkingLevelName | None = None,
) -> ThinkingLevelName:
    """Select an appropriate Gemini 3/4 thinking level (`LOW` for fast, `MEDIUM` for Writer/default, `HIGH` for Critic)."""
    if explicit is not None:
        upper = str(explicit).strip().upper()
        if upper in ("LOW", "MEDIUM", "HIGH"):
            return upper  # type: ignore[return-value]
    if tier == "fast":
        return "LOW"
    if response_schema is not None and "critic" in response_schema.__name__.lower():
        return "HIGH"
    return "MEDIUM"


def build_thinking_config(level: ThinkingLevelName) -> Any | None:
    """Build a `google.genai.types.ThinkingConfig` if the installed SDK supports it."""
    thinking_config_cls = getattr(genai_types, "ThinkingConfig", None)
    if thinking_config_cls is None:
        return None
    thinking_level_enum = getattr(genai_types, "ThinkingLevel", None)
    level_value: Any = (
        getattr(thinking_level_enum, level, level)
        if thinking_level_enum is not None
        else level
    )
    try:
        return thinking_config_cls(thinking_level=level_value)
    except Exception:
        return None


_GEMINI_FORBIDDEN_SCHEMA_KEYS = frozenset(
    {
        "additionalProperties",
        "additional_properties",
        "$schema",
        "title",
        "$defs",
        "definitions",
        "$id",
        "$comment",
        "exclusiveMinimum",
        "exclusiveMaximum",
    }
)


def _inline_and_sanitize_schema_node(
    node: Any,
    defs: dict[str, Any],
    visited_refs: set[str],
) -> Any:
    """Recursively dereference `$ref` and strip Gemini-incompatible schema keys at every depth."""
    if isinstance(node, list):
        return [
            _inline_and_sanitize_schema_node(item, defs, visited_refs) for item in node
        ]
    if not isinstance(node, dict):
        return copy.deepcopy(node)

    # Dereference local `$ref` (e.g. `#/$defs/AssignedTable` or `#/definitions/...`)
    if "$ref" in node and isinstance(node["$ref"], str):
        ref_name = node["$ref"].split("/")[-1]
        if ref_name in defs and ref_name not in visited_refs:
            visited_refs.add(ref_name)
            try:
                resolved = _inline_and_sanitize_schema_node(
                    copy.deepcopy(defs[ref_name]), defs, visited_refs
                )
            finally:
                visited_refs.remove(ref_name)
        else:
            resolved = {"type": "object"}

        merged: dict[str, Any] = (
            dict(resolved) if isinstance(resolved, dict) else {"type": "object"}
        )
        for key, value in node.items():
            if key == "$ref" or key in _GEMINI_FORBIDDEN_SCHEMA_KEYS:
                continue
            if key not in merged:
                merged[key] = _inline_and_sanitize_schema_node(
                    value, defs, visited_refs
                )
        return merged

    cleaned: dict[str, Any] = {}
    for key, value in node.items():
        if key in _GEMINI_FORBIDDEN_SCHEMA_KEYS:
            continue
        if key == "properties" and isinstance(value, dict):
            # Keep every declared model field name (including fields named `title`),
            # while recursively sanitizing each property's schema object.
            cleaned["properties"] = {
                prop_name: _inline_and_sanitize_schema_node(
                    prop_schema, defs, visited_refs
                )
                for prop_name, prop_schema in value.items()
            }
        elif key == "prefixItems" and isinstance(value, list):
            # Convert JSON Schema tuple `prefixItems` into OpenAPI-compatible `items`.
            sanitized_prefixes = [
                _inline_and_sanitize_schema_node(sub, defs, visited_refs)
                for sub in value
            ]
            if sanitized_prefixes and "items" not in cleaned:
                cleaned["items"] = sanitized_prefixes[0]
        elif isinstance(value, (dict, list)):
            cleaned[key] = _inline_and_sanitize_schema_node(value, defs, visited_refs)
        else:
            cleaned[key] = copy.deepcopy(value)

    # Normalize Pydantic single-value Literal (`const`) into OpenAPI `enum`.
    if "const" in cleaned:
        const_val = cleaned.pop("const")
        if cleaned.get("type") == "string" or isinstance(const_val, str):
            cleaned.setdefault("type", "string")
            cleaned["enum"] = [str(const_val)]

    # Normalize OpenAPI 3.0 nullability: `anyOf: [{type: X}, {type: "null"}]` -> `{type: X, nullable: True}`
    if "anyOf" in cleaned and isinstance(cleaned["anyOf"], list):
        non_null = [
            branch
            for branch in cleaned["anyOf"]
            if not (
                isinstance(branch, dict)
                and (
                    branch.get("type") == "null"
                    or (branch.get("nullable") is True and "type" not in branch and "properties" not in branch)
                )
            )
        ]
        if len(non_null) < len(cleaned["anyOf"]):
            cleaned["nullable"] = True
            if len(non_null) == 1 and isinstance(non_null[0], dict):
                sole = non_null[0]
                cleaned.pop("anyOf", None)
                for sub_key, sub_val in sole.items():
                    if sub_key not in _GEMINI_FORBIDDEN_SCHEMA_KEYS:
                        cleaned[sub_key] = sub_val
            elif non_null:
                cleaned["anyOf"] = non_null
            else:
                cleaned.pop("anyOf", None)

    if cleaned.get("type") == "null":
        cleaned.pop("type", None)
        cleaned["nullable"] = True

    if "default" in cleaned and cleaned["default"] is None:
        cleaned.pop("default", None)

    return cleaned


def sanitize_schema_for_gemini(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively remove `additionalProperties`, `$schema`, `title`, and inline `$defs`/`$ref` for Gemini Developer API."""
    if not isinstance(schema, dict):
        raise TypeError(f"Expected JSON Schema dict, got {type(schema).__name__}.")

    root_copy = copy.deepcopy(schema)
    defs: dict[str, Any] = {}
    for def_key in ("$defs", "definitions"):
        raw_defs = root_copy.get(def_key)
        if isinstance(raw_defs, dict):
            defs.update(raw_defs)

    sanitized = _inline_and_sanitize_schema_node(root_copy, defs, visited_refs=set())
    if not isinstance(sanitized, dict):
        return {"type": "object"}
    return sanitized


def prepare_response_schema_for_gemini(
    response_schema: type[BaseModel] | dict[str, Any],
) -> dict[str, Any]:
    """Convert a Pydantic `BaseModel` class or raw JSON Schema dict into a Gemini Developer API-safe schema dict."""
    if isinstance(response_schema, type) and issubclass(response_schema, BaseModel):
        raw_schema = response_schema.model_json_schema()
    elif isinstance(response_schema, dict):
        raw_schema = response_schema
    else:
        raise TypeError(
            f"Unsupported response_schema type for Gemini: {type(response_schema).__name__}"
        )
    return sanitize_schema_for_gemini(raw_schema)


def _mask_api_key(key: str) -> str:
    """Return a short non-sensitive preview of an API key for diagnostic logs."""
    cleaned = key.strip()
    if len(cleaned) <= 6:
        return "***"
    return f"{cleaned[:4]}...{cleaned[-2:]}"


_THINK_BLOCK_RE = re.compile(
    r"<think\b[^>]*>.*?</think>",
    flags=re.IGNORECASE | re.DOTALL,
)
_UNCLOSED_THINK_RE = re.compile(
    r"<think\b[^>]*>.*?(?=(?:```|\{))",
    flags=re.IGNORECASE | re.DOTALL,
)
_EMBEDDED_JSON_FENCE_RE = re.compile(
    r"```(?:json)?\s*\n?(.*?)\n?\s*```",
    flags=re.IGNORECASE | re.DOTALL,
)


def strip_think_tags(raw_text: str) -> str:
    """Remove `<think>...</think>` reasoning blocks emitted by Hermes or reasoning models."""
    if not raw_text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text)
    if "<think" in cleaned.lower():
        cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


def _strip_json_fences(raw_text: str) -> str:
    """Strip optional ```json ... ``` wrappers if a provider emits fenced JSON."""
    cleaned = raw_text.strip()
    match = _JSON_FENCE_RE.match(cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


def _extract_outermost_json_object(text: str) -> str | None:
    """Scan `text` for the first valid balanced `{...}` JSON object using a string-aware parser."""
    n = len(text)
    idx = 0
    while idx < n:
        start = text.find("{", idx)
        if start == -1:
            return None

        depth = 0
        in_string = False
        escaped = False
        pos = start
        while pos < n:
            ch = text[pos]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = text[start : pos + 1].strip()
                        try:
                            json.loads(candidate)
                            return candidate
                        except Exception:
                            break
            pos += 1
        idx = start + 1
    return None


def extract_clean_json(raw_text: str) -> str:
    """Fault-tolerant JSON extractor for Hermes/9Router outputs.

    1. Strips `<think>...</think>` reasoning blocks.
    2. Unwraps markdown ` ```json ... ``` ` fences (even when surrounded by prose).
    3. Extracts the outermost valid `{...}` JSON object.
    """
    if not raw_text or not raw_text.strip():
        return ""

    without_think = strip_think_tags(raw_text)
    if not without_think:
        return ""

    unwrapped = _strip_json_fences(without_think)
    try:
        parsed = json.loads(unwrapped)
        if isinstance(parsed, dict):
            return unwrapped
    except Exception:
        pass

    # Check any embedded ```json ... ``` code fences inside prose.
    for match in _EMBEDDED_JSON_FENCE_RE.finditer(without_think):
        fenced_body = match.group(1).strip()
        if not fenced_body:
            continue
        try:
            parsed = json.loads(fenced_body)
            if isinstance(parsed, dict):
                return fenced_body
        except Exception:
            nested = _extract_outermost_json_object(fenced_body)
            if nested is not None:
                return nested

    # Scan for outermost balanced valid `{...}` object in the cleaned response.
    balanced = _extract_outermost_json_object(unwrapped)
    if balanced is not None:
        return balanced

    # Final permissive slice fallback so Pydantic/JSON error reporting remains diagnostic.
    start = unwrapped.find("{")
    end = unwrapped.rfind("}")
    if start != -1 and end > start:
        return unwrapped[start : end + 1].strip()
    return unwrapped


def _extract_response_text(response: Any) -> str:
    """Extract UTF-8 text from a `GenerateContentResponse` or compatible stub."""
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    candidates = getattr(response, "candidates", None) or []
    parts_text: list[str] = []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            part_text = getattr(part, "text", None)
            if isinstance(part_text, str) and part_text:
                parts_text.append(part_text)
    return "\n".join(parts_text).strip()


def _format_validation_error_hint(exc: Exception, response_schema: type[BaseModel]) -> str:
    """Format a concise, field-level validation hint so the LLM can repair its JSON on retry."""
    cause = exc.__cause__ if isinstance(exc, LLMStructuredOutputError) and exc.__cause__ else exc
    if isinstance(cause, ValidationError):
        parts: list[str] = []
        for err in cause.errors()[:6]:
            loc = ".".join(str(p) for p in err.get("loc", ())) or "root"
            parts.append(f"{loc}: {err.get('msg', 'invalid value')}")
        return "; ".join(parts)
    if isinstance(cause, json.JSONDecodeError):
        return f"invalid JSON at line {cause.lineno} col {cause.colno}: {cause.msg}"
    return str(exc)[:300]


def _append_schema_repair_feedback(
    contents: str | Sequence[Any],
    *,
    error_hint: str,
    schema_name: str,
) -> str | list[Any]:
    """Append concise Pydantic/JSON validation feedback to `contents` for error-guided schema retry."""
    repair_note = (
        f"\n\n[SCHEMA VALIDATION RETRY]\n"
        f"Your previous response failed validation against `{schema_name}`: {error_hint}.\n"
        "Return ONLY a single strictly valid JSON object fixing those fields (no prose, no markdown fences)."
    )
    if isinstance(contents, str):
        return f"{contents}{repair_note}"
    return [*list(contents), repair_note]


def _parse_json_into_schema(raw_text: str, response_schema: type[T]) -> T:
    """Parse raw JSON text (cleaning `<think>`, code fences, or prose wrapper) into `response_schema`."""
    if not raw_text or not raw_text.strip():
        raise LLMStructuredOutputError(
            f"Empty response while expecting {response_schema.__name__}."
        )

    cleaned = extract_clean_json(raw_text)
    if not cleaned:
        raise LLMStructuredOutputError(
            f"Empty JSON payload after cleaning while expecting {response_schema.__name__}."
        )
    try:
        return response_schema.model_validate_json(cleaned)
    except ValidationError as exc:
        raise LLMStructuredOutputError(
            f"Failed validating JSON into {response_schema.__name__}: {exc}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise LLMStructuredOutputError(
            f"Invalid JSON received for {response_schema.__name__}: {exc}"
        ) from exc


def _parse_structured_response(response: Any, response_schema: type[T]) -> T:
    """Validate a `google-genai` response into `response_schema`, preferring `.parsed`."""
    parsed = getattr(response, "parsed", None)
    if parsed is not None:
        if isinstance(parsed, response_schema):
            return parsed
        if isinstance(parsed, BaseModel):
            try:
                return response_schema.model_validate(parsed.model_dump())
            except ValidationError as exc:
                raise LLMStructuredOutputError(
                    f"Model parsed payload did not match {response_schema.__name__}: {exc}"
                ) from exc
        if isinstance(parsed, dict):
            try:
                return response_schema.model_validate(parsed)
            except ValidationError as exc:
                raise LLMStructuredOutputError(
                    f"Model dict payload did not match {response_schema.__name__}: {exc}"
                ) from exc

    raw_text = _extract_response_text(response)
    return _parse_json_into_schema(raw_text, response_schema)


def _flatten_contents_to_text(contents: str | Sequence[Any]) -> str:
    """Flatten Gemini `contents` (string or part sequence) into a plain text prompt for OpenAI-compatible fallback."""
    if isinstance(contents, str):
        return contents
    chunks: list[str] = []
    for item in contents:
        if isinstance(item, str):
            chunks.append(item)
        elif hasattr(item, "text") and isinstance(getattr(item, "text"), str):
            chunks.append(getattr(item, "text"))
        elif isinstance(item, dict) and isinstance(item.get("text"), str):
            chunks.append(item["text"])
        else:
            chunks.append(str(item))
    return "\n\n".join(part for part in chunks if part)


def _is_model_unavailable_exception(exc: Exception) -> bool:
    """Return True when the API reports 404 NOT_FOUND or an unsupported/retired/deprecated model."""
    if isinstance(exc, LLMConfigurationError):
        return False
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        status_text = str(getattr(exc, "status", "") or "").upper()
        msg_lower = str(exc).lower()

        if "api key" in msg_lower or "api_key" in msg_lower:
            return False

        if code is not None and int(code) == 404:
            return True
        if status_text == "NOT_FOUND":
            return True
        if any(phrase in msg_lower for phrase in _MODEL_UNAVAILABLE_PHRASES):
            return True
        if "model" in msg_lower and (
            "is not supported" in msg_lower or "does not exist" in msg_lower
        ):
            return True
    return False


def _is_model_unusable_for_key_exception(exc: Exception) -> bool:
    """Return True when a model is unsupported, access-denied (403), or zero-quota (429 limit: 0) for the active API key."""
    if _is_model_unavailable_exception(exc):
        return True
    if isinstance(exc, LLMConfigurationError):
        return False
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        status_text = str(getattr(exc, "status", "") or "").upper()
        msg_lower = str(exc).lower()

        if (
            "api key not valid" in msg_lower
            or "api_key_invalid" in msg_lower
            or "invalid api key" in msg_lower
        ):
            return False

        if (code is not None and int(code) == 403) or status_text == "PERMISSION_DENIED":
            return True

        if (
            (code is not None and int(code) == 429)
            or status_text == "RESOURCE_EXHAUSTED"
        ):
            if any(phrase in msg_lower for phrase in _ZERO_QUOTA_PHRASES):
                return True
    return False


def _is_text_generation_gemini_model(
    model_name: str,
    *,
    output_token_limit: Any = None,
) -> bool:
    """Return True only for text/multimodal Gemini models suitable for academic drafting and JSON planning."""
    lower = normalize_model_name(model_name).lower()
    if not lower or not lower.startswith("gemini"):
        return False
    if lower in ("gemini-pro", "gemini-ultra"):
        return False
    if any(lower.startswith(prefix) for prefix in _LEGACY_RETIRED_GEMINI_PREFIXES):
        return False
    if any(tok in lower for tok in _NON_TEXT_GEMINI_TOKENS):
        return False
    if output_token_limit is not None:
        try:
            if int(output_token_limit) <= 0:
                return False
        except (TypeError, ValueError):
            pass
    return True


def _is_timeout_exception(exc: Exception) -> bool:
    """Return True for asyncio, built-in, or httpx timeout errors."""
    return isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException))


def _is_transient_exception(exc: Exception) -> bool:
    """Return True for transient network, timeout, rate-limit, or server overload errors."""
    if isinstance(exc, LLMConfigurationError) or _is_model_unavailable_exception(exc):
        return False
    if isinstance(
        exc,
        (
            TimeoutError,
            asyncio.TimeoutError,
            ConnectionError,
            OSError,
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.NetworkError,
            httpx.RemoteProtocolError,
            LLMTransientError,
        ),
    ):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status_code = exc.response.status_code if exc.response is not None else None
        return status_code is None or status_code in RETRYABLE_HTTP_STATUS_CODES
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        return code is None or int(code) in RETRYABLE_HTTP_STATUS_CODES
    return False


def _is_overload_exception(exc: Exception) -> bool:
    """Return True specifically for 429/503/504 overload errors."""
    if _is_model_unavailable_exception(exc):
        return False
    if isinstance(exc, httpx.HTTPStatusError):
        status_code = exc.response.status_code if exc.response is not None else None
        return status_code is not None and status_code in OVERLOAD_HTTP_STATUS_CODES
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code is not None:
            return int(code) in OVERLOAD_HTTP_STATUS_CODES
        msg = str(exc).upper()
        return any(
            token in msg
            for token in ("503", "504", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "GATEWAY")
        )
    if isinstance(exc, LLMTransientError):
        msg = str(exc).upper()
        return any(token in msg for token in ("429", "503", "504", "TIMEOUT", "OVERLOAD"))
    return False


def _is_failover_trigger_exception(exc: Exception) -> bool:
    """Return True when 429, 503, 504, or Timeout should trigger key cooldown/rotation and cross-provider failover."""
    return _is_overload_exception(exc) or _is_timeout_exception(exc)


def _is_schema_exception(exc: Exception) -> bool:
    """Return True for structured-output or empty-response parsing errors."""
    return isinstance(exc, LLMStructuredOutputError)


def _is_retryable_exception(exc: Exception) -> bool:
    """Return True for any transient network/API or structured-output error worth retrying."""
    if isinstance(exc, LLMConfigurationError) or _is_model_unavailable_exception(exc):
        return False
    return _is_transient_exception(exc) or _is_schema_exception(exc)


def _model_sort_key(model_name: str) -> tuple[int, int, int, str]:
    """Order newer stable Gemini versions first while preserving deterministic tie-breaking."""
    lower = model_name.lower()
    match = _GEMINI_VERSION_RE.match(lower)
    major = int(match.group(1)) if match else 0
    minor = int(match.group(2)) if (match and match.group(2) is not None) else 0
    is_experimental = (
        1 if any(tok in lower for tok in ("exp", "preview", "alpha", "beta")) else 0
    )
    return (-major, -minor, is_experimental, lower)


def _read_model_field(entry: Any, key: str, default: Any = None) -> Any:
    if isinstance(entry, dict):
        return entry.get(key, default)
    return getattr(entry, key, default)


def _read_model_field_any(entry: Any, keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        val = _read_model_field(entry, key, None)
        if val is not None and val != "":
            return val
    return default


def _extract_supported_actions(entry: Any) -> list[str]:
    raw_actions = _read_model_field_any(
        entry,
        ("supported_actions", "supportedActions", "supported_generation_methods", "supportedGenerationMethods"),
        None,
    )
    if raw_actions is None:
        return []
    return [str(action).strip() for action in raw_actions if str(action).strip()]


_MODEL_PARAM_SIZE_RE = re.compile(r"(?:^|[-_/])(\d+(?:\.\d+)?)[bB](?:$|[-_/:])")

_PROVIDER_ALIAS_MAP: dict[str, str] = {
    "nousresearch": "NousResearch",
    "nous": "NousResearch",
    "openrouter": "OpenRouter",
    "groq": "Groq",
    "anthropic": "Anthropic",
    "openai": "OpenAI",
    "meta-llama": "Meta Llama",
    "meta": "Meta Llama",
    "qwen": "Qwen",
    "alibaba": "Qwen",
    "deepseek": "DeepSeek",
    "mistralai": "Mistral AI",
    "mistral": "Mistral AI",
    "google": "Google Gemini",
    "x-ai": "xAI",
    "xai": "xAI",
    "cohere": "Cohere",
    "ollama": "Ollama",
    "together": "Together AI",
    "fireworks": "Fireworks AI",
    "perplexity": "Perplexity",
}

_UPPERCASE_MODEL_TOKENS = frozenset(
    {"gpt", "ai", "vl", "r1", "v2", "v3", "v4", "oss", "tts", "it", "fp8", "gguf"}
)


def _format_context_badge(token_limit: Any, model_id: str) -> str:
    """Format token context window limit (e.g. `1048576 -> '1M ctx'`, `131072 -> '128K ctx'`)."""
    limit_int: int | None = None
    if token_limit is not None:
        try:
            parsed = int(token_limit)
            if parsed > 0:
                limit_int = parsed
        except (TypeError, ValueError):
            limit_int = None

    if limit_int is not None:
        if limit_int >= 1_000_000:
            millions = limit_int / 1_000_000.0
            rounded_int = round(millions)
            if abs(millions - rounded_int) <= 0.12:
                return f"{rounded_int}M ctx"
            return f"{millions:.1f}M ctx"
        if limit_int >= 1_000:
            # Map common binary powers (131072 -> 128K, 65536 -> 64K, 32768 -> 32K, 16384 -> 16K, 8192 -> 8K)
            for binary_val, label in (
                (262_144, "256K ctx"),
                (131_072, "128K ctx"),
                (65_536, "64K ctx"),
                (32_768, "32K ctx"),
                (16_384, "16K ctx"),
                (8_192, "8K ctx"),
            ):
                if abs(limit_int - binary_val) <= 512:
                    return label
            return f"{round(limit_int / 1000)}K ctx"
        return f"{limit_int} ctx"

    lower = model_id.lower()
    if lower.startswith("gemini"):
        if "hydrogen" in lower or "gemini-1.5-pro" in lower:
            return "2M ctx"
        return "1M ctx"
    if any(tok in lower for tok in ("claude-3", "claude-4", "claude-sonnet", "claude-opus", "claude-haiku")):
        return "200K ctx"
    if any(
        tok in lower
        for tok in (
            "hermes-3",
            "hermes-4",
            "llama-3.1",
            "llama-3.2",
            "llama-3.3",
            "qwen-2.5",
            "qwen2.5",
            "qwen3",
            "gpt-4o",
            "gpt-4.1",
            "deepseek",
            "mistral",
            "mixtral",
        )
    ):
        return "128K ctx"
    return ""


def _prettify_model_display_name(model_id: str, raw_display_name: str | None = None) -> str:
    """Return a clean human-readable model display name."""
    cleaned_raw = str(raw_display_name or "").strip()
    if cleaned_raw and cleaned_raw.lower() != model_id.strip().lower():
        return cleaned_raw

    slug = model_id.strip()
    if "/" in slug:
        slug = slug.split("/")[-1]

    tag_suffix = ""
    if ":" in slug:
        slug, tag = slug.split(":", 1)
        tag = tag.strip()
        if tag:
            tag_suffix = f" ({tag.capitalize()})"

    # Special case: preserve `Flash-Lite` hyphenation nicely
    slug_norm = re.sub(r"flash[-_]lite", "Flash-Lite", slug, flags=re.IGNORECASE)
    parts = [p for p in re.split(r"[-_]+", slug_norm) if p]
    formatted: list[str] = []
    for part in parts:
        low = part.lower()
        if part == "Flash-Lite":
            formatted.append("Flash-Lite")
        elif low == "deepseek":
            formatted.append("DeepSeek")
        elif low == "gpt":
            formatted.append("GPT")
        elif low == "4o":
            formatted.append("4o")
        elif low in _UPPERCASE_MODEL_TOKENS:
            formatted.append(low.upper())
        elif re.fullmatch(r"\d+(?:\.\d+)?b", low):
            formatted.append(low.upper())
        elif re.fullmatch(r"\d+(?:\.\d+)*", low):
            formatted.append(part)
        else:
            formatted.append(part[0].upper() + part[1:])
    pretty = " ".join(formatted).strip() or model_id
    # Rejoin `GPT 4o` -> `GPT-4o`, `GPT 4.1` -> `GPT-4.1`
    pretty = re.sub(r"\bGPT (\d)", r"GPT-\1", pretty)
    # Rejoin `Flash Lite` -> `Flash-Lite` if split
    pretty = re.sub(r"\bFlash Lite\b", "Flash-Lite", pretty)
    return f"{pretty}{tag_suffix}"


def _resolve_model_provider(
    model_id: str,
    *,
    provider: str = "",
    owned_by: str | None = None,
) -> str:
    """Infer clean provider label (`Google Gemini`, `NousResearch`, `OpenRouter`, `Groq`, etc.)."""
    explicit = str(provider or "").strip()
    if explicit:
        return explicit

    lower_id = model_id.strip().lower()
    if lower_id.startswith("gemini"):
        return "Google Gemini"

    segments = [seg.strip().lower() for seg in lower_id.split("/") if seg.strip()]
    if len(segments) >= 2:
        for seg in segments[:-1]:
            if seg in _PROVIDER_ALIAS_MAP:
                return _PROVIDER_ALIAS_MAP[seg]

    owner_low = str(owned_by or "").strip().lower()
    if owner_low:
        for alias, label in _PROVIDER_ALIAS_MAP.items():
            if alias == owner_low or alias in owner_low:
                return label

    if "hermes" in lower_id:
        return "NousResearch"
    if "groq" in lower_id:
        return "Groq"
    if "openrouter" in lower_id:
        return "OpenRouter"
    if "claude" in lower_id:
        return "Anthropic"
    if any(tok in lower_id for tok in ("gpt-", "gpt4", "o1-", "o3-")):
        return "OpenAI"
    if "llama" in lower_id:
        return "Meta Llama"
    if "qwen" in lower_id:
        return "Qwen"
    if "deepseek" in lower_id:
        return "DeepSeek"
    if "mistral" in lower_id or "mixtral" in lower_id:
        return "Mistral AI"
    if "gemma" in lower_id:
        return "Google"

    if owner_low:
        return str(owned_by).strip().title()
    if len(segments) >= 2:
        return segments[0].replace("-", " ").title()
    return "9Router"


def enrich_model_metadata(
    model_id: str,
    *,
    provider: str = "",
    display_name: str | None = None,
    api_description: str | None = None,
    input_token_limit: Any = None,
    output_token_limit: Any = None,
    owned_by: str | None = None,
    context_length: Any = None,
) -> dict[str, Any]:
    """Build rich metadata (`display_name`, `provider`, `tier_badge`, `context_badge`, `description`) for Gemini & 9Router models."""
    clean_id = normalize_model_name(model_id) if "/" not in model_id or model_id.lower().startswith("models/") else model_id.strip()
    lower_id = clean_id.lower()
    resolved_provider = _resolve_model_provider(clean_id, provider=provider, owned_by=owned_by)
    pretty_name = _prettify_model_display_name(clean_id, raw_display_name=display_name)
    effective_ctx = input_token_limit if input_token_limit is not None else context_length
    context_badge = _format_context_badge(effective_ctx, clean_id)

    param_match = _MODEL_PARAM_SIZE_RE.search(clean_id)
    param_size = f"{param_match.group(1).upper()}B" if param_match else ""

    is_gemini = resolved_provider == "Google Gemini" or lower_id.startswith("gemini")
    is_preview = any(tok in lower_id for tok in ("preview", "exp", "experimental"))

    if is_gemini:
        if "lite" in lower_id or "8b" in lower_id:
            tier_badge = "Ultra-Fast · Low Latency"
            description = (
                "Siêu nhẹ, độ trễ thấp và tiết kiệm hạn mức; tối ưu phân loại nhanh, "
                "kiểm tra trích dẫn và rút trích skill tự động."
            )
        elif any(tok in lower_id for tok in ("pro", "hydrogen", "ultra", "thinking")):
            tier_badge = "Deep Reasoning · Large Context"
            description = (
                "Suy luận sâu và ngữ cảnh cực lớn; phù hợp lập dàn ý 2 pha, "
                "tổng hợp tài liệu dày và phân tích kinh tế phức tạp."
            )
        elif "flash" in lower_id:
            tier_badge = "Balanced · High Quota"
            description = (
                "Tốc độ nhanh, đọc bảng PDF tốt, phù hợp chạy code định lượng và xử lý lô tài liệu."
            )
        else:
            tier_badge = "General · Gemini"
            raw_desc = str(api_description or "").strip()
            description = (
                raw_desc
                if raw_desc and len(raw_desc) <= 160
                else "Model đa năng Google Gemini hỗ trợ phân tích tài liệu và lập luận học thuật."
            )
        if is_preview and "preview" not in tier_badge.lower():
            tier_badge = f"{tier_badge} · Preview"
    else:
        is_hermes = "hermes" in lower_id
        is_large_prose = any(tok in lower_id for tok in ("405b", "70b", "72b", "123b"))
        is_light = any(tok in lower_id for tok in ("lite", "8b", "7b", "3b", "mini", "nano", "haiku"))
        is_deep_reasoning = any(tok in lower_id for tok in ("pro", "hydrogen", "reason", "r1", "o1", "o3"))
        is_mid_balanced = any(tok in lower_id for tok in ("flash", "32b", "27b", "24b", "14b"))
        is_flagship_prose = any(tok in lower_id for tok in ("sonnet", "opus", "gpt-4o", "gpt-4.1")) and not is_light

        if is_hermes:
            if "hermes-4" in lower_id or "hermes4" in lower_id:
                tier_badge = f"{param_size} · Deep Prose" if param_size else "Deep Prose"
                description = (
                    "Lập luận phản biện chiều sâu (Bull-vs-Bear) và viết văn xuôi học thuật kinh tế "
                    "mạch lạc, tuân thủ chặt cấu trúc dàn ý."
                )
            elif is_large_prose:
                tier_badge = f"{param_size} · Recommended Prose" if param_size else "Recommended Prose"
                description = (
                    "Khuyên dùng viết văn xuôi học thuật kinh tế, giọng văn tự nhiên (anti-AI) "
                    "và lập luận phản biện chiều sâu."
                )
            elif is_light:
                tier_badge = f"{param_size} · Fast / Local" if param_size else "Fast / Local"
                description = (
                    "Siêu nhẹ, độ trễ thấp; phù hợp chạy local, chỉnh sửa nhanh đoạn văn "
                    "hoặc xử lý tác vụ biên tập ngắn."
                )
            else:
                tier_badge = f"{param_size} · Prose Engine" if param_size else "Prose Engine"
                description = (
                    "Model họ Hermes chuyên viết văn xuôi kinh tế học thuật và tinh chỉnh diễn đạt qua 9Router."
                )
        elif is_large_prose or is_flagship_prose:
            tier_badge = f"{param_size} · Academic Prose" if param_size else "Pro · Academic Prose"
            description = (
                "Viết văn xuôi học thuật kinh tế và lập luận phản biện chiều sâu, "
                "phù hợp đảm nhiệm vai trò Prose Writer."
            )
        elif is_light:
            tier_badge = f"{param_size} · Low Latency" if param_size else "Light · Low Latency"
            description = (
                "Siêu nhẹ, độ trễ thấp; phù hợp phản hồi nhanh, biên tập cục bộ hoặc dự phòng tiết kiệm chi phí."
            )
        elif is_deep_reasoning:
            tier_badge = f"{param_size} · Deep Reasoning" if param_size else "Deep Reasoning"
            description = (
                "Suy luận sâu và xử lý lập luận kinh tế phức tạp, phù hợp lập dàn ý và phản biện."
            )
        elif is_mid_balanced:
            tier_badge = f"{param_size} · Balanced" if param_size else "Balanced"
            description = (
                "Cân bằng tốc độ và chất lượng diễn đạt học thuật, phù hợp viết nháp kinh tế và dự phòng."
            )
        else:
            tier_badge = f"{param_size} · Prose Ready" if param_size else "Prose Ready"
            description = (
                "Model khả dụng qua 9Router; phù hợp viết văn xuôi kinh tế học thuật hoặc dự phòng linh hoạt."
            )

    result: dict[str, Any] = {
        "id": clean_id,
        "name": clean_id,
        "display_name": pretty_name,
        "provider": resolved_provider,
        "tier_badge": tier_badge,
        "context_badge": context_badge,
        "description": description,
    }
    if param_size:
        result["param_size"] = param_size
    if api_description:
        result["api_description"] = str(api_description).strip()
    if input_token_limit is not None:
        result["input_token_limit"] = input_token_limit
    if output_token_limit is not None:
        result["output_token_limit"] = output_token_limit
    return result


class LLMClient:
    """Async wrapper around `google-genai` with pacing, Gemini 3/4 compatibility, multi-key rotation, model fallback, and OpenAI-compatible fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Any | None = None,
        client_factory: ClientFactory | None = None,
        openai_http_client: Any | None = None,
        max_retries: int | None = None,
        transient_max_attempts: int | None = None,
        schema_max_retries: int | None = None,
        fallback_after_failures: int = DEFAULT_FALLBACK_AFTER_FAILURES,
        transient_backoff_schedule: Sequence[
            float
        ] = DEFAULT_TRANSIENT_BACKOFF_SCHEDULE,
        base_delay_seconds: float | None = None,
        max_delay_seconds: float | None = None,
        schema_base_delay_seconds: float = DEFAULT_SCHEMA_BASE_DELAY_SECONDS,
        schema_max_delay_seconds: float = DEFAULT_SCHEMA_MAX_DELAY_SECONDS,
        min_request_interval_sec: float | None = None,
        key_cooldown_seconds: float = DEFAULT_KEY_COOLDOWN_SECONDS,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        httpx_timeout: httpx.Timeout | None = None,
        jitter: bool = True,
        sleep_fn: SleepFn | None = None,
        pace_sleep_fn: SleepFn | None = None,
        clock_fn: ClockFn | None = None,
        on_retry_log: RetryLogCallback | None = None,
        model_list_cache_ttl_seconds: float = MODEL_LIST_CACHE_TTL_SECONDS,
    ) -> None:
        self.settings = settings or get_settings()
        self._client = client
        self._client_factory = client_factory
        self._openai_http_client = openai_http_client

        self._clients_by_key: dict[str, Any] = {}
        self._current_key_index: int = 0
        self._key_cooldown_until: dict[int, float] = {}
        self.key_cooldown_seconds: float = max(0.0, float(key_cooldown_seconds))

        # Request pacing (MIN_REQUEST_INTERVAL_SEC via asyncio.Lock).
        # Preserve legacy unit-test stubs that inject `client` directly without setting a pacing interval.
        if min_request_interval_sec is not None:
            self.min_request_interval_sec = max(0.0, float(min_request_interval_sec))
        elif client is not None and pace_sleep_fn is None and clock_fn is None:
            self.min_request_interval_sec = 0.0
        else:
            self.min_request_interval_sec = max(
                0.0, float(self.settings.min_request_interval_sec)
            )
        self._clock: ClockFn = clock_fn or time.monotonic
        self._pace_lock = asyncio.Lock()
        self._last_request_ts: float | None = None

        self._explicit_transient_max_attempts = (
            transient_max_attempts is not None or max_retries is not None
        )
        if transient_max_attempts is not None:
            self.transient_max_attempts = max(1, transient_max_attempts)
        elif max_retries is not None:
            self.transient_max_attempts = max(1, max_retries + 1)
        else:
            self.transient_max_attempts = DEFAULT_TRANSIENT_MAX_ATTEMPTS

        if schema_max_retries is not None:
            self.schema_max_retries = max(0, schema_max_retries)
        elif max_retries is not None:
            self.schema_max_retries = max(0, max_retries)
        else:
            self.schema_max_retries = DEFAULT_SCHEMA_MAX_RETRIES

        self.max_retries = self.transient_max_attempts - 1
        self.fallback_after_failures = max(1, fallback_after_failures)

        schedule = tuple(max(0.0, float(d)) for d in transient_backoff_schedule)
        self.transient_backoff_schedule: tuple[float, ...] = (
            schedule if schedule else DEFAULT_TRANSIENT_BACKOFF_SCHEDULE
        )

        self._custom_base_delay: float | None = (
            max(0.0, float(base_delay_seconds))
            if base_delay_seconds is not None
            else None
        )
        self.base_delay_seconds = (
            self._custom_base_delay
            if self._custom_base_delay is not None
            else self.transient_backoff_schedule[0]
        )
        default_max_delay = max(
            self.base_delay_seconds, self.transient_backoff_schedule[-1]
        )
        self.max_delay_seconds = (
            max(self.base_delay_seconds, float(max_delay_seconds))
            if max_delay_seconds is not None
            else default_max_delay
        )
        self.schema_base_delay_seconds = max(0.0, float(schema_base_delay_seconds))
        self.schema_max_delay_seconds = max(
            self.schema_base_delay_seconds, float(schema_max_delay_seconds)
        )
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.httpx_timeout: httpx.Timeout = httpx_timeout or httpx.Timeout(
            connect=min(10.0, self.timeout_seconds),
            read=min(55.0, self.timeout_seconds),
            write=min(15.0, self.timeout_seconds),
            pool=min(10.0, self.timeout_seconds),
        )
        self._explicit_backoff_schedule = (
            transient_backoff_schedule != DEFAULT_TRANSIENT_BACKOFF_SCHEDULE
            or base_delay_seconds is not None
        )
        self.jitter = jitter
        self._sleep: SleepFn = sleep_fn or asyncio.sleep
        self._pace_sleep: SleepFn = pace_sleep_fn or sleep_fn or asyncio.sleep
        self._on_retry_log = on_retry_log

        self.model_list_cache_ttl_seconds = max(
            0.0, float(model_list_cache_ttl_seconds)
        )
        self._models_cache: list[dict[str, Any]] | None = None
        self._models_cache_expires_at: float = 0.0
        self._models_cache_verified: bool = False
        self._unusable_models: set[str] = set()

    def resolve_model(self, tier: ModelTier) -> str:
        """Route tasks across `fast`, `smart`, `data_code`, and `prose_writer`."""
        return self.settings.get_model_name(tier)

    def resolve_task_role(
        self,
        tier: ModelTier,
        *,
        task_role: TaskRole | None = None,
        response_schema: type[BaseModel] | None = None,
        system_instruction: str | None = None,
    ) -> TaskRole:
        """Determine whether a call belongs to `data_code` (Gemini) or `prose_writer` (9Router Hermes / OpenAI-compat / Gemini fallback)."""
        if task_role in ("data_code", "prose_writer"):
            return task_role
        if tier == "data_code":
            return "data_code"
        if tier == "prose_writer":
            return "prose_writer"
        if (
            response_schema is not None
            and response_schema.__name__ in DATA_CODE_SCHEMA_NAMES
        ):
            return "data_code"
        if (
            response_schema is not None
            and response_schema.__name__ in PROSE_WRITER_SCHEMA_NAMES
        ):
            return "prose_writer"
        sys_lower = (system_instruction or "").lower()
        if any(hint in sys_lower for hint in _PROSE_INSTRUCTION_HINTS):
            return "prose_writer"
        return "data_code"

    def _can_use_openai_compat_fallback(self) -> bool:
        """Return True if OpenAI-compatible fallback should be used when Gemini fails."""
        if not self.settings.has_openai_compat_fallback:
            return False
        if (
            self._client is not None
            and self._openai_http_client is None
            and "openai_compat_api_key" not in self.settings.model_fields_set
        ):
            return False
        return True

    def _can_use_9router_cross_failover(self) -> bool:
        """Return True when Gemini peak-hour 429/503/504/Timeout calls can fail over to 9Router (`hermes_prose_model`)."""
        if (
            self.settings._is_explicitly_unconfigured_gemini_only()
            and not self.settings.has_explicit_9router_config
        ):
            return False
        if not bool(self.settings.use_9router_for_prose) and not self.settings.has_explicit_9router_config:
            return False
        if not self.settings.resolved_nine_router_base_url or not self.settings.resolved_hermes_prose_model:
            return False
        if self.settings.has_openai_compat_fallback and not self.settings.has_explicit_9router_config:
            return False
        if (
            self._client is not None
            and self._openai_http_client is None
            and not self.settings.has_explicit_9router_config
        ):
            return False
        return True

    def resolve_route(
        self,
        tier: ModelTier,
        *,
        task_role: TaskRole | None = None,
        response_schema: type[BaseModel] | None = None,
        system_instruction: str | None = None,
    ) -> tuple[Literal["gemini", "9router", "openai_compat"], str]:
        """Resolve target provider (`9router`, `openai_compat`, or `gemini`) and concrete model identifier."""
        role = self.resolve_task_role(
            tier,
            task_role=task_role,
            response_schema=response_schema,
            system_instruction=system_instruction,
        )
        if role == "prose_writer":
            allow_9router = self.settings.is_9router_prose_active
            if (
                allow_9router
                and self._client is not None
                and self._openai_http_client is None
                and not self.settings.has_explicit_9router_config
            ):
                allow_9router = False
            if allow_9router:
                return ("9router", self.settings.resolved_hermes_prose_model)

            allow_external = self.settings.has_external_prose_writer
            if (
                allow_external
                and self._client is not None
                and self._openai_http_client is None
                and "model_prose_writer" not in self.settings.model_fields_set
                and "prose_writer_api_key" not in self.settings.model_fields_set
            ):
                allow_external = False
            if allow_external:
                return ("openai_compat", self.settings.resolved_model_prose_writer)
            explicit_prose = (self.settings.model_prose_writer or "").strip()
            if explicit_prose and is_gemini_model_name(explicit_prose):
                return ("gemini", normalize_model_name(explicit_prose))
            if tier == "prose_writer":
                return ("gemini", self.settings.resolved_model_prose_writer)
            return ("gemini", self.resolve_model(tier))

        if (
            tier == "data_code"
            or task_role == "data_code"
            or (
                response_schema is not None
                and response_schema.__name__ in DATA_CODE_SCHEMA_NAMES
            )
        ):
            return ("gemini", self.settings.resolved_model_data_code)
        return ("gemini", self.resolve_model(tier))

    def invalidate_models_cache(self) -> None:
        """Clear the in-memory `client.models.list()` cache and probed unusable-model set."""
        self._models_cache = None
        self._models_cache_expires_at = 0.0
        self._models_cache_verified = False
        self._unusable_models.clear()

    def _mark_model_unusable(self, model_name: str) -> None:
        """Record a model as unsupported/unusable for the active API key and evict it from cache."""
        clean = normalize_model_name(model_name)
        if not clean:
            return
        self._unusable_models.add(clean)
        if self._models_cache is not None:
            self._models_cache = [
                item for item in self._models_cache if item.get("name") != clean
            ]

    def reset_api_key_state(self) -> None:
        """Reset cached SDK clients, cooldowns, and model cache after runtime API key updates."""
        self._clients_by_key.clear()
        self._key_cooldown_until.clear()
        self._current_key_index = 0
        self.invalidate_models_cache()

    @property
    def active_key_index(self) -> int:
        """Current Gemini API key pointer index (0-based)."""
        return self._current_key_index

    def _get_configured_api_keys(self) -> list[str]:
        return self.settings.resolved_gemini_api_keys

    def _select_active_api_key(self) -> tuple[int, str]:
        keys = self._get_configured_api_keys()
        if not keys:
            raise LLMConfigurationError(
                "GEMINI_API_KEY / GEMINI_API_KEYS is not configured. Configure it in Web UI Settings (API Key) or `.env`."
            )

        now = self._clock()
        self._current_key_index %= len(keys)
        if self._key_cooldown_until.get(self._current_key_index, 0.0) <= now:
            return self._current_key_index, keys[self._current_key_index]

        # Current key is still cooling down; pick the next healthy key if any.
        for offset in range(1, len(keys)):
            candidate_idx = (self._current_key_index + offset) % len(keys)
            if self._key_cooldown_until.get(candidate_idx, 0.0) <= now:
                self._current_key_index = candidate_idx
                return candidate_idx, keys[candidate_idx]

        # All keys are cooling down; choose the one whose cooldown expires earliest.
        earliest_idx = min(
            range(len(keys)),
            key=lambda idx: self._key_cooldown_until.get(idx, 0.0),
        )
        self._current_key_index = earliest_idx
        return earliest_idx, keys[earliest_idx]

    def _get_genai_client(self) -> Any:
        """Lazily initialize `google.genai.Client` for the currently active Gemini API key."""
        if self._client is not None:
            return self._client

        _, api_key = self._select_active_api_key()
        cached = self._clients_by_key.get(api_key)
        if cached is not None:
            return cached

        def _default_genai_factory(key: str) -> Any:
            http_options_cls = getattr(genai_types, "HttpOptions", None)
            if http_options_cls is not None:
                try:
                    return genai.Client(
                        api_key=key,
                        http_options=http_options_cls(
                            client_args={"timeout": self.httpx_timeout},
                            async_client_args={"timeout": self.httpx_timeout},
                        ),
                    )
                except Exception:
                    pass
            return genai.Client(api_key=key)

        factory = self._client_factory or _default_genai_factory
        created = factory(api_key)
        self._clients_by_key[api_key] = created
        return created

    def _rotate_api_key_on_overload(
        self,
        *,
        active_model: str,
        tried_keys_for_model: set[int],
        exc: Exception,
    ) -> bool:
        """Put the failing Gemini API key on cooldown and immediately switch to the next healthy key if available."""
        if self._client is not None:
            return False
        keys = self._get_configured_api_keys()
        if len(keys) <= 1:
            return False

        now = self._clock()
        failed_idx = self._current_key_index % len(keys)
        tried_keys_for_model.add(failed_idx)
        self._key_cooldown_until[failed_idx] = now + self.key_cooldown_seconds

        for offset in range(1, len(keys)):
            candidate_idx = (failed_idx + offset) % len(keys)
            if candidate_idx in tried_keys_for_model:
                continue
            if self._key_cooldown_until.get(candidate_idx, 0.0) <= now:
                self._current_key_index = candidate_idx
                msg = (
                    f"Gemini API key #{failed_idx + 1} ({_mask_api_key(keys[failed_idx])}) "
                    f"returned 429/503/504/Timeout on '{active_model}' ({exc}); "
                    f"placing key in {self.key_cooldown_seconds:.0f}s cooldown and rotating immediately "
                    f"to key #{candidate_idx + 1} ({_mask_api_key(keys[candidate_idx])})."
                )
                logger.warning("%s", msg)
                self._emit_retry_log(msg, level="warning")
                return True

        return False

    async def _pace_request(self) -> None:
        """Enforce `MIN_REQUEST_INTERVAL_SEC` between outbound requests using an `asyncio.Lock`."""
        if self.min_request_interval_sec <= 0.0:
            return
        async with self._pace_lock:
            now = self._clock()
            if self._last_request_ts is not None:
                elapsed = now - self._last_request_ts
                wait_sec = self.min_request_interval_sec - elapsed
                if wait_sec > 0.0:
                    await self._pace_sleep(wait_sec)
                    after = self._clock()
                    self._last_request_ts = after if after > now else (now + wait_sec)
                    return
            self._last_request_ts = now

    def _build_generate_content_config(
        self,
        *,
        model: str,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        response_schema: type[BaseModel] | None = None,
        tier: ModelTier = "smart",
        thinking_level: ThinkingLevelName | None = None,
    ) -> genai_types.GenerateContentConfig:
        """Construct a model-compatible `GenerateContentConfig`, omitting `temperature` and adding `thinking_config` on Gemini 3/4."""
        config_kwargs: dict[str, Any] = {}
        if response_schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = prepare_response_schema_for_gemini(
                response_schema
            )
        if system_instruction is not None:
            config_kwargs["system_instruction"] = system_instruction
        if max_output_tokens is not None:
            config_kwargs["max_output_tokens"] = max_output_tokens

        if is_gemini_3_or_4_model(model):
            # Gemini 3 / 4 models reject custom `temperature` on thinking-enabled endpoints.
            resolved_level = resolve_thinking_level(
                tier=tier,
                response_schema=response_schema,
                explicit=thinking_level,
            )
            thinking_cfg = build_thinking_config(resolved_level)
            if thinking_cfg is not None:
                config_kwargs["thinking_config"] = thinking_cfg
        else:
            if temperature is not None:
                config_kwargs["temperature"] = temperature

        try:
            return genai_types.GenerateContentConfig(**config_kwargs)
        except Exception:
            # Graceful fallback if an older SDK version does not accept `thinking_config`.
            config_kwargs.pop("thinking_config", None)
            return genai_types.GenerateContentConfig(**config_kwargs)

    async def _invoke_list_models(self) -> list[Any]:
        """Call `client.aio.models.list()` or sync `client.models.list()` safely."""
        client = self._get_genai_client()

        aio = getattr(client, "aio", None)
        aio_models = getattr(aio, "models", None) if aio is not None else None
        async_list_fn = (
            getattr(aio_models, "list", None) if aio_models is not None else None
        )
        if async_list_fn is not None:
            raw_iter = async_list_fn()
            if inspect.isawaitable(raw_iter):
                raw_iter = await asyncio.wait_for(
                    raw_iter, timeout=self.timeout_seconds
                )
            if hasattr(raw_iter, "__aiter__"):
                return [item async for item in raw_iter]
            return list(raw_iter)

        sync_models = getattr(client, "models", None)
        sync_list_fn = (
            getattr(sync_models, "list", None) if sync_models is not None else None
        )
        if sync_list_fn is None:
            raise LLMConfigurationError(
                "Configured Gemini client does not expose `models.list`."
            )
        return await asyncio.wait_for(
            asyncio.to_thread(lambda: list(sync_list_fn())),
            timeout=self.timeout_seconds,
        )

    async def _probe_single_model_usable(
        self,
        model_name: str,
        *,
        client: Any,
    ) -> bool:
        """Run a minimal generateContent check to confirm the active API key can actually call `model_name`."""
        probe_config = genai_types.GenerateContentConfig(
            max_output_tokens=16,
            temperature=0.0,
        )
        try:
            aio = getattr(client, "aio", None)
            aio_models = getattr(aio, "models", None) if aio is not None else None
            async_gen = (
                getattr(aio_models, "generate_content", None)
                if aio_models is not None
                else None
            )
            if async_gen is not None:
                await asyncio.wait_for(
                    async_gen(model=model_name, contents="1", config=probe_config),
                    timeout=_MODEL_PROBE_TIMEOUT_SECONDS,
                )
                return True

            sync_models = getattr(client, "models", None)
            sync_gen = (
                getattr(sync_models, "generate_content", None)
                if sync_models is not None
                else None
            )
            if sync_gen is None:
                return True
            await asyncio.wait_for(
                asyncio.to_thread(
                    lambda: sync_gen(
                        model=model_name, contents="1", config=probe_config
                    )
                ),
                timeout=_MODEL_PROBE_TIMEOUT_SECONDS,
            )
            return True
        except Exception as exc:
            if _is_model_unusable_for_key_exception(exc):
                logger.info(
                    "Excluding unusable Gemini model '%s' for current API key: %s",
                    model_name,
                    exc,
                )
                return False
            # Transient timeouts / temporary non-zero-quota rate limits / thinking-budget 400s
            # do not mean the model is unsupported; keep it available.
            return True

    async def list_available_models(
        self,
        *,
        force_refresh: bool = False,
        verify_usable: bool | None = None,
    ) -> dict[str, Any]:
        """Fetch, filter, and optionally live-probe usable text-generation `gemini*` models (cached 10 min)."""
        now = time.monotonic()
        if (
            not force_refresh
            and self._models_cache is not None
            and now < self._models_cache_expires_at
        ):
            cached_details = [
                dict(item)
                for item in self._models_cache
                if item.get("name") not in self._unusable_models
            ]
            return {
                "models": [item["name"] for item in cached_details],
                "model_details": cached_details,
                "cached": True,
                "cache_ttl_seconds": int(self.model_list_cache_ttl_seconds),
                "verified_usable": self._models_cache_verified,
                "excluded_models": sorted(self._unusable_models),
            }

        if force_refresh:
            self._unusable_models.clear()

        raw_models = await self._invoke_list_models()
        seen: set[str] = set()
        candidates: list[dict[str, Any]] = []
        excluded_static: set[str] = set()
        for entry in raw_models:
            raw_name = _read_model_field(entry, "name", "") or ""
            clean_name = normalize_model_name(str(raw_name))
            if not clean_name or not clean_name.lower().startswith("gemini"):
                continue

            actions = _extract_supported_actions(entry)
            if not any(action.lower() == "generatecontent" for action in actions):
                continue

            if clean_name in seen:
                continue
            seen.add(clean_name)

            output_limit = _read_model_field_any(
                entry, ("output_token_limit", "outputTokenLimit"), None
            )
            if not _is_text_generation_gemini_model(
                clean_name, output_token_limit=output_limit
            ):
                excluded_static.add(clean_name)
                continue

            if clean_name in self._unusable_models:
                continue

            display_name = _read_model_field_any(
                entry, ("display_name", "displayName"), None
            )
            api_description = _read_model_field(entry, "description", None) or ""
            input_limit = _read_model_field_any(
                entry, ("input_token_limit", "inputTokenLimit"), None
            )
            enriched = enrich_model_metadata(
                clean_name,
                provider="Google Gemini",
                display_name=str(display_name) if display_name is not None else None,
                api_description=str(api_description),
                input_token_limit=input_limit,
                output_token_limit=output_limit,
            )
            enriched["input_token_limit"] = input_limit
            enriched["output_token_limit"] = output_limit
            enriched["supported_actions"] = actions
            candidates.append(enriched)

        candidates.sort(key=lambda item: _model_sort_key(item["name"]))

        should_probe = (
            bool(verify_usable)
            if verify_usable is not None
            else (self._client is None)
        )
        filtered = list(candidates)
        if should_probe and candidates:
            probe_client = self._get_genai_client()
            sem = asyncio.Semaphore(_MODEL_PROBE_MAX_CONCURRENCY)

            async def _bounded_probe(item: dict[str, Any]) -> tuple[dict[str, Any], bool]:
                async with sem:
                    ok = await self._probe_single_model_usable(
                        item["name"], client=probe_client
                    )
                    return item, ok

            probe_results = await asyncio.gather(
                *(_bounded_probe(item) for item in candidates)
            )
            usable_items: list[dict[str, Any]] = []
            for item, ok in probe_results:
                if ok:
                    usable_items.append(item)
                else:
                    self._unusable_models.add(item["name"])
            filtered = usable_items

        self._models_cache = [dict(item) for item in filtered]
        self._models_cache_expires_at = now + self.model_list_cache_ttl_seconds
        self._models_cache_verified = should_probe

        all_excluded = sorted(excluded_static | self._unusable_models)
        return {
            "models": [item["name"] for item in filtered],
            "model_details": filtered,
            "cached": False,
            "cache_ttl_seconds": int(self.model_list_cache_ttl_seconds),
            "verified_usable": should_probe,
            "excluded_models": all_excluded,
        }

    def _apply_jitter(self, delay: float) -> float:
        if self.jitter and delay > 0:
            return delay * random.uniform(0.75, 1.25)
        return delay

    def _compute_backoff(self, attempt: int) -> float:
        """Compute exponential backoff delay (with optional bounded jitter) for retry `attempt` (0-indexed)."""
        delay = min(self.max_delay_seconds, self.base_delay_seconds * (2**attempt))
        return self._apply_jitter(delay)

    def _compute_transient_backoff(
        self, retry_index: int, total_attempt_index: int
    ) -> float:
        """Compute backoff for transient network/overload errors (`4s -> 8s -> 16s -> 30s -> 45s` + jitter)."""
        if self._custom_base_delay is not None:
            delay = min(
                self.max_delay_seconds,
                self._custom_base_delay * (2**total_attempt_index),
            )
        else:
            idx = min(retry_index, len(self.transient_backoff_schedule) - 1)
            delay = min(self.max_delay_seconds, self.transient_backoff_schedule[idx])
        return self._apply_jitter(delay)

    def _compute_schema_backoff(
        self, retry_index: int, total_attempt_index: int
    ) -> float:
        """Compute short backoff for structured-output schema parsing errors."""
        if self._custom_base_delay is not None:
            delay = min(
                self.max_delay_seconds,
                self._custom_base_delay * (2**total_attempt_index),
            )
        else:
            delay = min(
                self.schema_max_delay_seconds,
                self.schema_base_delay_seconds * (2**retry_index),
            )
        return self._apply_jitter(delay)

    def _emit_retry_log(self, message: str, level: LogLevel = "warning") -> None:
        """Forward retry/fallback status messages to configured and task-scoped SSE log callbacks."""
        callbacks: list[RetryLogCallback] = []
        if self._on_retry_log is not None:
            callbacks.append(self._on_retry_log)
        ctx_cb = _retry_log_callback_var.get()
        if ctx_cb is not None and ctx_cb not in callbacks:
            callbacks.append(ctx_cb)
        for cb in callbacks:
            try:
                cb(message, level)
            except Exception:
                logger.debug("Retry log callback raised an error.", exc_info=True)

    async def _invoke_generate_content(
        self,
        *,
        model: str,
        contents: str | Sequence[Any],
        config: genai_types.GenerateContentConfig,
    ) -> Any:
        """Invoke `google-genai` async API (falling back to threadpool if an injected stub is sync)."""
        await self._pace_request()
        client = self._get_genai_client()
        aio = getattr(client, "aio", None)
        aio_models = getattr(aio, "models", None) if aio is not None else None
        async_fn = (
            getattr(aio_models, "generate_content", None)
            if aio_models is not None
            else None
        )

        if async_fn is not None:
            coro = async_fn(model=model, contents=contents, config=config)
            return await asyncio.wait_for(coro, timeout=self.timeout_seconds)

        sync_models = getattr(client, "models", None)
        sync_fn = (
            getattr(sync_models, "generate_content", None)
            if sync_models is not None
            else None
        )
        if sync_fn is None:
            raise LLMConfigurationError(
                "Configured Gemini client does not expose `models.generate_content`."
            )
        return await asyncio.wait_for(
            asyncio.to_thread(sync_fn, model=model, contents=contents, config=config),
            timeout=self.timeout_seconds,
        )

    async def _invoke_openai_compat_chat(
        self,
        *,
        contents: str | Sequence[Any],
        system_instruction: str | None = None,
        response_schema: type[BaseModel] | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        is_primary: bool = False,
        is_9router: bool = False,
        is_cross_failover: bool = False,
    ) -> str:
        """Call an OpenAI-compatible `/chat/completions` endpoint via `httpx` (9Router Hermes, Prose Writer, or Gemini fallback)."""
        resolved_api_key = (
            api_key.strip()
            if api_key is not None
            else (
                self.settings.resolved_nine_router_api_key
                if is_9router
                else self.settings.openai_compat_api_key.strip()
            )
        )
        if not resolved_api_key:
            raise LLMConfigurationError(
                "API key is not configured for OpenAI-compatible provider."
            )

        resolved_base_url = (
            base_url.strip().rstrip("/")
            if base_url and base_url.strip()
            else (
                self.settings.resolved_nine_router_base_url
                if is_9router
                else self.settings.resolved_openai_compat_base_url
            )
        )
        resolved_model = (
            model.strip()
            if model and model.strip()
            else (
                self.settings.resolved_hermes_prose_model
                if is_9router
                else self.settings.resolved_openai_compat_model
            )
        )
        api_key = resolved_api_key
        base_url = resolved_base_url
        model = resolved_model
        endpoint = (
            base_url
            if base_url.endswith("/chat/completions")
            else f"{base_url}/chat/completions"
        )
        provider_label = "9Router (Hermes)" if is_9router else "OpenAI-compatible"

        sys_parts: list[str] = []
        if system_instruction:
            sys_parts.append(system_instruction.strip())
        if response_schema is not None:
            schema_json = json.dumps(
                prepare_response_schema_for_gemini(response_schema),
                ensure_ascii=False,
            )
            sys_parts.append(
                "CRITICAL OUTPUT CONTRACT: Return ONLY a single valid JSON object "
                f"conforming strictly to this JSON Schema for `{response_schema.__name__}` "
                "(no markdown fences, no <think> tags, no commentary outside JSON):\n"
                f"{schema_json}"
            )

        messages: list[dict[str, str]] = []
        if sys_parts:
            messages.append({"role": "system", "content": "\n\n".join(sys_parts)})
        messages.append(
            {"role": "user", "content": _flatten_contents_to_text(contents)}
        )

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        if response_schema is not None:
            payload["response_format"] = {"type": "json_object"}
        if temperature is not None:
            payload["temperature"] = temperature
        if max_output_tokens is not None:
            payload["max_tokens"] = max_output_tokens

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        if is_cross_failover and is_9router:
            route_notice = (
                f"Gemini quá tải/timeout giờ cao điểm; tự động chuyển dự phòng sang 9Router ({model})."
            )
            logger.warning("%s", route_notice)
            self._emit_retry_log(route_notice, level="warning")
        elif is_9router:
            route_notice = (
                f"Routing prose task via 9Router ({base_url}, model '{model}')."
            )
            logger.info("%s", route_notice)
            self._emit_retry_log(route_notice, level="info")
        elif is_primary:
            route_notice = (
                f"Routing prose task to OpenAI-compatible Prose Writer ({base_url}, model '{model}')."
            )
            logger.info("%s", route_notice)
            self._emit_retry_log(route_notice, level="info")
        else:
            fallback_notice = (
                f"All Gemini API keys and MODEL_FALLBACKS failed with 429/503/504/Timeout; "
                f"falling back to OpenAI-compatible provider ({base_url}, model '{model}')."
            )
            logger.warning("%s", fallback_notice)
            self._emit_retry_log(fallback_notice, level="warning")

        async def _post(body: dict[str, Any]) -> httpx.Response:
            await self._pace_request()
            if self._openai_http_client is not None:
                return await asyncio.wait_for(
                    self._openai_http_client.post(endpoint, json=body, headers=headers),
                    timeout=self.timeout_seconds,
                )
            async with httpx.AsyncClient(timeout=self.httpx_timeout) as http_client:
                return await asyncio.wait_for(
                    http_client.post(endpoint, json=body, headers=headers),
                    timeout=self.timeout_seconds,
                )

        response = await _post(payload)
        if response.status_code in {400, 422} and "response_format" in payload:
            # Some upstream providers behind 9Router reject `response_format: {"type": "json_object"}`.
            retry_payload = dict(payload)
            retry_payload.pop("response_format", None)
            response = await _post(retry_payload)

        if response.status_code == 404:
            raise LLMModelUnavailableError(
                f"{provider_label} ({model}) returned HTTP 404 (model not found): "
                f"{response.text[:400]}"
            )
        if response.status_code >= 400:
            raise LLMTransientError(
                f"{provider_label} ({model}) returned HTTP {response.status_code}: "
                f"{response.text[:400]}"
            )

        try:
            data = response.json()
        except Exception as exc:
            raise LLMStructuredOutputError(
                f"{provider_label} returned non-JSON HTTP body: {exc}"
            ) from exc

        choices = data.get("choices") or []
        if not choices:
            raise LLMStructuredOutputError(
                f"{provider_label} returned no choices."
            )
        message = choices[0].get("message") or {}
        content = message.get("content", "")
        if isinstance(content, list):
            text_parts = [
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("text")
            ]
            content = "\n".join(text_parts)
        text = str(content or "").strip()
        if response_schema is None:
            text = strip_think_tags(text)
        if not text:
            raise LLMStructuredOutputError(
                f"{provider_label} returned empty message content."
            )
        return text

    async def _execute_with_retry(
        self,
        operation_name: str,
        primary_model: str,
        fn: Callable[[str], Awaitable[Any]],
        *,
        openai_fallback_fn: Callable[[], Awaitable[Any]] | None = None,
        nine_router_fallback_fn: Callable[[], Awaitable[Any]] | None = None,
    ) -> Any:
        """Run an async LLM operation with instant 404 skip, multi-key 429/503/504/Timeout rotation, short backoff, model fallback, and cross-provider failover."""
        normalized_primary = normalize_model_name(primary_model)
        active_model = normalized_primary
        fallback_candidates = self.settings.get_fallback_models(
            current_model=normalized_primary
        )
        all_models = [normalized_primary, *fallback_candidates]

        cross_9router_ready = (
            nine_router_fallback_fn is not None and self._can_use_9router_cross_failover()
        )

        failed_models: set[str] = set()
        skipped_unavailable_models: set[str] = set()
        tried_models: list[str] = []
        tried_keys_by_model: dict[str, set[int]] = {}

        def _next_unfailed_model(current: str) -> str | None:
            for candidate in fallback_candidates:
                if candidate != current and candidate not in failed_models:
                    return candidate
            return None

        def _effective_transient_max_attempts() -> int:
            if self._explicit_transient_max_attempts:
                return self.transient_max_attempts
            if cross_9router_ready:
                # Step 2: retry up to 2 times (3 attempts total) with short backoff (2s, 5s)
                # before failing over to 9Router during peak-hour congestion.
                return FAILOVER_MAX_RETRIES + 1
            eligible_count = sum(
                1 for name in all_models if name not in skipped_unavailable_models
            )
            return max(
                self.transient_max_attempts,
                eligible_count * self.fallback_after_failures,
            )

        def _compute_active_transient_delay(
            retry_index: int, total_attempt_index: int
        ) -> float:
            if cross_9router_ready and not self._explicit_backoff_schedule:
                idx = min(retry_index, len(FAILOVER_BACKOFF_SCHEDULE) - 1)
                return self._apply_jitter(FAILOVER_BACKOFF_SCHEDULE[idx])
            return self._compute_transient_backoff(retry_index, total_attempt_index)

        async def _try_cross_provider_failover(last_exc: Exception) -> Any | None:
            if cross_9router_ready and nine_router_fallback_fn is not None:
                try:
                    return await nine_router_fallback_fn()
                except Exception as nr_exc:
                    msg = (
                        f"Chuyển dự phòng sang 9Router cũng gặp lỗi ({type(nr_exc).__name__}: {nr_exc})."
                    )
                    logger.warning("%s", msg)
                    self._emit_retry_log(msg, level="warning")
                    if openai_fallback_fn is not None and self._can_use_openai_compat_fallback():
                        return await openai_fallback_fn()
                    raise LLMTransientError(
                        f"{operation_name} failed on Gemini ({last_exc}) and 9Router failover ({nr_exc})"
                    ) from nr_exc
            if openai_fallback_fn is not None and self._can_use_openai_compat_fallback():
                return await openai_fallback_fn()
            return None

        transient_failures = 0
        schema_failures = 0
        consecutive_overload_failures = 0
        had_overload_failure = False
        had_failover_trigger = False
        total_attempts = 0
        configured_key_count = (
            1
            if self._client is not None
            else max(1, len(self._get_configured_api_keys()))
        )

        while True:
            total_attempts += 1
            if not tried_models or tried_models[-1] != active_model:
                tried_models.append(active_model)
            operation_label = f"{operation_name}[{active_model}]"
            try:
                return await fn(active_model)
            except Exception as exc:
                if isinstance(exc, LLMConfigurationError):
                    if (
                        openai_fallback_fn is not None
                        and self._can_use_openai_compat_fallback()
                    ):
                        return await openai_fallback_fn()
                    raise

                # 1) 404 NOT_FOUND / 403 model access denied / unsupported / zero-quota model:
                #    NEVER retry or sleep; evict from usable cache and switch to next untried fallback.
                if _is_model_unavailable_exception(exc) or (
                    configured_key_count <= 1
                    and _is_model_unusable_for_key_exception(exc)
                ):
                    self._mark_model_unusable(active_model)
                    failed_models.add(active_model)
                    skipped_unavailable_models.add(active_model)
                    next_model = _next_unfailed_model(active_model)
                    if next_model is not None:
                        msg = (
                            f"Model '{active_model}' is unavailable or unsupported ({exc}); "
                            f"skipping immediately without retry and switching to fallback model '{next_model}'."
                        )
                        logger.warning("%s", msg)
                        self._emit_retry_log(msg, level="warning")
                        active_model = next_model
                        consecutive_overload_failures = 0
                        continue

                    msg = (
                        f"Model '{active_model}' is unavailable or unsupported ({exc}) "
                        f"and no remaining fallback models are available "
                        f"(tried: {', '.join(tried_models)})."
                    )
                    logger.error("%s", msg)
                    self._emit_retry_log(msg, level="error")
                    raise LLMModelUnavailableError(
                        f"{operation_label} failed: {msg}"
                    ) from exc

                # 2) Transient overload (429/503/504) or network/timeout errors:
                #    Step 1: 30s cooldown & rotate GEMINI_API_KEYS immediately on 429/503/504/Timeout.
                #    Step 2: Retry with backoff + jitter (2s, 5s when cross-provider failover active).
                #    Step 3: Cross-provider failover to 9Router (hermes_prose_model) or OpenAI-compatible fallback.
                if _is_transient_exception(exc):
                    is_overload = _is_overload_exception(exc)
                    is_failover_trigger = _is_failover_trigger_exception(exc)
                    if is_overload:
                        had_overload_failure = True
                    if is_failover_trigger:
                        had_failover_trigger = True
                        tried_for_model = tried_keys_by_model.setdefault(
                            active_model, set()
                        )
                        if self._rotate_api_key_on_overload(
                            active_model=active_model,
                            tried_keys_for_model=tried_for_model,
                            exc=exc,
                        ):
                            # Immediate switch to next healthy key on the same model without sleeping.
                            continue

                        # When multiple keys are configured and all keys failed on `active_model`:
                        if self._client is None and configured_key_count > 1:
                            tried_for_model.add(
                                self._current_key_index % configured_key_count
                            )
                            if len(tried_for_model) >= configured_key_count:
                                failed_models.add(active_model)
                                next_model = _next_unfailed_model(active_model)
                                if next_model is not None:
                                    # Clear per-key cooldowns for the newly selected fallback model so every key can try it.
                                    self._key_cooldown_until.clear()
                                    self._current_key_index = 0
                                    msg = (
                                        f"All {configured_key_count} Gemini API keys returned 429/503/504/Timeout on "
                                        f"'{active_model}'; switching immediately to fallback model '{next_model}'."
                                    )
                                    logger.warning("%s", msg)
                                    self._emit_retry_log(msg, level="warning")
                                    active_model = next_model
                                    consecutive_overload_failures = 0
                                    continue

                                failover_res = await _try_cross_provider_failover(exc)
                                if failover_res is not None:
                                    return failover_res

                    transient_failures += 1
                    if is_overload:
                        consecutive_overload_failures += 1
                    else:
                        consecutive_overload_failures = 0

                    effective_max_attempts = _effective_transient_max_attempts()
                    if transient_failures >= effective_max_attempts:
                        if had_failover_trigger:
                            failover_res = await _try_cross_provider_failover(exc)
                            if failover_res is not None:
                                return failover_res
                        elif (
                            had_overload_failure
                            and openai_fallback_fn is not None
                            and self._can_use_openai_compat_fallback()
                        ):
                            return await openai_fallback_fn()
                        raise LLMTransientError(
                            f"{operation_label} failed after {total_attempts} attempt(s) "
                            f"({transient_failures} transient error(s)): {exc}"
                        ) from exc

                    switched_from: str | None = None
                    if consecutive_overload_failures >= self.fallback_after_failures:
                        next_model = _next_unfailed_model(active_model)
                        if next_model is not None:
                            failed_models.add(active_model)
                            switched_from = active_model
                            active_model = next_model
                            consecutive_overload_failures = 0
                        else:
                            failover_res = await _try_cross_provider_failover(exc)
                            if failover_res is not None:
                                return failover_res

                    delay = _compute_active_transient_delay(
                        transient_failures - 1, total_attempts - 1
                    )
                    if switched_from is not None:
                        msg = (
                            f"Model '{switched_from}' returned 503/429 "
                            f"{self.fallback_after_failures} times consecutively ({exc}); "
                            f"switching to fallback model '{active_model}' and retrying in {delay:.1f}s "
                            f"(attempt {transient_failures + 1}/{effective_max_attempts})."
                        )
                    else:
                        msg = (
                            f"LLM transient error on '{active_model}' "
                            f"(attempt {transient_failures}/{effective_max_attempts}): {exc}. "
                            f"Retrying in {delay:.1f}s..."
                        )
                    logger.warning("%s", msg)
                    self._emit_retry_log(msg, level="warning")
                    await self._sleep(delay)
                    continue

                # 3) Structured-output / empty-response schema parsing errors
                if _is_schema_exception(exc):
                    schema_failures += 1
                    consecutive_overload_failures = 0
                    if schema_failures > self.schema_max_retries:
                        raise

                    delay = self._compute_schema_backoff(
                        schema_failures - 1, total_attempts - 1
                    )
                    msg = (
                        f"LLM structured output error on '{active_model}' "
                        f"(attempt {schema_failures}/{self.schema_max_retries + 1}): {exc}. "
                        f"Retrying in {delay:.1f}s..."
                    )
                    logger.warning("%s", msg)
                    self._emit_retry_log(msg, level="warning")
                    await self._sleep(delay)
                    continue

                if isinstance(exc, LLMError):
                    raise
                raise LLMError(f"{operation_label} failed: {exc}") from exc

    async def generate_structured(
        self,
        contents: str | Sequence[Any],
        response_schema: type[T],
        *,
        tier: ModelTier = "smart",
        task_role: TaskRole | None = None,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        thinking_level: ThinkingLevelName | None = None,
    ) -> T:
        """Route structured JSON output to `MODEL_DATA_CODE` (Gemini) or `MODEL_PROSE_WRITER` (OpenAI-compat / Gemini fallback)."""
        provider, routed_model = self.resolve_route(
            tier,
            task_role=task_role,
            response_schema=response_schema,
            system_instruction=system_instruction,
        )

        last_schema_error: list[str] = [""]

        async def _call(active_model: str) -> T:
            effective_contents = (
                _append_schema_repair_feedback(
                    contents,
                    error_hint=last_schema_error[0],
                    schema_name=response_schema.__name__,
                )
                if last_schema_error[0]
                else contents
            )
            config = self._build_generate_content_config(
                model=active_model,
                system_instruction=system_instruction,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                response_schema=response_schema,
                tier=tier,
                thinking_level=thinking_level,
            )
            response = await self._invoke_generate_content(
                model=active_model,
                contents=effective_contents,
                config=config,
            )
            try:
                return _parse_structured_response(response, response_schema)
            except LLMStructuredOutputError as exc:
                last_schema_error[0] = _format_validation_error_hint(exc, response_schema)
                raise

        async def _openai_fallback() -> T:
            raw_text = await self._invoke_openai_compat_chat(
                contents=contents,
                system_instruction=system_instruction,
                response_schema=response_schema,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
            try:
                return _parse_json_into_schema(raw_text, response_schema)
            except LLMStructuredOutputError as exc:
                hint = _format_validation_error_hint(exc, response_schema)
                repaired_text = await self._invoke_openai_compat_chat(
                    contents=_append_schema_repair_feedback(
                        contents,
                        error_hint=hint,
                        schema_name=response_schema.__name__,
                    ),
                    system_instruction=system_instruction,
                    response_schema=response_schema,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                )
                return _parse_json_into_schema(repaired_text, response_schema)

        async def _nine_router_fallback() -> T:
            nr_model = self.settings.resolved_hermes_prose_model
            raw_text = await self._invoke_openai_compat_chat(
                contents=contents,
                system_instruction=system_instruction,
                response_schema=response_schema,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                base_url=self.settings.resolved_nine_router_base_url,
                api_key=self.settings.resolved_nine_router_api_key,
                model=nr_model,
                is_primary=False,
                is_9router=True,
                is_cross_failover=True,
            )
            try:
                return _parse_json_into_schema(raw_text, response_schema)
            except LLMStructuredOutputError as exc:
                hint = _format_validation_error_hint(exc, response_schema)
                repaired_text = await self._invoke_openai_compat_chat(
                    contents=_append_schema_repair_feedback(
                        contents,
                        error_hint=hint,
                        schema_name=response_schema.__name__,
                    ),
                    system_instruction=system_instruction,
                    response_schema=response_schema,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    base_url=self.settings.resolved_nine_router_base_url,
                    api_key=self.settings.resolved_nine_router_api_key,
                    model=nr_model,
                    is_primary=False,
                    is_9router=True,
                    is_cross_failover=True,
                )
                return _parse_json_into_schema(repaired_text, response_schema)

        if provider == "9router":
            try:
                raw_text = await self._invoke_openai_compat_chat(
                    contents=contents,
                    system_instruction=system_instruction,
                    response_schema=response_schema,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    base_url=self.settings.resolved_nine_router_base_url,
                    api_key=self.settings.resolved_nine_router_api_key,
                    model=routed_model,
                    is_primary=True,
                    is_9router=True,
                )
                try:
                    return _parse_json_into_schema(raw_text, response_schema)
                except LLMStructuredOutputError as schema_exc:
                    hint = _format_validation_error_hint(schema_exc, response_schema)
                    self._emit_retry_log(
                        f"9Router ({routed_model}) schema validation failed ({hint}); "
                        "retrying once with error feedback.",
                        level="warning",
                    )
                    repaired_text = await self._invoke_openai_compat_chat(
                        contents=_append_schema_repair_feedback(
                            contents,
                            error_hint=hint,
                            schema_name=response_schema.__name__,
                        ),
                        system_instruction=system_instruction,
                        response_schema=response_schema,
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                        base_url=self.settings.resolved_nine_router_base_url,
                        api_key=self.settings.resolved_nine_router_api_key,
                        model=routed_model,
                        is_primary=True,
                        is_9router=True,
                    )
                    return _parse_json_into_schema(repaired_text, response_schema)
            except Exception as exc:
                if self._client is not None or self._get_configured_api_keys():
                    fallback_gemini = self.settings.resolved_model_data_code
                    msg = (
                        f"[9Router Fallback] 9Router ({self.settings.resolved_nine_router_base_url}, "
                        f"model '{routed_model}') gặp lỗi ({type(exc).__name__}: {exc}); "
                        f"tự động chuyển dự phòng sang Gemini ({fallback_gemini})."
                    )
                    logger.warning("%s", msg)
                    self._emit_retry_log(msg, level="warning")
                    return await self._execute_with_retry(
                        f"generate_structured:{response_schema.__name__}",
                        fallback_gemini,
                        _call,
                        openai_fallback_fn=None,
                        nine_router_fallback_fn=None,
                    )
                raise

        if provider == "openai_compat":
            try:
                raw_text = await self._invoke_openai_compat_chat(
                    contents=contents,
                    system_instruction=system_instruction,
                    response_schema=response_schema,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    base_url=self.settings.resolved_prose_writer_base_url,
                    api_key=self.settings.resolved_prose_writer_api_key,
                    model=routed_model,
                    is_primary=True,
                )
                try:
                    return _parse_json_into_schema(raw_text, response_schema)
                except LLMStructuredOutputError as schema_exc:
                    hint = _format_validation_error_hint(schema_exc, response_schema)
                    self._emit_retry_log(
                        f"Primary Prose Writer ({routed_model}) schema validation failed ({hint}); "
                        "retrying once with error feedback.",
                        level="warning",
                    )
                    repaired_text = await self._invoke_openai_compat_chat(
                        contents=_append_schema_repair_feedback(
                            contents,
                            error_hint=hint,
                            schema_name=response_schema.__name__,
                        ),
                        system_instruction=system_instruction,
                        response_schema=response_schema,
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                        base_url=self.settings.resolved_prose_writer_base_url,
                        api_key=self.settings.resolved_prose_writer_api_key,
                        model=routed_model,
                        is_primary=True,
                    )
                    return _parse_json_into_schema(repaired_text, response_schema)
            except Exception as exc:
                if self._client is not None or self._get_configured_api_keys():
                    msg = (
                        f"Primary Prose Writer ({routed_model}) failed ({exc}); "
                        f"falling back to Gemini ({self.settings.get_model_name('smart')})."
                    )
                    logger.warning("%s", msg)
                    self._emit_retry_log(msg, level="warning")
                    return await self._execute_with_retry(
                        f"generate_structured:{response_schema.__name__}",
                        self.settings.get_model_name("smart"),
                        _call,
                        openai_fallback_fn=None,
                    )
                raise

        return await self._execute_with_retry(
            f"generate_structured:{response_schema.__name__}",
            routed_model,
            _call,
            openai_fallback_fn=_openai_fallback,
            nine_router_fallback_fn=_nine_router_fallback,
        )

    async def generate_text(
        self,
        contents: str | Sequence[Any],
        *,
        tier: ModelTier = "fast",
        task_role: TaskRole | None = None,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        thinking_level: ThinkingLevelName | None = None,
    ) -> str:
        """Route plain text generation to `MODEL_DATA_CODE` (Gemini) or 9Router Hermes / OpenAI-compat with Gemini fallback."""
        provider, routed_model = self.resolve_route(
            tier,
            task_role=task_role,
            response_schema=None,
            system_instruction=system_instruction,
        )

        async def _call(active_model: str) -> str:
            config = self._build_generate_content_config(
                model=active_model,
                system_instruction=system_instruction,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                response_schema=None,
                tier=tier,
                thinking_level=thinking_level,
            )
            response = await self._invoke_generate_content(
                model=active_model,
                contents=contents,
                config=config,
            )
            text = _extract_response_text(response)
            if not text:
                raise LLMStructuredOutputError(
                    f"Empty text response received from model '{active_model}'."
                )
            return text

        async def _openai_fallback() -> str:
            return await self._invoke_openai_compat_chat(
                contents=contents,
                system_instruction=system_instruction,
                response_schema=None,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )

        async def _nine_router_text_fallback() -> str:
            return await self._invoke_openai_compat_chat(
                contents=contents,
                system_instruction=system_instruction,
                response_schema=None,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                base_url=self.settings.resolved_nine_router_base_url,
                api_key=self.settings.resolved_nine_router_api_key,
                model=self.settings.resolved_hermes_prose_model,
                is_primary=False,
                is_9router=True,
                is_cross_failover=True,
            )

        if provider == "9router":
            try:
                return await self._invoke_openai_compat_chat(
                    contents=contents,
                    system_instruction=system_instruction,
                    response_schema=None,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    base_url=self.settings.resolved_nine_router_base_url,
                    api_key=self.settings.resolved_nine_router_api_key,
                    model=routed_model,
                    is_primary=True,
                    is_9router=True,
                )
            except Exception as exc:
                if self._client is not None or self._get_configured_api_keys():
                    fallback_gemini = self.settings.resolved_model_data_code
                    msg = (
                        f"[9Router Fallback] 9Router ({self.settings.resolved_nine_router_base_url}, "
                        f"model '{routed_model}') gặp lỗi ({type(exc).__name__}: {exc}); "
                        f"tự động chuyển dự phòng sang Gemini ({fallback_gemini})."
                    )
                    logger.warning("%s", msg)
                    self._emit_retry_log(msg, level="warning")
                    return await self._execute_with_retry(
                        "generate_text",
                        fallback_gemini,
                        _call,
                        openai_fallback_fn=None,
                        nine_router_fallback_fn=None,
                    )
                raise

        if provider == "openai_compat":
            try:
                return await self._invoke_openai_compat_chat(
                    contents=contents,
                    system_instruction=system_instruction,
                    response_schema=None,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    base_url=self.settings.resolved_prose_writer_base_url,
                    api_key=self.settings.resolved_prose_writer_api_key,
                    model=routed_model,
                    is_primary=True,
                )
            except Exception as exc:
                if self._client is not None or self._get_configured_api_keys():
                    msg = (
                        f"Primary Prose Writer ({routed_model}) failed ({exc}); "
                        f"falling back to Gemini ({self.settings.get_model_name('smart')})."
                    )
                    logger.warning("%s", msg)
                    self._emit_retry_log(msg, level="warning")
                    return await self._execute_with_retry(
                        "generate_text",
                        self.settings.get_model_name("smart"),
                        _call,
                        openai_fallback_fn=None,
                    )
                raise

        return await self._execute_with_retry(
            "generate_text",
            routed_model,
            _call,
            openai_fallback_fn=_openai_fallback,
            nine_router_fallback_fn=_nine_router_text_fallback,
        )
