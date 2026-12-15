"""Unit & API tests for dynamic Gemini model routing, instant 404 fallback skip, and SQLite app_settings persistence."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from pydantic import BaseModel

from app.config import (
    DEFAULT_MODEL_FALLBACKS,
    DEFAULT_MODEL_FAST,
    DEFAULT_MODEL_SMART,
    Settings,
)
from app.database import Database
from app.main import create_app
from app.pipeline.orchestrator import PipelineOrchestrator
from app.services.llm_client import (
    LLMClient,
    LLMModelUnavailableError,
    bind_llm_retry_logger,
)


class _SimpleSchema(BaseModel):
    answer: str


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text
        self.parsed = None


def _make_404_error(
    model: str = "gemini-2.5-pro",
    message: str | None = None,
) -> genai_errors.APIError:
    msg = (
        message
        or f"models/{model} is not found for API version v1beta, or is not supported for generateContent."
    )
    return genai_errors.APIError(
        404,
        {"error": {"code": 404, "message": msg, "status": "NOT_FOUND"}},
    )


def _make_unsupported_400_error(model: str = "gemini-old") -> genai_errors.APIError:
    return genai_errors.APIError(
        400,
        {
            "error": {
                "code": 400,
                "message": f"Model '{model}' has been deprecated and is not supported for generateContent.",
                "status": "INVALID_ARGUMENT",
            }
        },
    )


def _make_503_error(
    message: str = "Service is temporarily overloaded.",
) -> genai_errors.APIError:
    return genai_errors.APIError(
        503,
        {"error": {"code": 503, "message": message, "status": "UNAVAILABLE"}},
    )


def _make_429_error(
    message: str = "Quota exceeded for model.",
) -> genai_errors.APIError:
    return genai_errors.APIError(
        429,
        {"error": {"code": 429, "message": message, "status": "RESOURCE_EXHAUSTED"}},
    )


def _make_fake_genai_client(
    outcomes: list[Any],
    recorded_models: list[str],
    listed_models: list[Any] | None = None,
    list_counter: list[int] | None = None,
) -> Any:
    class _FakeAsyncModels:
        async def generate_content(
            self, *, model: str, contents: Any, config: Any = None
        ) -> Any:
            recorded_models.append(model)
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    class _FakeSyncModels:
        def list(self) -> list[Any]:
            if list_counter is not None:
                list_counter[0] += 1
            return list(listed_models or [])

    class _FakeGenAIClient:
        def __init__(self) -> None:
            self.aio = SimpleNamespace(models=_FakeAsyncModels())
            self.models = _FakeSyncModels()

    return _FakeGenAIClient()


# ---------------------------------------------------------------------------
# (a) 404 NOT_FOUND / Unsupported Model Instant Skip Tests
# ---------------------------------------------------------------------------


def test_default_settings_do_not_hardcode_gemini_2_5_pro() -> None:
    """Default configuration uses MODEL_FALLBACKS and never hardcodes gemini-2.5-pro."""
    assert DEFAULT_MODEL_FAST != "gemini-2.5-pro"
    assert DEFAULT_MODEL_SMART != "gemini-2.5-pro"
    assert "gemini-2.5-pro" not in DEFAULT_MODEL_FALLBACKS


@pytest.mark.asyncio
async def test_llm_client_404_not_found_skips_immediately_without_retry_or_backoff() -> (
    None
):
    """When primary model returns 404 NOT_FOUND, call it exactly once with 0 sleep and switch immediately."""
    recorded_models: list[str] = []
    recorded_sleeps: list[float] = []
    retry_logs: list[tuple[str, str]] = []

    outcomes: list[Any] = [
        _make_404_error("gemini-2.5-pro"),
        _FakeResponse(text='{"answer": "ok from fallback"}'),
    ]

    async def fake_sleep(delay: float) -> None:
        recorded_sleeps.append(delay)

    settings = Settings(
        GEMINI_API_KEY="unit-test-key",
        MODEL_FAST="gemini-2.5-flash",
        MODEL_SMART="gemini-2.5-pro",
        MODEL_FALLBACKS="gemini-2.5-flash,gemini-2.5-flash-lite",
    )
    llm = LLMClient(
        settings=settings,
        client=_make_fake_genai_client(outcomes, recorded_models),
        jitter=False,
        sleep_fn=fake_sleep,
    )

    with bind_llm_retry_logger(lambda msg, lvl: retry_logs.append((lvl, msg))):
        result = await llm.generate_structured(
            "Explain attention", _SimpleSchema, tier="smart"
        )

    assert result == _SimpleSchema(answer="ok from fallback")
    assert recorded_models == ["gemini-2.5-pro", "gemini-2.5-flash"]
    assert recorded_models.count("gemini-2.5-pro") == 1
    assert recorded_sleeps == []
    assert len(retry_logs) == 1
    assert retry_logs[0][0] == "warning"
    assert "gemini-2.5-pro" in retry_logs[0][1]
    assert "gemini-2.5-flash" in retry_logs[0][1]


@pytest.mark.asyncio
async def test_llm_client_404_and_unsupported_chain_skips_all_bad_models_and_raises_when_exhausted() -> (
    None
):
    """Skip multiple 404/deprecated models immediately without sleep; raise LLMModelUnavailableError if none left."""
    recorded_models: list[str] = []
    recorded_sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        recorded_sleeps.append(delay)

    settings = Settings(
        GEMINI_API_KEY="unit-test-key",
        MODEL_FAST="gemini-dead-1",
        MODEL_SMART="gemini-dead-1",
        MODEL_FALLBACKS="gemini-dead-2, gemini-2.5-flash-lite",
    )

    # 1) First two unavailable -> third succeeds immediately with 0 sleeps
    llm_ok = LLMClient(
        settings=settings,
        client=_make_fake_genai_client(
            [
                _make_404_error("gemini-dead-1"),
                _make_unsupported_400_error("gemini-dead-2"),
                _FakeResponse(text="Recovered on 3rd model"),
            ],
            recorded_models,
        ),
        jitter=False,
        sleep_fn=fake_sleep,
    )
    assert await llm_ok.generate_text("Hello", tier="fast") == "Recovered on 3rd model"
    assert recorded_models == [
        "gemini-dead-1",
        "gemini-dead-2",
        "gemini-2.5-flash-lite",
    ]
    assert recorded_sleeps == []

    # 2) All models 404 -> raises LLMModelUnavailableError with 0 sleeps and 1 attempt per model
    exhausted_models: list[str] = []
    exhausted_sleeps: list[float] = []
    exhausted_logs: list[tuple[str, str]] = []

    async def capture_sleep(delay: float) -> None:
        exhausted_sleeps.append(delay)

    llm_exhaust = LLMClient(
        settings=settings,
        client=_make_fake_genai_client(
            [
                _make_404_error("gemini-dead-1"),
                _make_404_error("gemini-dead-2"),
                _make_404_error("gemini-2.5-flash-lite"),
            ],
            exhausted_models,
        ),
        jitter=False,
        sleep_fn=capture_sleep,
        on_retry_log=lambda msg, lvl: exhausted_logs.append((lvl, msg)),
    )
    with pytest.raises(LLMModelUnavailableError):
        await llm_exhaust.generate_text("Hello", tier="fast")

    assert exhausted_models == [
        "gemini-dead-1",
        "gemini-dead-2",
        "gemini-2.5-flash-lite",
    ]
    assert exhausted_sleeps == []
    assert exhausted_logs[-1][0] == "error"


@pytest.mark.asyncio
async def test_llm_client_overload_slides_across_multiple_fallbacks_and_never_repeats_failed_models() -> (
    None
):
    """503/429 backoff slides down the full MODEL_FALLBACKS chain, combining with instant 404 skip without repeats."""
    recorded_models: list[str] = []
    recorded_sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        recorded_sleeps.append(delay)

    settings = Settings(
        GEMINI_API_KEY="unit-test-key",
        MODEL_FAST="gemini-m1",
        MODEL_SMART="gemini-m1",
        MODEL_FALLBACKS="gemini-m1, gemini-m2, gemini-m3, gemini-m2",
    )
    assert settings.get_fallback_models("gemini-m1") == ["gemini-m2", "gemini-m3"]

    # m1 fails 503 x2 -> switches to m2 (sleep 4, 8); m2 fails 404 -> instantly skips to m3 (no sleep!); m3 succeeds
    llm = LLMClient(
        settings=settings,
        client=_make_fake_genai_client(
            [
                _make_503_error(),
                _make_429_error(),
                _make_404_error("gemini-m2"),
                _FakeResponse(text="Final fallback succeeded"),
            ],
            recorded_models,
        ),
        fallback_after_failures=2,
        jitter=False,
        sleep_fn=fake_sleep,
    )
    text = await llm.generate_text("Hi", tier="smart")
    assert text == "Final fallback succeeded"
    assert recorded_models == ["gemini-m1", "gemini-m1", "gemini-m2", "gemini-m3"]
    assert recorded_sleeps == [4.0, 8.0]


# ---------------------------------------------------------------------------
# (b) GET /api/models & PUT /api/settings/models API + SQLite Runtime Tests
# ---------------------------------------------------------------------------


def test_api_models_list_cache_refresh_and_put_settings_updates_runtime_and_persists(
    tmp_path: Path,
) -> None:
    """Verify GET /api/models filtering/prefix-strip/10m-cache/refresh and PUT /api/settings/models persistence."""
    workspaces_dir = tmp_path / "workspaces"
    db_path = tmp_path / "models_test.db"
    settings = Settings(
        GEMINI_API_KEY="unit-test-key",
        MODEL_FAST="gemini-2.5-flash",
        MODEL_SMART="gemini-2.5-flash",
        MODEL_FALLBACKS="gemini-2.5-flash-lite",
        WORKSPACES_DIR=workspaces_dir,
        DATABASE_PATH=db_path,
    )
    db = Database(db_path)

    fake_listed = [
        SimpleNamespace(
            name="models/gemini-2.5-flash",
            display_name="Gemini 2.5 Flash",
            description="Fast multimodal model",
            input_token_limit=1048576,
            output_token_limit=65536,
            supported_actions=["generateContent", "countTokens"],
        ),
        SimpleNamespace(
            name="models/gemini-2.5-flash-lite",
            display_name="Gemini 2.5 Flash-Lite",
            description="Lightweight model",
            input_token_limit=1048576,
            output_token_limit=65536,
            supported_actions=["generateContent"],
        ),
        SimpleNamespace(
            name="models/gemini-2.0-flash",
            display_name="Gemini 2.0 Flash",
            description="Previous gen flash",
            input_token_limit=1048576,
            output_token_limit=8192,
            supported_actions=["generateContent"],
        ),
        SimpleNamespace(
            name="models/gemini-embedding-001",
            display_name="Gemini Embedding",
            description="Embeddings only",
            supported_actions=["embedContent"],
        ),
        SimpleNamespace(
            name="models/imagen-3.0-generate-002",
            display_name="Imagen 3",
            description="Image generator",
            supported_actions=["predict"],
        ),
        SimpleNamespace(
            name="models/text-embedding-004",
            display_name="Text Embedding",
            description="Non-gemini embedding",
            supported_actions=["embedContent"],
        ),
    ]
    list_counter = [0]
    recorded_models: list[str] = []
    fake_genai = _make_fake_genai_client(
        outcomes=[],
        recorded_models=recorded_models,
        listed_models=fake_listed,
        list_counter=list_counter,
    )
    llm_client = LLMClient(settings=settings, client=fake_genai)
    orchestrator = PipelineOrchestrator(
        db=db,
        settings=settings,
        llm=llm_client,
        workspaces_dir=workspaces_dir,
    )
    app = create_app(
        settings=settings,
        db=db,
        orchestrator=orchestrator,
        llm_client=llm_client,
    )

    with TestClient(app) as client:
        # 1) GET /api/models fetches, filters gemini* + generateContent, strips `models/`
        res1 = client.get("/api/models")
        assert res1.status_code == 200
        body1 = res1.json()
        assert body1["error"] is None
        assert body1["cached"] is False
        assert body1["cache_ttl_seconds"] == 600
        assert body1["models"] == [
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-2.0-flash",
        ]
        assert all(not m.startswith("models/") for m in body1["models"])
        assert body1["model_fast"] == "gemini-2.5-flash"
        assert body1["model_smart"] == "gemini-2.5-flash"
        assert body1["model_fallbacks"] == ["gemini-2.5-flash-lite"]
        assert list_counter[0] == 1

        # 2) Second GET /api/models hits the 10-minute in-memory cache
        res2 = client.get("/api/models")
        assert res2.status_code == 200
        assert res2.json()["cached"] is True
        assert list_counter[0] == 1

        # 3) GET /api/models?refresh=true bypasses cache
        res3 = client.get("/api/models?refresh=true")
        assert res3.status_code == 200
        assert res3.json()["cached"] is False
        assert list_counter[0] == 2

        # 4) PUT /api/settings/models rejects empty model_smart
        bad_put = client.put("/api/settings/models", json={"model_smart": "   "})
        assert bad_put.status_code == 422

        # 5) PUT /api/settings/models saves to SQLite and updates runtime LLMClient immediately
        put_res = client.put(
            "/api/settings/models",
            json={
                "model_fast": "models/gemini-2.5-flash-lite",
                "model_smart": "gemini-2.0-flash",
                "model_fallbacks": ["models/gemini-2.5-flash", "gemini-2.5-flash-lite"],
            },
        )
        assert put_res.status_code == 200
        put_body = put_res.json()
        assert put_body["status"] == "updated"
        assert put_body["model_fast"] == "gemini-2.5-flash-lite"
        assert put_body["model_smart"] == "gemini-2.0-flash"
        assert put_body["model_fallbacks"] == [
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
        ]

        # Runtime settings + LLMClient reflect change immediately without restart
        assert llm_client.resolve_model("fast") == "gemini-2.5-flash-lite"
        assert llm_client.resolve_model("smart") == "gemini-2.0-flash"
        assert llm_client.settings.fallback_models == [
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
        ]

        # SQLite app_settings persisted the overrides
        assert db.get_model_overrides() == {
            "model_fast": "gemini-2.5-flash-lite",
            "model_smart": "gemini-2.0-flash",
            "model_fallbacks": "gemini-2.5-flash,gemini-2.5-flash-lite",
        }

        # GET /api/models reflects updated active routing immediately
        res4 = client.get("/api/models")
        assert res4.status_code == 200
        body4 = res4.json()
        assert body4["model_fast"] == "gemini-2.5-flash-lite"
        assert body4["model_smart"] == "gemini-2.0-flash"
        assert body4["model_fallbacks"] == ["gemini-2.5-flash", "gemini-2.5-flash-lite"]

        # Header UI renders the interactive popover with the updated active model (no hardcoded 2.5-pro)
        idx = client.get("/")
        assert idx.status_code == 200
        assert "header-model-selector-btn" in idx.text
        assert "header-model-popover" in idx.text
        assert "gemini-2.0-flash" in idx.text
        assert "gemini-2.5-pro" not in idx.text

    # 6) Simulate server restart: fresh Settings hydrates persisted overrides from SQLite app_settings
    restarted_settings = Settings(
        GEMINI_API_KEY="unit-test-key",
        MODEL_FAST="gemini-2.5-flash",
        MODEL_SMART="gemini-2.5-flash",
        MODEL_FALLBACKS="gemini-2.5-flash-lite",
        WORKSPACES_DIR=workspaces_dir,
        DATABASE_PATH=db_path,
    )
    restarted_app = create_app(settings=restarted_settings, db=db)
    with TestClient(restarted_app) as restarted_client:
        assert restarted_settings.get_model_name("fast") == "gemini-2.5-flash-lite"
        assert restarted_settings.get_model_name("smart") == "gemini-2.0-flash"
        assert restarted_settings.fallback_models == [
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
        ]
        assert (
            restarted_app.state.orchestrator.llm.resolve_model("smart")
            == "gemini-2.0-flash"
        )
        assert restarted_client.get("/health").status_code == 200


@pytest.mark.asyncio
async def test_list_available_models_filters_nontext_and_probes_key_usability() -> None:
    """Filter out TTS/image/audio/robotics/legacy models and probe per-key usability (excluding gemini-4-neon 403/404 and 429 limit:0)."""
    listed = [
        SimpleNamespace(
            name="models/gemini-4-neon",
            display_name="Gemini 4 Neon",
            description="Restricted preview",
            output_token_limit=65536,
            supported_actions=["generateContent"],
        ),
        SimpleNamespace(
            name="models/gemini-2.5-pro",
            display_name="Gemini 2.5 Pro",
            description="Zero-quota on free key",
            output_token_limit=65536,
            supported_actions=["generateContent"],
        ),
        SimpleNamespace(
            name="models/gemini-2.5-flash",
            display_name="Gemini 2.5 Flash",
            description="Usable flash model",
            output_token_limit=65536,
            supported_actions=["generateContent"],
        ),
        SimpleNamespace(
            name="models/gemini-2.5-flash-lite",
            display_name="Gemini 2.5 Flash-Lite",
            description="Transiently busy but supported",
            output_token_limit=65536,
            supported_actions=["generateContent"],
        ),
        SimpleNamespace(
            name="models/gemini-2.5-flash-image",
            display_name="Gemini 2.5 Flash Image",
            description="Image generation only",
            output_token_limit=8192,
            supported_actions=["generateContent"],
        ),
        SimpleNamespace(
            name="models/gemini-2.5-flash-preview-tts",
            display_name="Gemini 2.5 TTS",
            description="Audio TTS only",
            output_token_limit=8192,
            supported_actions=["generateContent"],
        ),
        SimpleNamespace(
            name="models/gemini-2.5-flash-native-audio-preview",
            display_name="Gemini Audio",
            description="Native audio streaming",
            output_token_limit=8192,
            supported_actions=["generateContent"],
        ),
        SimpleNamespace(
            name="models/gemini-robotics-er-1.5-preview",
            display_name="Gemini Robotics",
            description="Robotics model",
            output_token_limit=8192,
            supported_actions=["generateContent"],
        ),
        SimpleNamespace(
            name="models/gemini-1.5-pro",
            display_name="Gemini 1.5 Pro",
            description="Retired legacy model",
            output_token_limit=8192,
            supported_actions=["generateContent"],
        ),
    ]

    probed: list[str] = []

    class _ProbingAsyncModels:
        async def generate_content(
            self, *, model: str, contents: Any, config: Any = None
        ) -> Any:
            probed.append(model)
            if model == "gemini-4-neon":
                raise genai_errors.APIError(
                    403,
                    {
                        "error": {
                            "code": 403,
                            "message": "Caller does not have access to model gemini-4-neon.",
                            "status": "PERMISSION_DENIED",
                        }
                    },
                )
            if model == "gemini-2.5-pro":
                raise genai_errors.APIError(
                    429,
                    {
                        "error": {
                            "code": 429,
                            "message": "Quota exceeded for metric free_tier_requests, limit: 0.",
                            "status": "RESOURCE_EXHAUSTED",
                        }
                    },
                )
            if model == "gemini-2.5-flash-lite":
                raise _make_503_error("Temporarily overloaded")
            return _FakeResponse(text="1")

    class _ProbingClient:
        def __init__(self) -> None:
            self.aio = SimpleNamespace(models=_ProbingAsyncModels())
            self.models = SimpleNamespace(list=lambda: list(listed))

    settings = Settings(GEMINI_API_KEY="unit-test-key")
    llm = LLMClient(settings=settings, client=_ProbingClient())

    res = await llm.list_available_models(force_refresh=True, verify_usable=True)

    # Only truly supported & usable text models remain
    assert res["models"] == ["gemini-2.5-flash", "gemini-2.5-flash-lite"]
    assert res["verified_usable"] is True
    # Static non-text / legacy models were never even probed
    assert "gemini-2.5-flash-image" not in probed
    assert "gemini-2.5-flash-preview-tts" not in probed
    assert "gemini-2.5-flash-native-audio-preview" not in probed
    assert "gemini-robotics-er-1.5-preview" not in probed
    assert "gemini-1.5-pro" not in probed
    # Unsupported / zero-quota models were probed and excluded
    assert "gemini-4-neon" in res["excluded_models"]
    assert "gemini-2.5-pro" in res["excluded_models"]
    assert "gemini-2.5-flash-image" in res["excluded_models"]

