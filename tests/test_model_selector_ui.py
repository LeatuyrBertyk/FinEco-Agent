"""Tests for upgraded Models & API Keys modal, rich backend model metadata enrichment,
searchable 9Router model combobox, and Header active model assignment tooltip."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
from fastapi.testclient import TestClient

from app.config import Settings
from app.database import Database
from app.main import create_app
from app.services.llm_client import LLMClient, enrich_model_metadata


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "_env_file": None,
        "GEMINI_API_KEY": "AIzaSyModelMetaTestKey123",
        "MODEL_FAST": "gemini-2.5-flash-lite",
        "MODEL_SMART": "gemini-2.5-flash",
        "MODEL_DATA_CODE": "gemini-2.5-flash",
        "MODEL_FALLBACKS": "gemini-2.5-flash-lite",
        "NINE_ROUTER_BASE_URL": "http://localhost:20128/v1",
        "NINE_ROUTER_API_KEY": "9router",
        "HERMES_PROSE_MODEL": "nousresearch/hermes-3-llama-3.1-70b",
        "USE_9ROUTER_FOR_PROSE": True,
        "MIN_REQUEST_INTERVAL_SEC": 0.0,
        "DATABASE_PATH": str(tmp_path / "model_meta.db"),
        "WORKSPACES_DIR": str(tmp_path / "workspaces"),
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_enrich_model_metadata_gemini_and_9router_keyword_mapping() -> None:
    """Verify `enrich_model_metadata` maps context badges, providers, tier badges, and English descriptions."""
    flash = enrich_model_metadata(
        "models/gemini-2.5-flash",
        provider="Google Gemini",
        display_name="Gemini 2.5 Flash",
        input_token_limit=1048576,
    )
    assert flash["id"] == "gemini-2.5-flash"
    assert flash["display_name"] == "Gemini 2.5 Flash"
    assert flash["provider"] == "Google Gemini"
    assert flash["tier_badge"] == "Balanced · High Quota"
    assert flash["context_badge"] == "1M ctx"
    assert (
        flash["description"]
        == "Fast throughput and strong table parsing, ideal for PDF extraction and Python quant scripts."
    )

    hydrogen = enrich_model_metadata(
        "gemini-4-hydrogen",
        provider="Google Gemini",
        input_token_limit=2097152,
    )
    assert hydrogen["display_name"] == "Gemini 4 Hydrogen"
    assert hydrogen["context_badge"] == "2M ctx"
    assert hydrogen["tier_badge"] == "Deep Reasoning · Pro"
    assert (
        hydrogen["description"]
        == "High-capacity reasoning and large context window for complex outlining and synthesis."
    )

    lite = enrich_model_metadata(
        "gemini-2.5-flash-lite",
        provider="Google Gemini",
        display_name="Gemini 2.5 Flash-Lite",
        input_token_limit=1048576,
    )
    assert lite["context_badge"] == "1M ctx"
    assert lite["tier_badge"] == "Ultra-Fast · Lightweight"
    assert (
        lite["description"]
        == "Low-latency model suited for fast verification, citation checks, and local execution."
    )

    hermes70 = enrich_model_metadata(
        "nousresearch/hermes-3-llama-3.1-70b",
        owned_by="nousresearch",
        context_length=131072,
    )
    assert hermes70["provider"] == "NousResearch"
    assert hermes70["display_name"] == "Hermes 3 Llama 3.1 70B"
    assert hermes70["context_badge"] == "128K ctx"
    assert hermes70["tier_badge"] == "Prose & Debate"
    assert (
        hermes70["description"]
        == "Instruction-tuned prose engine for natural academic writing and dialectical counter-arguments."
    )

    hermes8 = enrich_model_metadata("nousresearch/hermes-3-llama-3.1-8b")
    assert hermes8["provider"] == "NousResearch"
    assert hermes8["tier_badge"] == "Ultra-Fast · Lightweight"
    assert (
        hermes8["description"]
        == "Low-latency model suited for fast verification, citation checks, and local execution."
    )

    groq_model = enrich_model_metadata(
        "groq/llama-3.3-70b-versatile",
        owned_by="groq",
    )
    assert groq_model["provider"] == "Groq"
    assert groq_model["tier_badge"] == "Prose & Debate"
    assert groq_model["context_badge"] == "128K ctx"

    openrouter_claude = enrich_model_metadata(
        "openrouter/anthropic/claude-3.7-sonnet",
        owned_by="openrouter",
    )
    assert openrouter_claude["provider"] == "OpenRouter"
    assert openrouter_claude["context_badge"] == "200K ctx"
    assert openrouter_claude["tier_badge"] == "Prose & Debate"

    generic_model = enrich_model_metadata("custom/mystery-model")
    assert (
        generic_model["description"]
        == "General-purpose model available via configured API endpoint."
    )


def test_api_models_and_9router_endpoints_return_rich_metadata_objects(
    tmp_path: Path,
) -> None:
    """Both `GET /api/models` and `GET /api/models/9router` return enriched `model_details` objects."""
    settings = _make_settings(tmp_path)
    db = Database(settings.resolved_database_path)

    fake_gemini_entries = [
        SimpleNamespace(
            name="models/gemini-2.5-flash",
            displayName="Gemini 2.5 Flash",
            description="Fast multimodal model",
            inputTokenLimit=1048576,
            outputTokenLimit=65536,
            supported_actions=["generateContent"],
        ),
        SimpleNamespace(
            name="models/gemini-2.5-flash-lite",
            displayName="Gemini 2.5 Flash-Lite",
            description="Lightweight fast model",
            inputTokenLimit=1048576,
            outputTokenLimit=65536,
            supported_actions=["generateContent"],
        ),
        SimpleNamespace(
            name="models/gemini-4-hydrogen",
            displayName="Gemini 4 Hydrogen",
            description="Deep reasoning flagship",
            inputTokenLimit=2097152,
            outputTokenLimit=65536,
            supported_actions=["generateContent"],
        ),
    ]
    fake_genai_client = SimpleNamespace(
        models=SimpleNamespace(list=lambda: list(fake_gemini_entries))
    )
    llm_client = LLMClient(settings=settings, client=fake_genai_client)

    def _mock_9router(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "groq/llama-3.3-70b-versatile",
                        "owned_by": "groq",
                        "context_length": 131072,
                    },
                    {
                        "id": "nousresearch/hermes-3-llama-3.1-70b",
                        "owned_by": "nousresearch",
                        "context_length": 131072,
                    },
                    {
                        "id": "nousresearch/hermes-4-70b",
                        "owned_by": "nousresearch",
                    },
                    {
                        "id": "openrouter/meta-llama/llama-3.1-405b-instruct",
                        "owned_by": "openrouter",
                    },
                ]
            },
        )

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_mock_9router))
    app = create_app(
        settings=settings,
        db=db,
        llm_client=llm_client,
        nine_router_http_client=mock_http,
    )

    with TestClient(app) as client:
        # 1. GET /api/models
        g_resp = client.get("/api/models")
        assert g_resp.status_code == 200
        g_body = g_resp.json()
        assert len(g_body["model_details"]) == 3
        by_id = {m["id"]: m for m in g_body["model_details"]}
        assert by_id["gemini-2.5-flash"]["provider"] == "Google Gemini"
        assert by_id["gemini-2.5-flash"]["context_badge"] == "1M ctx"
        assert by_id["gemini-2.5-flash"]["tier_badge"] == "Balanced · High Quota"
        assert by_id["gemini-2.5-flash"]["description"]
        assert by_id["gemini-4-hydrogen"]["context_badge"] == "2M ctx"
        assert by_id["gemini-4-hydrogen"]["tier_badge"] == "Deep Reasoning · Pro"
        assert by_id["gemini-2.5-flash-lite"]["tier_badge"] == "Ultra-Fast · Lightweight"

        # 2. GET /api/models/9router
        nr_resp = client.get("/api/models/9router")
        assert nr_resp.status_code == 200
        nr_body = nr_resp.json()
        assert nr_body["connected"] is True
        assert len(nr_body["model_details"]) == 4
        # Hermes models sorted first
        assert nr_body["model_details"][0]["is_hermes"] is True
        assert nr_body["model_details"][1]["is_hermes"] is True
        nr_by_id = {m["id"]: m for m in nr_body["model_details"]}
        for item in nr_by_id.values():
            assert item["display_name"]
            assert item["provider"]
            assert item["tier_badge"]
            assert item["description"]
        assert nr_by_id["nousresearch/hermes-3-llama-3.1-70b"]["provider"] == "NousResearch"
        assert nr_by_id["groq/llama-3.3-70b-versatile"]["provider"] == "Groq"
        assert nr_by_id["openrouter/meta-llama/llama-3.1-405b-instruct"]["provider"] == "OpenRouter"
        assert nr_by_id["openrouter/meta-llama/llama-3.1-405b-instruct"]["tier_badge"] == "Prose & Debate"

        # 3. Web UI HTML & CSS contract verification (100% English UI)
        home = client.get("/")
        assert home.status_code == 200
        html = home.text
        assert "w-[92vw] max-w-[680px]" in html
        assert 'id="gemini-model-role-rows"' in html
        assert "Financial table parsing, dense PDF extraction &amp; Python quant execution" in html
        assert "Two-phase outlining, complex reasoning &amp; automatic failover" in html
        assert "Fast classification, citation checks &amp; automated skill extraction" in html
        assert "Primary prose &amp; debate writer; auto-falls back to Gemini on error." in html
        assert "Hermes-3 70B · Recommended for prose" in html
        assert "Hermes-3 8B · Fast / Local" in html
        assert "Hermes-4 70B · Deep reasoning" in html
        assert "Active Model Assignment" in html
        assert 'id="nine-router-model-combobox"' in html
        assert 'id="nine-router-search-input"' in html
        assert 'id="popover-9router-menu"' in html
        assert 'id="header-model-tooltip"' in html
        assert "Prose Writer:" in html
        assert "Data &amp; Quant:" in html
        assert "Fallback / Fast:" in html
        assert "Phân công Model" not in html
        assert "Đọc bảng BCTC" not in html
        assert "Khuyên dùng viết bài" not in html
        assert "bg-gradient-" not in html
        assert "linear-gradient" not in html
        assert "radial-gradient" not in html

        css = client.get("/static/css/custom.css").text
        assert ".model-rich-menu" in css
        assert "max-height: 280px" in css
        assert "linear-gradient" not in css
        assert "radial-gradient" not in css
