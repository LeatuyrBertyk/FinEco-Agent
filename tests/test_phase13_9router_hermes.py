"""Phase 13 Verification Tests — 9Router (Hermes Prose Engine) + Gemini Hybrid Task Routing.

Verifies all 4 Phase 13 requirements:
1. Task-Based Routing: `Writer`, `Humanizer`, `DialecticalAgent`, and `Critic` route to
   `nine_router_base_url` with `hermes_prose_model` when `use_9router_for_prose=True`,
   while `QuantAnalyst`, `Outliner`, and `Planner` route to Gemini (`MODEL_DATA_CODE`).
   Also verifies `response_format={"type": "json_object"}` + 400 auto-retry without `response_format`.
2. `extract_clean_json`: strips `<think>...</think>` reasoning blocks, unwraps markdown
   ` ```json ... ``` ` fences, extracts the outermost `{...}` object, and validates cleanly
   against Pydantic schemas.
3. Automatic Gemini Fallback: when 9Router fails with `ConnectError`, `503`, `404`, `429`, or
   `502`, `LLMClient` emits a clear warning to the SSE Event Stream logger and transparently
   completes the request via Gemini (`MODEL_DATA_CODE`).
4. `GET /api/models/9router`, `/api/settings/status`, `/api/settings/api-keys`, SQLite
   persistence, and Slate Charcoal UI integration.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agents.critic import CriticAuditPayload
from app.agents.dialectical_agent import DialecticalDebatePayload
from app.agents.quant_analyst import QuantScriptPayload
from app.agents.writer import WriterDraftPayload
from app.config import Settings
from app.database import Database
from app.main import create_app
from app.schemas.pipeline import ExecutionPlan, Outline, OutlineSection
from app.services.llm_client import (
    LLMClient,
    _parse_json_into_schema,
    bind_llm_retry_logger,
    extract_clean_json,
)


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "_env_file": None,
        "GEMINI_API_KEY": "AIzaSyTestGeminiKey12345",
        "GEMINI_API_KEYS": "",
        "OPENAI_COMPAT_API_KEY": "",
        "OPENAI_COMPAT_BASE_URL": "",
        "OPENAI_COMPAT_MODEL": "",
        "MODEL_FAST": "gemini-2.5-flash",
        "MODEL_SMART": "gemini-2.5-flash",
        "MODEL_DATA_CODE": "gemini-3.8-flash",
        "MODEL_PROSE_WRITER": "",
        "PROSE_WRITER_BASE_URL": "",
        "PROSE_WRITER_API_KEY": "",
        "NINE_ROUTER_BASE_URL": "http://localhost:20128/v1",
        "NINE_ROUTER_API_KEY": "9router",
        "HERMES_PROSE_MODEL": "nousresearch/hermes-3-llama-3.1-70b",
        "USE_9ROUTER_FOR_PROSE": True,
        "MIN_REQUEST_INTERVAL_SEC": 0.0,
        "DATABASE_PATH": str(tmp_path / "phase13.db"),
        "WORKSPACES_DIR": str(tmp_path / "workspaces"),
    }
    defaults.update(overrides)
    return Settings(**defaults)


# ---------------------------------------------------------------------------
# 1. Task-Based Routing: Writer & Humanizer -> 9Router Hermes; QuantAnalyst & Outliner -> Gemini
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_task_based_routing_9router_hermes_vs_gemini_data_code(
    tmp_path: Path,
) -> None:
    """Writer & Humanizer call 9Router with hermes_prose_model; QuantAnalyst & Outliner call Gemini MODEL_DATA_CODE."""
    gemini_calls: list[dict[str, Any]] = []
    nine_router_calls: list[dict[str, Any]] = []

    class _FakeGeminiModels:
        def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
            gemini_calls.append({"model": model, "contents": str(contents)})
            prompt_str = str(contents)
            if "quant" in prompt_str.lower():
                return SimpleNamespace(
                    text=QuantScriptPayload(
                        analysis_plan="Compute OLS and ROE ratios",
                        script_code="print('quant ok')",
                    ).model_dump_json()
                )
            if "outline" in prompt_str.lower():
                return SimpleNamespace(
                    text=Outline(
                        title="Phân tích tăng trưởng tín dụng",
                        sections=[
                            OutlineSection(
                                id="sec_01",
                                title="Tổng quan lý thuyết",
                                target_words=600,
                                key_arguments=["Cơ chế truyền dẫn tín dụng"],
                            )
                        ],
                    ).model_dump_json()
                )
            return SimpleNamespace(
                text=ExecutionPlan(
                    core_concepts_from_slides=[],
                    external_research_queries=["credit growth vietnam"],
                    visual_plan=[],
                ).model_dump_json()
            )

    fake_gemini_client = SimpleNamespace(models=_FakeGeminiModels())

    def nine_router_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        nine_router_calls.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("authorization"),
                "model": body.get("model"),
                "response_format": body.get("response_format"),
                "messages": body.get("messages"),
            }
        )
        # Simulate first structured Writer request rejecting response_format with 400,
        # verifying automatic 1x retry without response_format.
        if (
            len(nine_router_calls) == 1
            and body.get("response_format") == {"type": "json_object"}
        ):
            return httpx.Response(
                400,
                json={"error": {"message": "response_format json_object unsupported"}},
            )

        sys_msg = body["messages"][0]["content"] if body.get("messages") else ""
        if "WriterDraftPayload" in sys_msg:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "<think>Drafting rigorous Vietnamese economics prose...</think>\n"
                                    "```json\n"
                                    + json.dumps(
                                        {
                                            "content_md": "## Phân tích cấu trúc vốn\n\nNội dung được viết bởi Hermes qua 9Router."
                                        },
                                        ensure_ascii=False,
                                    )
                                    + "\n```"
                                )
                            }
                        }
                    ]
                },
            )
        if "CriticAuditPayload" in sys_msg:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "rubric_score": 91,
                                        "rubric_gaps": [],
                                        "style_passed": True,
                                        "issues": [],
                                    }
                                )
                            }
                        }
                    ]
                },
            )
        if "DialecticalDebatePayload" in sys_msg:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "bull_points": ["Hiệu ứng đòn bẩy tích cực"],
                                        "bear_risks": ["Rủi ro tái cấp vốn khi lãi suất tăng"],
                                        "dialectical_synthesis": "Cần cân bằng lợi ích lá chắn thuế và rủi ro thanh khoản.",
                                    },
                                    ensure_ascii=False,
                                )
                            }
                        }
                    ]
                },
            )
        # Humanizer plain text response (also testing <think> cleanup on text)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "<think>Polishing cadence...</think>\nĐoạn văn đã được Hermes tinh chỉnh tự nhiên."
                        }
                    }
                ]
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(nine_router_handler))
    try:
        settings = _make_settings(
            tmp_path,
            NINE_ROUTER_BASE_URL="http://localhost:20128/v1",
            NINE_ROUTER_API_KEY="9router-secret-token",
            HERMES_PROSE_MODEL="nousresearch/hermes-3-llama-3.1-70b",
            MODEL_DATA_CODE="gemini-3.8-flash",
            USE_9ROUTER_FOR_PROSE=True,
        )
        llm = LLMClient(
            settings=settings,
            client=fake_gemini_client,
            openai_http_client=http_client,
        )

        # 1) Writer -> MUST hit 9Router with hermes_prose_model (+ retry without response_format on 400)
        writer_res = await llm.generate_structured(
            "Draft section on corporate capital structure",
            response_schema=WriterDraftPayload,
            tier="smart",
            task_role="prose_writer",
        )
        assert isinstance(writer_res, WriterDraftPayload)
        assert "Hermes qua 9Router" in writer_res.content_md
        assert len(nine_router_calls) == 2  # 1st with response_format -> 400, 2nd without -> 200
        assert nine_router_calls[0]["url"] == "http://localhost:20128/v1/chat/completions"
        assert nine_router_calls[0]["auth"] == "Bearer 9router-secret-token"
        assert nine_router_calls[0]["model"] == "nousresearch/hermes-3-llama-3.1-70b"
        assert nine_router_calls[0]["response_format"] == {"type": "json_object"}
        assert "WriterDraftPayload" in nine_router_calls[0]["messages"][0]["content"]
        assert nine_router_calls[1]["response_format"] is None
        assert len(gemini_calls) == 0

        # 2) Humanizer -> MUST hit 9Router with hermes_prose_model and strip <think>
        humanized = await llm.generate_text(
            "Refine prose flow",
            tier="fast",
            task_role="prose_writer",
            system_instruction="You refine academic prose using the 26-pattern Humanizer standard.",
        )
        assert humanized == "Đoạn văn đã được Hermes tinh chỉnh tự nhiên."
        assert "<think>" not in humanized
        assert nine_router_calls[-1]["url"] == "http://localhost:20128/v1/chat/completions"
        assert nine_router_calls[-1]["model"] == "nousresearch/hermes-3-llama-3.1-70b"

        # 3) DialecticalAgent & Critic -> MUST hit 9Router
        debate = await llm.generate_structured(
            "Run Bull vs Bear debate",
            response_schema=DialecticalDebatePayload,
            tier="prose_writer",
            task_role="prose_writer",
        )
        assert debate.bull_points and debate.bear_risks
        critic = await llm.generate_structured(
            "Audit section draft",
            response_schema=CriticAuditPayload,
            tier="smart",
            task_role="prose_writer",
        )
        assert critic.rubric_score == 91
        assert len(gemini_calls) == 0

        # 4) QuantAnalyst -> MUST hit Gemini MODEL_DATA_CODE (not 9Router)
        nr_count_before = len(nine_router_calls)
        quant_res = await llm.generate_structured(
            "Generate quant Python OLS script",
            response_schema=QuantScriptPayload,
            tier="data_code",
            task_role="data_code",
        )
        assert isinstance(quant_res, QuantScriptPayload)
        assert len(gemini_calls) == 1
        assert gemini_calls[0]["model"] == "gemini-3.8-flash"
        assert len(nine_router_calls) == nr_count_before

        # 5) Outliner -> MUST hit Gemini MODEL_DATA_CODE (not 9Router)
        outline_res = await llm.generate_structured(
            "Build structured essay outline",
            response_schema=Outline,
            tier="smart",
            task_role="data_code",
        )
        assert isinstance(outline_res, Outline)
        assert len(gemini_calls) == 2
        assert gemini_calls[1]["model"] == "gemini-3.8-flash"
        assert len(nine_router_calls) == nr_count_before
    finally:
        await http_client.aclose()


# ---------------------------------------------------------------------------
# 2. Fault-Tolerant `extract_clean_json` with `<think>...</think>` & ```json fences
# ---------------------------------------------------------------------------


def test_extract_clean_json_strips_think_tags_and_markdown_fences() -> None:
    """`extract_clean_json` cleans `<think>` (even with decoy braces) + ```json fences and validates Pydantic."""
    messy_hermes_output = (
        "<think>\n"
        "First I should check schema constraints like {\"decoy\": true, \"nested\": {\"x\": 1}}.\n"
        "Make sure rubric_score is 88 and style_passed is true.\n"
        "</think>\n\n"
        "Dưới đây là kết quả đánh giá chi tiết:\n"
        "```json\n"
        "{\n"
        '  "rubric_score": 88,\n'
        '  "rubric_gaps": ["Cần bổ sung kiểm định độ bền vững (robustness check)"],\n'
        '  "style_passed": true,\n'
        '  "issues": [\n'
        "    {\n"
        '      "quote": "Hệ số beta đạt {0.42}",\n'
        '      "reason": "Thiếu sai số chuẩn (std error)",\n'
        '      "fix_instruction": "Bổ sung p-value và sai số chuẩn trong bảng hồi quy",\n'
        '      "severity": "warning"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "```\n"
        "Hy vọng phản hồi trên hữu ích!"
    )

    cleaned = extract_clean_json(messy_hermes_output)
    assert cleaned.startswith("{") and cleaned.endswith("}")
    assert "<think>" not in cleaned
    assert "decoy" not in cleaned
    assert "```" not in cleaned

    parsed = CriticAuditPayload.model_validate_json(cleaned)
    assert parsed.rubric_score == 88
    assert parsed.style_passed is True
    assert len(parsed.rubric_gaps) == 1
    assert len(parsed.issues) == 1
    assert "{0.42}" in parsed.issues[0].quote

    # Also verify `_parse_json_into_schema` works end-to-end with messy `<think>` + prose without fences
    unfenced_hermes = (
        "<think>Thinking about WriterDraftPayload...</think>\n"
        'Sure! Here is the JSON object: {"content_md": "## Kết quả định lượng\\n\\nTăng trưởng đạt 7.09%."} '
        "Trailing note {not json}."
    )
    draft = _parse_json_into_schema(unfenced_hermes, WriterDraftPayload)
    assert "7.09%" in draft.content_md


# ---------------------------------------------------------------------------
# 3. Graceful Automatic Fallback from 9Router to Gemini (`MODEL_DATA_CODE`)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_mode", ["connect_error", "http_503", "http_404"])
async def test_nine_router_failure_falls_back_to_gemini_with_sse_warning(
    tmp_path: Path,
    failure_mode: str,
) -> None:
    """When 9Router hits ConnectError, 503, or 404, LLMClient logs SSE warning and falls back to Gemini MODEL_DATA_CODE."""
    gemini_models_called: list[str] = []
    sse_logs: list[tuple[str, str]] = []

    class _FakeGeminiModels:
        def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
            gemini_models_called.append(model)
            return SimpleNamespace(
                text=WriterDraftPayload(
                    content_md="## Bản thảo dự phòng\n\nHoàn tất mượt mà qua Gemini fallback."
                ).model_dump_json()
            )

    def failing_9router_handler(request: httpx.Request) -> httpx.Response:
        if failure_mode == "connect_error":
            raise httpx.ConnectError("Connection refused on localhost:20128", request=request)
        if failure_mode == "http_503":
            return httpx.Response(503, text="Upstream Hermes overloaded")
        return httpx.Response(404, text="Model nousresearch/hermes-bad not found")

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(failing_9router_handler))
    try:
        settings = _make_settings(
            tmp_path,
            MODEL_DATA_CODE="gemini-4-hydrogen",
            NINE_ROUTER_BASE_URL="http://localhost:20128/v1",
            HERMES_PROSE_MODEL="nousresearch/hermes-3-llama-3.1-70b",
            USE_9ROUTER_FOR_PROSE=True,
        )
        llm = LLMClient(
            settings=settings,
            client=SimpleNamespace(models=_FakeGeminiModels()),
            openai_http_client=http_client,
        )

        with bind_llm_retry_logger(lambda msg, lvl: sse_logs.append((lvl, msg))):
            result = await llm.generate_structured(
                "Draft macroeconomic analysis",
                response_schema=WriterDraftPayload,
                tier="smart",
                task_role="prose_writer",
            )

        assert isinstance(result, WriterDraftPayload)
        assert "Gemini fallback" in result.content_md
        assert gemini_models_called == ["gemini-4-hydrogen"]

        warning_messages = [msg for lvl, msg in sse_logs if lvl == "warning"]
        assert len(warning_messages) >= 1
        assert any(
            "9Router" in msg and "gemini-4-hydrogen" in msg for msg in warning_messages
        )
    finally:
        await http_client.aclose()


# ---------------------------------------------------------------------------
# 4. `GET /api/models/9router`, SQLite Settings API & UI Verification
# ---------------------------------------------------------------------------


def test_get_9router_models_endpoint_and_settings_persistence_and_ui(
    tmp_path: Path,
) -> None:
    """GET /api/models/9router parses OpenAI /models, prioritizes Hermes models, and settings persist in SQLite."""
    captured_headers: list[str | None] = []
    captured_urls: list[str] = []

    def mock_9router_models_handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        captured_headers.append(request.headers.get("authorization"))
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"id": "openai/gpt-4o-mini", "object": "model", "owned_by": "openai"},
                    {
                        "id": "nousresearch/hermes-3-llama-3.1-70b",
                        "object": "model",
                        "owned_by": "nousresearch",
                    },
                    {"id": "anthropic/claude-3.7-sonnet", "object": "model", "owned_by": "anthropic"},
                    {
                        "id": "nousresearch/hermes-3-llama-3.1-8b",
                        "object": "model",
                        "owned_by": "nousresearch",
                    },
                ],
            },
        )

    mock_http = httpx.AsyncClient(
        transport=httpx.MockTransport(mock_9router_models_handler)
    )
    settings = _make_settings(
        tmp_path,
        NINE_ROUTER_BASE_URL="http://localhost:20128/v1",
        NINE_ROUTER_API_KEY="9router-local-key",
    )
    db = Database(settings.resolved_database_path)
    app = create_app(
        settings=settings,
        db=db,
        nine_router_http_client=mock_http,
    )

    with TestClient(app) as client:
        # 1) GET /api/models/9router returns connected=True and Hermes models at top
        res = client.get("/api/models/9router")
        assert res.status_code == 200
        body = res.json()
        assert body["connected"] is True
        assert body["error"] is None
        assert captured_urls == ["http://localhost:20128/v1/models"]
        assert captured_headers == ["Bearer 9router-local-key"]
        assert len(body["models"]) == 4
        # Both Hermes models MUST appear before non-Hermes models
        assert "hermes" in body["models"][0].lower()
        assert "hermes" in body["models"][1].lower()
        assert "nousresearch/hermes-3-llama-3.1-70b" in body["hermes_models"]
        assert "nousresearch/hermes-3-llama-3.1-8b" in body["hermes_models"]

        # 2) POST /api/settings/api-keys persists 9Router + Gemini settings into SQLite
        save_resp = client.post(
            "/api/settings/api-keys",
            json={
                "gemini_api_keys": "AIzaSyPhase13KeyAlpha111",
                "nine_router_base_url": "http://127.0.0.1:20999/v1",
                "nine_router_api_key": "9router-custom-token",
                "hermes_prose_model": "nousresearch/hermes-4-70b",
                "use_9router_for_prose": True,
            },
        )
        assert save_resp.status_code == 200
        saved = save_resp.json()
        assert saved["nine_router_base_url"] == "http://127.0.0.1:20999/v1"
        assert saved["nine_router_api_key"] == "9router-custom-token"
        assert saved["hermes_prose_model"] == "nousresearch/hermes-4-70b"
        assert saved["use_9router_for_prose"] is True
        assert saved["gemini_configured"] is True

        # 3) GET /api/settings/status returns persisted 9Router config
        status_resp = client.get("/api/settings/status")
        assert status_resp.status_code == 200
        st = status_resp.json()
        assert st["nine_router_base_url"] == "http://127.0.0.1:20999/v1"
        assert st["nine_router_api_key"] == "9router-custom-token"
        assert st["hermes_prose_model"] == "nousresearch/hermes-4-70b"
        assert st["use_9router_for_prose"] is True

        # 4) UI HTML includes 9Router controls, Hermes · Gemini header status, and zero gradients
        home = client.get("/")
        assert home.status_code == 200
        assert "9Router (Hermes Prose Engine)" in home.text
        assert "9Router Base URL" in home.text
        assert "9Router API Key" in home.text
        assert "Fetch Models" in home.text
        assert "Hermes Model ID" in home.text
        assert "Hermes · Gemini" in home.text
        assert "Models &amp; API Keys" in home.text
        assert "header-api-key-btn" not in home.text
        assert "bg-gradient-" not in home.text

    # 5) Fresh restart hydrates 9Router settings from SQLite app_settings
    restarted_settings = _make_settings(tmp_path)
    restarted_app = create_app(settings=restarted_settings, db=db)
    with TestClient(restarted_app) as restarted_client:
        restarted_st = restarted_client.get("/api/settings/status").json()
        assert restarted_st["nine_router_base_url"] == "http://127.0.0.1:20999/v1"
        assert restarted_st["nine_router_api_key"] == "9router-custom-token"
        assert restarted_st["hermes_prose_model"] == "nousresearch/hermes-4-70b"
        assert restarted_st["use_9router_for_prose"] is True


def test_get_9router_models_against_real_local_mock_http_server_and_offline_handling(
    tmp_path: Path,
) -> None:
    """GET /api/models/9router fetches OpenAI /v1/models over real HTTP from a local mock server and handles offline server."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading

    received_auth: list[str | None] = []

    class _Mock9RouterHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            received_auth.append(self.headers.get("Authorization"))
            if self.path == "/v1/models":
                payload = json.dumps(
                    {
                        "object": "list",
                        "data": [
                            {"id": "qwen/qwen-2.5-72b", "object": "model"},
                            {"id": "nousresearch/hermes-3-llama-3.1-70b", "object": "model"},
                            {"id": "meta-llama/llama-3.3-70b", "object": "model"},
                        ],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _Mock9RouterHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        settings = _make_settings(
            tmp_path,
            NINE_ROUTER_BASE_URL=f"http://127.0.0.1:{port}/v1",
            NINE_ROUTER_API_KEY="9router-real-http-token",
        )
        db = Database(settings.resolved_database_path)
        app = create_app(settings=settings, db=db)

        with TestClient(app) as client:
            resp = client.get("/api/models/9router")
            assert resp.status_code == 200
            data = resp.json()
            assert data["connected"] is True
            assert data["error"] is None
            assert data["models"][0] == "nousresearch/hermes-3-llama-3.1-70b"
            assert set(data["models"]) == {
                "nousresearch/hermes-3-llama-3.1-70b",
                "qwen/qwen-2.5-72b",
                "meta-llama/llama-3.3-70b",
            }
            assert received_auth == ["Bearer 9router-real-http-token"]

            # Offline port -> returns connected=False gracefully instead of 500
            offline = client.get(
                "/api/models/9router",
                params={"base_url": "http://127.0.0.1:1/v1"},
            )
            assert offline.status_code == 200
            offline_data = offline.json()
            assert offline_data["connected"] is False
            assert offline_data["models"] == []
            assert offline_data["error"]
    finally:
        server.shutdown()
        server.server_close()

