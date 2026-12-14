"""Phase 7 Verification Tests: API Quota Optimization, Multi-Key Rotation, OpenAI-Compatible Fallback,
Gemini 3/4 Compatibility, Zero-LLM Spatial & Vector PDF Extraction, Multi-Figure Enforcement, and Outline Pinning API.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import matplotlib
import pymupdf
import pytest
from fastapi.testclient import TestClient
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from PIL import Image, ImageDraw
from pydantic import BaseModel

from app.agents.critic import (
    DEFAULT_MIN_RUBRIC_SCORE,
    CriticAuditPayload,
    needs_revision,
)
from app.agents.outliner import load_outline, save_outline
from app.agents.writer import (
    MAX_WRITER_FTS_CHUNKS,
    MAX_WRITER_FTS_WORDS,
    WriterAgent,
    WriterDraftPayload,
    extract_rolling_summary,
)
from app.config import Settings, init_project_workspace
from app.database import Database
from app.main import create_app
from app.schemas.pipeline import (
    ChunkSearchResult,
    CriticIssue,
    CriticReport,
    Outline,
    OutlineSection,
)
from app.schemas.profile import ProfessorProfile
from app.schemas.project import AssetCatalog, AssetItem, ProjectCreate
from app.services.ingestion import ingest_project
from app.services.llm_client import LLMClient, bind_llm_retry_logger
from app.services.validators import validate_markdown_draft
from app.services.visual_agent import (
    assign_figures_to_sections,
    match_local_assets,
    select_section_figures,
)


class _DemoPayload(BaseModel):
    topic: str
    score: int


class _FakeResponse:
    def __init__(self, *, text: str = "", parsed: Any = None) -> None:
        self.text = text
        self.parsed = parsed


def _make_png_bytes(
    width: int,
    height: int,
    color: tuple[int, int, int],
    accent: tuple[int, int, int],
) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    draw = ImageDraw.Draw(img)
    draw.rectangle(
        [8, 8, max(10, width - 8), max(10, height - 8)],
        outline=accent,
        width=4,
    )
    draw.line([(0, 0), (width - 1, height - 1)], fill=accent, width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_429_error(message: str = "Quota exceeded (429)") -> genai_errors.APIError:
    return genai_errors.APIError(
        429,
        {"error": {"code": 429, "message": message, "status": "RESOURCE_EXHAUSTED"}},
    )


def _make_textbook_pdf(pdf_path: Path) -> None:
    """Create a 3-page PDF testing:
    - Repeated logo across pages 1 & 2 (must be filtered out)
    - Extreme aspect-ratio banner 600x60 (must be filtered out)
    - Valid bitmap figure on page 1 with spatial caption 'Hình 2.1: ...' and surrounding context
    - Vector-drawn diagram (>15 draw_rect/draw_line calls) above 'Hình 3.4: ...' on page 3
    """
    font_path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    assert font_path.exists()

    logo_bytes = _make_png_bytes(200, 200, color=(150, 30, 30), accent=(255, 255, 255))
    banner_bytes = _make_png_bytes(600, 60, color=(40, 40, 40), accent=(200, 200, 0))
    diagram_bytes = _make_png_bytes(320, 240, color=(20, 50, 95), accent=(20, 184, 166))

    doc = pymupdf.open()

    # Page 1: repeated logo + banner + valid bitmap figure + spatial caption + surrounding context
    doc.new_page(width=595, height=842)
    p1 = doc[0]
    p1.insert_font(fontname="dejavu", fontfile=str(font_path))
    p1.insert_image(pymupdf.Rect(480, 20, 560, 100), stream=logo_bytes)
    p1.insert_image(pymupdf.Rect(50, 110, 530, 140), stream=banner_bytes)
    p1.insert_text(
        (50, 170),
        (
            "Chương 2 trình bày kiến trúc bộ mã hóa Transformer với cơ chế tự chú ý đa đầu\n"
            "giúp mô hình hóa quan hệ phụ thuộc xa trong chuỗi văn bản học thuật."
        ),
        fontname="dejavu",
        fontsize=11,
    )
    p1.insert_image(pymupdf.Rect(80, 210, 400, 420), stream=diagram_bytes)
    p1.insert_text(
        (80, 445),
        "Hình 2.1: Sơ đồ kiến trúc bộ mã hóa Transformer và tầng tự chú ý đa đầu.",
        fontname="dejavu",
        fontsize=10.5,
    )

    # Page 2: same logo repeated (triggers >= 2 pages filter!)
    doc.new_page(width=595, height=842)
    p2 = doc[1]
    p2.insert_font(fontname="dejavu", fontfile=str(font_path))
    p2.insert_image(pymupdf.Rect(480, 20, 560, 100), stream=logo_bytes)
    p2.insert_text(
        (50, 120),
        "Trang 2 chứa nội dung lý thuyết bổ sung và logo nhà xuất bản lặp lại ở góc trên.",
        fontname="dejavu",
        fontsize=11,
    )

    # Page 3: vector diagram (> 15 draw_rect / draw_line calls) above 'Hình 3.4: ...' with NO bitmap image
    doc.new_page(width=595, height=842)
    p3 = doc[2]
    p3.insert_font(fontname="dejavu", fontfile=str(font_path))
    p3.insert_text(
        (50, 80),
        "Mục 3.4 mô tả quy trình đồng bộ hóa trạng thái trong hệ thống phân tán nhiều nút.",
        fontname="dejavu",
        fontsize=11,
    )
    # Draw 10 vector rectangles and 10 vector lines (20 vector objects > 15) inside y=130..300
    for idx in range(10):
        x0 = 70 + (idx % 5) * 90
        y0 = 135 + (idx // 5) * 85
        p3.draw_rect(
            pymupdf.Rect(x0, y0, x0 + 65, y0 + 45),
            color=(0.1, 0.3, 0.6),
            fill=(0.9, 0.95, 1.0),
            width=1.2,
        )
        p3.draw_line(
            pymupdf.Point(x0 + 65, y0 + 22),
            pymupdf.Point(x0 + 88, y0 + 22),
            color=(0.1, 0.5, 0.4),
            width=1.2,
        )

    p3.insert_text(
        (70, 325),
        "Hình 3.4: Lưu đồ luồng dữ liệu phân tán vẽ bằng đối tượng vector.",
        fontname="dejavu",
        fontsize=10.5,
    )

    doc.save(str(pdf_path))
    doc.close()


# ---------------------------------------------------------------------------
# 1. Stage 1 Zero-LLM Ingestion: Logo Filter, Spatial Caption, Vector Crop
# ---------------------------------------------------------------------------


def test_ingestion_zero_llm_filters_logos_captures_spatial_caption_and_crops_vector(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Stage 1 spends 0 LLM calls, drops repeated logos & extreme banners, captures Hình X.Y, and crops vector diagrams."""
    llm_calls: list[str] = []

    def _forbid_genai_client(*args: Any, **kwargs: Any) -> Any:
        llm_calls.append("called")
        raise AssertionError("Stage 1 ingestion must make 0 Vision LLM calls!")

    monkeypatch.setattr(genai, "Client", _forbid_genai_client)

    workspaces_dir = tmp_path / "workspaces"
    db_path = tmp_path / "phase7_ingest.db"
    settings = Settings(
        GEMINI_API_KEY="real-looking-key-should-not-be-called",
        WORKSPACES_DIR=workspaces_dir,
        DATABASE_PATH=db_path,
    )
    db = Database(db_path)
    db.init_db()

    project = db.create_project(
        ProjectCreate(
            title="Giáo trình học sâu và hệ phân tán",
            topic="Phân tích sơ đồ kiến trúc từ giáo trình",
            language="vi",
        )
    )
    workspace = init_project_workspace(project.slug, workspaces_dir=workspaces_dir)
    _make_textbook_pdf(workspace.inputs / "textbook.pdf")

    result = ingest_project(
        project_id=project.id,
        project_slug=project.slug,
        db=db,
        workspaces_dir=workspaces_dir,
        settings=settings,
        use_vision_captioning=True,  # Must still make 0 LLM calls!
    )

    assert llm_calls == []
    assert workspace.asset_catalog_json.is_file()

    catalog = AssetCatalog.model_validate_json(
        workspace.asset_catalog_json.read_text(encoding="utf-8")
    )
    # Exactly 2 valid assets: Page 1 bitmap figure + Page 3 vector cropped diagram.
    # Repeated 200x200 logo (Pages 1 & 2) and 600x60 banner (ratio 10 > 5.0) must be excluded.
    assert len(result.assets_extracted) == 2
    assert len(catalog.assets) == 2

    by_page = {asset.location_label: asset for asset in catalog.assets}
    assert "Page 1" in by_page
    assert "Page 3" in by_page
    assert "Page 2" not in by_page

    p1_asset = by_page["Page 1"]
    assert "Hình 2.1" in p1_asset.description
    assert "Page 1" in p1_asset.description
    assert "tự chú ý đa đầu" in p1_asset.page_context
    assert (workspace.root / p1_asset.relative_path).is_file()

    p3_asset = by_page["Page 3"]
    assert p3_asset.filename.endswith(".png")
    assert "_vec" in p3_asset.filename
    assert "Hình 3.4" in p3_asset.description
    assert "Page 3" in p3_asset.description
    assert "hệ thống phân tán" in p3_asset.page_context
    vec_file = workspace.root / p3_asset.relative_path
    assert vec_file.is_file()
    with Image.open(vec_file) as img:
        assert img.format == "PNG"
        assert img.width >= 150 and img.height >= 150


# ---------------------------------------------------------------------------
# 2. LLMClient Multi-Key Rotation, OpenAI-Compatible Fallback, Gemini 3/4 & Pacing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_llm_client_rotates_keys_on_429_and_falls_back_to_openai_compat() -> None:
    """Verify rotation from key_1 to key_2 on 429, and automatic fallback to mock OpenAI-compatible endpoint when all Gemini keys fail."""
    # Part 2A: key_1 -> 429, key_2 -> succeeds immediately without sleep
    called_keys_a: list[str] = []
    retry_logs_a: list[tuple[str, str]] = []
    sleeps_a: list[float] = []

    def _factory_a(api_key: str) -> Any:
        class _AsyncModels:
            async def generate_content(
                self, *, model: str, contents: Any, config: Any = None
            ) -> Any:
                called_keys_a.append(api_key)
                if api_key == "key_1_primary":
                    raise _make_429_error("Key 1 rate limit hit")
                return _FakeResponse(text='{"topic": "Rotated Key 2", "score": 91}')

        return SimpleNamespace(aio=SimpleNamespace(models=_AsyncModels()))

    async def _sleep_a(delay: float) -> None:
        sleeps_a.append(delay)

    settings_a = Settings(
        GEMINI_API_KEY="",
        GEMINI_API_KEYS="key_1_primary,key_2_backup",
        MODEL_FAST="gemini-2.5-flash",
        MODEL_SMART="gemini-2.5-flash",
        MODEL_FALLBACKS="gemini-2.5-flash-lite",
        MIN_REQUEST_INTERVAL_SEC=0.0,
    )
    llm_a = LLMClient(
        settings=settings_a,
        client_factory=_factory_a,
        min_request_interval_sec=0.0,
        jitter=False,
        sleep_fn=_sleep_a,
    )

    with bind_llm_retry_logger(lambda msg, lvl: retry_logs_a.append((lvl, msg))):
        res_a = await llm_a.generate_structured(
            "Test rotation", _DemoPayload, tier="smart"
        )

    assert res_a == _DemoPayload(topic="Rotated Key 2", score=91)
    assert called_keys_a == ["key_1_primary", "key_2_backup"]
    assert sleeps_a == []
    assert llm_a.active_key_index == 1
    assert any("rotating immediately" in msg for _, msg in retry_logs_a)

    # Part 2B: All Gemini keys & MODEL_FALLBACKS fail with 429 -> slide to mock OpenAI-compatible endpoint
    gemini_attempts: list[tuple[str, str]] = []
    openai_requests: list[dict[str, Any]] = []
    retry_logs_b: list[tuple[str, str]] = []

    def _factory_all_429(api_key: str) -> Any:
        class _AsyncModels:
            async def generate_content(
                self, *, model: str, contents: Any, config: Any = None
            ) -> Any:
                gemini_attempts.append((api_key, model))
                raise _make_429_error(f"429 exhausted on {api_key}/{model}")

        return SimpleNamespace(aio=SimpleNamespace(models=_AsyncModels()))

    def _openai_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        openai_requests.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("authorization"),
                "body": body,
            }
        )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-fallback-1",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": '{"topic": "OpenAI Compat Fallback", "score": 88}',
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    settings_b = Settings(
        GEMINI_API_KEY="",
        GEMINI_API_KEYS="key_1,key_2",
        MODEL_FAST="gemini-2.5-flash",
        MODEL_SMART="gemini-2.5-flash",
        MODEL_FALLBACKS="gemini-2.5-flash-lite",
        MIN_REQUEST_INTERVAL_SEC=0.0,
        OPENAI_COMPAT_BASE_URL="https://mock-groq.local/openai/v1",
        OPENAI_COMPAT_API_KEY="sk-compat-test-key",
        OPENAI_COMPAT_MODEL="llama-3.3-70b-versatile",
    )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_openai_handler)
    ) as mock_http:
        llm_b = LLMClient(
            settings=settings_b,
            client_factory=_factory_all_429,
            openai_http_client=mock_http,
            min_request_interval_sec=0.0,
            jitter=False,
            sleep_fn=_sleep_a,
        )
        with bind_llm_retry_logger(lambda msg, lvl: retry_logs_b.append((lvl, msg))):
            res_b = await llm_b.generate_structured(
                "Draft structured JSON",
                _DemoPayload,
                tier="smart",
                system_instruction="Return strict JSON.",
            )

    assert res_b == _DemoPayload(topic="OpenAI Compat Fallback", score=88)
    # Tried both keys on primary and both keys on fallback before sliding to OpenAI-compatible provider
    assert ("key_1", "gemini-2.5-flash") in gemini_attempts
    assert ("key_2", "gemini-2.5-flash") in gemini_attempts
    assert ("key_1", "gemini-2.5-flash-lite") in gemini_attempts
    assert ("key_2", "gemini-2.5-flash-lite") in gemini_attempts
    assert len(openai_requests) == 1
    assert (
        openai_requests[0]["url"]
        == "https://mock-groq.local/openai/v1/chat/completions"
    )
    assert openai_requests[0]["auth"] == "Bearer sk-compat-test-key"
    assert openai_requests[0]["body"]["model"] == "llama-3.3-70b-versatile"
    assert openai_requests[0]["body"]["response_format"] == {"type": "json_object"}
    assert any("OpenAI-compatible provider" in msg for _, msg in retry_logs_b)


@pytest.mark.asyncio
async def test_llm_client_gemini_3_4_config_and_request_pacing() -> None:
    """Verify Gemini 3/4 omits temperature, sets LOW/MEDIUM/HIGH thinking_config, and enforces MIN_REQUEST_INTERVAL_SEC."""
    captured_configs: list[tuple[str, Any]] = []
    pace_sleeps: list[float] = []
    fake_now = [100.0]

    async def _pace_sleep(delay: float) -> None:
        pace_sleeps.append(delay)
        fake_now[0] += delay

    class _FakeAsyncModels:
        async def generate_content(
            self, *, model: str, contents: Any, config: Any = None
        ) -> Any:
            captured_configs.append((model, config))
            schema = getattr(config, "response_schema", None)
            props = schema.get("properties", {}) if isinstance(schema, dict) else {}
            if schema is CriticAuditPayload or "rubric_score" in props:
                return _FakeResponse(
                    text=CriticAuditPayload(
                        rubric_score=90, style_passed=True, issues=[]
                    ).model_dump_json()
                )
            if schema is WriterDraftPayload or "content_md" in props:
                return _FakeResponse(
                    text=WriterDraftPayload(
                        content_md="## Heading\n\nBody."
                    ).model_dump_json()
                )
            return _FakeResponse(text="fast text output")

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=_FakeAsyncModels()))
    settings = Settings(
        GEMINI_API_KEY="unit-key",
        MODEL_FAST="gemini-3.8-flash",
        MODEL_SMART="gemini-4-hydrogen",
        MODEL_FALLBACKS="gemini-2.5-flash",
        MIN_REQUEST_INTERVAL_SEC=4.0,
    )
    llm = LLMClient(
        settings=settings,
        client=fake_client,
        min_request_interval_sec=4.0,
        pace_sleep_fn=_pace_sleep,
        clock_fn=lambda: fake_now[0],
        jitter=False,
    )

    # 1) Fast task -> LOW thinking, temperature omitted
    await llm.generate_text("Quick prompt", tier="fast", temperature=0.7)
    # 2) Writer task -> MEDIUM thinking, temperature omitted (triggers 4.0s pacing wait)
    await llm.generate_structured(
        "Write", WriterDraftPayload, tier="smart", temperature=0.35
    )
    # 3) Critic task -> HIGH thinking, temperature omitted (triggers 4.0s pacing wait)
    await llm.generate_structured(
        "Audit", CriticAuditPayload, tier="smart", temperature=0.0
    )

    assert len(captured_configs) == 3
    for _model, cfg in captured_configs:
        assert getattr(cfg, "temperature", None) is None

    assert (
        captured_configs[0][1].thinking_config.thinking_level
        == genai_types.ThinkingLevel.LOW
    )
    assert (
        captured_configs[1][1].thinking_config.thinking_level
        == genai_types.ThinkingLevel.MEDIUM
    )
    assert (
        captured_configs[2][1].thinking_config.thinking_level
        == genai_types.ThinkingLevel.HIGH
    )
    assert pace_sleeps == [4.0, 4.0]


# ---------------------------------------------------------------------------
# 3. Visual Agent (`page_context` + Multi-Figure Dedup), Validator & Pure-Python Summary
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_visual_agent_page_context_matching_validator_assigned_figures_and_writer_limits(
    tmp_path: Path,
) -> None:
    """Verify visual_agent matches via page_context without cross-section duplicates, validator catches missing assigned_figures,
    and WriterAgent uses 0-LLM rolling summary + <=4 FTS5 chunks / <=1500 words cap."""
    workspace = init_project_workspace("visual-val-test", workspaces_dir=tmp_path)

    # Write 3 valid PNG files on disk
    for idx in range(1, 4):
        (workspace.assets_extracted / f"tb_p00{idx}_img01.png").write_bytes(
            _make_png_bytes(220, 180, color=(30 * idx, 50, 90), accent=(255, 255, 255))
        )

    catalog = AssetCatalog(
        project_id="proj-1",
        assets=[
            AssetItem(
                filename="tb_p001_img01.png",
                source_file="textbook.pdf",
                location_label="Page 1",
                description="Figure extracted from textbook.pdf (Page 1)",
                page_context="FlashAttention reduces HBM memory bandwidth overhead using IO-aware tiling on GPU SRAM.",
                category="extracted",
                relative_path="assets/extracted/tb_p001_img01.png",
                width=220,
                height=180,
            ),
            AssetItem(
                filename="tb_p002_img01.png",
                source_file="textbook.pdf",
                location_label="Page 2",
                description="Figure extracted from textbook.pdf (Page 2)",
                page_context="Tiling block schedule and softmax recomputation for FlashAttention kernel optimization.",
                category="extracted",
                relative_path="assets/extracted/tb_p002_img01.png",
                width=220,
                height=180,
            ),
            AssetItem(
                filename="tb_p003_img01.png",
                source_file="textbook.pdf",
                location_label="Page 3",
                description="Figure extracted from textbook.pdf (Page 3)",
                page_context="Distributed consensus protocol Raft leader election and log replication states.",
                category="extracted",
                relative_path="assets/extracted/tb_p003_img01.png",
                width=220,
                height=180,
            ),
        ],
    )

    # Match using page_context even though `description` is generic
    matches = match_local_assets(
        "FlashAttention IO-aware tiling SRAM", catalog, top_k=3
    )
    matched_paths = [asset.relative_path for asset, _ in matches]
    assert "assets/extracted/tb_p001_img01.png" in matched_paths
    assert "assets/extracted/tb_p002_img01.png" in matched_paths

    # Cross-section exclusion prevents duplicate assignments
    picked_sec2 = select_section_figures(
        "FlashAttention tiling recomputation",
        catalog,
        max_figures=2,
        exclude_paths={"assets/extracted/tb_p001_img01.png"},
    )
    assert all(
        a.relative_path != "assets/extracted/tb_p001_img01.png" for a in picked_sec2
    )
    assert any(
        a.relative_path == "assets/extracted/tb_p002_img01.png" for a in picked_sec2
    )

    sections = [
        OutlineSection(
            id="sec_01",
            title="FlashAttention và kỹ thuật IO-aware tiling",
            target_words=400,
            key_arguments=[
                "Giảm truy cập HBM trên SRAM",
                "Tính toán lại softmax theo khối",
            ],
        ),
        OutlineSection(
            id="sec_02",
            title="Đồng thuận phân tán Raft",
            target_words=400,
            key_arguments=["Bầu chọn leader và nhân bản log"],
        ),
    ]
    assigned_map = assign_figures_to_sections(
        sections, catalog, max_figures_per_section=2
    )
    assert len(assigned_map["sec_01"]) == 2
    assert "assets/extracted/tb_p003_img01.png" in assigned_map["sec_02"]
    assert set(assigned_map["sec_01"]).isdisjoint(set(assigned_map["sec_02"]))

    # Validator catches missing assigned_figures and reports the exact missing filename
    draft_missing_fig = (
        "## Phân tích bộ nhớ {#sec-memory}\n\n"
        "Đoạn văn chỉ chèn một hình và quên hình thứ hai.\n\n"
        "![Sơ đồ FlashAttention](assets/extracted/tb_p001_img01.png)\n"
    )
    val_fail = validate_markdown_draft(
        draft_missing_fig,
        workspace=workspace,
        valid_bib_keys=set(),
        valid_local_refs=set(),
        assigned_figures=[
            "assets/extracted/tb_p001_img01.png",
            "assets/extracted/tb_p002_img01.png",
        ],
    )
    assert val_fail.passed is False
    assert "assets/extracted/tb_p002_img01.png" in val_fail.missing_assigned_figures
    assert any("tb_p002_img01.png" in err for err in val_fail.errors)

    # Once all assigned figures are embedded, validation passes
    draft_complete = (
        draft_missing_fig
        + "\n![Lịch phân khối softmax](assets/extracted/tb_p002_img01.png)\n"
    )
    val_ok = validate_markdown_draft(
        draft_complete,
        workspace=workspace,
        valid_bib_keys=set(),
        valid_local_refs=set(),
        assigned_figures=[
            "assets/extracted/tb_p001_img01.png",
            "assets/extracted/tb_p002_img01.png",
        ],
    )
    assert val_ok.passed is True
    assert val_ok.missing_assigned_figures == []

    # Critic needs_revision policy: ONLY when deterministic_passed == False or rubric_score < 85
    assert DEFAULT_MIN_RUBRIC_SCORE == 85
    assert (
        needs_revision(
            CriticReport(
                section_id="sec_01",
                iteration=1,
                deterministic_passed=True,
                rubric_score=85,
                style_passed=True,
                issues=[
                    CriticIssue(
                        severity="blocker",
                        quote="x",
                        reason="minor",
                        fix_instruction="fix",
                    )
                ],
            )
        )
        is False
    )
    assert (
        needs_revision(
            CriticReport(
                section_id="sec_01",
                iteration=1,
                deterministic_passed=True,
                rubric_score=84,
                style_passed=True,
                issues=[],
            )
        )
        is True
    )

    # Pure-Python rolling summary (0 LLM calls) + FTS5 prompt budget (<= 4 chunks, <= ~1500 words)
    long_words = [f"word{i}" for i in range(500)]
    summary = extract_rolling_summary(" ".join(long_words))
    assert "word0" in summary and "word149" in summary
    assert "[...]" in summary
    assert "word350" in summary and "word499" in summary
    assert "word250" not in summary

    class _NoCallLLM:
        def resolve_model(self, tier: str) -> str:
            return "gemini-2.5-flash"

        async def generate_structured(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Should not be called")

        async def generate_text(self, *args: Any, **kwargs: Any) -> str:
            raise AssertionError("summarize_section must make 0 LLM calls!")

    writer = WriterAgent(_NoCallLLM())
    zero_llm_summary = await writer.summarize_section(sections[0], " ".join(long_words))
    assert "[...]" in zero_llm_summary

    db_tmp = Database(tmp_path / "writer_test.db")
    db_tmp.init_db()
    proj_obj = db_tmp.create_project(
        ProjectCreate(title="Test", topic="FlashAttention", language="vi")
    )
    many_chunks = [
        ChunkSearchResult(
            project_id=proj_obj.id,
            source_file="textbook.pdf",
            location_label=f"Page {i}",
            content=" ".join(f"chunk{i}_tok{j}" for j in range(600)),
            snippet="...",
            bm25_score=-1.0,
        )
        for i in range(1, 8)
    ]
    sec_with_figs = sections[0].model_copy(
        update={
            "assigned_figures": [
                "assets/extracted/tb_p001_img01.png",
                "assets/extracted/tb_p002_img01.png",
            ]
        }
    )
    prompt = writer.build_prompt(
        project=proj_obj,
        profile=ProfessorProfile(),
        outline=Outline(title="Test Essay", sections=[sec_with_figs]),
        section=sec_with_figs,
        local_chunks=many_chunks,
        research_notes=[],
        asset_catalog=catalog,
    )
    # Only top 4 chunks included (Pages 1..4), Pages 5..7 omitted
    assert "Page 4" in prompt
    assert "Page 5" not in prompt
    assert f"Top {MAX_WRITER_FTS_CHUNKS}" in prompt
    # Extract the FTS5 block and verify word count stays bounded by MAX_WRITER_FTS_WORDS
    fts_section = prompt.split("# Retrieved Local Course Material Chunks", 1)[1].split(
        "# Verified External Research Notes", 1
    )[0]
    assert len(fts_section.split()) <= MAX_WRITER_FTS_WORDS + 80
    assert "MANDATORY VISUAL REQUIREMENT" in prompt
    assert "assets/extracted/tb_p001_img01.png" in prompt
    assert "assets/extracted/tb_p002_img01.png" in prompt


# ---------------------------------------------------------------------------
# 4. Manual Figure Pinning API (`POST /api/projects/{id}/outline/assign-figure`) & Templates
# ---------------------------------------------------------------------------


def test_assign_figure_api_and_template_image_width_limits(tmp_path: Path) -> None:
    """Verify POST /api/projects/{id}/outline/assign-figure adds/removes figures in outline.json and templates cap image width at 80%."""
    workspaces_dir = tmp_path / "workspaces"
    db_path = tmp_path / "assign_fig.db"
    settings = Settings(
        GEMINI_API_KEY="",
        WORKSPACES_DIR=workspaces_dir,
        DATABASE_PATH=db_path,
    )
    db = Database(db_path)
    db.init_db()
    app = create_app(settings=settings, db=db)

    with TestClient(app) as client:
        created = client.post(
            "/api/projects",
            json={
                "title": "Figure Pinning Project",
                "topic": "Manual textbook figure selection",
                "language": "vi",
            },
        )
        assert created.status_code == 201
        project_id = created.json()["id"]
        project_slug = created.json()["slug"]

        workspace = init_project_workspace(project_slug, workspaces_dir=workspaces_dir)
        fig1 = workspace.assets_extracted / "textbook_p001_img01.png"
        fig2 = workspace.assets_extracted / "textbook_p003_vec01.png"
        fig1.write_bytes(_make_png_bytes(240, 180, (10, 20, 40), (200, 200, 200)))
        fig2.write_bytes(_make_png_bytes(240, 180, (40, 20, 10), (200, 200, 200)))

        save_outline(
            workspace,
            Outline(
                title="Tiểu luận mẫu",
                sections=[
                    OutlineSection(
                        id="sec_01", title="Cơ sở lý thuyết", target_words=500
                    ),
                    OutlineSection(
                        id="sec_02", title="Phân tích thực nghiệm", target_words=500
                    ),
                ],
            ),
        )

        # Add fig1 to sec_01
        resp_add1 = client.post(
            f"/api/projects/{project_id}/outline/assign-figure",
            json={
                "section_id": "sec_01",
                "figure_path": "assets/extracted/textbook_p001_img01.png",
                "action": "add",
            },
        )
        assert resp_add1.status_code == 200
        assert resp_add1.json()["sections"][0]["assigned_figures"] == [
            "assets/extracted/textbook_p001_img01.png"
        ]

        # Idempotent duplicate add does not create duplicates
        resp_dup = client.post(
            f"/api/projects/{project_id}/outline/assign-figure",
            json={
                "section_id": "sec_01",
                "figure_path": "../assets/extracted/textbook_p001_img01.png",
                "action": "add",
            },
        )
        assert resp_dup.status_code == 200
        assert resp_dup.json()["sections"][0]["assigned_figures"] == [
            "assets/extracted/textbook_p001_img01.png"
        ]

        # Add fig2 to sec_01
        resp_add2 = client.post(
            f"/api/projects/{project_id}/outline/assign-figure",
            json={
                "section_id": "sec_01",
                "figure_path": "assets/extracted/textbook_p003_vec01.png",
                "action": "add",
            },
        )
        assert resp_add2.status_code == 200
        assert resp_add2.json()["sections"][0]["assigned_figures"] == [
            "assets/extracted/textbook_p001_img01.png",
            "assets/extracted/textbook_p003_vec01.png",
        ]

        # Remove fig1 from sec_01
        resp_rem = client.post(
            f"/api/projects/{project_id}/outline/assign-figure",
            json={
                "section_id": "sec_01",
                "figure_path": "assets/extracted/textbook_p001_img01.png",
                "action": "remove",
            },
        )
        assert resp_rem.status_code == 200
        assert resp_rem.json()["sections"][0]["assigned_figures"] == [
            "assets/extracted/textbook_p003_vec01.png"
        ]

        # Persisted on disk in state/outline.json
        persisted = load_outline(workspace)
        assert persisted is not None
        assert persisted.sections[0].assigned_figures == [
            "assets/extracted/textbook_p003_vec01.png"
        ]

        # Missing figure path rejected with 422; unknown section rejected with 404
        resp_missing_fig = client.post(
            f"/api/projects/{project_id}/outline/assign-figure",
            json={
                "section_id": "sec_01",
                "figure_path": "assets/extracted/does_not_exist.png",
                "action": "add",
            },
        )
        assert resp_missing_fig.status_code == 422

        resp_missing_sec = client.post(
            f"/api/projects/{project_id}/outline/assign-figure",
            json={
                "section_id": "sec_99",
                "figure_path": "assets/extracted/textbook_p003_vec01.png",
                "action": "add",
            },
        )
        assert resp_missing_sec.status_code == 404

    # Verify export templates cap default image width to 80%
    typ_tpl = (settings.templates_dir / "essay_template.typ").read_text(
        encoding="utf-8"
    )
    tex_tpl = (settings.templates_dir / "essay_template.tex").read_text(
        encoding="utf-8"
    )
    assert "#set image(width: 80%)" in typ_tpl
    assert "0.80\\linewidth" in tex_tpl
