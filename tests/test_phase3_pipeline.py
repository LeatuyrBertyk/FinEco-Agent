"""Phase 3 Verification Tests: LLMClient (routing/structured output/retry), 4 Agents, 6-Stage Orchestrator, SSE, Pause/Resume & Critic Auto-Revision."""

from __future__ import annotations

import asyncio
import json
import io
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import httpx
import pytest
from google.genai import errors as genai_errors
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.util import Inches
from pydantic import BaseModel

from app.agents.critic import CriticAuditPayload, load_critic_logs
from app.agents.outliner import load_outline
from app.agents.planner import load_execution_plan
from app.agents.writer import WriterDraftPayload
from app.config import ModelTier, Settings, WorkspacePaths, init_project_workspace
from app.database import Database
from app.pipeline.orchestrator import (
    ChartScriptPayload,
    OutlineValidationError,
    PipelineEvent,
    PipelineOrchestrator,
)
from app.schemas.pipeline import (
    CoreConcept,
    CriticIssue,
    CriticReport,
    ExecutionPlan,
    Outline,
    OutlineSection,
    VisualPlanItem,
)
from app.schemas.profile import ProfessorProfile
from app.schemas.project import ProjectCreate, StageStatus
from app.services.llm_client import (
    LLMClient,
    LLMConfigurationError,
    LLMError,
    LLMStructuredOutputError,
)
from app.services.validators import validate_markdown_draft
from app.services.visual_agent import build_bar_chart_script

T = TypeVar("T", bound=BaseModel)


# ---------------------------------------------------------------------------
# Deterministic Mock Helpers
# ---------------------------------------------------------------------------


def _make_sample_png(width: int = 360, height: int = 240) -> bytes:
    img = Image.new("RGB", (width, height), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle([12, 12, width - 12, height - 12], outline=(20, 184, 166), width=4)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _create_sample_pptx(pptx_path: Path) -> None:
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    if slide.shapes.title is not None:
        slide.shapes.title.text = "Self-Attention & Transformer Foundations"
    textbox = slide.shapes.add_textbox(
        Inches(0.6), Inches(1.4), Inches(6.0), Inches(1.5)
    )
    textbox.text_frame.text = "Scaled dot-product attention computes context-aware token representations in parallel."
    slide.shapes.add_picture(
        io.BytesIO(_make_sample_png(360, 240)),
        Inches(0.6),
        Inches(3.1),
        width=Inches(3.2),
    )
    prs.save(str(pptx_path))


def _make_mock_research_transport() -> httpx.MockTransport:
    crossref_payload = {
        "message": {
            "items": [
                {
                    "type": "proceedings-article",
                    "title": ["Attention Is All You Need"],
                    "author": [
                        {"given": "Ashish", "family": "Vaswani"},
                        {"given": "Noam", "family": "Shazeer"},
                    ],
                    "issued": {"date-parts": [[2017]]},
                    "container-title": ["NeurIPS"],
                    "DOI": "10.48550/arxiv.1706.03762",
                    "URL": "https://doi.org/10.48550/arxiv.1706.03762",
                    "abstract": "We propose the Transformer architecture based solely on attention mechanisms.",
                }
            ]
        }
    }
    s2_payload = {
        "data": [
            {
                "title": "FlashAttention: Fast and Memory-Efficient Exact Attention",
                "authors": [{"name": "Tri Dao"}, {"name": "Daniel Y. Fu"}],
                "year": 2022,
                "venue": "NeurIPS",
                "externalIds": {"DOI": "10.48550/arxiv.2205.14135"},
                "url": "https://arxiv.org/abs/2205.14135",
                "abstract": "FlashAttention uses IO-aware tiling to compute exact attention with fewer HBM accesses.",
                "citationCount": 2800,
                "publicationTypes": ["Conference"],
            }
        ]
    }
    arxiv_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2205.14135v2</id>
        <published>2022-05-27T00:00:00Z</published>
        <title>FlashAttention: Fast and Memory-Efficient Exact Attention</title>
        <summary>IO-aware exact attention achieves substantial speedups on long sequences.</summary>
        <author><name>Tri Dao</name></author>
      </entry>
    </feed>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.crossref.org" in url:
            return httpx.Response(200, json=crossref_payload)
        if "api.semanticscholar.org" in url:
            return httpx.Response(200, json=s2_payload)
        if "export.arxiv.org" in url:
            return httpx.Response(200, text=arxiv_xml)
        return httpx.Response(404)

    return httpx.MockTransport(handler)


@dataclass
class RecordedLLMCall:
    kind: str
    tier: ModelTier
    model: str
    schema_name: str
    temperature: float | None
    prompt: str


class MockPipelineLLM:
    """Deterministic scripted LLM implementing `LLMClientProtocol` and recording routing/prompts."""

    def __init__(
        self,
        settings: Settings,
        *,
        flawed_sec01_iterations: bool = False,
    ) -> None:
        self.settings = settings
        self.flawed_sec01_iterations = flawed_sec01_iterations
        self.calls: list[RecordedLLMCall] = []
        self.writer_attempts: dict[str, int] = {}
        self.critic_attempts: dict[str, int] = {}

    def resolve_model(self, tier: ModelTier) -> str:
        return self.settings.get_model_name(tier)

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
        prompt_text = contents if isinstance(contents, str) else str(contents)
        self.calls.append(
            RecordedLLMCall(
                kind="structured",
                tier=tier,
                model=self.resolve_model(tier),
                schema_name=response_schema.__name__,
                temperature=temperature,
                prompt=prompt_text,
            )
        )

        if response_schema is ExecutionPlan:
            return ExecutionPlan(
                core_concepts_from_slides=[
                    CoreConcept(
                        concept="Scaled dot-product self-attention",
                        source_file="lecture_slides.pptx",
                        location_label="Slide 1",
                    )
                ],
                external_research_queries=["transformer attention efficiency"],
                visual_plan=[
                    VisualPlanItem(
                        purpose="Reuse lecture attention diagram",
                        strategy="reuse_from_slide",
                        details="Self-attention figure from Slide 1",
                    ),
                    VisualPlanItem(
                        purpose="Attention Latency Benchmark",
                        strategy="generate_chart_matplotlib",
                        details="Compare latency of Standard Attention vs FlashAttention in milliseconds",
                    ),
                ],
            )  # type: ignore[return-value]

        if response_schema is ChartScriptPayload:
            script = build_bar_chart_script(
                title="Attention Latency Comparison (ms)",
                labels=["Standard", "FlashAttention"],
                values=[48.0, 15.2],
                x_label="Method",
                y_label="Latency (ms)",
            )
            return ChartScriptPayload(script_code=script)  # type: ignore[return-value]

        if response_schema is Outline:
            # Extract generated chart path dynamically from prompt's verified figure list
            chart_fig = "assets/generated/chart_02_attention-latency-benchmark.png"
            slide_fig = "assets/extracted/lecture-slides_s001_img01.png"
            for line in prompt_text.splitlines():
                if "assets/generated/" in line:
                    chart_fig = line.split()[1].strip()
                elif "assets/extracted/" in line:
                    slide_fig = line.split()[1].strip()

            return Outline(
                title="Phân Tích Cơ Chế Tự Chú Ý và Hiệu Năng Bộ Nhớ",
                sections=[
                    OutlineSection(
                        id="sec_01",
                        title="Cơ sở lý thuyết của cơ chế tự chú ý",
                        target_words=350,
                        key_arguments=[
                            "Định nghĩa scaled dot-product attention theo bài giảng",
                            "So sánh song song hóa với mạng hồi quy",
                        ],
                        assigned_cite_keys=["Vaswani2017Attention", "Slide 1"],
                        assigned_figures=[slide_fig],
                        rubric_mapping=["Conceptual Accuracy & Slide Grounding"],
                    ),
                    OutlineSection(
                        id="sec_02",
                        title="Tối ưu hóa bộ nhớ với FlashAttention và phản biện",
                        target_words=400,
                        key_arguments=[
                            "Giảm truy cập HBM thông qua IO-aware tiling",
                            "Phản biện về chi phí triển khai phần cứng chuyên biệt",
                        ],
                        assigned_cite_keys=["Dao2022Flashattention"],
                        assigned_figures=[chart_fig],
                        rubric_mapping=[
                            "Critical Analysis & Evidence Depth",
                            "Structure, Coherence & Visual Support",
                        ],
                    ),
                ],
            )  # type: ignore[return-value]

        if response_schema is WriterDraftPayload:
            import re as _re

            m_sec = _re.search(r"Section ID:\s*(sec_\d+)", prompt_text)
            sec_id = m_sec.group(1) if m_sec else "sec_01"
            attempt = self.writer_attempts.get(sec_id, 0) + 1
            self.writer_attempts[sec_id] = attempt

            if sec_id == "sec_01":
                if self.flawed_sec01_iterations and attempt == 1:
                    # Deliberately flawed draft #1: fake cite, banned phrase, missing blank line before list
                    bad_md = (
                        "## Tóm tắt\n\n"
                        "Không thể phủ nhận rằng kiến trúc Transformer [@FakeGhost2099] thay đổi hoàn toàn NLP.\n\n"
                        "Các điểm nổi bật:\n"
                        "- Thiếu dòng trống trước danh sách và thiếu trích dẫn bài giảng.\n"
                    )
                    return WriterDraftPayload(content_md=bad_md)  # type: ignore[return-value]

                sec1_filler = (
                    "Trong kiến trúc xử lý chuỗi hiện đại, phép nhân ma trận truy vấn và khóa sau khi chuẩn hóa "
                    "bằng căn bậc hai của chiều biểu diễn giúp giữ phương sai của tích vô hướng ổn định trước "
                    "bước chuẩn hóa xác suất softmax. Nhờ đó, gradient lan truyền ngược không rơi vào vùng bão hòa "
                    "khi kích thước vector ẩn tăng cao trên các mô hình sâu nhiều tầng. Khi so sánh với mạng hồi quy "
                    "truyền thống phải xử lý từng bước thời gian theo thứ tự tuyến tính, cơ chế tự chú ý cho phép "
                    "mọi cặp vị trí trong chuỗi trao đổi thông tin trực tiếp chỉ qua một bước tính toán ma trận. "
                    "Khoảng cách đường đi cực ngắn giữa hai token ở đầu và cuối văn bản rút gọn suy hao thông tin "
                    "ngữ cảnh dài hạn, đồng thời khai thác triệt để năng lực nhân ma trận song song của phần cứng GPU. "
                    "Trên phương diện triển khai thực tế, phép chiếu đa đầu tách không gian đặc trưng thành nhiều "
                    "không gian con độc lập để mô hình đồng thời nắm bắt quan hệ cú pháp cục bộ và phụ thuộc ngữ nghĩa "
                    "toàn cục trong cùng một tầng mạng. Mỗi đầu chú ý học một mẫu trọng số riêng biệt, sau đó các "
                    "vector đầu ra được nối lại và chiếu tuyến tính về chiều biểu diễn chuẩn của khối Transformer. "
                    "Cách tổ chức tính toán này cải thiện rõ rệt tốc độ huấn luyện trên kho ngữ liệu lớn, tạo tiền đề "
                    "cho khả năng mở rộng quy mô tham số mà các kiến trúc hồi quy tuần tự khó đạt được trong cùng ngân sách tính toán."
                )

                if self.flawed_sec01_iterations and attempt == 2:
                    # Deterministic checks pass (including Word Count Floor), but lacks counter-argument depth -> Critic still scores 84 < 85
                    mid_md = (
                        "## Tóm tắt\n\n"
                        "Cơ chế scaled dot-product attention cho phép mô hình hóa phụ thuộc xa song song "
                        "theo bài giảng [Slide 1] và công trình gốc [@Vaswani2017Attention]. "
                        f"{sec1_filler}\n\n"
                        "Ngoài ra, chuẩn hóa tầng kết hợp kết nối tắt giúp ổn định phân phối kích hoạt xuyên suốt "
                        "quá trình tối ưu hóa bằng thuật toán Adam trên các tập dữ liệu đa ngôn ngữ có độ dài biến thiên. "
                        "Cơ chế mã hóa vị trí cung cấp thông tin thứ tự cần thiết vì phép tự chú ý thuần túy bất biến "
                        "với hoán vị đầu vào.\n"
                    )
                    return WriterDraftPayload(content_md=mid_md)  # type: ignore[return-value]

                good_sec1 = (
                    "## Tóm tắt\n\n"
                    "Theo định nghĩa trong bài giảng [Slide 1], cơ chế scaled dot-product attention tính toán "
                    "biểu diễn ngữ cảnh song song thay vì tuần tự như mạng hồi quy [@Vaswani2017Attention]. "
                    "Tuy nhiên, độ phức tạp bậc hai theo độ dài chuỗi đặt ra giới hạn bộ nhớ đáng kể khi mở rộng ngữ cảnh. "
                    f"{sec1_filler}\n\n"
                    "**Từ khóa:** cơ chế tự chú ý, kiến trúc Transformer, FlashAttention, tối ưu bộ nhớ\n"
                )
                return WriterDraftPayload(content_md=good_sec1)  # type: ignore[return-value]

            # Embed any figure(s) assigned to this section in the prompt so deterministic check passes
            assigned_figs_md: list[str] = []
            for line in prompt_text.splitlines():
                if "`assets/" in line and "(or `../assets/" in line:
                    m_fig = _re.search(r"`(\.\./assets/[^`]+)`", line)
                    if m_fig:
                        assigned_figs_md.append(
                            f"![Hình minh họa phân tích thực nghiệm]({m_fig.group(1)})"
                        )
            figs_block = ("\n\n" + "\n\n".join(assigned_figs_md)) if assigned_figs_md else ""
            m_heading = _re.search(r"^- Heading:\s*(.+)$", prompt_text, flags=_re.MULTILINE)
            sec_heading = m_heading.group(1).strip() if m_heading else f"## Phần {sec_id}"

            sec2_filler = (
                "Trên kiến trúc GPU hiện đại, tốc độ tính toán dấu phẩy động trên đơn vị xử lý tensor vượt xa "
                "băng thông truyền dữ liệu giữa bộ nhớ băng thông cao HBM và bộ nhớ đệm SRAM nằm ngay trên chip. "
                "Trong cài đặt tự chú ý chuẩn, thuật toán phải ghi toàn bộ ma trận điểm số kích thước bình phương "
                "ra HBM sau phép nhân truy vấn với khóa, rồi lại đọc ngược vào chip để tính softmax, áp dụng dropout "
                "và tiếp tục ghi lại HBM trước khi nhân với ma trận giá trị. Chuỗi thao tác đọc ghi lặp lại này khiến "
                "quá trình huấn luyện bị nghẽn băng thông bộ nhớ thay vì tận dụng tối đa năng lực tính toán thực tế. "
                "FlashAttention giải quyết trực tiếp nút thắt đó bằng cách chia các ma trận truy vấn, khóa và giá trị "
                "thành những khối nhỏ vừa khít dung lượng SRAM trên chip. Nhờ kỹ thuật cập nhật thống kê softmax trực tuyến "
                "theo từng khối mà không cần lưu toàn bộ ma trận chú ý ra HBM, thuật toán giảm mạnh lưu lượng truy cập "
                "bộ nhớ ngoài trong khi vẫn bảo toàn kết quả toán học chính xác tuyệt đối chứ không dùng phép xấp xỉ. "
                "Trong pha lan truyền ngược, thay vì lưu trữ ma trận chú ý khổng lồ chiếm dụng bộ nhớ, thuật toán chỉ "
                "lưu hệ số chuẩn hóa nhỏ gọn và tính toán lại các khối cần thiết ngay trong SRAM. Chi phí phép toán "
                "tăng nhẹ nhưng thời gian thực thi thực tế giảm sâu do cắt bỏ gần như toàn bộ độ trễ đọc ghi HBM. "
                "Tuy nhiên, đánh giá phản biện cho thấy lợi ích tốc độ phụ thuộc đáng kể vào kích thước SRAM, kiến trúc "
                "luồng thực thi và đặc thù phần cứng của từng thế hệ GPU, đồng thời làm tăng chi phí kỹ thuật khi "
                "triển khai các mặt nạ chú ý tùy biến phức tạp cho những bài toán chuyên biệt."
            )

            good_other = (
                f"{sec_heading}\n\n"
                "Tiếp nối khung phân tích của bài giảng [Slide 1], cơ chế tự chú ý song song và FlashAttention áp dụng kỹ thuật phân khối "
                "nhận thức vào/ra nhằm giảm số lần đọc ghi HBM [@Vaswani2017Attention; @Dao2022Flashattention]. "
                "Ở góc độ phản biện, cách tiếp cận này phụ thuộc chặt chẽ vào kiến trúc SRAM của GPU thế hệ mới. "
                f"{sec2_filler}\n\n"
                "Những đánh đổi kỹ thuật cần lưu ý:\n\n"
                "- Giảm độ trễ suy luận rõ rệt trên chuỗi dài [@Dao2022Flashattention].\n"
                "- Tăng độ phức tạp khi bảo trì nhân CUDA tùy biến.\n"
                f"{figs_block}\n"
            )
            return WriterDraftPayload(content_md=good_other)  # type: ignore[return-value]

        if response_schema is CriticAuditPayload:
            import re as _re

            m_sec = _re.search(r"Section ID:\s*(sec_\d+)", prompt_text)
            sec_id = m_sec.group(1) if m_sec else "sec_01"
            attempt = self.critic_attempts.get(sec_id, 0) + 1
            self.critic_attempts[sec_id] = attempt

            if sec_id == "sec_01" and self.flawed_sec01_iterations:
                if attempt == 1:
                    return CriticAuditPayload(
                        rubric_score=62,
                        style_passed=False,
                        issues=[
                            CriticIssue(
                                severity="blocker",
                                quote="Không thể phủ nhận rằng kiến trúc Transformer [@FakeGhost2099]",
                                reason="Uses banned Vietnamese cliché and unverified citation key.",
                                fix_instruction="Remove cliché, replace with [@Vaswani2017Attention] and [Slide 1], and add blank line before list.",
                            )
                        ],
                    )  # type: ignore[return-value]
                if attempt == 2:
                    return CriticAuditPayload(
                        rubric_score=84,
                        style_passed=True,
                        issues=[
                            CriticIssue(
                                severity="blocker",
                                quote="Cơ chế scaled dot-product attention cho phép mô hình hóa phụ thuộc xa song song",
                                reason="Missing critical counter-argument about quadratic sequence-length memory cost.",
                                fix_instruction="Add an explicit counter-argument discussing quadratic memory complexity and structured bullet takeaways.",
                            )
                        ],
                    )  # type: ignore[return-value]

            return CriticAuditPayload(
                rubric_score=95,
                style_passed=True,
                issues=[],
            )  # type: ignore[return-value]

        raise AssertionError(f"Unexpected schema requested: {response_schema}")

    async def generate_text(
        self,
        contents: str | Sequence[Any],
        *,
        tier: ModelTier = "fast",
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        prompt_text = contents if isinstance(contents, str) else str(contents)
        self.calls.append(
            RecordedLLMCall(
                kind="text",
                tier=tier,
                model=self.resolve_model(tier),
                schema_name="str",
                temperature=temperature,
                prompt=prompt_text,
            )
        )
        if "# Original Draft Markdown\n" in prompt_text:
            return prompt_text.split("# Original Draft Markdown\n", 1)[1].strip()
        return (
            "Phần mở đầu đã trình bày định nghĩa scaled dot-product attention theo [Slide 1] và "
            "[@Vaswani2017Attention], đồng thời chỉ ra nút thắt bộ nhớ bậc hai theo độ dài chuỗi."
        )


@pytest.fixture()
def isolated_env(tmp_path: Path) -> tuple[Settings, Database]:
    workspaces_dir = tmp_path / "workspaces"
    db_path = tmp_path / "phase3_test.db"
    settings = Settings(
        GEMINI_API_KEY="test-api-key",
        MODEL_FAST="gemini-2.5-flash",
        MODEL_SMART="gemini-2.5-pro",
        WORKSPACES_DIR=workspaces_dir,
        DATABASE_PATH=db_path,
    )
    db = Database(db_path)
    db.init_db()
    return settings, db


# ---------------------------------------------------------------------------
# 1. LLMClient Unit Tests (Model Routing, Structured Outputs, Retry/Backoff)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_llm_client_routing_structured_output_and_retry_backoff() -> None:
    """Verify MODEL_FAST/MODEL_SMART routing, Pydantic Structured Outputs, retry on 429/malformed JSON, and fail-fast on 400."""

    class SampleContract(BaseModel):
        topic: str
        score: int

    class FakeResponse:
        def __init__(self, *, text: str = "", parsed: Any = None) -> None:
            self.text = text
            self.parsed = parsed

    recorded_models: list[str] = []
    recorded_configs: list[Any] = []
    recorded_sleeps: list[float] = []

    outcomes: list[Any] = [
        # Call 1 (structured smart): transient 429 -> malformed JSON -> valid fenced JSON
        genai_errors.APIError(429, {"error": {"message": "Rate limited"}}),
        FakeResponse(text="not valid json {{{"),
        FakeResponse(text='```json\n{"topic": "Transformers", "score": 96}\n```'),
        # Call 2 (text fast): succeeds on first attempt
        FakeResponse(text="Concise rolling summary."),
        # Call 3 (non-retryable 400): must fail fast with 0 sleeps
        genai_errors.APIError(400, {"error": {"message": "Invalid argument"}}),
    ]

    class FakeAsyncModels:
        async def generate_content(
            self, *, model: str, contents: Any, config: Any = None
        ) -> Any:
            recorded_models.append(model)
            recorded_configs.append(config)
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    class FakeGenAIClient:
        def __init__(self) -> None:
            self.aio = type("Aio", (), {"models": FakeAsyncModels()})()

    async def fake_sleep(delay: float) -> None:
        recorded_sleeps.append(delay)

    settings = Settings(
        GEMINI_API_KEY="unit-test-key",
        MODEL_FAST="gemini-2.5-flash",
        MODEL_SMART="gemini-2.5-pro",
    )
    llm = LLMClient(
        settings=settings,
        client=FakeGenAIClient(),
        max_retries=3,
        base_delay_seconds=0.5,
        jitter=False,
        sleep_fn=fake_sleep,
    )

    # 1) Structured call routed to MODEL_SMART retries 429 and malformed JSON, then parses cleanly
    parsed = await llm.generate_structured(
        "Plan essay",
        SampleContract,
        tier="smart",
        temperature=0.0,
    )
    assert parsed == SampleContract(topic="Transformers", score=96)
    assert recorded_models[:3] == ["gemini-2.5-pro"] * 3
    assert recorded_configs[0].response_mime_type == "application/json"
    assert isinstance(recorded_configs[0].response_schema, dict)
    assert set(recorded_configs[0].response_schema["properties"].keys()) == {"topic", "score"}
    assert "additionalProperties" not in json.dumps(recorded_configs[0].response_schema)
    assert recorded_configs[0].temperature == 0.0
    assert recorded_sleeps == [0.5, 1.0]

    # 2) Text call routed to MODEL_FAST
    summary = await llm.generate_text("Summarize section", tier="fast")
    assert summary == "Concise rolling summary."
    assert recorded_models[3] == "gemini-2.5-flash"

    # 3) Non-retryable 400 fails immediately without extra sleep
    sleep_count_before = len(recorded_sleeps)
    with pytest.raises(LLMError):
        await llm.generate_text("Bad request", tier="fast")
    assert len(recorded_sleeps) == sleep_count_before

    # 4) Missing API key raises LLMConfigurationError immediately
    unconfigured = LLMClient(
        settings=Settings(GEMINI_API_KEY=""),
        sleep_fn=fake_sleep,
    )
    with pytest.raises(LLMConfigurationError):
        await unconfigured.generate_text("Hello", tier="fast")


# ---------------------------------------------------------------------------
# 2. Full 6-Stage State Machine + SSE + Pause/Resume across Stage 4
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_orchestrator_state_transitions_sse_and_pause_resume_across_stage4(
    isolated_env: tuple[Settings, Database],
) -> None:
    """Verify INPUT -> AWAITING_OUTLINE_APPROVAL -> EXPORTED, real-time SSE, and pause/resume with a fresh Orchestrator."""
    settings, db = isolated_env
    project = db.create_project(
        ProjectCreate(
            title="Phân Tích Cơ Chế Tự Chú Ý",
            topic="Đánh giá cơ chế scaled dot-product attention và FlashAttention",
            target_word_count=750,
            language="vi",
        )
    )
    assert project.stage == StageStatus.INPUT

    workspace = init_project_workspace(
        project.slug, workspaces_dir=settings.resolved_workspaces_dir
    )
    _create_sample_pptx(workspace.inputs / "lecture_slides.pptx")

    mock_llm_1 = MockPipelineLLM(settings, flawed_sec01_iterations=False)

    async with httpx.AsyncClient(
        transport=_make_mock_research_transport()
    ) as http_client:
        orchestrator_1 = PipelineOrchestrator(
            db=db,
            settings=settings,
            llm=mock_llm_1,
            workspaces_dir=settings.resolved_workspaces_dir,
            http_client=http_client,
            use_vision_captioning=False,
        )

        # Subscribe to live SSE events before starting Stages 1–4
        live_events_phase1: list[PipelineEvent] = []
        queue_1 = orchestrator_1.event_bus.register_queue(project.id)

        outline = await orchestrator_1.run_until_outline_gate(project.id)

        while not queue_1.empty():
            live_events_phase1.append(queue_1.get_nowait())
        orchestrator_1.event_bus.unregister_queue(project.id, queue_1)

    # Assert exact pause state at Stage 4 HITL gate (Phase 20: 5-tier academic outline)
    paused_project = db.get_project(project.id)
    assert paused_project is not None
    assert paused_project.stage == StageStatus.AWAITING_OUTLINE_APPROVAL
    assert len(outline.sections) == 5
    assert outline.sections[0].section_role == "abstract"
    assert outline.sections[-1].section_role == "conclusion"

    # Verify persisted Stage 1-4 artifacts on disk
    assert load_execution_plan(workspace) is not None
    assert workspace.references_bib.is_file()
    assert "Vaswani2017Attention" in workspace.references_bib.read_text(
        encoding="utf-8"
    )
    assert "Dao2022Flashattention" in workspace.references_bib.read_text(
        encoding="utf-8"
    )
    assert workspace.research_notes_json.is_file()
    assert workspace.asset_catalog_json.is_file()
    assert load_outline(workspace) is not None
    assert list(workspace.assets_extracted.glob("*.png"))
    assert list(workspace.assets_generated.glob("*.png"))

    # Verify stage_started order and SSE wire formatting for Stages 1-4
    stage_sequence_1 = [
        ev.payload["stage"]
        for ev in live_events_phase1
        if ev.event_type == "stage_started"
    ]
    assert stage_sequence_1 == [
        StageStatus.INGESTING.value,
        StageStatus.PLANNING.value,
        StageStatus.RESEARCH.value,
        StageStatus.AWAITING_OUTLINE_APPROVAL.value,
    ]
    awaiting_events = [
        ev for ev in live_events_phase1 if ev.event_type == "awaiting_approval"
    ]
    assert len(awaiting_events) == 1
    sse_wire = awaiting_events[0].to_sse_string()
    assert "event: awaiting_approval\n" in sse_wire
    assert "data: " in sse_wire

    # --- Simulate server restart & resume from persisted SQLite + workspace ---
    mock_llm_2 = MockPipelineLLM(settings, flawed_sec01_iterations=False)
    orchestrator_2 = PipelineOrchestrator(
        db=db,
        settings=settings,
        llm=mock_llm_2,
        workspaces_dir=settings.resolved_workspaces_dir,
        use_vision_captioning=False,
    )

    # Calling run_until_outline_gate while already paused must NOT re-run Planner/Outliner
    resumed_outline = await orchestrator_2.run_until_outline_gate(project.id)
    assert resumed_outline == outline
    assert mock_llm_2.calls == []

    # Now user approves outline and resumes through Stage 5 & Stage 6
    queue_2 = orchestrator_2.event_bus.register_queue(project.id)
    export_result = await orchestrator_2.approve_outline_and_resume(project.id)
    live_events_phase2: list[PipelineEvent] = []
    while not queue_2.empty():
        live_events_phase2.append(queue_2.get_nowait())
    orchestrator_2.event_bus.unregister_queue(project.id, queue_2)

    final_project = db.get_project(project.id)
    assert final_project is not None
    assert final_project.stage == StageStatus.EXPORTED
    assert export_result.stage == StageStatus.EXPORTED
    assert len(export_result.drafts) == len(outline.sections)
    assert all(d.status == "approved" for d in export_result.drafts)

    # Verify Stage 5-6 stage_started transitions & required SSE event types
    stage_sequence_2 = [
        ev.payload["stage"]
        for ev in live_events_phase2
        if ev.event_type == "stage_started"
    ]
    assert stage_sequence_2 == [
        StageStatus.DRAFTING.value,
        StageStatus.EXPORTING.value,
        StageStatus.EXPORTED.value,
    ]
    emitted_types_2 = {ev.event_type for ev in live_events_phase2}
    assert {
        "stage_started",
        "section_updated",
        "critic_result",
        "pdf_compiled",
    }.issubset(emitted_types_2)

    # Verify persisted files & final assembled Markdown passes deterministic validation
    assert (workspace.drafts / "sec_01.md").is_file()
    assert (workspace.drafts / "sec_02.md").is_file()
    assert workspace.critic_logs_json.is_file()
    assert workspace.final_essay_md.is_file()

    final_md = workspace.final_essay_md.read_text(encoding="utf-8")
    assert outline.title in final_md
    assert "## Tài liệu tham khảo" in final_md
    final_validation = validate_markdown_draft(
        final_md,
        workspace=workspace,
        profile=ProfessorProfile(),
        db=db,
        project_id=project.id,
        base_dir=workspace.output,
    )
    assert final_validation.passed is True, (
        f"Final essay failed validation: {final_validation.errors}"
    )

    # Verify model routing & rolling summary continuity across agents
    assert any(
        c.schema_name == "ExecutionPlan" and c.tier == "smart" for c in mock_llm_1.calls
    )
    assert any(
        c.schema_name == "ChartScriptPayload" and c.tier == "fast"
        for c in mock_llm_1.calls
    )
    assert any(
        c.schema_name == "Outline" and c.tier == "smart" for c in mock_llm_1.calls
    )
    writer_calls = [
        c for c in mock_llm_2.calls if c.schema_name == "WriterDraftPayload"
    ]
    critic_calls = [
        c for c in mock_llm_2.calls if c.schema_name == "CriticAuditPayload"
    ]
    humanize_calls = [
        c for c in mock_llm_2.calls if c.kind == "text" and "Sentence Burstiness" in c.prompt
    ]
    summary_calls = [
        c for c in mock_llm_2.calls if c.kind == "text" and "Sentence Burstiness" not in c.prompt
    ]

    assert len(writer_calls) == len(outline.sections)
    assert all(c.tier == "smart" and c.temperature == 0.35 for c in writer_calls)
    assert len(critic_calls) == len(outline.sections)
    assert all(c.tier == "smart" and c.temperature == 0.0 for c in critic_calls)
    # Prose humanization runs 1 MODEL_FAST pass per drafted section
    assert len(humanize_calls) == len(outline.sections)
    assert all(c.tier == "fast" for c in humanize_calls)
    # Rolling summary is pure-Python (0 LLM calls) extracting leading/trailing words from sec_01
    assert len(summary_calls) == 0
    # Second section's writer prompt must receive the pure-Python rolling excerpt of sec_01
    assert "scaled dot-product attention" in writer_calls[1].prompt
    assert "độ phức tạp bậc hai" in writer_calls[1].prompt

    # Verify SQLite stage_events table persisted the complete event log
    db_events = db.list_stage_events(project.id)
    assert len(db_events) >= len(live_events_phase1) + len(live_events_phase2)


# ---------------------------------------------------------------------------
# 3. Critic Forces Writer Revision Loop (Deterministic Failure + Rubric Blocker)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_critic_triggers_writer_revision_until_clean_approval(
    isolated_env: tuple[Settings, Database],
) -> None:
    """Verify Layer 1 Validator + Layer 2 Critic force Writer to revise flawed drafts across iterations."""
    settings, db = isolated_env
    project = db.create_project(
        ProjectCreate(
            title="Kiểm Thử Vòng Lặp Critic",
            topic="Đánh giá cơ chế tự chú ý và FlashAttention",
            target_word_count=750,
            language="vi",
        )
    )
    workspace = init_project_workspace(
        project.slug, workspaces_dir=settings.resolved_workspaces_dir
    )
    _create_sample_pptx(workspace.inputs / "lecture_slides.pptx")

    mock_llm = MockPipelineLLM(settings, flawed_sec01_iterations=True)

    async with httpx.AsyncClient(
        transport=_make_mock_research_transport()
    ) as http_client:
        orchestrator = PipelineOrchestrator(
            db=db,
            settings=settings,
            llm=mock_llm,
            workspaces_dir=settings.resolved_workspaces_dir,
            http_client=http_client,
            use_vision_captioning=False,
        )
        await orchestrator.run_until_outline_gate(project.id)

        queue = orchestrator.event_bus.register_queue(project.id)
        export_result = await orchestrator.approve_outline_and_resume(project.id)
        events: list[PipelineEvent] = []
        while not queue.empty():
            events.append(queue.get_nowait())
        orchestrator.event_bus.unregister_queue(project.id, queue)

    assert export_result.stage == StageStatus.EXPORTED

    # sec_01 undergoes up to max_revisions=2 (3 total iterations):
    # iter 1: deterministic fail (fake cite + banned phrase + list spacing + short) + score 62 -> revision #1
    # iter 2: deterministic pass + score 84 (< 85 threshold) -> revision #2
    # iter 3: deterministic pass + score 95 (>= 85 threshold) -> approved cleanly!
    assert mock_llm.writer_attempts["sec_01"] == 3
    assert mock_llm.critic_attempts["sec_01"] == 3
    assert mock_llm.writer_attempts["sec_02"] == 1

    persisted_reports = load_critic_logs(workspace)
    sec1_reports = [r for r in persisted_reports if r.section_id == "sec_01"]
    assert len(sec1_reports) == 3

    # Iteration 1 report caught deterministic errors authoritatively
    assert sec1_reports[0].iteration == 1
    assert sec1_reports[0].deterministic_passed is False
    assert sec1_reports[0].style_passed is False
    assert sec1_reports[0].rubric_score == 62
    assert any("FakeGhost2099" in err for err in sec1_reports[0].deterministic_errors)
    assert any(
        "không thể phủ nhận rằng" in err.lower()
        for err in sec1_reports[0].deterministic_errors
    )

    # Iteration 2 passed deterministic validator but scored 84 (< 85) -> triggers 2nd revision
    assert sec1_reports[1].iteration == 2
    assert sec1_reports[1].deterministic_passed is True
    assert sec1_reports[1].rubric_score == 84

    # Iteration 3 passed deterministic validator and met >= 85 rubric threshold -> approved
    assert sec1_reports[2].iteration == 3
    assert sec1_reports[2].deterministic_passed is True
    assert sec1_reports[2].rubric_score == 95

    # Verify Writer received exact deterministic errors & Critic fix instructions on revision prompts
    sec1_writer_prompts = [
        c.prompt
        for c in mock_llm.calls
        if c.schema_name == "WriterDraftPayload" and "Section ID: sec_01" in c.prompt
    ]
    assert len(sec1_writer_prompts) == 3
    assert "REVISION REQUIRED (Iteration 2)" in sec1_writer_prompts[1]
    assert "FakeGhost2099" in sec1_writer_prompts[1]
    assert "REVISION REQUIRED (Iteration 3)" in sec1_writer_prompts[2]

    # Verify SSE section_updated transitions for sec_01 reflect 2 revision cycles
    sec1_statuses = [
        ev.payload["status"]
        for ev in events
        if ev.event_type == "section_updated"
        and ev.payload.get("section_id") == "sec_01"
    ]
    assert sec1_statuses == ["drafting", "revising", "revising", "approved"]

    # Verify final saved sec_01.md on disk is the clean revised version
    saved_sec1 = (workspace.drafts / "sec_01.md").read_text(encoding="utf-8")
    assert "FakeGhost2099" not in saved_sec1
    assert "Vaswani2017Attention" in saved_sec1


# ---------------------------------------------------------------------------
# 4. Mid-Stage-5 Crash/Resume & Invalid Outline Rejection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mid_stage5_resume_skips_completed_sections_and_rejects_bad_outline(
    isolated_env: tuple[Settings, Database],
) -> None:
    """Verify resuming mid-DRAFTING skips already-approved sections and invalid edited outlines are blocked."""
    settings, db = isolated_env
    project = db.create_project(
        ProjectCreate(
            title="Resume Mid Drafting Test",
            topic="Self-Attention and FlashAttention",
            target_word_count=750,
            language="vi",
        )
    )
    workspace = init_project_workspace(
        project.slug, workspaces_dir=settings.resolved_workspaces_dir
    )
    _create_sample_pptx(workspace.inputs / "lecture_slides.pptx")

    # Run Stages 1-4 to populate valid workspace artifacts
    mock_llm_setup = MockPipelineLLM(settings, flawed_sec01_iterations=False)
    async with httpx.AsyncClient(
        transport=_make_mock_research_transport()
    ) as http_client:
        setup_orch = PipelineOrchestrator(
            db=db,
            settings=settings,
            llm=mock_llm_setup,
            workspaces_dir=settings.resolved_workspaces_dir,
            http_client=http_client,
            use_vision_captioning=False,
        )
        outline = await setup_orch.run_until_outline_gate(project.id)

    # 1) Edited outline with hallucinated cite key MUST raise OutlineValidationError
    bad_outline = outline.model_copy(
        update={
            "sections": [
                outline.sections[0].model_copy(
                    update={"assigned_cite_keys": ["NonExistentCite2099"]}
                )
            ]
        }
    )
    with pytest.raises(OutlineValidationError) as exc_info:
        await setup_orch.approve_outline_and_resume(
            project.id, updated_outline=bad_outline
        )
    assert any("NonExistentCite2099" in err for err in exc_info.value.errors)

    # 2) Simulate server crash mid-Stage-5: sec_01 already approved on disk, stage=DRAFTING
    (workspace.drafts / "sec_01.md").write_text(
        "## Cơ sở lý thuyết của cơ chế tự chú ý\n\n"
        "Định nghĩa chuẩn từ [Slide 1] và [@Vaswani2017Attention].\n",
        encoding="utf-8",
    )
    from app.agents.critic import save_critic_logs

    save_critic_logs(
        workspace,
        [
            CriticReport(
                section_id="sec_01",
                iteration=1,
                deterministic_passed=True,
                deterministic_errors=[],
                rubric_score=96,
                style_passed=True,
                issues=[],
            )
        ],
    )
    db.update_project_stage(project.id, StageStatus.DRAFTING)

    # Instantiate fresh orchestrator and resume: only sec_02 should be drafted!
    mock_llm_resume = MockPipelineLLM(settings, flawed_sec01_iterations=False)
    resume_orch = PipelineOrchestrator(
        db=db,
        settings=settings,
        llm=mock_llm_resume,
        workspaces_dir=settings.resolved_workspaces_dir,
        use_vision_captioning=False,
    )
    result = await resume_orch.approve_outline_and_resume(project.id)

    assert result.stage == StageStatus.EXPORTED
    assert "sec_01" not in mock_llm_resume.writer_attempts
    assert mock_llm_resume.writer_attempts.get("sec_02") == 1
    assert len(result.drafts) == len(outline.sections)
    assert workspace.final_essay_md.is_file()
