"""Phase 4 Verification Tests: Typst Template, Markdown Assembly, Self-Healing stderr Repair Loop, and Missing-Typst Fallback."""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import fitz
import pytest
from PIL import Image, ImageDraw
from pydantic import BaseModel

from app.config import ModelTier, Settings, WorkspacePaths, init_project_workspace
from app.schemas.pipeline import DraftSection, Outline, OutlineSection, ResearchNote
from app.schemas.profile import ProfessorProfile
from app.schemas.project import Project
from app.services.compiler import (
    MAX_COMPILE_RETRIES,
    STDERR_TAIL_CHARS,
    EssayCompiler,
    TypstFixPayload,
    assemble_markdown_essay,
    compile_typst_with_self_healing,
    ensure_markdown_list_spacing,
    find_typst_binary,
    markdown_to_typst,
    render_typst_document,
)
from app.services.validators import (
    check_markdown_list_spacing,
    validate_markdown_draft,
)

T = TypeVar("T", bound=BaseModel)


# ---------------------------------------------------------------------------
# Helpers & Mock Fixer LLM
# ---------------------------------------------------------------------------


def _make_sample_png(path: Path, width: int = 320, height: int = 200) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, width - 10, height - 10], outline=(20, 184, 166), width=4)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    path.write_bytes(buf.getvalue())
    return path


def _setup_sample_workspace(
    tmp_path: Path,
    *,
    language: str = "vi",
) -> tuple[
    Settings,
    Project,
    Outline,
    ProfessorProfile,
    WorkspacePaths,
    list[DraftSection],
    list[ResearchNote],
]:
    workspaces_dir = tmp_path / "workspaces"
    settings = Settings(
        GEMINI_API_KEY="test-key",
        MODEL_FAST="gemini-2.5-flash",
        MODEL_SMART="gemini-2.5-pro",
        WORKSPACES_DIR=workspaces_dir,
        DATABASE_PATH=tmp_path / "phase4_test.db",
    )
    project = Project(
        id="proj-phase4-001",
        slug="phan-tich-flashattention",
        title="Phân tích cơ chế Tự chú ý và FlashAttention",
        topic="Đánh giá kiến trúc Transformer và tối ưu hóa bộ nhớ GPU",
        target_word_count=1200,
        language="vi" if language == "vi" else "en",
    )
    workspace = init_project_workspace(project.slug, workspaces_dir=workspaces_dir)

    # Create a real PNG chart in assets/generated/
    _make_sample_png(workspace.assets_generated / "latency_chart.png")

    # Populate valid references.bib
    workspace.references_bib.write_text(
        "@inproceedings{Vaswani2017Attention,\n"
        "  title = {Attention Is All You Need},\n"
        "  author = {Vaswani, Ashish and Shazeer, Noam},\n"
        "  year = {2017},\n"
        "  booktitle = {NeurIPS}\n"
        "}\n\n"
        "@inproceedings{Dao2022Flashattention,\n"
        "  title = {FlashAttention: Fast and Memory-Efficient Exact Attention},\n"
        "  author = {Dao, Tri and Fu, Daniel Y.},\n"
        "  year = {2022},\n"
        "  booktitle = {NeurIPS}\n"
        "}\n",
        encoding="utf-8",
    )

    research_notes = [
        ResearchNote(
            cite_key="Vaswani2017Attention",
            title="Attention Is All You Need",
            authors=["Ashish Vaswani", "Noam Shazeer"],
            year=2017,
            doi="10.48550/arxiv.1706.03762",
            source_api="crossref",
        ),
        ResearchNote(
            cite_key="Dao2022Flashattention",
            title="FlashAttention: Fast and Memory-Efficient Exact Attention",
            authors=["Tri Dao", "Daniel Y. Fu"],
            year=2022,
            doi="10.48550/arxiv.2205.14135",
            source_api="semantic_scholar",
        ),
    ]

    outline = Outline(
        title="Phân tích cơ chế Tự chú ý và FlashAttention",
        sections=[
            OutlineSection(
                id="sec_01",
                title="Cơ sở lý thuyết tiếng Việt về Tự chú ý",
                target_words=600,
                assigned_cite_keys=["Vaswani2017Attention"],
                assigned_figures=["assets/generated/latency_chart.png"],
            ),
            OutlineSection(
                id="sec_02",
                title="Đánh giá hiệu năng bộ nhớ với FlashAttention",
                target_words=600,
                assigned_cite_keys=["Dao2022Flashattention"],
            ),
        ],
    )

    # Deliberately omit a blank line before a list in sec_01 to verify compiler auto-normalizes it
    drafts = [
        DraftSection(
            section_id="sec_01",
            title="Cơ sở lý thuyết tiếng Việt về Tự chú ý",
            content_md=(
                "## Cơ sở lý thuyết tiếng Việt về Tự chú ý\n\n"
                "Kiến trúc **Transformer** sử dụng cơ chế _scaled dot-product attention_ "
                "với khả năng xử lý song song toàn bộ chuỗi [@Vaswani2017Attention]. "
                "Các ký tự tiếng Việt đặc trưng: ă, â, đ, ê, ô, ơ, ư, ệ, ộ, ự và ký hiệu C# / $100.\n"
                "- Điểm mạnh thứ nhất: giảm độ dài đường truyền phụ thuộc xa.\n"
                "- Điểm mạnh thứ hai: khai thác tốt song song hóa phần cứng GPU.\n\n"
                "![Biểu đồ độ trễ suy luận trên GPU](assets/generated/latency_chart.png)\n"
            ),
            word_count=65,
            status="approved",
        ),
        DraftSection(
            section_id="sec_02",
            title="Đánh giá hiệu năng bộ nhớ với FlashAttention",
            content_md=(
                "## Đánh giá hiệu năng bộ nhớ với FlashAttention\n\n"
                "Thuật toán `FlashAttention` tối ưu phân khối SRAM để giảm đọc ghi HBM "
                "[@Dao2022Flashattention; @Vaswani2017Attention].\n\n"
                "| Phương pháp | Độ phức tạp bộ nhớ | Tốc độ |\n"
                "| --- | :---: | ---: |\n"
                "| Standard Attention | O(N^2) | 1.0x |\n"
                "| FlashAttention | O(N) | 3.2x |\n\n"
                "> Phân khối nhận thức vào/ra giúp tránh lưu ma trận chú ý trung gian trên HBM.\n"
            ),
            word_count=55,
            status="approved",
        ),
    ]

    profile = ProfessorProfile(
        profile_name="GS. Nguyễn Minh Tuấn",
        citation_style="APA 7th",
    )
    return settings, project, outline, profile, workspace, drafts, research_notes


@dataclass
class RecordedFixCall:
    tier: ModelTier
    temperature: float | None
    prompt: str
    system_instruction: str | None


class MockTypstFixerLLM:
    """Mock `LLMClientProtocol` simulating `MODEL_FAST` fixing broken Typst across retries."""

    def __init__(self, settings: Settings, *, mode: str = "fix_in_two_steps") -> None:
        self.settings = settings
        self.mode = mode
        self.calls: list[RecordedFixCall] = []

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
        assert response_schema is TypstFixPayload
        prompt_text = contents if isinstance(contents, str) else str(contents)
        self.calls.append(
            RecordedFixCall(
                tier=tier,
                temperature=temperature,
                prompt=prompt_text,
                system_instruction=system_instruction,
            )
        )
        attempt_num = len(self.calls)

        # Extract the current `.typ` source from the prompt block
        marker = "```typst\n"
        start = prompt_text.index(marker) + len(marker)
        end = prompt_text.rindex("\n```")
        current_src = prompt_text[start:end]

        if self.mode == "always_broken":
            return TypstFixPayload(
                fixed_typst_source=current_src,
                fix_summary=f"Attempt {attempt_num} failed to fix broken syntax.",
            )  # type: ignore[return-value]

        if self.mode == "fix_in_two_steps":
            if attempt_num == 1:
                # Fix first deliberate syntax error, intentionally leaving the second error for retry #2
                patched = current_src.replace(
                    "#unknown_broken_macro(123",
                    "Nội dung đã sửa lỗi thứ nhất.",
                )
                return TypstFixPayload(
                    fixed_typst_source=patched,
                    fix_summary="Removed invalid `#unknown_broken_macro(` call.",
                )  # type: ignore[return-value]

            # Retry #2: fix the second deliberate syntax error (`#strong[Unclosed bracket...`)
            patched = current_src.replace(
                "#strong[Lỗi cú pháp Typst không đóng ngoặc",
                "*Lỗi cú pháp Typst đã được vá hoàn chỉnh*",
            )
            return TypstFixPayload(
                fixed_typst_source=patched,
                fix_summary="Closed unclosed `#strong[` bracket cleanly.",
            )  # type: ignore[return-value]

        raise ValueError(f"Unsupported mock mode: {self.mode}")

    async def generate_text(
        self,
        contents: str | Sequence[Any],
        *,
        tier: ModelTier = "fast",
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        raise AssertionError(
            "Typst Fixer should use structured output `TypstFixPayload`."
        )


# ---------------------------------------------------------------------------
# 1. Template & Markdown Formatting Compliance Tests
# ---------------------------------------------------------------------------


def test_essay_template_configures_vietnamese_fonts_and_bibliography() -> None:
    """Verify `templates/essay_template.typ` exists, configures UTF-8/Vietnamese fonts, and loads `../references.bib`."""
    settings = Settings()
    template_path = settings.templates_dir / "essay_template.typ"
    assert template_path.is_file(), "templates/essay_template.typ must exist"

    content = template_path.read_text(encoding="utf-8")
    assert "DejaVu Serif" in content
    assert "Fira Sans" in content
    assert "../references.bib" in content
    assert "#bibliography(" in content
    assert "{{BODY}}" in content


def test_markdown_assembly_enforces_list_spacing_and_omits_inline_mermaid(
    tmp_path: Path,
) -> None:
    """Verify Markdown assembler inserts blank lines before lists, normalizes image paths, and strips inline Mermaid in Typst."""
    settings, project, outline, profile, workspace, drafts, notes = (
        _setup_sample_workspace(tmp_path)
    )

    # Verify standalone list spacing normalizer preserves fenced code blocks
    messy_md = (
        "Đoạn văn mở đầu:\n"
        "- Mục một\n"
        "- Mục hai\n\n"
        "```python\n"
        "items = [\n"
        "- 1\n"
        "]\n"
        "```\n"
        "1. Bước một\n"
        "2. Bước hai\n"
    )
    fixed_md = ensure_markdown_list_spacing(messy_md)
    assert check_markdown_list_spacing(fixed_md) == []
    assert "items = [\n- 1\n]" in fixed_md

    # Assemble essay from drafts (sec_01 had missing blank line before list & `assets/...` path)
    md_path = assemble_markdown_essay(
        project=project,
        outline=outline,
        drafts=drafts,
        research_notes=notes,
        workspace=workspace,
    )
    assert md_path == workspace.final_essay_md
    assembled = md_path.read_text(encoding="utf-8")
    assert check_markdown_list_spacing(assembled) == []
    assert "assets/generated/latency_chart.png" in assembled
    assert "../assets/" not in assembled
    assert (workspace.output / "assets/generated/latency_chart.png").is_file()
    assert "## Tài liệu tham khảo" in assembled

    validation = validate_markdown_draft(
        assembled,
        workspace=workspace,
        profile=profile,
        base_dir=workspace.output,
    )
    assert validation.passed is True, (
        f"Assembled Markdown failed validation: {validation.errors}"
    )

    # Verify Mermaid code blocks are never emitted into Typst output
    typst_body = markdown_to_typst(
        "## Biểu đồ\n\n```mermaid\ngraph TD;\n  A-->B;\n```\n\nVăn bản bình thường.\n"
    )
    assert "```mermaid" not in typst_body
    assert "graph TD" not in typst_body
    assert "Văn bản bình thường." in typst_body


# ---------------------------------------------------------------------------
# 2. Clean Vietnamese Typst Rendering & Real PDF Compilation (All 4 Styles)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_essay_compiler_builds_clean_vietnamese_pdf_and_supports_citation_styles(
    tmp_path: Path,
) -> None:
    """Verify full EssayCompiler renders UTF-8 Vietnamese Typst and compiles PDF (or falls back if typst missing)."""
    settings, project, outline, profile, workspace, drafts, notes = (
        _setup_sample_workspace(tmp_path)
    )

    compiler = EssayCompiler(settings=settings)
    result = await compiler.compile_essay(
        project=project,
        outline=outline,
        profile=profile,
        workspace=workspace,
        drafts=drafts,
        research_notes=notes,
    )

    assert workspace.final_essay_md.is_file()
    assert workspace.final_essay_typ.is_file()
    typ_source = workspace.final_essay_typ.read_text(encoding="utf-8")
    assert "#cite(<Vaswani2017Attention>)" in typ_source
    assert "#cite(<Dao2022Flashattention>)" in typ_source
    assert 'image("../assets/generated/latency_chart.png"' in typ_source
    assert "#bibliography(" in typ_source
    assert '"../references.bib"' in typ_source

    if find_typst_binary() is None:
        assert result.typst_available is False
        assert result.pdf_compiled is False
        assert result.warnings
        return

    assert result.typst_available is True
    assert result.pdf_compiled is True, (
        f"Expected clean PDF build, got: {result.error_message}"
    )
    assert result.retries_used == 0
    assert result.attempts == 1
    assert workspace.final_essay_pdf.is_file()
    assert workspace.final_essay_pdf.read_bytes().startswith(b"%PDF-")

    # Verify Vietnamese UTF-8 glyphs and bibliography entries rendered into PDF text
    with fitz.open(workspace.final_essay_pdf) as pdf_doc:
        extracted_text = "\n".join(page.get_text("text") for page in pdf_doc)
    assert "FlashAttention" in extracted_text
    assert "Tài liệu tham khảo" in extracted_text
    assert "Vaswani" in extracted_text

    # Also verify IEEE citation style renders & compiles cleanly
    ieee_profile = profile.model_copy(update={"citation_style": "IEEE"})
    ieee_res = await compiler.compile_essay(
        project=project,
        outline=outline,
        profile=ieee_profile,
        workspace=workspace,
        drafts=drafts,
        research_notes=notes,
    )
    assert ieee_res.pdf_compiled is True
    assert 'style: "ieee"' in workspace.final_essay_typ.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 3. Deliberate Syntax Error -> stderr Capture -> MODEL_FAST Fixer -> Clean PDF
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_self_healing_loop_captures_stderr_invokes_fast_fixer_and_recovers(
    tmp_path: Path,
) -> None:
    """Inject deliberate Typst syntax errors and prove compiler.py captures stderr, calls MODEL_FAST Fixer, and compiles cleanly."""
    if find_typst_binary() is None:
        pytest.skip(
            "Typst binary is not installed; fallback path is verified separately."
        )

    settings, project, outline, profile, workspace, drafts, notes = (
        _setup_sample_workspace(tmp_path)
    )
    md_path = assemble_markdown_essay(
        project=project,
        outline=outline,
        drafts=drafts,
        research_notes=notes,
        workspace=workspace,
    )
    typ_path = render_typst_document(
        project=project,
        outline=outline,
        profile=profile,
        workspace=workspace,
        settings=settings,
    )

    # Inject TWO deliberate Typst syntax errors right before `#bibliography(...)`
    original_typ = typ_path.read_text(encoding="utf-8")
    broken_typ = original_typ.replace(
        "#bibliography(",
        "#unknown_broken_macro(123\n\n#strong[Lỗi cú pháp Typst không đóng ngoặc\n\n#bibliography(",
    )
    typ_path.write_text(broken_typ, encoding="utf-8")

    mock_llm = MockTypstFixerLLM(settings, mode="fix_in_two_steps")
    result = await compile_typst_with_self_healing(
        typst_path=typ_path,
        pdf_path=workspace.final_essay_pdf,
        root_dir=workspace.root,
        llm=mock_llm,
        max_retries=MAX_COMPILE_RETRIES,
        language=project.language,
        final_essay_md_path=md_path,
    )

    # Must succeed after exactly 2 Fixer repairs (3 total compile runs: fail -> fail -> pass)
    assert result.typst_available is True
    assert result.pdf_compiled is True, f"Self-healing failed: {result.error_message}"
    assert result.retries_used == 2
    assert result.attempts == 3
    assert len(result.attempt_logs) == 3
    assert result.attempt_logs[0].returncode != 0
    assert result.attempt_logs[1].returncode != 0
    assert result.attempt_logs[2].returncode == 0
    assert workspace.final_essay_pdf.is_file()
    assert workspace.final_essay_pdf.read_bytes().startswith(b"%PDF-")

    # Verify Fixer routed strictly to MODEL_FAST (tier="fast", temp=0.0) and received real stderr
    assert len(mock_llm.calls) == 2
    for call in mock_llm.calls:
        assert call.tier == "fast"
        assert call.temperature == 0.0
        assert "error:" in call.prompt.lower()
        assert len(result.attempt_logs[0].stderr_tail) <= STDERR_TAIL_CHARS

    # Verify patched `.typ` on disk contains repaired Vietnamese text
    final_typ_text = typ_path.read_text(encoding="utf-8")
    assert "Lỗi cú pháp Typst đã được vá hoàn chỉnh" in final_typ_text
    assert "#unknown_broken_macro" not in final_typ_text


@pytest.mark.asyncio
async def test_self_healing_loop_enforces_max_4_retries_limit(
    tmp_path: Path,
) -> None:
    """Verify the self-healing loop stops gracefully after MAX_COMPILE_RETRIES (4) when errors persist."""
    if find_typst_binary() is None:
        pytest.skip(
            "Typst binary is not installed; fallback path is verified separately."
        )

    settings, project, outline, profile, workspace, drafts, notes = (
        _setup_sample_workspace(tmp_path)
    )
    md_path = assemble_markdown_essay(
        project=project,
        outline=outline,
        drafts=drafts,
        research_notes=notes,
        workspace=workspace,
    )
    typ_path = render_typst_document(
        project=project,
        outline=outline,
        profile=profile,
        workspace=workspace,
        settings=settings,
    )

    # Inject persistent unclosed bracket error
    typ_path.write_text(
        typ_path.read_text(encoding="utf-8") + "\n#broken_syntax_error(\n",
        encoding="utf-8",
    )

    mock_llm = MockTypstFixerLLM(settings, mode="always_broken")
    result = await compile_typst_with_self_healing(
        typst_path=typ_path,
        pdf_path=workspace.final_essay_pdf,
        root_dir=workspace.root,
        llm=mock_llm,
        max_retries=MAX_COMPILE_RETRIES,
        language=project.language,
        final_essay_md_path=md_path,
    )

    assert MAX_COMPILE_RETRIES == 4
    assert result.typst_available is True
    assert result.pdf_compiled is False
    assert result.retries_used == 4
    assert result.attempts == 5  # 1 initial compile + 4 self-healing retries
    assert len(mock_llm.calls) == 4
    assert len(result.attempt_logs) == 5
    assert result.error_message
    assert any("4 self-healing" in w for w in result.warnings)
    # Markdown and Typst artifacts remain safely preserved
    assert workspace.final_essay_md.is_file()
    assert workspace.final_essay_typ.is_file()


# ---------------------------------------------------------------------------
# 4. Graceful Fallback When `typst` Binary Is Missing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_missing_typst_binary_triggers_graceful_fallback_and_preserves_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify missing `typst` CLI returns a clean warning with install instructions and preserves `.md` + `.typ`."""
    settings, project, outline, profile, workspace, drafts, notes = (
        _setup_sample_workspace(tmp_path)
    )

    # Simulate host machine without `typst` installed on PATH
    monkeypatch.setattr("app.services.compiler.shutil.which", lambda _cmd: None)

    compiler = EssayCompiler(settings=settings, typst_bin="typst")
    result = await compiler.compile_essay(
        project=project,
        outline=outline,
        profile=profile,
        workspace=workspace,
        drafts=drafts,
        research_notes=notes,
    )

    assert result.typst_available is False
    assert result.pdf_compiled is False
    assert result.attempts == 0
    assert result.retries_used == 0
    assert result.final_essay_pdf_path == ""
    assert Path(result.final_essay_md_path).is_file()
    assert Path(result.final_essay_typ_path).is_file()
    assert workspace.final_essay_md.is_file()
    assert workspace.final_essay_typ.is_file()
    assert not workspace.final_essay_pdf.exists()
    assert any("typst" in w.lower() and "install" in w.lower() for w in result.warnings)
