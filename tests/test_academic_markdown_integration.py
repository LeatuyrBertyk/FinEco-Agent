"""Comprehensive verification tests for Academic Markdown authoring skill integration.

Covers:
1. Loading `templates/authoring_skill.md` into Writer & Critic system prompts, Professor Profile toggle, and API.
2. Deterministic validators: cross-references vs BibTeX citations, slug/HTML anchor bans, Unicode math,
   inline math spacing, block spacing around lists/tables/`$$`, Mermaid ban, emojis, horizontal rules, and style warnings.
3. Externalized assets: Graphviz (`dot`) & Mermaid CLI (`mmdc`) renderers with temp source cleanup, and `output/assets/` sync.
4. Pandoc/XeLaTeX, Pandoc/Typst (+ fallback), and DOCX conversions of `{#sec-...}`, `\\begin{aligned}`, and `::: {.theorem}`.
"""

from __future__ import annotations

import io
import os
import shutil
import stat
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.agents.critic import CriticAgent, build_critic_system_instruction
from app.agents.writer import WriterAgent, build_writer_system_instruction
from app.config import (
    Settings,
    WorkspacePaths,
    init_project_workspace,
    load_authoring_skill,
)
from app.database import Database
from app.main import create_app
from app.schemas.pipeline import (
    DraftSection,
    Outline,
    OutlineSection,
    ResearchNote,
    VisualPlanItem,
)
from app.schemas.profile import ProfessorProfile
from app.schemas.project import AssetCatalog, Project, ProjectCreate, StageStatus
from app.services.compiler import (
    assemble_markdown_essay,
    compile_typst_with_self_healing,
    markdown_to_typst,
    render_typst_document,
)
from app.services.exporters import export_docx, export_latex
from app.services.research import ReferenceRecord, append_records_to_bibtex
from app.services.validators import (
    check_academic_style_warnings,
    check_cross_references,
    check_decorative_emojis,
    check_filler_horizontal_rules,
    check_inline_math_spacing,
    check_markdown_block_spacing,
    check_no_inline_mermaid,
    check_unicode_math_symbols,
    sanitize_academic_markdown,
    validate_markdown_draft,
)
from app.services.visual_agent import (
    execute_visual_plan,
    load_asset_catalog,
    render_graphviz_diagram,
    render_mermaid_diagram,
)


def _make_sample_png(width: int = 320, height: int = 200) -> bytes:
    img = Image.new("RGB", (width, height), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, width - 10, height - 10], outline=(20, 184, 166), width=4)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


SAMPLE_BIBTEX = """@inproceedings{Vaswani2017Attention,
  author = {Ashish Vaswani and Noam Shazeer},
  title = {{Attention Is All You Need}},
  year = {2017},
  booktitle = {NeurIPS},
  doi = {10.48550/arxiv.1706.03762}
}
"""


def _setup_workspace(
    tmp_path: Path,
) -> tuple[Settings, Database, Project, WorkspacePaths]:
    settings = Settings(
        GEMINI_API_KEY="test-key",
        WORKSPACES_DIR=tmp_path / "workspaces",
        DATABASE_PATH=tmp_path / "academic_skill_test.db",
        SECRETS_DIR=tmp_path / ".secrets",
    )
    db = Database(settings.resolved_database_path)
    db.init_db()
    project = db.create_project(
        ProjectCreate(
            title="Phân tích Hội tụ Mô hình Chú ý",
            topic="Đánh giá lý thuyết hội tụ và hiệu năng Self-Attention",
            target_word_count=1200,
            language="vi",
        )
    )
    workspace = init_project_workspace(
        project.slug,
        workspaces_dir=settings.resolved_workspaces_dir,
    )
    workspace.references_bib.write_text(SAMPLE_BIBTEX, encoding="utf-8")
    return settings, db, project, workspace


# ---------------------------------------------------------------------------
# 1. Authoring Skill Prompt Injection, Profile Toggle & API Endpoint
# ---------------------------------------------------------------------------


def test_authoring_skill_prompt_injection_and_api(tmp_path: Path) -> None:
    settings, db, project, workspace = _setup_workspace(tmp_path)

    skill_text = load_authoring_skill(settings=settings)
    assert skill_text
    assert "Pandoc" in skill_text
    assert "kebab-case" in skill_text

    default_profile = ProfessorProfile(domain_mode="stem_math")
    assert default_profile.enforce_academic_markdown_skill is True

    writer_sys_on = build_writer_system_instruction(default_profile, settings=settings)
    critic_sys_on = build_critic_system_instruction(default_profile, settings=settings)
    assert "Mandatory Academic Markdown & Rigor Standard" in writer_sys_on
    assert "Pandoc" in writer_sys_on
    assert "::: {.theorem #thm-name}" in writer_sys_on
    assert "Mandatory Proof-Rigor & Academic Prose Audit Criteria" in critic_sys_on
    assert "missing hypotheses" in critic_sys_on.lower()

    disabled_profile = ProfessorProfile(domain_mode="stem_math", enforce_academic_markdown_skill=False)
    writer_sys_off = build_writer_system_instruction(
        disabled_profile, settings=settings
    )
    critic_sys_off = build_critic_system_instruction(
        disabled_profile, settings=settings
    )
    assert "Mandatory Academic Markdown & Rigor Standard" not in writer_sys_off
    assert "Mandatory Proof-Rigor & Academic Prose Audit Criteria" not in critic_sys_off

    # Verify Auto-Revise prompt receives deterministic style warnings
    section = OutlineSection(
        id="sec_01",
        title="Giới thiệu",
        target_words=300,
        key_arguments=["Động cơ nghiên cứu"],
        assigned_cite_keys=["Vaswani2017Attention"],
    )
    outline = Outline(title=project.title, sections=[section])
    writer = WriterAgent(llm=None, settings=settings)  # type: ignore[arg-type]
    revise_prompt = writer.build_prompt(
        project=project,
        profile=default_profile,
        outline=outline,
        section=section,
        local_chunks=[],
        research_notes=[],
        asset_catalog=AssetCatalog(project_id=project.id, assets=[]),
        iteration=2,
        previous_draft_md="## Giới thiệu {#sec-introduction}\n\nNội dung cũ.",
        deterministic_warnings=["Repeated bold lead-in list pattern detected."],
    )
    assert "Layer 1 Academic Style Warnings" in revise_prompt
    assert "Repeated bold lead-in list pattern detected." in revise_prompt

    critic = CriticAgent(llm=None, settings=settings)  # type: ignore[arg-type]
    validation = validate_markdown_draft(
        "## Giới thiệu {#sec-introduction}\n\nPhương pháp học sâu (Deep Learning) [@Vaswani2017Attention].\n",
        workspace=workspace,
        profile=default_profile,
    )
    assert validation.passed is True
    assert validation.warnings
    critic_prompt = critic.build_prompt(
        project=project,
        profile=default_profile,
        section=section,
        draft_md="## Giới thiệu {#sec-introduction}\n",
        iteration=1,
        validation=validation,
    )
    assert "Layer 1 Academic Style Warnings" in critic_prompt
    assert "Deep Learning" in critic_prompt

    # API endpoint exposes authoring_skill.md and persists enforce_academic_markdown_skill
    app = create_app(settings=settings, db=db)
    client = TestClient(app)
    resp = client.get("/api/templates/authoring-skill")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["exists"] is True
    assert "academic-markdown-authoring" in payload["content"]

    put_resp = client.put(
        f"/api/projects/{project.id}/profile",
        json=disabled_profile.model_dump(mode="json"),
    )
    assert put_resp.status_code == 200
    assert put_resp.json()["enforce_academic_markdown_skill"] is False


# ---------------------------------------------------------------------------
# 2. Deterministic Validators: Cross-Refs vs Citations, Math, Hygiene & Style
# ---------------------------------------------------------------------------


def test_cross_references_separated_from_citations(tmp_path: Path) -> None:
    _settings, _db, _project, workspace = _setup_workspace(tmp_path)
    profile = ProfessorProfile()

    # (a1) Matching @sec-introduction / @thm-bound passes and is NOT reported as a fake citation
    valid_md = """## Giới thiệu {#sec-introduction}

Xem trình bày chi tiết tại @sec-introduction và chứng minh trong [@thm-bound] dựa trên [@Vaswani2017Attention].

::: {.theorem #thm-bound title="Chặn trên sai số"}
Với mọi $x \\in \\mathbb{R}^d$, ta có $\\|x\\|_2 \\ge 0$.
:::
"""
    res_ok = validate_markdown_draft(valid_md, workspace=workspace, profile=profile)
    assert res_ok.passed is True, f"Expected pass, got: {res_ok.errors}"
    assert "sec-introduction" in res_ok.verified_cross_refs
    assert "thm-bound" in res_ok.verified_cross_refs
    assert "Vaswani2017Attention" in res_ok.verified_cite_keys
    assert res_ok.missing_cite_keys == []
    assert res_ok.missing_cross_refs == []

    # (a2) Unmatched @sec-missing fails as cross-reference error, NOT hallucinated citation
    broken_xref_md = """## Giới thiệu {#sec-introduction}

Như trình bày tại @sec-missing và [@thm-ghost], mô hình cải thiện hiệu năng [@Vaswani2017Attention].
"""
    res_bad = validate_markdown_draft(
        broken_xref_md, workspace=workspace, profile=profile
    )
    assert res_bad.passed is False
    assert "sec-missing" in res_bad.missing_cross_refs
    assert "thm-ghost" in res_bad.missing_cross_refs
    assert res_bad.missing_cite_keys == []
    assert all("references.bib" not in err for err in res_bad.errors)

    # (a3) Non-English / non-kebab-case heading slugs and raw HTML `<a id=...>` are forbidden
    bad_slug_md = """## Chương 1 {#chuong1-gioi-thieu}

## Phương pháp {#sec-Phương-Pháp}

<a id="sec-old"></a>
Nội dung kiểm thử.
"""
    _v, _m, slug_errs = check_cross_references(bad_slug_md)
    assert any("chuong1-gioi-thieu" in e for e in slug_errs)
    assert any("sec-Phương-Pháp" in e for e in slug_errs)
    assert any("<a id=" in e for e in slug_errs)


def test_math_markdown_hygiene_and_style_warnings(tmp_path: Path) -> None:
    _settings, _db, _project, workspace = _setup_workspace(tmp_path)
    profile = ProfessorProfile(domain_mode="stem_math")

    # Unicode math symbols
    unicode_errs = check_unicode_math_symbols("Ta có ∑ x_i → 0 và x ≤ y với ∀x ∈ S.\n")
    assert len(unicode_errs) == 1
    assert "∑" in unicode_errs[0]
    assert "→" in unicode_errs[0]

    # Inline math spacing: `$ x $` fails, `$x$` and currency `$100` / `$5 and $10` pass
    assert (
        check_inline_math_spacing(
            "Chi phí là $100 hoặc từ $5 and $10 cho $x + y = z$.\n"
        )
        == []
    )
    bad_math_errs = check_inline_math_spacing("Biểu thức sai là $ x + y $ và $ z$.\n")
    assert len(bad_math_errs) == 2

    # Block spacing around lists, tables, and `$$`
    bad_spacing_md = """Đoạn mở đầu thiếu dòng trống:
- Mục thứ nhất
- Mục thứ hai
Đoạn nối ngay sau list.

Đoạn trước bảng:
| A | B |
| --- | --- |
| 1 | 2 |
Đoạn sau bảng.

Đoạn trước công thức:
$$
E = mc^2
$$
Đoạn sau công thức.
"""
    spacing_errs = check_markdown_block_spacing(bad_spacing_md)
    assert len(spacing_errs) == 6

    # Mermaid, decorative emojis, filler horizontal rules (YAML frontmatter allowed)
    assert len(check_no_inline_mermaid("```mermaid\ngraph TD\nA-->B\n```\n")) == 1
    assert len(check_decorative_emojis("Kết quả rất tốt 🚀 và đã đạt ✅.\n")) == 1
    assert (
        check_filler_horizontal_rules(
            "---\ntitle: Valid YAML\n---\n\n## Intro {#sec-intro}\n"
        )
        == []
    )
    assert (
        len(
            check_filler_horizontal_rules("## Intro {#sec-intro}\n\n---\n\nNội dung.\n")
        )
        == 1
    )

    # Style warnings: repeated `- **...:**` bold lead-ins and Vietnamese (English gloss)
    style_md = """## Phân tích {#sec-analysis}

Phương pháp học sâu (Deep Learning) và cơ chế tự chú ý (Self-Attention) sử dụng GPU (GPU) mang lại lợi ích:

- **Tốc độ:** Xử lý song song tốt.
- **Độ chính xác:** Giảm sai số đáng kể.
"""
    warnings = check_academic_style_warnings(style_md)
    assert any("bold lead-in" in w.lower() for w in warnings)
    assert any("Deep Learning" in w for w in warnings)
    assert any("Self-Attention" in w for w in warnings)
    assert not any("(GPU)" in w for w in warnings)

    # Full unified draft validation aggregates all hard checks cleanly
    flawed_md = """## Giới thiệu {#sec-introduction}

Với ∑ x_i → 0 và $ x $, xem sơ đồ 🚀:
- Mục một

---

```mermaid
graph LR
  A --> B
```
"""
    full_res = validate_markdown_draft(flawed_md, workspace=workspace, profile=profile)
    assert full_res.passed is False
    assert len(full_res.math_errors) >= 2
    assert len(full_res.markdown_spacing_errors) >= 1
    assert len(full_res.mermaid_errors) == 1
    assert len(full_res.hygiene_errors) == 2


# ---------------------------------------------------------------------------
# 3. Externalized Assets: Graphviz (`dot`), Mermaid CLI (`mmdc`) & output/assets Sync
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_graphviz_and_mermaid_diagram_renderers_and_asset_sync(
    tmp_path: Path,
) -> None:
    _settings, _db, project, workspace = _setup_workspace(tmp_path)

    dot_source = """
    digraph G {
        rankdir=LR;
        Input -> Attention -> Output;
    }
    """

    # Graphviz (`dot`): test real render when installed on host
    if shutil.which("dot"):
        res_png = render_graphviz_diagram(
            dot_source=dot_source,
            workspace=workspace,
            output_filename="pipeline_flow.png",
            output_format="png",
            description="Sơ đồ luồng xử lý Attention",
            project_id=project.id,
        )
        assert res_png.success is True, res_png.error
        assert res_png.asset is not None
        assert res_png.asset.relative_path == "assets/generated/pipeline-flow.png"
        assert Path(res_png.output_path).is_file()
        assert not list(workspace.assets_generated.glob("*.dot"))

        res_svg = render_graphviz_diagram(
            dot_source=dot_source,
            workspace=workspace,
            output_filename="pipeline_flow.svg",
            output_format="svg",
            description="Sơ đồ SVG",
            project_id=project.id,
        )
        assert res_svg.success is True, res_svg.error
        assert (
            Path(res_svg.output_path).read_text(encoding="utf-8").lower().find("<svg")
            != -1
        )

    # Mermaid CLI (`mmdc`): test with executable mock binary verifying temp .mmd cleanup + graceful missing binary
    fake_mmdc = tmp_path / "fake_mmdc.py"
    png_bytes = _make_sample_png(280, 160)
    fake_mmdc.write_text(
        f"""#!/usr/bin/env python3
import sys
from pathlib import Path
args = sys.argv[1:]
in_path = Path(args[args.index("-i") + 1])
out_path = Path(args[args.index("-o") + 1])
assert in_path.is_file() and "graph TD" in in_path.read_text(encoding="utf-8")
out_path.write_bytes({png_bytes!r})
""",
        encoding="utf-8",
    )
    fake_mmdc.chmod(fake_mmdc.stat().st_mode | stat.S_IEXEC)

    res_mmd = render_mermaid_diagram(
        mermaid_source="graph TD\n  A[Query] --> B[Attention]\n",
        workspace=workspace,
        output_filename="arch_diagram.png",
        description="Sơ đồ Mermaid đã render tĩnh",
        project_id=project.id,
        mmdc_bin=str(fake_mmdc),
    )
    assert res_mmd.success is True, res_mmd.error
    assert res_mmd.asset is not None
    assert res_mmd.asset.relative_path == "assets/generated/arch-diagram.png"
    assert Path(res_mmd.output_path).is_file()
    assert not list(workspace.assets_generated.glob("*.mmd"))

    # Missing binary fails gracefully without raising
    res_missing = render_mermaid_diagram(
        mermaid_source="graph TD\n  A --> B\n",
        workspace=workspace,
        output_filename="missing_bin.png",
        mmdc_bin=None,
    )
    if not shutil.which("mmdc"):
        assert res_missing.success is False
        assert res_missing.binary_available is False

    # execute_visual_plan handles Graphviz strategy cleanly
    if shutil.which("dot"):
        plan_res = await execute_visual_plan(
            visual_plan=[
                VisualPlanItem(
                    purpose="Pipeline Overview",
                    strategy="generate_diagram_graphviz",
                    details=dot_source,
                )
            ],
            workspace=workspace,
            project_id=project.id,
        )
        assert len(plan_res.generated) == 1
        catalog = load_asset_catalog(workspace, project_id=project.id)
        assert any(a.source_file == "graphviz_dot" for a in catalog.assets)

    # Assemble final_essay.md -> normalizes `../assets/...` to `assets/...` and syncs `output/assets/`
    outline = Outline(
        title="Bài tiểu luận kiểm thử Asset",
        sections=[OutlineSection(id="sec_01", title="Giới thiệu", target_words=200)],
    )
    draft = DraftSection(
        section_id="sec_01",
        title="Giới thiệu",
        content_md=(
            "## Giới thiệu {#sec-introduction}\n\n"
            "![Sơ đồ kiến trúc](../assets/generated/arch-diagram.png)\n"
        ),
        word_count=10,
        status="approved",
    )
    md_path = assemble_markdown_essay(
        project=project,
        outline=outline,
        drafts=[draft],
        research_notes=[],
        workspace=workspace,
    )
    assembled = md_path.read_text(encoding="utf-8")
    assert "![Sơ đồ kiến trúc](assets/generated/arch-diagram.png)" in assembled
    assert "../assets/" not in assembled
    assert (workspace.output / "assets/generated/arch-diagram.png").is_file()

    val = validate_markdown_draft(
        assembled,
        workspace=workspace,
        profile=ProfessorProfile(),
        base_dir=workspace.output,
    )
    assert val.passed is True, val.errors


# ---------------------------------------------------------------------------
# 4. Pandoc/XeLaTeX + Pandoc/Typst + DOCX Conversion of Theorems & Aligned Math
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_theorems_aligned_math_and_crossrefs_export_to_tex_typ_and_docx(
    tmp_path: Path,
) -> None:
    settings, _db, project, workspace = _setup_workspace(tmp_path)
    profile = ProfessorProfile(citation_style="APA 7th")
    (workspace.assets_generated / "chart.png").write_bytes(_make_sample_png(300, 180))

    academic_md = """# Phân tích Hội tụ Mô hình Chú ý

## Giới thiệu {#sec-introduction}

Nghiên cứu này trình bày phân tích định lượng dựa trên [@Vaswani2017Attention] và chứng minh chặn sai số trong @thm-convergence tại @sec-theory.

## Cơ sở lý thuyết {#sec-theory}

::: {.definition #thm-loss title="Hàm mất mát bậc hai"}
Với $x \\in \\mathbb{R}^d$, hàm mất mát được xác định bởi $L(x) = \\frac{1}{2}\\|Ax - b\\|_2^2$.
:::

::: {.theorem #thm-convergence title="Chặn sai số hội tụ"}
Với mọi $x \\in \\mathbb{R}^d$ và hằng số $C > 0$, bất đẳng thức sau luôn đúng:

$$
\\begin{aligned}
L(x) &= \\sum_{i=1}^{n} (y_i - f(x_i))^2 \\\\
     &\\le C \\|x\\|_2^2
\\end{aligned}
$$
:::

::: {.proof}
Áp dụng bất đẳng thức Cauchy-Schwarz cho tổng hữu hạn ta thu được điều phải chứng minh.
:::

![Biểu đồ hội tụ thực nghiệm](assets/generated/chart.png)
"""
    workspace.final_essay_md.write_text(academic_md, encoding="utf-8")

    # (1) LaTeX (.tex) via Pandoc + Lua filter + real XeLaTeX compilation
    tex_res = export_latex(
        project=project,
        workspace=workspace,
        profile=profile,
        settings=settings,
        compile_pdf=bool(shutil.which("xelatex")),
    )
    tex_content = Path(tex_res.tex_path).read_text(encoding="utf-8")
    assert r"\usepackage{amsmath,amssymb,amsthm}" in tex_content
    assert r"\newtheorem{theorem}" in tex_content
    assert r"\label{sec-introduction}" in tex_content
    assert r"\begin{theorem}[Chặn sai số hội tụ]\label{thm-convergence}" in tex_content
    assert r"\begin{aligned}" in tex_content
    assert r"\begin{proof}" in tex_content
    assert r"\ref{thm-convergence}" in tex_content
    assert r"\ref{sec-theory}" in tex_content
    assert "Vaswani2017Attention" in tex_content
    if shutil.which("xelatex"):
        # Compile a bibliography-free theorem + aligned math document directly via real XeLaTeX
        # (independent of whether optional `biblatex.sty` is installed on the host).
        no_bib_ws = init_project_workspace(
            "xelatex-theorem-check",
            workspaces_dir=settings.resolved_workspaces_dir,
        )
        no_bib_ws.references_bib.write_text("", encoding="utf-8")
        (no_bib_ws.assets_generated / "chart.png").write_bytes(_make_sample_png(300, 180))
        no_bib_md = academic_md.replace(" [@Vaswani2017Attention]", "")
        no_bib_ws.final_essay_md.write_text(no_bib_md, encoding="utf-8")
        xe_res = export_latex(
            project=project,
            workspace=no_bib_ws,
            profile=profile,
            settings=settings,
            compile_pdf=True,
        )
        assert xe_res.pdf_compiled is True, f"XeLaTeX failed: {xe_res.warnings}"
        assert Path(xe_res.pdf_path).is_file()

    # (1b) LaTeX Python fallback also converts theorem divs, labels, and aligned math cleanly
    tex_fb_res = export_latex(
        project=project,
        workspace=workspace,
        profile=profile,
        settings=settings,
        compile_pdf=False,
        force_fallback=True,
    )
    fb_tex = Path(tex_fb_res.tex_path).read_text(encoding="utf-8")
    assert r"\label{sec-introduction}" in fb_tex
    assert r"\begin{theorem}[Chặn sai số hội tụ]\label{thm-convergence}" in fb_tex
    assert r"\begin{proof}" in fb_tex
    assert r"\ref{thm-convergence}" in fb_tex

    # (2) Typst (.typ) via Pandoc + Lua filter + real `typst compile`
    outline = Outline(
        title=project.title,
        sections=[
            OutlineSection(id="sec_01", title="Giới thiệu", target_words=200),
            OutlineSection(id="sec_02", title="Cơ sở lý thuyết", target_words=300),
        ],
    )
    typ_path = render_typst_document(
        project=project,
        outline=outline,
        profile=profile,
        workspace=workspace,
        markdown_text=academic_md,
        settings=settings,
    )
    typ_text = typ_path.read_text(encoding="utf-8")
    assert "<sec-introduction>" in typ_text
    assert "<sec-theory>" in typ_text
    assert "<thm-convergence>" in typ_text
    assert "@thm-convergence" in typ_text
    assert "@sec-theory" in typ_text
    assert "#cite(<Vaswani2017Attention>)" in typ_text
    assert 'image("../assets/generated/chart.png"' in typ_text

    if shutil.which("typst"):
        compile_res = await compile_typst_with_self_healing(
            typst_path=typ_path,
            pdf_path=workspace.final_essay_pdf,
            root_dir=workspace.root,
            max_retries=0,
            language="vi",
            final_essay_md_path=workspace.final_essay_md,
        )
        assert compile_res.pdf_compiled is True, (
            f"Typst failed: {compile_res.error_message}"
        )
        assert workspace.final_essay_pdf.is_file()

    # (2b) Pure-Python Typst fallback still preserves `{#sec-...}` -> `<sec-...>`
    fb_typ = markdown_to_typst(
        academic_md,
        valid_bib_keys={"Vaswani2017Attention"},
        force_fallback=True,
    )
    assert "<sec-introduction>" in fb_typ
    assert "#cite(<Vaswani2017Attention>)" in fb_typ

    # (3) DOCX export via Pandoc with Lua filter before --citeproc
    docx_res = export_docx(
        project=project,
        workspace=workspace,
        profile=profile,
        settings=settings,
    )
    assert Path(docx_res.docx_path).is_file()
    if shutil.which("pandoc"):
        assert docx_res.engine == "pandoc"
        assert docx_res.warnings == []


# ---------------------------------------------------------------------------
# 5. Deterministic Sanitizer, Blocking Validators & Legacy Profile Fallback
# ---------------------------------------------------------------------------


def test_sanitize_unicode_math_and_validator_pass(tmp_path: Path) -> None:
    _settings, _db, _project, workspace = _setup_workspace(tmp_path)
    profile = ProfessorProfile(domain_mode="stem_math")

    # (a) Exact prompt requirement: auto-wrap Unicode math operands into LaTeX `$ ... $` and pass validator
    raw_sentence = "Cho phần tử x ∈ A và ma trận kích thước m × n với n ≤ 10"
    sanitized = sanitize_academic_markdown(raw_sentence)
    assert (
        sanitized
        == r"Cho phần tử $x \in A$ và ma trận kích thước $m \times n$ với $n \le 10$"
    )
    res_ok = validate_markdown_draft(sanitized, workspace=workspace, profile=profile)
    assert res_ok.passed is True, f"Expected sanitized text to pass, got: {res_ok.errors}"
    assert res_ok.math_errors == []

    # Raw version MUST fail deterministic validation (deterministic_passed = False)
    res_raw = validate_markdown_draft(raw_sentence, workspace=workspace, profile=profile)
    assert res_raw.passed is False
    assert res_raw.math_errors

    # Every symbol in the complete 26-glyph Unicode math table is caught by validator and sanitized cleanly
    from app.services.validators import UNICODE_MATH_SYMBOLS

    expected_glyphs = {
        "×", "÷", "·", "±", "∈", "∉", "⊂", "⊆", "∪", "∩",
        "→", "←", "↔", "⇒", "⇔", "≤", "≥", "≠", "≈", "≡",
        "∀", "∃", "∑", "∏", "∫", "∞",
    }
    assert expected_glyphs.issubset(set(UNICODE_MATH_SYMBOLS.keys()))

    all_symbols_md = (
        "## Kiểm thử ký hiệu {#sec-math-check}\n\n"
        "Xét a × b, a ÷ b, u · v, x ± 1, x ∈ A, y ∉ B, A ⊂ B ⊆ C, A ∪ B ≠ A ∩ B.\n\n"
        "Ta có n → ∞, A ← B, A ↔ B, P ⇒ Q, P ⇔ Q, x ≤ y, y ≥ z, a ≈ b, a ≡ b.\n\n"
        "Với ∀x ∈ S và ∃y ∈ S, tổng ∑_{i=1}^n x_i và tích ∏_{k=1}^n k cùng tích phân ∫_0^∞ f(t) dt.\n\n"
        "Công thức đã có sẵn: $x ∈ A$ và $m × n$.\n\n"
        "$$\n"
        "∑_{i=1}^n x_i ≤ C · n\n"
        "$$\n\n"
        "Mã nguồn `m × n` và chi phí từ $5 đến $10 cho k × m.\n"
    )
    raw_check = validate_markdown_draft(all_symbols_md, workspace=workspace, profile=profile)
    assert raw_check.passed is False
    assert len(raw_check.math_errors) >= 4

    sanitized_all = sanitize_academic_markdown(all_symbols_md)
    assert "$x \\in A$" in sanitized_all
    assert "$$x \\in A$$" not in sanitized_all
    assert "`m × n`" in sanitized_all
    assert "$5 đến $10" in sanitized_all
    assert "$k \\times m$" in sanitized_all
    assert check_unicode_math_symbols(sanitized_all) == []
    assert check_inline_math_spacing(sanitized_all) == []
    clean_check = validate_markdown_draft(sanitized_all, workspace=workspace, profile=profile)
    assert clean_check.passed is True, f"Unexpected errors: {clean_check.errors}"


def test_sanitize_vietnamese_capitalization_and_blocking_validators(
    tmp_path: Path,
) -> None:
    from app.agents.critic import needs_revision
    from app.schemas.pipeline import CriticReport
    from app.services.validators import (
        check_bold_leadin_errors,
        check_vietnamese_capitalization,
    )

    _settings, _db, _project, workspace = _setup_workspace(tmp_path)
    profile = ProfessorProfile()

    # (b) Exact prompt requirement: Vietnamese Title Case heading normalized while preserving Pandoc slug
    raw_heading = "## 1. Tổng Quan Về Các Phương Pháp Đếm {#sec-overview}"
    sanitized_heading = sanitize_academic_markdown(raw_heading)
    assert (
        sanitized_heading
        == "## 1. Tổng quan về các phương pháp đếm {#sec-overview}"
    )

    # Acronyms, CamelCase terms, foreign proper names, and Vietnamese proper nouns are preserved
    assert (
        sanitize_academic_markdown(
            "## 2. Phân Tích Giao Thức HTTP, API và Cơ Sở Dữ Liệu SQL Tại Việt Nam {#sec-api}"
        )
        == "## 2. Phân tích giao thức HTTP, API và cơ sở dữ liệu SQL tại Việt Nam {#sec-api}"
    )
    assert (
        sanitize_academic_markdown(
            "## 3. Chứng Minh Định Lý Cauchy-Schwarz và Chuỗi Markov Với FlashAttention {#sec-markov}"
        )
        == "## 3. Chứng minh định lý Cauchy-Schwarz và chuỗi Markov với FlashAttention {#sec-markov}"
    )
    assert (
        sanitize_academic_markdown(
            "## 4. TỔNG QUAN VỀ PHƯƠNG PHÁP PHÂN TÍCH PDF {#sec-pdf}"
        )
        == "## 4. Tổng quan về phương pháp phân tích PDF {#sec-pdf}"
    )
    assert (
        sanitize_academic_markdown("Tổng Quan Về Phương Pháp")
        == "Tổng quan về phương pháp"
    )
    proper_prose = "Nguyễn Văn An nghiên cứu tiếng Việt tại Hà Nội bằng API và SQL."
    assert sanitize_academic_markdown(proper_prose) == proper_prose
    assert check_vietnamese_capitalization(proper_prose) == []

    # Blocking validator checks: Title Case (>=3 VI words), ALL CAPS VI word, and repeated bold lead-in lists
    title_case_res = validate_markdown_draft(
        raw_heading + "\n\nNội dung bài viết.\n",
        workspace=workspace,
        profile=profile,
    )
    assert title_case_res.passed is False
    assert any("Title Case" in e for e in title_case_res.hygiene_errors)

    all_caps_res = validate_markdown_draft(
        "## Giới thiệu {#sec-intro}\n\nĐây là PHƯƠNG PHÁP quan trọng sử dụng API và HTTP.\n",
        workspace=workspace,
        profile=profile,
    )
    assert all_caps_res.passed is False
    assert any("ALL-CAPS" in e for e in all_caps_res.hygiene_errors)
    assert not any("API" in e or "HTTP" in e for e in all_caps_res.hygiene_errors)

    bold_leadin_md = (
        "## Phân tích {#sec-analysis}\n\n"
        "Các ưu điểm chính gồm:\n\n"
        "- **Tốc độ:** Xử lý song song tốt.\n"
        "- **Độ chính xác:** Giảm sai số đáng kể.\n"
    )
    assert check_bold_leadin_errors(bold_leadin_md)
    bold_res = validate_markdown_draft(bold_leadin_md, workspace=workspace, profile=profile)
    assert bold_res.passed is False
    assert any("bold lead-in" in e.lower() for e in bold_res.hygiene_errors)

    # Confirm failed deterministic validation forces Auto-Revision even with high rubric score
    report = CriticReport(
        section_id="sec_01",
        iteration=1,
        deterministic_passed=bold_res.passed,
        deterministic_errors=list(bold_res.errors),
        rubric_score=95,
        style_passed=False,
        issues=[],
    )
    assert needs_revision(report) is True


@pytest.mark.asyncio
async def test_legacy_profile_fallback_and_all_agents_skill_sanitization(
    tmp_path: Path,
) -> None:
    import json
    from typing import Any

    from app.agents.outliner import OutlinerAgent, build_outliner_system_instruction
    from app.agents.writer import WriterDraftPayload
    from app.pipeline.orchestrator import load_or_init_professor_profile
    from app.schemas.pipeline import ExecutionPlan

    settings, db, project, workspace = _setup_workspace(tmp_path)

    # (c) Legacy project profile JSON missing `enforce_academic_markdown_skill` -> auto-defaults to True
    legacy_payload = ProfessorProfile(domain_mode="stem_math").model_dump(mode="json")
    legacy_payload.pop("enforce_academic_markdown_skill", None)
    workspace.professor_profile_json.write_text(
        json.dumps(legacy_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    loaded_legacy = load_or_init_professor_profile(workspace)
    assert loaded_legacy.enforce_academic_markdown_skill is True

    # Also verify explicit null falls back to True
    legacy_payload["enforce_academic_markdown_skill"] = None
    workspace.professor_profile_json.write_text(
        json.dumps(legacy_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    loaded_null = load_or_init_professor_profile(workspace)
    assert loaded_null.enforce_academic_markdown_skill is True

    # All 3 agents (Outliner, Writer, Critic) inject `templates/authoring_skill.md`
    outliner_sys = build_outliner_system_instruction(loaded_legacy, settings=settings)
    writer_sys = build_writer_system_instruction(loaded_legacy, settings=settings)
    critic_sys = build_critic_system_instruction(loaded_legacy, settings=settings)
    for sys_prompt in (outliner_sys, writer_sys, critic_sys):
        assert "Academic Markdown Authoring & Rigor" in sys_prompt
        assert "Pandoc" in sys_prompt

    # Mock LLM capturing system_instruction and emitting raw Unicode math + Vietnamese Title Case
    captured_sys: dict[str, str] = {}

    class _StubLLM:
        async def generate_structured(
            self,
            *,
            contents: Any,
            response_schema: type[Any],
            tier: str = "smart",
            system_instruction: str | None = None,
            temperature: float | None = None,
        ) -> Any:
            captured_sys[response_schema.__name__] = system_instruction or ""
            if response_schema is Outline:
                return Outline(
                    title="Tổng Quan Về Các Phương Pháp Đếm Trong Toán Rời Rạc",
                    sections=[
                        OutlineSection(
                            id="sec_01",
                            title="1. Tổng Quan Về Các Phương Pháp Đếm",
                            target_words=400,
                            key_arguments=[
                                "Xét tập x ∈ A và ma trận m × n với n ≤ 10"
                            ],
                            assigned_cite_keys=["Vaswani2017Attention"],
                            assigned_figures=[],
                            rubric_mapping=["Conceptual Accuracy & Slide Grounding"],
                        )
                    ],
                )
            if response_schema is WriterDraftPayload:
                return WriterDraftPayload(
                    content_md=(
                        "## 1. Tổng Quan Về Các Phương Pháp Đếm {#sec-overview}\n\n"
                        "Cho phần tử x ∈ A và ma trận kích thước m × n với n ≤ 10 [@Vaswani2017Attention].\n"
                    )
                )
            raise AssertionError(f"Unexpected schema: {response_schema}")

    stub_llm = _StubLLM()
    outliner = OutlinerAgent(llm=stub_llm, settings=settings)  # type: ignore[arg-type]
    plan = ExecutionPlan(
        thesis_statement="Phân tích phương pháp đếm",
        core_concepts_from_slides=[],
        external_research_queries=[],
        visual_plan=[],
    )
    outline, outline_val, _warnings = await outliner.generate_outline(
        project=project,
        profile=loaded_legacy,
        execution_plan=plan,
        workspace=workspace,
        db=db,
    )
    assert outline_val.passed is True
    assert "Academic Markdown Authoring & Rigor" in captured_sys["Outline"]
    assert outline.title == "Tổng quan về các phương pháp đếm trong toán rời rạc"
    # Phase 20: Outliner enforces the 5-tier academic skeleton (`Tóm tắt` -> `1. Giới thiệu` -> `2. ...` -> `N. Kết luận`)
    assert outline.sections[0].section_role == "abstract"
    assert outline.sections[0].is_numbered is False
    target_sec = next(
        s for s in outline.sections if "Tổng quan về các phương pháp đếm" in s.title
    )
    assert target_sec.title.endswith("Tổng quan về các phương pháp đếm")
    assert (
        target_sec.key_arguments[0]
        == r"Xét tập $x \in A$ và ma trận $m \times n$ với $n \le 10$"
    )

    writer = WriterAgent(llm=stub_llm, settings=settings)  # type: ignore[arg-type]
    draft = await writer.draft_section(
        project=project,
        profile=loaded_legacy,
        outline=outline,
        section=target_sec,
        local_chunks=[],
        research_notes=[],
        asset_catalog=AssetCatalog(project_id=project.id, assets=[]),
    )
    assert "Academic Markdown Authoring & Rigor" in captured_sys["WriterDraftPayload"]
    assert "## 1. Tổng quan về các phương pháp đếm {#sec-overview}" in draft.content_md
    assert (
        r"Cho phần tử $x \in A$ và ma trận kích thước $m \times n$ với $n \le 10$"
        in draft.content_md
    )
    draft_val = validate_markdown_draft(
        draft.content_md, workspace=workspace, profile=loaded_legacy
    )
    assert draft_val.passed is True, f"Expected sanitized draft to pass, got: {draft_val.errors}"
