"""Phase 5 Verification Tests: 3-Column Dark Slate Web UI, Full REST/SSE API Wiring, Assets & Exports."""

from __future__ import annotations

import io
import json
import re
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.util import Inches
from pydantic import BaseModel

from app.agents.critic import CriticAuditPayload
from app.agents.writer import WriterDraftPayload
from app.config import ModelTier, Settings, WorkspacePaths, get_workspace_paths
from app.database import Database
from app.main import create_app
from app.pipeline.orchestrator import ChartScriptPayload, PipelineOrchestrator
from app.schemas.pipeline import (
    CoreConcept,
    DraftSection,
    ExecutionPlan,
    Outline,
    OutlineSection,
    ResearchNote,
    VisualPlanItem,
)
from app.schemas.profile import ProfessorProfile
from app.schemas.project import Project, StageStatus
from app.services.research import (
    ReferenceRecord,
    ResearchResult,
    format_bibtex_entry,
    save_research_notes,
)
from app.services.visual_agent import (
    VisualGatheringResult,
    load_asset_catalog,
)

T = TypeVar("T", bound=BaseModel)


def _make_sample_png(width: int = 320, height: int = 220) -> bytes:
    img = Image.new("RGB", (width, height), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, width - 10, height - 10], outline=(20, 184, 166), width=4)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_sample_pptx_bytes() -> bytes:
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    if slide.shapes.title is not None:
        slide.shapes.title.text = "Transformer Self-Attention Mechanisms"
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(1.3), Inches(6.0), Inches(1.5))
    tb.text_frame.text = "Scaled dot-product attention enables parallel context modeling across long sequences."
    slide.shapes.add_picture(
        io.BytesIO(_make_sample_png()),
        Inches(0.6),
        Inches(3.0),
        width=Inches(3.2),
    )
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def _make_minimal_pdf_bytes() -> bytes:
    """Create a minimal valid single-page PDF byte stream."""
    return (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >> endobj\n"
        b"xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n"
        b"0000000058 00000 n \n0000000115 00000 n \n"
        b"trailer << /Size 4 /Root 1 0 R >>\nstartxref\n190\n%%EOF\n"
    )


class _DeterministicPhase5LLM:
    """Mock LLM implementing `LLMClientProtocol` for fast, deterministic Phase 5 API tests."""

    def __init__(self, workspace_getter: Any) -> None:
        self._workspace_getter = workspace_getter
        self._draft_calls = 0

    async def generate_structured(
        self,
        *,
        contents: Any,
        response_schema: type[T],
        tier: ModelTier = "smart",
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> T:
        if response_schema is ExecutionPlan:
            return ExecutionPlan(
                core_concepts_from_slides=[
                    CoreConcept(
                        concept="Scaled Dot-Product Attention",
                        source_file="lecture_slides.pptx",
                        location_label="Slide 1",
                    )
                ],
                external_research_queries=["transformer self-attention architecture"],
                visual_plan=[
                    VisualPlanItem(
                        purpose="Illustrate self-attention diagram from lecture slides",
                        strategy="reuse_from_slide",
                        details="Use extracted diagram from Slide 1",
                    )
                ],
            )  # type: ignore[return-value]

        if response_schema is Outline:
            ws: WorkspacePaths = self._workspace_getter()
            catalog = load_asset_catalog(ws, project_id="tmp")
            fig_list = [catalog.assets[0].relative_path] if catalog.assets else []
            return Outline(
                title="Evaluating Transformer Attention Architectures",
                sections=[
                    OutlineSection(
                        id="sec_01",
                        title="Foundations of Self-Attention",
                        target_words=350,
                        key_arguments=[
                            "Contrast parallel self-attention against sequential recurrence"
                        ],
                        assigned_cite_keys=["Vaswani2017Attention", "Slide 1"],
                        assigned_figures=fig_list,
                        rubric_mapping=["Conceptual Accuracy & Slide Grounding"],
                    ),
                    OutlineSection(
                        id="sec_02",
                        title="Critical Trade-offs and Empirical Scaling",
                        target_words=400,
                        key_arguments=[
                            "Evaluate quadratic memory complexity and IO-aware mitigations"
                        ],
                        assigned_cite_keys=["Dao2022FlashAttention"],
                        assigned_figures=[],
                        rubric_mapping=["Critical Analysis & Evidence Depth"],
                    ),
                ],
            )  # type: ignore[return-value]

        if response_schema is WriterDraftPayload:
            self._draft_calls += 1
            ws = self._workspace_getter()
            catalog = load_asset_catalog(ws, project_id="tmp")
            fig_rel = f"../{catalog.assets[0].relative_path}" if catalog.assets else ""
            prompt_text = str(contents)
            needs_fig = bool(fig_rel and catalog.assets[0].relative_path in prompt_text)
            m_heading = re.search(r"^- Heading:\s*(.+)$", prompt_text, flags=re.MULTILINE)
            sec_heading = m_heading.group(1).strip() if m_heading else "## Foundations of Self-Attention"
            if needs_fig or "Foundations of Self-Attention" in sec_heading:
                fig_md = (
                    f"\n\n![Self-attention architecture diagram]({fig_rel})"
                    if needs_fig
                    else ""
                )
                sec1_body = " ".join(
                    [
                        "Scaled dot-product attention computes pairwise compatibility across all positions simultaneously by projecting input representations into query, key, and value subspaces before normalizing similarity scores by the square root of the head dimension.",
                        "This scaling factor keeps dot-product variance bounded so softmax gradients remain well conditioned during deep network optimization across variable context lengths.",
                        "Unlike recurrent models that propagate hidden states step by step and suffer from sequential latency and gradient attenuation over distant dependencies, self-attention connects every token pair through a constant path length.",
                        "Multi-head projection partitions the representation dimension into parallel attention heads so syntactic locality and long-range semantic relations are captured within the same layer without sacrificing matrix-multiplication throughput on modern accelerators.",
                        "Residual connections and layer normalization stabilize activation distributions across stacked blocks, allowing deeper architectures to scale cleanly with dataset volume and compute budgets.",
                        "Positional encodings inject sequence order information because pure attention weights are permutation equivariant across input positions, ensuring that phrase structure and temporal order remain distinguishable.",
                        "From a systems viewpoint, dense matrix kernels saturate tensor cores far more efficiently than step-dependent recurrence, reducing wall-clock training time on large corpora while preserving representation fidelity.",
                        "At the same time, computing full pairwise similarity matrices establishes the structural trade-off between global expressivity and quadratic memory footprint that motivates hardware-aware algorithms in later sections.",
                    ]
                    * 2
                )
                md = (
                    f"{sec_heading}\n\n"
                    "Course lectures define scaled dot-product attention as a parallel sequence operator [Slide 1]. "
                    "This formulation eliminates recurrent bottlenecks and enables global token interaction [@Vaswani2017Attention]. "
                    f"{sec1_body}"
                    f"{fig_md}\n\n"
                    "- Parallel computation across sequence positions\n"
                    "- Direct path length between distant tokens"
                )
            else:
                sec2_body = " ".join(
                    [
                        "Standard attention implementations materialize intermediate score and probability matrices in high-bandwidth memory, creating severe memory-transfer overhead whenever sequence lengths expand into thousands of tokens.",
                        "Because arithmetic throughput on modern graphics processors grows much faster than off-chip memory bandwidth, standard attention kernels spend most execution cycles waiting on repeated reads and writes rather than performing floating-point operations.",
                        "IO-aware tiling partitions query, key, and value matrices into compact blocks that reside inside fast on-chip SRAM so softmax statistics and partial weighted sums are accumulated incrementally in a single fused pass.",
                        "By tracking running block maxima and normalization denominators through online softmax rescaling, the fused algorithm reproduces exact attention outputs without resorting to low-rank or sparse approximations that degrade perplexity on retrieval-heavy benchmarks.",
                        "During backward propagation, recomputing small attention tiles inside on-chip memory avoids storing the full quadratic activation matrix in off-chip memory, trading modest extra arithmetic for dramatic reductions in wall-clock latency and memory footprint.",
                        "Empirical scaling studies confirm that reducing memory traffic yields multi-fold speedups on long documents and unlocks larger batch sizes under fixed accelerator memory constraints.",
                        "A balanced critical appraisal must nevertheless weigh hardware coupling and engineering maintenance costs against raw throughput gains.",
                        "Optimal tile sizes depend closely on SRAM capacity, register pressure, and warp scheduling policies that vary across accelerator generations, making custom kernel maintenance substantially harder than standard library matrix calls.",
                        "In addition, irregular attention masks, variable sequence packing, and sparse block patterns introduce control-flow divergence that can reduce achieved bandwidth utilization unless kernels are carefully specialized.",
                        "Evaluating attention architectures therefore requires jointly measuring mathematical fidelity, memory-hierarchy traffic, hardware portability, and long-term implementation maintainability across deployment environments.",
                    ]
                    * 4
                )
                if "Section Role: `abstract`" in prompt_text:
                    md = (
                        "## Abstract\n\n"
                        + " ".join(sec2_body.split()[:200])
                        + "\n\n**Keywords:** self-attention, FlashAttention, memory hierarchy, IO-aware tiling\n"
                    )
                else:
                    md = (
                        f"{sec_heading}\n\n"
                        "Despite strong accuracy, standard attention incurs quadratic memory cost over sequence length. "
                        "IO-aware tiling mitigates memory bandwidth bottlenecks without approximating exact attention [@Dao2022FlashAttention]. "
                        f"{sec2_body}\n\n"
                        "- Exact attention scores preserved\n"
                        "- Reduced high-bandwidth memory reads"
                    )
            return WriterDraftPayload(content_md=md)  # type: ignore[return-value]

        if response_schema is CriticAuditPayload:
            return CriticAuditPayload(
                rubric_score=95,
                style_passed=True,
                issues=[],
            )  # type: ignore[return-value]

        if response_schema is ChartScriptPayload:
            return ChartScriptPayload(
                script_code="import matplotlib.pyplot as plt\nplt.plot([1,2],[1,4])\nplt.savefig(OUTPUT_PATH, dpi=OUTPUT_DPI)\n"
            )  # type: ignore[return-value]

        raise AssertionError(
            f"Unexpected schema requested in mock LLM: {response_schema}"
        )

    async def generate_text(
        self,
        contents: Any,
        *,
        tier: ModelTier = "fast",
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        prompt_text = str(contents)
        if "# Original Draft Markdown\n" in prompt_text:
            return prompt_text.split("# Original Draft Markdown\n", 1)[1].strip()
        return "Section establishes scaled dot-product attention foundations and motivates complexity analysis."


async def _mock_research_runner(
    queries: Sequence[str],
    workspace: WorkspacePaths,
) -> ResearchResult:
    records = [
        ReferenceRecord(
            cite_key="Vaswani2017Attention",
            entry_type="inproceedings",
            title="Attention Is All You Need",
            authors=["Ashish Vaswani", "Noam Shazeer"],
            year=2017,
            venue="NeurIPS",
            doi="10.48550/arxiv.1706.03762",
            url="https://arxiv.org/abs/1706.03762",
            source_api="crossref",
            abstract="The Transformer relies entirely on self-attention mechanisms.",
            key_takeaways=[
                "Self-attention replaces recurrence for parallel sequence modeling."
            ],
        ),
        ReferenceRecord(
            cite_key="Dao2022FlashAttention",
            entry_type="inproceedings",
            title="FlashAttention: Fast and Memory-Efficient Exact Attention",
            authors=["Tri Dao", "Daniel Y. Fu"],
            year=2022,
            venue="NeurIPS",
            doi="10.48550/arxiv.2205.14135",
            url="https://arxiv.org/abs/2205.14135",
            source_api="semantic_scholar",
            abstract="IO-aware tiling computes exact attention with reduced HBM overhead.",
            key_takeaways=[
                "IO-aware tiling avoids materializing the full attention matrix."
            ],
        ),
    ]
    bib_text = "\n\n".join(format_bibtex_entry(r) for r in records) + "\n"
    workspace.references_bib.write_text(bib_text, encoding="utf-8")
    notes: list[ResearchNote] = [r.to_research_note() for r in records]
    save_research_notes(workspace.research_notes_json, notes)
    return ResearchResult(
        queries=list(queries),
        records_added=records,
        notes=notes,
        references_bib_path=str(workspace.references_bib),
        research_notes_path=str(workspace.research_notes_json),
    )


async def _mock_visual_runner(
    visual_plan: Sequence[VisualPlanItem],
    workspace: WorkspacePaths,
    project_id: str,
    chart_scripts: dict[int, str],
) -> VisualGatheringResult:
    catalog = load_asset_catalog(workspace, project_id=project_id)
    return VisualGatheringResult(
        matched_local=list(catalog.assets),
        downloaded=[],
        generated=[],
        catalog_path=str(workspace.asset_catalog_json),
    )


async def _mock_compiler_hook(
    project: Project,
    outline: Outline,
    profile: ProfessorProfile,
    workspace: WorkspacePaths,
    drafts: Sequence[DraftSection],
) -> dict[str, Any]:
    workspace.output.mkdir(parents=True, exist_ok=True)
    workspace.final_essay_typ.write_text(
        f'= {outline.title}\n#bibliography("../references.bib")\n',
        encoding="utf-8",
    )
    workspace.final_essay_pdf.write_bytes(_make_minimal_pdf_bytes())
    return {
        "pdf_compiled": True,
        "final_essay_md_path": str(workspace.final_essay_md),
        "final_essay_typ_path": str(workspace.final_essay_typ),
        "final_essay_pdf_path": str(workspace.final_essay_pdf),
        "warnings": [],
    }


@pytest.fixture()
def phase5_env(
    tmp_path: Path,
) -> tuple[Settings, Database, PipelineOrchestrator, dict[str, WorkspacePaths]]:
    workspaces_dir = tmp_path / "workspaces"
    db_path = tmp_path / "phase5_test.db"
    settings = Settings(
        GEMINI_API_KEY="test-key",
        WORKSPACES_DIR=workspaces_dir,
        DATABASE_PATH=db_path,
    )
    db = Database(db_path)
    db.init_db()

    holder: dict[str, WorkspacePaths] = {}
    llm = _DeterministicPhase5LLM(workspace_getter=lambda: holder["workspace"])
    orchestrator = PipelineOrchestrator(
        db=db,
        settings=settings,
        llm=llm,
        workspaces_dir=workspaces_dir,
        research_runner=_mock_research_runner,
        visual_runner=_mock_visual_runner,
        compiler_hook=_mock_compiler_hook,
        use_vision_captioning=False,
    )
    return settings, db, orchestrator, holder


def test_ui_index_and_static_assets(phase5_env: Any) -> None:
    settings, db, orchestrator, _ = phase5_env
    app = create_app(settings=settings, db=db, orchestrator=orchestrator)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["phase"] == "5"

        index = client.get("/")
        assert index.status_code == 200
        assert "text/html" in index.headers["content-type"]
        html_body = index.text
        assert "cdn.tailwindcss.com" in html_body
        assert "alpinejs" in html_body
        assert "htmx.org" in html_body
        assert "#07111e" in html_body
        assert "#0c1829" in html_body
        assert "#245b8f" in html_body
        assert "#38a8d8" in html_body
        assert "FinEco Agent" in html_body
        assert "FinEcon Scholar" not in html_body
        assert "ScholarAgent" not in html_body
        assert "Professor Profile" in html_body
        assert "Approve & Start Drafting" in html_body
        assert "Typst Document Preview" in html_body
        assert "typst-preview-main" in html_body
        assert "<iframe" not in html_body
        assert "Export Bundle (.zip)" in html_body
        assert "Activity Log" in html_body
        assert "activity-log-raw-toggle" in html_body
        assert "/static/css/custom.css" in html_body
        assert "/static/js/app.js" in html_body

        css = client.get("/static/css/custom.css")
        assert css.status_code == 200
        assert "text/css" in css.headers["content-type"]
        assert "#07111e" in css.text
        assert "#0c1829" in css.text
        assert "#245b8f" in css.text
        assert "#38a8d8" in css.text

        js = client.get("/static/js/app.js")
        assert js.status_code == 200
        assert "javascript" in js.headers["content-type"]
        assert "EventSource" in js.text
        assert "scholarApp" in js.text
        assert "/approve-outline" in js.text
        assert "/export/pdf" in js.text


def test_projects_files_profile_and_presets_routes(phase5_env: Any) -> None:
    settings, db, orchestrator, _ = phase5_env
    app = create_app(settings=settings, db=db, orchestrator=orchestrator)

    with TestClient(app) as client:
        created = client.post(
            "/api/projects",
            json={
                "title": "AI Ethics in Higher Education",
                "topic": "Evaluating academic integrity policies for LLM-assisted writing",
                "target_word_count": 3000,
                "language": "en",
                "custom_instructions": "Use IEEE citations.",
            },
        )
        assert created.status_code == 201
        project = created.json()
        project_id = project["id"]

        listed = client.get("/api/projects")
        assert listed.status_code == 200
        assert any(p["id"] == project_id for p in listed.json())

        fetched = client.get(f"/api/projects/{project_id}")
        assert fetched.status_code == 200
        assert fetched.json()["title"] == "AI Ethics in Higher Education"

        up = client.post(
            f"/api/projects/{project_id}/files",
            files=[
                (
                    "files",
                    (
                        "notes.md",
                        b"# Lecture Notes\n\nIntegrity rubric.",
                        "text/markdown",
                    ),
                )
            ],
        )
        assert up.status_code == 201
        assert up.json()[0]["filename"] == "notes.md"

        rm = client.delete(f"/api/projects/{project_id}/files/notes.md")
        assert rm.status_code == 200
        assert rm.json()["status"] == "deleted"

        prof_get = client.get(f"/api/projects/{project_id}/profile")
        assert prof_get.status_code == 200
        profile_data = prof_get.json()
        assert profile_data["citation_style"] == "APA 7th"

        profile_data["profile_name"] = "Prof. Tran (Strict IEEE)"
        profile_data["citation_style"] = "IEEE"
        profile_data["tone"] = "analytical_critical"
        profile_data["banned_phrases"] = ["delve into", "game-changer"]

        prof_put = client.put(f"/api/projects/{project_id}/profile", json=profile_data)
        assert prof_put.status_code == 200
        assert prof_put.json()["citation_style"] == "IEEE"

        ws = get_workspace_paths(
            project["slug"], workspaces_dir=settings.resolved_workspaces_dir
        )
        assert ws.professor_profile_json.is_file()
        assert "Prof. Tran (Strict IEEE)" in ws.professor_profile_json.read_text(
            encoding="utf-8"
        )

        preset_post = client.post("/api/profiles/presets", json=profile_data)
        assert preset_post.status_code == 201
        preset = preset_post.json()
        assert preset["profile_name"] == "Prof. Tran (Strict IEEE)"
        assert preset["profile"]["citation_style"] == "IEEE"

        presets_get = client.get("/api/profiles/presets")
        assert presets_get.status_code == 200
        assert len(presets_get.json()) == 1
        assert presets_get.json()[0]["profile_name"] == "Prof. Tran (Strict IEEE)"

        deleted = client.delete(f"/api/projects/{project_id}")
        assert deleted.status_code == 200
        assert not ws.root.exists()
        assert client.get(f"/api/projects/{project_id}").status_code == 404


def test_end_to_end_pipeline_outline_assets_and_exports(phase5_env: Any) -> None:
    settings, db, orchestrator, holder = phase5_env
    app = create_app(settings=settings, db=db, orchestrator=orchestrator)

    with TestClient(app) as client:
        created = client.post(
            "/api/projects",
            json={
                "title": "Transformer Attention Study",
                "topic": "Analyze scaled dot-product attention and IO-aware FlashAttention",
                "target_word_count": 2000,
                "language": "en",
            },
        )
        assert created.status_code == 201
        project = created.json()
        project_id = project["id"]
        ws = get_workspace_paths(
            project["slug"], workspaces_dir=settings.resolved_workspaces_dir
        )
        holder["workspace"] = ws

        upload = client.post(
            f"/api/projects/{project_id}/files",
            files=[
                (
                    "files",
                    (
                        "lecture_slides.pptx",
                        _make_sample_pptx_bytes(),
                        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                    ),
                )
            ],
        )
        assert upload.status_code == 201

        assert client.get(f"/api/projects/{project_id}/outline").status_code == 404

        run_res = client.post(
            f"/api/projects/{project_id}/run",
            params={"background": "false"},
            json={"force_restart": False},
        )
        assert run_res.status_code == 200
        assert run_res.json()["stage"] == StageStatus.AWAITING_OUTLINE_APPROVAL.value

        outline_res = client.get(f"/api/projects/{project_id}/outline")
        assert outline_res.status_code == 200
        outline_json = outline_res.json()
        assert len(outline_json["sections"]) == 6
        assert outline_json["sections"][0]["section_role"] == "abstract"
        assert outline_json["sections"][0]["is_numbered"] is False
        fig_sec_idx = next(
            idx
            for idx, s in enumerate(outline_json["sections"])
            if s.get("assigned_figures")
        )
        assert len(outline_json["sections"][fig_sec_idx]["assigned_figures"]) == 1

        bad_outline = json.loads(json.dumps(outline_json))
        bad_outline["sections"][fig_sec_idx]["assigned_cite_keys"].append("FakeHallucinated2099")
        bad_put = client.put(f"/api/projects/{project_id}/outline", json=bad_outline)
        assert bad_put.status_code == 422
        assert "errors" in bad_put.json()["detail"]

        outline_json["title"] = "Evaluating Modern Transformer Attention Architectures"
        outline_json["sections"][fig_sec_idx]["target_words"] = 450
        good_put = client.put(f"/api/projects/{project_id}/outline", json=outline_json)
        assert good_put.status_code == 200
        assert (
            good_put.json()["title"]
            == "Evaluating Modern Transformer Attention Architectures"
        )

        rel_fig = outline_json["sections"][fig_sec_idx]["assigned_figures"][0]
        subpath = rel_fig.removeprefix("assets/")
        asset_res = client.get(f"/api/projects/{project_id}/assets/{subpath}")
        assert asset_res.status_code == 200
        assert asset_res.headers["content-type"].startswith("image/")
        assert len(asset_res.content) > 100

        traversal_res = client.get(
            f"/api/projects/{project_id}/assets/..%2Finputs%2Flecture_slides.pptx"
        )
        assert traversal_res.status_code in {400, 404}

        approve_res = client.post(
            f"/api/projects/{project_id}/approve-outline",
            params={"background": "false"},
            json={"outline": outline_json, "force_redraft": False},
        )
        assert approve_res.status_code == 200
        assert approve_res.json()["stage"] == StageStatus.EXPORTED.value
        assert approve_res.json()["pdf_compiled"] is True

        state_res = client.get(f"/api/projects/{project_id}/state")
        assert state_res.status_code == 200
        state_body = state_res.json()
        assert state_body["project"]["stage"] == "EXPORTED"
        assert state_body["exports"]["pdf"] is True
        assert state_body["exports"]["md"] is True
        assert state_body["exports"]["bib"] is True
        assert len(state_body["drafts"]) == len(outline_json["sections"])
        assert len(state_body["critic_logs"]) == len(outline_json["sections"])
        assert state_body["audit_summary"]["rubric_match"] == 95
        assert state_body["audit_summary"]["style_passed"] is True
        assert state_body["audit_summary"]["citations_verified"] >= 3
        assert (
            state_body["audit_summary"]["citations_verified"]
            == state_body["audit_summary"]["citations_total"]
        )

        preview_res = client.get(f"/api/projects/{project_id}/preview-html")
        assert preview_res.status_code == 200
        assert "Foundations of Self-Attention" in preview_res.text
        assert f"/api/projects/{project_id}/assets/" in preview_res.text

        pdf_inline = client.get(f"/api/projects/{project_id}/export/pdf")
        assert pdf_inline.status_code == 200
        assert pdf_inline.headers["content-type"] == "application/pdf"
        assert pdf_inline.headers["content-disposition"].startswith("inline;")
        assert pdf_inline.content.startswith(b"%PDF-")

        pdf_dl = client.get(
            f"/api/projects/{project_id}/export/pdf", params={"download": "1"}
        )
        assert pdf_dl.status_code == 200
        assert pdf_dl.headers["content-disposition"].startswith("attachment;")

        md_res = client.get(f"/api/projects/{project_id}/export/md")
        assert md_res.status_code == 200
        assert "text/markdown" in md_res.headers["content-type"]
        assert "Foundations of Self-Attention" in md_res.text
        assert "Vaswani2017Attention" in md_res.text
        assert "Dao2022FlashAttention" in md_res.text

        bib_res = client.get(f"/api/projects/{project_id}/export/bib")
        assert bib_res.status_code == 200
        assert "bibtex" in bib_res.headers["content-type"]
        assert "@inproceedings{Vaswani2017Attention," in bib_res.text
        assert "@inproceedings{Dao2022FlashAttention," in bib_res.text

        zip_res = client.get(f"/api/projects/{project_id}/export/zip")
        assert zip_res.status_code == 200
        assert zip_res.headers["content-type"] == "application/zip"
        with zipfile.ZipFile(io.BytesIO(zip_res.content), "r") as zf:
            names = set(zf.namelist())
            assert "output/final_essay.md" in names
            assert "output/final_essay.typ" in names
            assert "output/final_essay.pdf" in names
            assert "references.bib" in names
            assert "state/outline.json" in names
            assert "state/professor_profile.json" in names
            assert "drafts/sec_01.md" in names
            assert any(name.startswith("assets/extracted/") for name in names)

        assert client.get(f"/api/projects/{project_id}/export/odt").status_code == 400

        del_cite = client.delete(
            f"/api/projects/{project_id}/citations/Dao2022FlashAttention"
        )
        assert del_cite.status_code == 200
        bib_after = client.get(f"/api/projects/{project_id}/export/bib").text
        assert "Dao2022FlashAttention" not in bib_after
        assert "Vaswani2017Attention" in bib_after


def test_sse_events_endpoint_replays_and_streams_live_events(phase5_env: Any) -> None:
    settings, db, orchestrator, holder = phase5_env
    app = create_app(settings=settings, db=db, orchestrator=orchestrator)

    with TestClient(app) as client:
        created = client.post(
            "/api/projects",
            json={
                "title": "SSE Stream Test",
                "topic": "Verify Server-Sent Events replay and live broadcast",
                "language": "en",
            },
        )
        assert created.status_code == 201
        project = created.json()
        project_id = project["id"]
        holder["workspace"] = get_workspace_paths(
            project["slug"], workspaces_dir=settings.resolved_workspaces_dir
        )

        ev1 = orchestrator.event_bus.publish(
            project_id,
            "stage_started",
            {"stage": "PLANNING", "message": "Planning started"},
        )
        ev2 = orchestrator.event_bus.publish(
            project_id,
            "log_message",
            {
                "stage": "PLANNING",
                "level": "info",
                "message": "Generated execution plan",
            },
        )

        replay = client.get(
            f"/api/projects/{project_id}/events",
            params={"after_id": 0, "replay_only": "true"},
        )
        assert replay.status_code == 200
        assert "text/event-stream" in replay.headers["content-type"]
        body = replay.text
        assert f"id: {ev1.id}" in body
        assert "event: stage_started" in body
        assert f"id: {ev2.id}" in body
        assert "event: log_message" in body
        assert "Generated execution plan" in body

        bg_run = client.post(
            f"/api/projects/{project_id}/run",
            json={"force_restart": True},
        )
        assert bg_run.status_code == 202
        assert bg_run.json()["status"] == "started"

        collected_events: list[dict[str, Any]] = []
        with client.stream(
            "GET",
            f"/api/projects/{project_id}/events",
            headers={"Last-Event-ID": str(ev2.id)},
            params={"max_events": 25},
        ) as stream_res:
            assert stream_res.status_code == 200
            assert "text/event-stream" in stream_res.headers["content-type"]
            for line in stream_res.iter_lines():
                if line.startswith("data: "):
                    parsed = json.loads(line.removeprefix("data: "))
                    collected_events.append(parsed)
                    if parsed.get("event_type") == "awaiting_approval":
                        break

        event_types = [ev["event_type"] for ev in collected_events]
        assert "stage_started" in event_types
        assert "awaiting_approval" in event_types
        assert all(ev["id"] > ev2.id for ev in collected_events)
