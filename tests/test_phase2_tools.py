"""Phase 2 Verification Tests: Research (BibTeX/APIs), Visual Agent (Catalog/Wikimedia/Matplotlib), and Deterministic Validators."""

from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import pytest
from PIL import Image, ImageDraw

from app.config import WorkspacePaths, init_project_workspace
from app.database import Database
from app.schemas.pipeline import Outline, OutlineSection, ResearchNote, VisualPlanItem
from app.schemas.profile import ProfessorProfile
from app.schemas.project import AssetCatalog, AssetItem, ProjectCreate
from app.services.research import (
    ReferenceRecord,
    append_records_to_bibtex,
    deduplicate_records,
    extract_bibtex_keys,
    format_bibtex_entry,
    generate_cite_key,
    load_research_notes,
    parse_bibtex_entries,
    run_research_queries,
    sanitize_bibtex_value,
)
from app.services.validators import (
    validate_markdown_draft,
    validate_outline,
)
from app.services.visual_agent import (
    build_bar_chart_script,
    download_wikimedia_image,
    execute_visual_plan,
    find_best_local_asset,
    generate_matplotlib_chart,
    load_asset_catalog,
    match_local_assets,
    save_asset_catalog,
    validate_matplotlib_script,
)


def _make_sample_png(width: int = 320, height: int = 240) -> bytes:
    """Create a valid in-memory PNG for mocked Wikimedia downloads and fixture assets."""
    img = Image.new("RGB", (width, height), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle([16, 16, width - 16, height - 16], outline=(20, 184, 166), width=4)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def project_workspace(tmp_path: Path) -> tuple[str, WorkspacePaths, Database]:
    """Initialize an isolated project workspace and SQLite FTS5 database."""
    db = Database(tmp_path / "phase2_test.db")
    db.init_db()
    project = db.create_project(
        ProjectCreate(
            title="Transformer Scaling Analysis",
            topic="Evaluating self-attention scaling and retrieval augmentation",
            language="vi",
        )
    )
    workspace = init_project_workspace(
        project.slug, workspaces_dir=tmp_path / "workspaces"
    )
    return project.id, workspace, db


# ---------------------------------------------------------------------------
# 1. Research Service Tests (BibTeX Sanitization, Deduplication, 3 APIs)
# ---------------------------------------------------------------------------


def test_bibtex_key_generation_sanitization_and_deduplication(
    project_workspace: tuple[str, WorkspacePaths, Database],
) -> None:
    """Verify AuthorYearWord key generation, BibTeX escaping, and DOI/title deduplication."""
    _, workspace, _ = project_workspace

    # Key generation (English, Vietnamese with đ/Đ, stopwords, collision resolution)
    used: set[str] = set()
    k1 = generate_cite_key(
        ["Ashish Vaswani", "Noam Shazeer"], 2017, "Attention Is All You Need", used
    )
    assert k1 == "Vaswani2017Attention"
    used.add(k1)

    k2 = generate_cite_key(
        ["Vaswani, Ashish"], 2017, "The Attention Scaling Study", used
    )
    assert k2 == "Vaswani2017Attentiona"
    used.add(k2)

    k3 = generate_cite_key(
        ["Đặng, Minh Tuấn"], 2024, "Một Nghiên Cứu về Mô Hình Ngôn Ngữ", used
    )
    assert k3 == "Dang2024Nghien"

    # Sanitization removes JATS/HTML tags, raw braces, and escapes LaTeX specials
    dirty = "<jats:p>Attention &amp; 100% R&D_cost {broken} #1 $5</jats:p>"
    sanitized = sanitize_bibtex_value(dirty)
    assert "<jats:p>" not in sanitized
    assert "{" not in sanitized and "}" not in sanitized
    assert r"\&" in sanitized
    assert r"\%" in sanitized
    assert r"\_" in sanitized
    assert r"\#" in sanitized
    assert r"\$" in sanitized

    # Deduplication across DOI variants & title punctuation variants + metadata merge
    records = [
        ReferenceRecord(
            entry_type="inproceedings",
            title="Attention Is All You Need",
            authors=["Ashish Vaswani"],
            year=2017,
            venue="NeurIPS",
            doi="https://doi.org/10.48550/ARXIV.1706.03762",
            source_api="crossref",
            abstract="",
        ),
        ReferenceRecord(
            entry_type="misc",
            title="Attention is all you need!",
            authors=["Ashish Vaswani", "Noam Shazeer", "Niki Parmar"],
            year=2017,
            doi="doi:10.48550/arxiv.1706.03762",
            url="https://arxiv.org/abs/1706.03762",
            source_api="semantic_scholar",
            abstract="The dominant sequence transduction models rely on attention mechanisms. We propose the Transformer architecture.",
            citation_count=120000,
        ),
        ReferenceRecord(
            entry_type="article",
            title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
            authors=["Patrick Lewis", "Ethan Perez"],
            year=2020,
            venue="NeurIPS & ACL Workshop 100%_Valid",
            doi="10.48550/arxiv.2005.11401",
            url="https://arxiv.org/abs/2005.11401?a=1&b_2=3",
            source_api="arxiv",
            abstract="Pre-trained neural language models store factual knowledge in parameters.",
        ),
    ]

    deduped = deduplicate_records(records)
    assert len(deduped) == 2
    first = deduped[0]
    assert first.cite_key == "Vaswani2017Attention"
    # Richer metadata merged from second duplicate hit
    assert len(first.authors) == 3
    assert "Transformer architecture" in first.abstract
    assert first.citation_count == 120000
    assert first.venue == "NeurIPS"

    # Format and write to references.bib, verify URL is NOT escaped while venue IS escaped
    bib_entry_second = format_bibtex_entry(deduped[1])
    assert r"NeurIPS \& ACL Workshop 100\%\_Valid" in bib_entry_second
    assert "url = {https://arxiv.org/abs/2005.11401?a=1&b_2=3}" in bib_entry_second

    added_first = append_records_to_bibtex(workspace.references_bib, records)
    assert len(added_first) == 2
    keys_on_disk = extract_bibtex_keys(
        workspace.references_bib.read_text(encoding="utf-8")
    )
    assert keys_on_disk == {"Vaswani2017Attention", "Lewis2020Retrieval"}

    # Appending the exact same records again must be idempotent (0 new duplicates)
    added_second = append_records_to_bibtex(workspace.references_bib, records)
    assert added_second == []
    parsed_entries = parse_bibtex_entries(
        workspace.references_bib.read_text(encoding="utf-8")
    )
    assert len(parsed_entries) == 2


@pytest.mark.asyncio
async def test_run_research_queries_crossref_semantic_scholar_and_arxiv(
    project_workspace: tuple[str, WorkspacePaths, Database],
) -> None:
    """Verify concurrent Crossref + Semantic Scholar + arXiv fetching, deduplication, and persistence."""
    _, workspace, _ = project_workspace

    crossref_payload = {
        "message": {
            "items": [
                {
                    "type": "journal-article",
                    "title": ["Scaling Laws for Neural Language Models & Beyond"],
                    "author": [{"given": "Jared", "family": "Kaplan"}],
                    "issued": {"date-parts": [[2020]]},
                    "container-title": ["Journal of Machine Learning"],
                    "DOI": "10.1000/scaling.2020",
                    "URL": "https://doi.org/10.1000/scaling.2020",
                    "abstract": "<jats:p>Empirical scaling laws show smooth power-law improvements with compute.</jats:p>",
                }
            ]
        }
    }

    s2_payload = {
        "data": [
            {
                # Duplicate of Crossref paper by DOI, with extra authors
                "title": "Scaling Laws for Neural Language Models & Beyond",
                "authors": [{"name": "Jared Kaplan"}, {"name": "Sam McCandlish"}],
                "year": 2020,
                "venue": "Journal of Machine Learning",
                "externalIds": {"DOI": "10.1000/SCALING.2020"},
                "url": "https://www.semanticscholar.org/paper/scaling",
                "abstract": "Empirical scaling laws show smooth power-law improvements with compute and dataset size.",
                "citationCount": 4200,
                "publicationTypes": ["JournalArticle"],
            },
            {
                "title": "FlashAttention: Fast and Memory-Efficient Exact Attention",
                "authors": [{"name": "Tri Dao"}, {"name": "Daniel Y. Fu"}],
                "year": 2022,
                "venue": "NeurIPS",
                "externalIds": {
                    "DOI": "10.48550/arXiv.2205.14135",
                    "ArXiv": "2205.14135",
                },
                "url": "https://www.semanticscholar.org/paper/flashattention",
                "abstract": "FlashAttention uses IO-aware tiling to compute exact attention with sub-quadratic HBM reads.",
                "citationCount": 2800,
                "publicationTypes": ["Conference"],
            },
        ]
    }

    arxiv_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
      <entry>
        <id>http://arxiv.org/abs/2307.09288v2</id>
        <published>2023-07-18T17:00:00Z</published>
        <title>Llama 2: Open Foundation and Fine-Tuned Chat Models</title>
        <summary>We develop and release Llama 2, a collection of pretrained and fine-tuned large language models.</summary>
        <author><name>Hugo Touvron</name></author>
        <author><name>Louis Martin</name></author>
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
            return httpx.Response(
                200, text=arxiv_xml, headers={"content-type": "application/atom+xml"}
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        result = await run_research_queries(
            queries=["transformer scaling laws"],
            workspace=workspace,
            max_results_per_api=3,
            client=client,
        )

    assert result.warnings == []
    # 4 raw hits across 3 APIs -> 3 unique papers after DOI deduplication
    assert len(result.records_added) == 3
    keys = {rec.cite_key for rec in result.records_added}
    assert keys == {"Kaplan2020Scaling", "Dao2022Flashattention", "Touvron2023Llama"}

    bib_text = workspace.references_bib.read_text(encoding="utf-8")
    assert extract_bibtex_keys(bib_text) == keys
    assert r"Scaling Laws for Neural Language Models \& Beyond" in bib_text

    # Verify state/research_notes.json schema and takeaways
    assert workspace.research_notes_json.is_file()
    loaded_notes = load_research_notes(workspace.research_notes_json)
    assert len(loaded_notes) == 3
    assert all(isinstance(n, ResearchNote) for n in loaded_notes)
    kaplan_note = next(n for n in loaded_notes if n.cite_key == "Kaplan2020Scaling")
    assert len(kaplan_note.authors) == 2
    assert len(kaplan_note.key_takeaways) >= 1


@pytest.mark.asyncio
async def test_run_research_queries_handles_partial_api_failure(
    project_workspace: tuple[str, WorkspacePaths, Database],
) -> None:
    """Ensure a 429 rate-limit from one API degrades gracefully with a warning while others persist."""
    _, workspace, _ = project_workspace

    arxiv_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/1706.03762v7</id>
        <published>2017-06-12T00:00:00Z</published>
        <title>Attention Is All You Need</title>
        <summary>We propose a new simple network architecture, the Transformer, based solely on attention mechanisms.</summary>
        <author><name>Ashish Vaswani</name></author>
      </entry>
    </feed>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.semanticscholar.org" in url:
            return httpx.Response(429, text="Too Many Requests")
        if "api.crossref.org" in url:
            return httpx.Response(200, json={"message": {"items": []}})
        if "export.arxiv.org" in url:
            return httpx.Response(200, text=arxiv_xml)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await run_research_queries(
            queries=["attention mechanism"],
            workspace=workspace,
            client=client,
        )

    assert len(result.warnings) == 1
    assert "semantic_scholar" in result.warnings[0]
    assert len(result.records_added) == 1
    assert result.records_added[0].cite_key == "Vaswani2017Attention"


# ---------------------------------------------------------------------------
# 2. Visual Agent Tests (Catalog Matcher, Wikimedia Fetcher, Matplotlib 300 DPI)
# ---------------------------------------------------------------------------


def test_local_asset_catalog_matcher(
    project_workspace: tuple[str, WorkspacePaths, Database],
) -> None:
    """Verify matching local extracted assets using English, Vietnamese, and slide/page references."""
    project_id, workspace, _ = project_workspace

    catalog = AssetCatalog(
        project_id=project_id,
        assets=[
            AssetItem(
                filename="textbook_p001_img01.png",
                source_file="textbook_chapter1.pdf",
                location_label="Page 1",
                description="Kiến trúc Transformer và cơ chế tự chú ý đa đầu (Multi-Head Self-Attention).",
                category="extracted",
                relative_path="assets/extracted/textbook_p001_img01.png",
                width=400,
                height=300,
            ),
            AssetItem(
                filename="slides_s002_img01.png",
                source_file="lecture_slides.pptx",
                location_label="Slide 2",
                description="Backpropagation gradient flow diagram with residual skip connections.",
                category="extracted",
                relative_path="assets/extracted/slides_s002_img01.png",
                width=500,
                height=350,
            ),
        ],
    )
    save_asset_catalog(workspace, catalog)

    # Vietnamese diacritic-insensitive query
    matches_vn = match_local_assets("co che tu chu y Transformer", catalog)
    assert len(matches_vn) >= 1
    assert matches_vn[0][0].filename == "textbook_p001_img01.png"

    # Slide location boost
    best_slide = find_best_local_asset(
        purpose="Illustrate residual gradient flow",
        details="Reuse figure from Slide 2 showing backpropagation",
        catalog=catalog,
    )
    assert best_slide is not None
    assert best_slide.filename == "slides_s002_img01.png"


@pytest.mark.asyncio
async def test_wikimedia_open_image_fetcher_and_attribution(
    project_workspace: tuple[str, WorkspacePaths, Database],
) -> None:
    """Verify Wikimedia Commons search filters non-free licenses, downloads PNG, and saves attribution."""
    project_id, workspace, _ = project_workspace
    png_bytes = _make_sample_png(480, 320)

    wiki_json = {
        "query": {
            "pages": {
                "101": {
                    "title": "File:NonFree_Logo.png",
                    "imageinfo": [
                        {
                            "url": "https://upload.wikimedia.org/nonfree.png",
                            "descriptionurl": "https://commons.wikimedia.org/wiki/File:NonFree_Logo.png",
                            "width": 600,
                            "height": 600,
                            "mime": "image/png",
                            "extmetadata": {
                                "LicenseShortName": {"value": "Fair use"},
                                "Artist": {"value": "Corp"},
                            },
                        }
                    ],
                },
                "202": {
                    "title": "File:Transformer_Model_Architecture.png",
                    "imageinfo": [
                        {
                            "url": "https://upload.wikimedia.org/transformer_arch.png",
                            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Transformer_Model_Architecture.png",
                            "width": 480,
                            "height": 320,
                            "mime": "image/png",
                            "extmetadata": {
                                "LicenseShortName": {"value": "CC BY-SA 4.0"},
                                "LicenseUrl": {
                                    "value": "https://creativecommons.org/licenses/by-sa/4.0"
                                },
                                "Artist": {"value": "<a href='#'>Dvortygirl</a>"},
                                "ImageDescription": {
                                    "value": "<p>Encoder-decoder Transformer diagram.</p>"
                                },
                            },
                        }
                    ],
                },
            }
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "commons.wikimedia.org/w/api.php" in url:
            return httpx.Response(200, json=wiki_json)
        if "upload.wikimedia.org/transformer_arch.png" in url:
            return httpx.Response(
                200, content=png_bytes, headers={"content-type": "image/png"}
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        asset = await download_wikimedia_image(
            query="transformer model architecture",
            workspace=workspace,
            project_id=project_id,
            client=client,
        )

    assert asset is not None
    assert asset.category == "downloaded"
    assert asset.relative_path.startswith("assets/downloaded/")
    saved_path = workspace.root / asset.relative_path
    assert saved_path.is_file()
    assert asset.width == 480 and asset.height == 320
    assert "Dvortygirl" in asset.attribution
    assert "CC BY-SA 4.0" in asset.attribution
    assert "commons.wikimedia.org" in asset.attribution

    # Verify attribution persisted to state/asset_catalog.json
    reloaded = load_asset_catalog(workspace, project_id=project_id)
    assert len(reloaded.assets) == 1
    assert reloaded.assets[0].attribution == asset.attribution


def test_matplotlib_subprocess_generates_real_300dpi_png_and_enforces_safety(
    project_workspace: tuple[str, WorkspacePaths, Database],
) -> None:
    """Verify real 300 DPI PNG generation in assets/generated/, AST sandboxing, and timeout enforcement."""
    project_id, workspace, _ = project_workspace

    # 1. Generate a real 300 DPI PNG chart (with Vietnamese UTF-8 title)
    script = build_bar_chart_script(
        title="So sánh độ chính xác mô hình (%)",
        labels=["RNN", "LSTM", "Transformer", "RAG-LLM"],
        values=[74.2, 81.5, 91.8, 95.4],
        x_label="Kiến trúc",
        y_label="Điểm F1 (%)",
    )
    outcome = generate_matplotlib_chart(
        script_code=script,
        workspace=workspace,
        output_filename="model_accuracy_comparison.png",
        description="Bar chart comparing F1 accuracy across sequence architectures.",
        project_id=project_id,
        timeout_seconds=15,
        dpi=300,
    )

    assert outcome.success is True, f"Chart generation failed: {outcome.error}"
    assert outcome.timed_out is False
    assert outcome.asset is not None
    assert outcome.asset.category == "generated"
    assert (
        outcome.asset.relative_path == "assets/generated/model-accuracy-comparison.png"
    )

    png_path = workspace.root / outcome.asset.relative_path
    assert png_path.is_file()
    assert png_path.parent == workspace.assets_generated
    assert png_path.stat().st_size > 5_000  # real rendered PNG, not a stub

    with Image.open(png_path) as img:
        assert img.format == "PNG"
        assert img.width > 1000  # 7.5in * 300 DPI > 1000px
        assert img.height > 600
        dpi_info = img.info.get("dpi")
        assert dpi_info is not None
        assert round(float(dpi_info[0])) == 300
        assert round(float(dpi_info[1])) == 300

    catalog = load_asset_catalog(workspace, project_id=project_id)
    assert any(a.relative_path == outcome.asset.relative_path for a in catalog.assets)

    # 2. Unsafe scripts must be rejected before subprocess launch
    unsafe_os = "import os\nos.system('echo pwned')\n"
    assert len(validate_matplotlib_script(unsafe_os)) >= 1
    rejected_os = generate_matplotlib_chart(
        script_code=unsafe_os,
        workspace=workspace,
        output_filename="evil.png",
    )
    assert rejected_os.success is False
    assert "Unsafe Matplotlib script rejected" in rejected_os.error
    assert not (workspace.assets_generated / "evil.png").exists()

    unsafe_eval = "eval('1+1')\n"
    assert len(validate_matplotlib_script(unsafe_eval)) >= 1

    # 3. Subprocess timeout enforcement (1s timeout kills infinite loop cleanly)
    infinite_loop_script = "while True:\n    pass\n"
    timeout_outcome = generate_matplotlib_chart(
        script_code=infinite_loop_script,
        workspace=workspace,
        output_filename="hang.png",
        timeout_seconds=1,
    )
    assert timeout_outcome.success is False
    assert timeout_outcome.timed_out is True
    assert "timed out" in timeout_outcome.error.lower()


@pytest.mark.asyncio
async def test_execute_visual_plan_orchestrates_all_three_strategies(
    project_workspace: tuple[str, WorkspacePaths, Database],
) -> None:
    """Verify `execute_visual_plan` handles reuse_from_slide, fetch_open_image, and generate_chart_matplotlib."""
    project_id, workspace, _ = project_workspace

    # Seed one extracted slide asset
    extracted_path = workspace.assets_extracted / "slides_s001_img01.png"
    extracted_path.write_bytes(_make_sample_png(300, 200))
    save_asset_catalog(
        workspace,
        AssetCatalog(
            project_id=project_id,
            assets=[
                AssetItem(
                    filename=extracted_path.name,
                    source_file="lecture_slides.pptx",
                    location_label="Slide 1",
                    description="Attention mechanism block diagram from lecture Slide 1",
                    category="extracted",
                    relative_path=f"assets/extracted/{extracted_path.name}",
                    width=300,
                    height=200,
                )
            ],
        ),
    )

    plan = [
        VisualPlanItem(
            purpose="Reuse lecture attention diagram",
            strategy="reuse_from_slide",
            details="Attention diagram from Slide 1",
        ),
        VisualPlanItem(
            purpose="Benchmark Latency Comparison",
            strategy="generate_chart_matplotlib",
            details="Compare inference latency across models",
        ),
    ]
    chart_script = build_bar_chart_script(
        title="Inference Latency (ms)",
        labels=["Baseline", "FlashAttention"],
        values=[42.0, 14.5],
        y_label="ms",
    )

    summary = await execute_visual_plan(
        visual_plan=plan,
        workspace=workspace,
        project_id=project_id,
        chart_scripts={1: chart_script},
    )

    assert summary.warnings == []
    assert len(summary.matched_local) == 1
    assert summary.matched_local[0].filename == "slides_s001_img01.png"
    assert len(summary.generated) == 1
    assert (workspace.root / summary.generated[0].relative_path).is_file()


# ---------------------------------------------------------------------------
# 3. Deterministic Validators Tests
# ---------------------------------------------------------------------------


def test_validators_catch_fake_cite_missing_image_banned_phrase_spacing_and_mermaid(
    project_workspace: tuple[str, WorkspacePaths, Database],
) -> None:
    """Verify validators.py passes clean drafts and accurately flags every violation category."""
    project_id, workspace, db = project_workspace

    # Populate references.bib with one real verified entry
    append_records_to_bibtex(
        workspace.references_bib,
        [
            ReferenceRecord(
                entry_type="inproceedings",
                title="Attention Is All You Need",
                authors=["Ashish Vaswani"],
                year=2017,
                venue="NeurIPS",
                doi="10.48550/arxiv.1706.03762",
                source_api="crossref",
            )
        ],
    )

    # Index one local slide chunk in SQLite FTS5
    db.insert_document_chunks(
        [
            (
                project_id,
                "lecture_slides.pptx",
                "Slide 1",
                "Self-attention computes pairwise compatibility scores.",
            )
        ]
    )

    # Create a real generated PNG asset on disk
    valid_chart = workspace.assets_generated / "latency_chart.png"
    valid_chart.write_bytes(_make_sample_png(300, 200))

    profile = ProfessorProfile()

    # Case A: Clean, valid academic draft MUST pass
    clean_draft = """## 1. Cơ chế tự chú ý

Kiến trúc Transformer thay thế mạng hồi quy bằng cơ chế tự chú ý đa đầu [@Vaswani2017Attention] dựa trên định nghĩa trong bài giảng [Slide 1].

Các ưu điểm chính gồm:

- Khả năng tính toán song song trên chuỗi dài.
- Giảm độ dài đường truyền tín hiệu giữa hai vị trí bất kỳ [@Vaswani2017Attention, tr. 1].

![Biểu đồ độ trễ suy luận](../assets/generated/latency_chart.png)
"""
    clean_res = validate_markdown_draft(
        clean_draft,
        workspace=workspace,
        profile=profile,
        db=db,
        project_id=project_id,
    )
    assert clean_res.passed is True, (
        f"Expected clean draft to pass, got: {clean_res.errors}"
    )
    assert clean_res.errors == []
    assert "Vaswani2017Attention" in clean_res.verified_cite_keys
    assert "Slide 1" in clean_res.verified_cite_keys
    assert "../assets/generated/latency_chart.png" in clean_res.verified_image_paths

    # Case B: Flawed draft with fake cite key, fake local slide, missing image, external image,
    # banned English + Vietnamese clichés, missing blank line before list, and inline Mermaid block
    flawed_draft = """## 2. Phân tích thực nghiệm

Trong thế giới hiện đại ngày nay, chúng ta cần delve into hiệu năng của mô hình [@FakeHallucinated2099; @Vaswani2017Attention] và tham chiếu [Slide 99].

Kết quả nổi bật bao gồm:
- Tốc độ hội tụ tăng mạnh nhưng thiếu dòng trống trước danh sách.
- Không thể phủ nhận rằng mô hình hoạt động tốt hơn.

![Ảnh không tồn tại](../assets/generated/nonexistent_chart.png)
![Ảnh URL ngoài](https://example.com/forbidden.png)

```mermaid
graph TD
  A --> B
```
"""
    flawed_res = validate_markdown_draft(
        flawed_draft,
        workspace=workspace,
        profile=profile,
        db=db,
        project_id=project_id,
    )
    assert flawed_res.passed is False

    # 1) Fake citation keys caught (while real Vaswani2017Attention is verified)
    assert "FakeHallucinated2099" in flawed_res.missing_cite_keys
    assert "Slide 99" in flawed_res.missing_cite_keys
    assert "Vaswani2017Attention" in flawed_res.verified_cite_keys

    # 2) Missing & forbidden external image paths caught
    assert "../assets/generated/nonexistent_chart.png" in flawed_res.missing_image_paths
    assert "https://example.com/forbidden.png" in flawed_res.missing_image_paths

    # 3) Banned phrases caught (both English and Vietnamese, case-insensitive)
    found_lower = {p.lower() for p in flawed_res.found_banned_phrases}
    assert "delve into" in found_lower
    assert "trong thế giới hiện đại ngày nay" in found_lower
    assert "không thể phủ nhận rằng" in found_lower

    # 4) Missing blank line before list caught
    assert len(flawed_res.markdown_spacing_errors) == 1

    # 5) Inline Mermaid block caught
    assert len(flawed_res.mermaid_errors) == 1

    # All error categories aggregated in `.errors`
    assert len(flawed_res.errors) >= 8


def test_validate_outline_stage4_gate(
    project_workspace: tuple[str, WorkspacePaths, Database],
) -> None:
    """Verify Stage 4 Outline validator approves valid keys/figures and blocks invalid ones."""
    project_id, workspace, db = project_workspace

    append_records_to_bibtex(
        workspace.references_bib,
        [
            ReferenceRecord(
                title="Attention Is All You Need",
                authors=["Ashish Vaswani"],
                year=2017,
                doi="10.48550/arxiv.1706.03762",
            )
        ],
    )
    db.insert_document_chunks([(project_id, "slides.pptx", "Slide 1", "Intro content")])
    existing_fig = workspace.assets_generated / "chart_01.png"
    existing_fig.write_bytes(_make_sample_png(300, 200))

    valid_outline = Outline(
        title="Valid Essay",
        sections=[
            OutlineSection(
                id="sec_01",
                title="Introduction",
                target_words=400,
                assigned_cite_keys=["Vaswani2017Attention", "Slide 1"],
                assigned_figures=["assets/generated/chart_01.png"],
            )
        ],
    )
    ok = validate_outline(
        valid_outline, workspace=workspace, db=db, project_id=project_id
    )
    assert ok.passed is True

    bad_outline = Outline(
        title="Invalid Essay",
        sections=[
            OutlineSection(
                id="sec_01",
                title="Introduction",
                target_words=400,
                assigned_cite_keys=["GhostCitation2026"],
                assigned_figures=["assets/generated/missing_fig.png"],
            )
        ],
    )
    bad = validate_outline(
        bad_outline, workspace=workspace, db=db, project_id=project_id
    )
    assert bad.passed is False
    assert "GhostCitation2026" in bad.missing_cite_keys
    assert "assets/generated/missing_fig.png" in bad.missing_image_paths
