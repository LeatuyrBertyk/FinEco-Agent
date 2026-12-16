"""Stage 3 Resumable Researcher Agent: query-capped academic search, batched (batch_size=5) verification under Semaphore(2), and per-batch disk checkpoints (`state/stage3_checkpoint.json`)."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from app.agents.quant_analyst import load_quant_results
from app.config import WorkspacePaths
from app.database import Database
from app.schemas.pipeline import ResearchNote
from app.schemas.project import Project
from app.services.ingestion import (
    extract_source_metadata_sync,
    load_extracted_tables,
    load_source_metadata,
    load_tabular_summaries,
    upsert_source_bibtex,
)
from app.services.llm_client import LLMClient, LLMClientProtocol, call_llm_structured
from app.services.research import (
    ReferenceRecord,
    ResearchResult,
    append_records_to_bibtex,
    deduplicate_records,
    extract_key_takeaways,
    load_research_notes,
    normalize_doi,
    normalize_title,
    parse_bibtex_entries,
    save_research_notes,
    search_arxiv,
    search_crossref,
    search_semantic_scholar,
)

logger = logging.getLogger(__name__)

STAGE3_BATCH_SIZE = 5
STAGE3_MAX_CONCURRENT_BATCHES = 2
STAGE3_QUERY_CONCURRENCY = 3
STAGE3_API_CALL_TIMEOUT_SECONDS = 35.0
STAGE3_HTTPX_TIMEOUT = httpx.Timeout(connect=10.0, read=25.0, write=10.0, pool=10.0)

MAX_QUERIES_SHORT_ESSAY = 6
MAX_QUERIES_MEDIUM_ESSAY = 10
MAX_QUERIES_LARGE_ESSAY = 12
MAX_QUERIES_LONG_ESSAY = 16

ProgressCallback = Callable[[str], None]
BatchVerifierFn = Callable[
    [Sequence[ReferenceRecord], int], Awaitable[list[ReferenceRecord]]
]

RESEARCHER_CURATION_SYSTEM_INSTRUCTION = (
    "You are an Academic Literature Curator verifying a small batch (up to 5) of peer-reviewed references. "
    "For each candidate paper index, determine whether it is relevant to the research topic and produce "
    "1-3 concise, strictly grounded key takeaways derived ONLY from the provided title and abstract. "
    "Never invent statistics or claims not present in the abstract. "
    "Return strictly valid JSON matching BatchSourceVerificationPayload."
)


class VerifiedSourceSummary(BaseModel):
    """Per-paper relevance decision and concise takeaways returned for a batch of <= 5 papers."""

    index: int = Field(ge=0)
    relevant: bool = True
    key_takeaways: list[str] = Field(default_factory=list)


class BatchSourceVerificationPayload(BaseModel):
    """Structured LLM output for verifying and summarizing a single Stage 3 batch (<= 5 papers)."""

    items: list[VerifiedSourceSummary] = Field(default_factory=list)


class Stage3Checkpoint(BaseModel):
    """Resumable Stage 3 progress persisted to `state/stage3_checkpoint.json` after each batch."""

    project_id: str = ""
    queries: list[str] = Field(default_factory=list)
    completed_queries: list[str] = Field(default_factory=list)
    candidates: list[ReferenceRecord] = Field(default_factory=list)
    verified_records: list[ReferenceRecord] = Field(default_factory=list)
    verified_fingerprints: list[str] = Field(default_factory=list)
    processed_candidates: int = 0
    total_candidates: int = 0
    batch_size: int = STAGE3_BATCH_SIZE
    completed: bool = False
    warnings: list[str] = Field(default_factory=list)
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


def compute_max_research_queries(target_word_count: int) -> int:
    """Scale Stage 3 external search query budget reasonably by essay length (max 16 for >15,000 words)."""
    words = max(0, int(target_word_count or 0))
    if words > 15_000:
        return MAX_QUERIES_LONG_ESSAY
    if words > 10_000:
        return MAX_QUERIES_LARGE_ESSAY
    if words > 5_000:
        return MAX_QUERIES_MEDIUM_ESSAY
    return MAX_QUERIES_SHORT_ESSAY


def cap_research_queries(
    queries: Sequence[str],
    *,
    target_word_count: int,
) -> list[str]:
    """Deduplicate and cap Stage 3 academic search queries based on essay word budget."""
    limit = compute_max_research_queries(target_word_count)
    seen: set[str] = set()
    capped: list[str] = []
    for raw in queries:
        cleaned = " ".join(str(raw or "").split()).strip()
        if not cleaned:
            continue
        low = cleaned.lower()
        if low in seen:
            continue
        seen.add(low)
        capped.append(cleaned)
        if len(capped) >= limit:
            break
    return capped


def _record_fingerprint(record: ReferenceRecord) -> str:
    """Stable deduplication fingerprint based on normalized DOI or normalized title."""
    norm_doi = normalize_doi(record.doi)
    if norm_doi:
        return f"doi:{norm_doi}"
    return f"title:{normalize_title(record.title)}"


def save_stage3_checkpoint(
    workspace: WorkspacePaths,
    checkpoint: Stage3Checkpoint,
) -> Path:
    """Atomically persist `Stage3Checkpoint` to `state/stage3_checkpoint.json`."""
    workspace.state.mkdir(parents=True, exist_ok=True)
    updated = checkpoint.model_copy(
        update={"updated_at": datetime.now(timezone.utc).isoformat()}
    )
    target = workspace.stage3_checkpoint_json
    tmp_path = target.with_suffix(".json.tmp")
    tmp_path.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
    tmp_path.replace(target)
    return target


def load_stage3_checkpoint(workspace: WorkspacePaths) -> Stage3Checkpoint | None:
    """Load `state/stage3_checkpoint.json` if present and valid."""
    target = workspace.stage3_checkpoint_json
    if not target.is_file():
        return None
    try:
        raw = target.read_text(encoding="utf-8").strip()
        if not raw:
            return None
        return Stage3Checkpoint.model_validate_json(raw)
    except Exception as exc:
        logger.warning("Failed parsing Stage 3 checkpoint at %s: %s", target, exc)
        return None


def _chunk_sequence(
    items: Sequence[ReferenceRecord],
    batch_size: int,
) -> list[list[ReferenceRecord]]:
    size = max(1, int(batch_size))
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


class ResearcherAgent:
    """Stage 3 Research Agent with query capping, batched Semaphore(2) curation, and per-batch checkpoints."""

    def __init__(
        self,
        llm: LLMClientProtocol | None = None,
        *,
        batch_size: int = STAGE3_BATCH_SIZE,
        max_concurrent_batches: int = STAGE3_MAX_CONCURRENT_BATCHES,
        max_results_per_api: int = 5,
        sources: Sequence[str] = ("crossref", "semantic_scholar", "arxiv"),
        enable_llm_curation: bool | None = None,
    ) -> None:
        self.llm = llm
        self.batch_size = max(1, int(batch_size))
        self.max_concurrent_batches = max(1, int(max_concurrent_batches))
        self.max_results_per_api = max(1, int(max_results_per_api))
        self.sources = tuple(sources)
        # Default: enable LLM batch curation only when backed by a real LLMClient (preserving mock-LLM test compatibility).
        if enable_llm_curation is not None:
            self.enable_llm_curation = bool(enable_llm_curation)
        else:
            self.enable_llm_curation = isinstance(llm, LLMClient)

    async def _fetch_query_candidates(
        self,
        queries: Sequence[str],
        *,
        http_client: httpx.AsyncClient | None = None,
        semantic_scholar_api_key: str | None = None,
        crossref_mailto: str | None = None,
    ) -> tuple[list[ReferenceRecord], list[str], list[str]]:
        """Query academic APIs with bounded concurrency (`Semaphore(3)`) and strict timeouts."""
        owns_client = http_client is None
        http = http_client or httpx.AsyncClient(timeout=STAGE3_HTTPX_TIMEOUT)
        query_sem = asyncio.Semaphore(STAGE3_QUERY_CONCURRENCY)

        fetched: list[ReferenceRecord] = []
        warnings: list[str] = []
        completed_queries: list[str] = []

        async def _run_source(source: str, query_text: str) -> list[ReferenceRecord]:
            async with query_sem:
                if source == "crossref":
                    coro = search_crossref(
                        query_text,
                        limit=self.max_results_per_api,
                        client=http,
                        mailto=crossref_mailto,
                    )
                elif source == "semantic_scholar":
                    coro = search_semantic_scholar(
                        query_text,
                        limit=self.max_results_per_api,
                        client=http,
                        api_key=semantic_scholar_api_key,
                    )
                elif source == "arxiv":
                    coro = search_arxiv(
                        query_text,
                        limit=self.max_results_per_api,
                        client=http,
                    )
                else:
                    raise ValueError(f"Unsupported research source: {source}")
                return await asyncio.wait_for(
                    coro, timeout=STAGE3_API_CALL_TIMEOUT_SECONDS
                )

        try:
            for query_text in queries:
                outcomes = await asyncio.gather(
                    *(_run_source(src, query_text) for src in self.sources),
                    return_exceptions=True,
                )
                any_succeeded = False
                for src, outcome in zip(self.sources, outcomes, strict=True):
                    if isinstance(outcome, Exception):
                        msg = f"{src} query failed for '{query_text}': {outcome}"
                        logger.warning("%s", msg)
                        warnings.append(msg)
                    else:
                        any_succeeded = True
                        fetched.extend(outcome)
                if any_succeeded:
                    completed_queries.append(query_text)
        finally:
            if owns_client:
                await http.aclose()

        return fetched, completed_queries, warnings

    async def _curate_batch_with_llm(
        self,
        batch: Sequence[ReferenceRecord],
        *,
        topic: str,
        language: str,
    ) -> list[ReferenceRecord]:
        """Use `MODEL_FAST` to filter & summarize a single batch of <= 5 papers."""
        if not batch or self.llm is None:
            return list(batch)

        items_payload = [
            {
                "index": idx,
                "title": rec.title,
                "authors": rec.authors[:4],
                "year": rec.year,
                "venue": rec.venue,
                "abstract": (rec.abstract or "")[:900],
            }
            for idx, rec in enumerate(batch)
        ]
        prompt = (
            f"# Research Topic\n{topic}\n"
            f"- Output takeaway language: {'Vietnamese' if language == 'vi' else 'English'}\n\n"
            f"# Candidate Sources (Batch of {len(batch)})\n"
            f"{json.dumps(items_payload, indent=2, ensure_ascii=False)}\n\n"
            "Evaluate every index 0..N-1: mark `relevant=true` unless clearly off-topic, "
            "and write 1-3 factual `key_takeaways` grounded strictly in the abstract."
        )
        payload = await call_llm_structured(
            self.llm,
            contents=prompt,
            response_schema=BatchSourceVerificationPayload,
            tier="fast",
            task_role="data_code",
            system_instruction=RESEARCHER_CURATION_SYSTEM_INSTRUCTION,
            temperature=0.1,
            max_output_tokens=1200,
        )
        by_idx = {item.index: item for item in payload.items}
        verified: list[ReferenceRecord] = []
        for idx, rec in enumerate(batch):
            decision = by_idx.get(idx)
            if decision is not None and not decision.relevant:
                continue
            takeaways = (
                [t.strip() for t in decision.key_takeaways if t and t.strip()][:3]
                if decision is not None and decision.key_takeaways
                else (rec.key_takeaways or extract_key_takeaways(rec.abstract))
            )
            verified.append(rec.model_copy(update={"key_takeaways": takeaways}))
        # Guard against overly aggressive filtering dropping an entire valid batch.
        if not verified:
            return [
                rec.model_copy(
                    update={
                        "key_takeaways": rec.key_takeaways
                        or extract_key_takeaways(rec.abstract)
                    }
                )
                for rec in batch
            ]
        return verified

    def _map_local_sources_only(
        self,
        *,
        workspace: WorkspacePaths,
        project: Project,
        db: Database | None = None,
    ) -> tuple[list[ResearchNote], int]:
        """Synthesize and map uploaded local sources (FTS5, PDF tables, quant results) with zero external API calls."""
        source_meta = load_source_metadata(workspace)

        if workspace.inputs.is_dir():
            for fpath in sorted(workspace.inputs.iterdir()):
                if not fpath.is_file() or fpath.name.startswith("."):
                    continue
                if fpath.name not in source_meta:
                    try:
                        meta_obj = extract_source_metadata_sync(fpath, workspace)
                        source_meta[fpath.name] = meta_obj
                    except Exception as exc:
                        logger.warning(
                            "Local-only metadata extraction fallback failed for %s: %s",
                            fpath.name,
                            exc,
                        )
                else:
                    try:
                        upsert_source_bibtex(workspace, source_meta[fpath.name])
                    except Exception:
                        pass

        extracted_tables = load_extracted_tables(workspace)
        tabular_summaries = load_tabular_summaries(workspace)
        quant_results = load_quant_results(workspace)

        chunks_by_file: dict[str, list[dict[str, str]]] = {}
        if db is not None and project.id:
            try:
                for ch in db.list_project_chunks(project.id):
                    sf = str(ch.get("source_file") or "")
                    if sf:
                        chunks_by_file.setdefault(sf, []).append(ch)
            except Exception as exc:
                logger.debug("Local-only FTS5 lookup skipped: %s", exc)

        local_notes: list[ResearchNote] = []
        for filename, meta in sorted(source_meta.items()):
            year_int: int | None = None
            ym = re.search(r"(19\d{2}|20\d{2})", str(meta.year or ""))
            if ym:
                year_int = int(ym.group(1))

            authors_list = [
                a.strip()
                for a in re.split(r";|\band\b", str(meta.authors or ""))
                if a.strip()
            ] or ["Uploaded Source"]

            takeaways: list[str] = []
            # Map extracted PDF tables for this file
            file_pdf_tables = [
                t
                for t in extracted_tables
                if str(t.get("source_file") or "") == filename
            ]
            if file_pdf_tables:
                takeaways.append(
                    f"Contains {len(file_pdf_tables)} extracted financial/macro table(s) "
                    f"(e.g., {file_pdf_tables[0].get('source_label', 'Table 1')})."
                )

            # Map spreadsheet summaries for this file
            file_tab = [
                t
                for t in tabular_summaries
                if str(t.get("source_file") or "") == filename
            ]
            for tbl in file_tab[:2]:
                cols = ", ".join(str(c) for c in (tbl.get("columns") or [])[:6])
                takeaways.append(
                    f"Spreadsheet sheet '{tbl.get('sheet_name', 'Sheet1')}' "
                    f"({tbl.get('row_count', 0)} rows; columns: {cols})."
                )

            # Map quantitative findings if available
            if quant_results is not None and quant_results.key_findings:
                if (
                    not quant_results.datasets_analyzed
                    or filename in quant_results.datasets_analyzed
                ):
                    for finding in quant_results.key_findings[:2]:
                        clean_f = " ".join(str(finding).split()).strip()
                        if clean_f:
                            takeaways.append(clean_f[:240])

            # Map leading FTS5 chunk excerpt
            file_chunks = chunks_by_file.get(filename) or []
            abstract_excerpt = ""
            if file_chunks:
                first_content = " ".join(str(file_chunks[0].get("content") or "").split())
                abstract_excerpt = first_content[:360]
                if not takeaways and abstract_excerpt:
                    takeaways.append(abstract_excerpt[:220])

            if not takeaways:
                takeaways.append(
                    f"Uploaded local source document: {meta.title or filename}."
                )

            local_notes.append(
                ResearchNote(
                    cite_key=meta.cite_key,
                    title=meta.title or filename,
                    authors=authors_list,
                    year=year_int,
                    source_api="local_upload",
                    abstract=abstract_excerpt,
                    key_takeaways=takeaways[:5],
                )
            )

        save_research_notes(workspace.research_notes_json, local_notes, merge_existing=False)
        mapped_count = len(source_meta) if source_meta else len(project.files)
        return local_notes, mapped_count

    async def research(
        self,
        *,
        queries: Sequence[str],
        workspace: WorkspacePaths,
        project: Project | None = None,
        db: Database | None = None,
        target_word_count: int | None = None,
        http_client: httpx.AsyncClient | None = None,
        candidates_override: Sequence[ReferenceRecord] | None = None,
        batch_verifier: BatchVerifierFn | None = None,
        on_progress: ProgressCallback | None = None,
        force_restart: bool = False,
        semantic_scholar_api_key: str | None = None,
        crossref_mailto: str | None = None,
    ) -> ResearchResult:
        """Execute Stage 3 search + batched verification (`batch_size=5`, `Semaphore(2)`) with per-batch checkpoints."""
        if project is not None and project.strict_local_only:
            local_notes, mapped_count = await asyncio.to_thread(
                self._map_local_sources_only,
                workspace=workspace,
                project=project,
                db=db,
            )
            local_ckpt = Stage3Checkpoint(
                project_id=project.id,
                queries=[],
                completed_queries=[],
                candidates=[],
                verified_records=[],
                verified_fingerprints=[],
                processed_candidates=mapped_count,
                total_candidates=mapped_count,
                batch_size=self.batch_size,
                completed=True,
                warnings=[],
            )
            await asyncio.to_thread(save_stage3_checkpoint, workspace, local_ckpt)
            msg = (
                f"Stage 3 · Local-only mode: mapped {mapped_count} uploaded sources "
                "(external search disabled)"
            )
            logger.info("%s", msg)
            if on_progress is not None:
                on_progress(msg)
            return ResearchResult(
                queries=[],
                records_added=[],
                notes=local_notes,
                references_bib_path=str(workspace.references_bib),
                research_notes_path=str(workspace.research_notes_json),
                warnings=[],
            )

        effective_words = (
            target_word_count
            if target_word_count is not None
            else (project.target_word_count if project is not None else 2500)
        )
        project_id = project.id if project is not None else ""
        topic = project.topic if project is not None else ""
        language = project.language if project is not None else "vi"

        capped_queries = cap_research_queries(queries, target_word_count=effective_words)
        if len([q for q in queries if str(q or "").strip()]) > len(capped_queries):
            msg = (
                f"Stage 3 · Capped search queries to {len(capped_queries)} "
                f"optimized queries for {effective_words:,}-word target."
            )
            logger.info("%s", msg)
            if on_progress is not None:
                on_progress(msg)

        checkpoint: Stage3Checkpoint | None = (
            None if force_restart else load_stage3_checkpoint(workspace)
        )

        # If a previous checkpoint completed cleanly for the same queries, reuse persisted artifacts.
        if (
            checkpoint is not None
            and checkpoint.completed
            and workspace.research_notes_json.is_file()
            and not candidates_override
        ):
            existing_notes = load_research_notes(workspace.research_notes_json)
            if on_progress is not None:
                on_progress(
                    f"Stage 3 · Restored {len(existing_notes)} verified academic sources from checkpoint."
                )
            return ResearchResult(
                queries=checkpoint.queries or capped_queries,
                records_added=[],
                notes=existing_notes,
                references_bib_path=str(workspace.references_bib),
                research_notes_path=str(workspace.research_notes_json),
                warnings=list(checkpoint.warnings),
            )

        warnings: list[str] = list(checkpoint.warnings) if checkpoint is not None else []
        completed_queries: list[str] = (
            list(checkpoint.completed_queries) if checkpoint is not None else []
        )
        verified_records: list[ReferenceRecord] = (
            list(checkpoint.verified_records) if checkpoint is not None else []
        )
        verified_fps: set[str] = (
            set(checkpoint.verified_fingerprints)
            if checkpoint is not None
            else {_record_fingerprint(r) for r in verified_records}
        )

        # Phase A: Gather or restore candidate pool
        if candidates_override is not None:
            candidate_pool = deduplicate_records(list(candidates_override), existing_entries=())
        elif checkpoint is not None and checkpoint.candidates:
            candidate_pool = list(checkpoint.candidates)
            if on_progress is not None:
                on_progress(
                    f"Stage 3 · Resuming verification from checkpoint "
                    f"({len(verified_fps)}/{len(candidate_pool)} academic sources processed)."
                )
        else:
            remaining_queries = [
                q for q in capped_queries if q not in set(completed_queries)
            ]
            if not remaining_queries and not capped_queries:
                existing_notes = load_research_notes(workspace.research_notes_json)
                return ResearchResult(
                    queries=[],
                    records_added=[],
                    notes=existing_notes,
                    references_bib_path=str(workspace.references_bib),
                    research_notes_path=str(workspace.research_notes_json),
                )

            fetched, newly_completed, fetch_warnings = await self._fetch_query_candidates(
                remaining_queries,
                http_client=http_client,
                semantic_scholar_api_key=semantic_scholar_api_key,
                crossref_mailto=crossref_mailto,
            )
            warnings.extend(fetch_warnings)
            for q in newly_completed:
                if q not in completed_queries:
                    completed_queries.append(q)

            existing_bib_text = (
                workspace.references_bib.read_text(encoding="utf-8")
                if workspace.references_bib.is_file()
                else ""
            )
            existing_bib_entries = parse_bibtex_entries(existing_bib_text)
            candidate_pool = deduplicate_records(
                fetched, existing_entries=existing_bib_entries
            )

        total_candidates = len(candidate_pool)
        checkpoint_state = Stage3Checkpoint(
            project_id=project_id,
            queries=capped_queries,
            completed_queries=completed_queries,
            candidates=candidate_pool,
            verified_records=verified_records,
            verified_fingerprints=sorted(verified_fps),
            processed_candidates=min(total_candidates, len(verified_fps)),
            total_candidates=total_candidates,
            batch_size=self.batch_size,
            completed=False,
            warnings=warnings,
        )
        await asyncio.to_thread(save_stage3_checkpoint, workspace, checkpoint_state)

        # Phase B: Filter & verify remaining candidates in batches of `batch_size = 5` under `Semaphore(2)`
        remaining_candidates = [
            rec for rec in candidate_pool if _record_fingerprint(rec) not in verified_fps
        ]
        batches = _chunk_sequence(remaining_candidates, self.batch_size)
        batch_sem = asyncio.Semaphore(self.max_concurrent_batches)
        state_lock = asyncio.Lock()

        newly_added_records: list[ReferenceRecord] = []
        processed_counter = len(verified_fps)

        async def _process_single_batch(
            batch_idx: int,
            batch_items: list[ReferenceRecord],
        ) -> None:
            nonlocal processed_counter
            async with batch_sem:
                if batch_verifier is not None:
                    curated = await batch_verifier(batch_items, batch_idx)
                elif self.enable_llm_curation and self.llm is not None:
                    try:
                        curated = await self._curate_batch_with_llm(
                            batch_items,
                            topic=topic,
                            language=language,
                        )
                    except Exception as exc:
                        warn = (
                            f"Stage 3 batch #{batch_idx + 1} LLM curation fallback "
                            f"({type(exc).__name__}): {exc}"
                        )
                        logger.warning("%s", warn)
                        warnings.append(warn)
                        curated = [
                            rec.model_copy(
                                update={
                                    "key_takeaways": rec.key_takeaways
                                    or extract_key_takeaways(rec.abstract)
                                }
                            )
                            for rec in batch_items
                        ]
                else:
                    curated = [
                        rec.model_copy(
                            update={
                                "key_takeaways": rec.key_takeaways
                                or extract_key_takeaways(rec.abstract)
                            }
                        )
                        for rec in batch_items
                    ]

                async with state_lock:
                    added_now = await asyncio.to_thread(
                        append_records_to_bibtex,
                        workspace.references_bib,
                        curated,
                    )
                    if added_now:
                        newly_added_records.extend(added_now)
                        new_notes = [r.to_research_note() for r in added_now]
                        await asyncio.to_thread(
                            save_research_notes,
                            workspace.research_notes_json,
                            new_notes,
                            True,
                        )
                    verified_records.extend(curated)
                    for item in batch_items:
                        verified_fps.add(_record_fingerprint(item))
                    processed_counter = min(total_candidates, len(verified_fps))

                    ckpt_update = Stage3Checkpoint(
                        project_id=project_id,
                        queries=capped_queries,
                        completed_queries=completed_queries,
                        candidates=candidate_pool,
                        verified_records=verified_records,
                        verified_fingerprints=sorted(verified_fps),
                        processed_candidates=processed_counter,
                        total_candidates=total_candidates,
                        batch_size=self.batch_size,
                        completed=False,
                        warnings=warnings,
                    )
                    await asyncio.to_thread(
                        save_stage3_checkpoint, workspace, ckpt_update
                    )

                    if on_progress is not None and total_candidates > 0:
                        on_progress(
                            f"Stage 3 · Verified {processed_counter}/{total_candidates} academic sources"
                        )

        if batches:
            batch_tasks = [
                asyncio.create_task(_process_single_batch(idx, batch))
                for idx, batch in enumerate(batches)
            ]
            outcomes = await asyncio.gather(*batch_tasks, return_exceptions=True)
            first_error = next(
                (out for out in outcomes if isinstance(out, Exception)),
                None,
            )
            if first_error is not None:
                # Preserve all batches saved to state/stage3_checkpoint.json before propagating failure.
                raise first_error

        # Mark Stage 3 checkpoint completed once every batch finishes cleanly.
        final_checkpoint = Stage3Checkpoint(
            project_id=project_id,
            queries=capped_queries,
            completed_queries=completed_queries,
            candidates=candidate_pool,
            verified_records=verified_records,
            verified_fingerprints=sorted(verified_fps),
            processed_candidates=total_candidates,
            total_candidates=total_candidates,
            batch_size=self.batch_size,
            completed=True,
            warnings=warnings,
        )
        await asyncio.to_thread(save_stage3_checkpoint, workspace, final_checkpoint)

        all_notes = await asyncio.to_thread(
            load_research_notes, workspace.research_notes_json
        )
        return ResearchResult(
            queries=capped_queries,
            records_added=newly_added_records,
            notes=all_notes,
            references_bib_path=str(workspace.references_bib),
            research_notes_path=str(workspace.research_notes_json),
            warnings=warnings,
        )
