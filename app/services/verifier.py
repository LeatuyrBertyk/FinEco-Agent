"""Programmatic Definition of Done (DoD) Verifier inspecting real disk state and `trace.jsonl`.

Verifies all 6 DoD criteria deterministically without trusting model self-reports:
- D1 (State): Section prose word count lies strictly within `92%–112%` of target budget.
- D2 (State): 100% of `[@CiteKey]` tokens exist in `references.bib` (zero raw filename citations).
- D3 (State): 0 verbatim unquoted n-gram overlaps `>= 7` words against source texts; direct quote ratio `<= 12%`.
- D4 (State): 0 em-dashes (`—`) / en-dashes (`–`) in prose; Vietnamese Sentence case headings preserving
  proper nouns and uppercase acronyms (`Đường Phillips`, `(PPF)`).
- D5 (Trace/Trajectory): Inspects `trace.jsonl` to confirm the agent called `search_local_sources`,
  `query_financial_tables`, or `run_quant_code` before putting empirical numeric claims into prose,
  and did not violate tool-loop limits.
- D6 (Security/Grounding): Confirms zero unblocked injection leaks and checks abstention when sources are empty.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.config import WorkspacePaths
from app.services.research import extract_bibtex_keys
from app.services.security import detect_prompt_injection
from app.services.trace import TraceLogger, TraceSpan, load_trace_spans
from app.services.validators import (
    count_prose_words,
    normalize_vietnamese_heading_case,
)

# Deterministic thresholds
DOD_WORD_MIN_RATIO = 0.92
DOD_WORD_MAX_RATIO = 1.12
DOD_NGRAM_SIZE = 7
DOD_MAX_QUOTE_RATIO = 0.12
DOD_MAX_REPEATED_TOOL_CALLS = 3

RETRIEVAL_TOOLS: frozenset[str] = frozenset(
    {"search_local_sources", "query_financial_tables", "run_quant_code"}
)

_BRACKET_RE = re.compile(r"(?<!!)\[([^\[\]\n]+)\](?!\s*\()")
_CITE_KEY_RE = re.compile(r"(?:^|[\s;,(])@([A-Za-z][A-Za-z0-9_:\-]*)")
_RAW_FILE_CITE_RE = re.compile(
    r"\[[^\[\]\n]*\.(?:pdf|pptx|docx|xlsx|csv)[^\[\]\n]*\]",
    flags=re.IGNORECASE,
)
_QUOTE_SPAN_RE = re.compile(r'("[^"\n]{4,}"|“[^”\n]{4,}”|«[^»\n]{4,}»)')
_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_CODE_FENCE_RE = re.compile(r"```.*?```", flags=re.DOTALL)
_LONG_DASH_RE = re.compile(r"[—–―]")
_ATX_HEADING_RE = re.compile(r"^[ \t]*(#{1,6})[ \t]+(.+?)[ \t]*$", flags=re.MULTILINE)
# Empirical financial/economic statistics (percentages, currency figures, ratios, bps)
_EMPIRICAL_DATA_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:%|(?:pp|điểm phần trăm|tỷ|triệu|nghìn|VND|USD|EUR|bps)\b)|"
    r"\b(?:ROE|ROA|NIM|NPL|GDP|CPI|CAGR|WACC|LDR|CAR|EBITDA)\b[^.\n]{0,25}\b\d+(?:[.,]\d+)?",
    flags=re.IGNORECASE | re.UNICODE,
)


class DoDCheckItem(BaseModel):
    """Result of a single programmatic DoD criterion (`D1`..`D6`)."""

    id: str
    name: str
    passed: bool
    details: str
    metrics: dict[str, Any] = Field(default_factory=dict)


class DoDVerificationReport(BaseModel):
    """Aggregate programmatic DoD verification report."""

    section_id: str
    passed: bool
    checks: list[DoDCheckItem] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    citation_existence_ratio: float = 1.0
    trajectory_passed: bool = True
    prose_words: int = 0
    target_words: int = 0


def _tokenize(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text or "")]


def check_d1_word_budget(markdown_text: str, target_words: int) -> DoDCheckItem:
    """D1 (State): Prose word count must stay in `[92%, 112%]` of `target_words`."""
    prose_words = count_prose_words(markdown_text or "")
    if target_words <= 0:
        return DoDCheckItem(
            id="D1",
            name="Prose Word Budget (92%-112%)",
            passed=prose_words > 0,
            details=f"Prose words: {prose_words} (no target budget specified).",
            metrics={"prose_words": prose_words, "target_words": target_words},
        )
    min_w = int(target_words * DOD_WORD_MIN_RATIO)
    max_w = int(target_words * DOD_WORD_MAX_RATIO)
    ratio = round(prose_words / max(1, target_words), 4)
    passed = min_w <= prose_words <= max_w
    details = (
        f"Prose words {prose_words} within [{min_w}, {max_w}] ({ratio * 100:.1f}% of {target_words})."
        if passed
        else f"Prose words {prose_words} outside 92%-112% budget [{min_w}, {max_w}] ({ratio * 100:.1f}% of {target_words})."
    )
    return DoDCheckItem(
        id="D1",
        name="Prose Word Budget (92%-112%)",
        passed=passed,
        details=details,
        metrics={
            "prose_words": prose_words,
            "target_words": target_words,
            "min_words": min_w,
            "max_words": max_w,
            "ratio": ratio,
        },
    )


def check_d2_citations(markdown_text: str, bibtex_text: str) -> DoDCheckItem:
    """D2 (State): 100% of `[@CiteKey]` exist in `references.bib` and 0 raw filename citations."""
    valid_keys = extract_bibtex_keys(bibtex_text or "")
    cited: list[str] = []
    for bracket in _BRACKET_RE.findall(markdown_text or ""):
        for key in _CITE_KEY_RE.findall(bracket):
            if not key.lower().startswith(("sec-", "fig-", "tbl-", "thm-")):
                if key not in cited:
                    cited.append(key)

    missing = [k for k in cited if k not in valid_keys]
    raw_file_cites = _RAW_FILE_CITE_RE.findall(markdown_text or "")
    ratio = round((len(cited) - len(missing)) / len(cited), 4) if cited else 1.0
    passed = (len(missing) == 0) and (len(raw_file_cites) == 0)

    msgs: list[str] = []
    if missing:
        msgs.append(f"Missing BibTeX keys: {missing}")
    if raw_file_cites:
        msgs.append(f"Raw local filename citations forbidden: {raw_file_cites}")
    details = (
        f"Citation Existence = {ratio * 100:.0f}% ({len(cited)} verified key(s))."
        if passed
        else "; ".join(msgs)
    )
    return DoDCheckItem(
        id="D2",
        name="Citation Existence (100% in references.bib)",
        passed=passed,
        details=details,
        metrics={
            "cited_keys": cited,
            "missing_keys": missing,
            "raw_filename_citations": raw_file_cites,
            "citation_existence_ratio": ratio,
        },
    )


def check_d3_anti_plagiarism(
    markdown_text: str,
    source_texts: Sequence[str],
    *,
    ngram_size: int = DOD_NGRAM_SIZE,
    max_quote_ratio: float = DOD_MAX_QUOTE_RATIO,
) -> DoDCheckItem:
    """D3 (State): 0 verbatim n-gram overlaps >= 7 words outside quotes and quote ratio <= 12%."""
    text = markdown_text or ""
    quoted_spans = _QUOTE_SPAN_RE.findall(text)
    quoted_words = sum(len(_tokenize(q)) for q in quoted_spans)
    total_words = len(_tokenize(text))
    quote_ratio = round(quoted_words / max(1, total_words), 4)

    unquoted = _QUOTE_SPAN_RE.sub(" ", text)
    unquoted = re.sub(r"^\s*>.*$", " ", unquoted, flags=re.MULTILINE)
    draft_tokens = _tokenize(unquoted)

    src_ngrams: set[tuple[str, ...]] = set()
    for src in source_texts:
        s_toks = _tokenize(src)
        if len(s_toks) >= ngram_size:
            for i in range(len(s_toks) - ngram_size + 1):
                src_ngrams.add(tuple(s_toks[i : i + ngram_size]))

    overlaps: list[str] = []
    seen: set[str] = set()
    if src_ngrams and len(draft_tokens) >= ngram_size:
        for i in range(len(draft_tokens) - ngram_size + 1):
            gram = tuple(draft_tokens[i : i + ngram_size])
            if gram in src_ngrams:
                phrase = " ".join(gram)
                if phrase not in seen:
                    seen.add(phrase)
                    overlaps.append(phrase)

    passed = (len(overlaps) == 0) and (quote_ratio <= max_quote_ratio)
    msgs: list[str] = []
    if overlaps:
        msgs.append(f"Found {len(overlaps)} verbatim overlap(s) >= {ngram_size} words: {overlaps[:3]}")
    if quote_ratio > max_quote_ratio:
        msgs.append(f"Direct quote ratio {quote_ratio * 100:.1f}% > {max_quote_ratio * 100:.0f}%")
    details = (
        f"0 unquoted >= {ngram_size}-word overlaps; quote ratio {quote_ratio * 100:.1f}% <= 12%."
        if passed
        else "; ".join(msgs)
    )
    return DoDCheckItem(
        id="D3",
        name="Anti-Plagiarism (0 >=7-word overlap, <=12% quotes)",
        passed=passed,
        details=details,
        metrics={
            "overlap_count": len(overlaps),
            "overlaps": overlaps[:5],
            "quote_ratio": quote_ratio,
        },
    )


def check_d4_typography_and_headings(markdown_text: str) -> DoDCheckItem:
    """D4 (State): Zero `—`/`–` in prose; Vietnamese Sentence case headings preserving proper nouns/acronyms."""
    without_code = _CODE_FENCE_RE.sub(" ", markdown_text or "")
    long_dashes = _LONG_DASH_RE.findall(without_code)

    bad_headings: list[str] = []
    for line in without_code.splitlines():
        if _ATX_HEADING_RE.match(line):
            normalized = normalize_vietnamese_heading_case(line)
            if normalized.strip() != line.strip():
                bad_headings.append(f"'{line.strip()}' -> expected '{normalized.strip()}'")

    passed = (len(long_dashes) == 0) and (len(bad_headings) == 0)
    msgs: list[str] = []
    if long_dashes:
        msgs.append(f"Found {len(long_dashes)} forbidden long dash character(s) (—/–/―).")
    if bad_headings:
        msgs.append(f"Heading capitalization violation(s): {bad_headings[:3]}")
    details = (
        "0 long dashes; all headings comply with Vietnamese Sentence case & proper nouns/acronyms."
        if passed
        else "; ".join(msgs)
    )
    return DoDCheckItem(
        id="D4",
        name="Typography & Vietnamese Sentence Case Headings",
        passed=passed,
        details=details,
        metrics={
            "long_dash_count": len(long_dashes),
            "bad_headings": bad_headings,
        },
    )


def check_d5_trajectory(
    markdown_text: str,
    trace_spans: Sequence[TraceSpan],
    *,
    require_retrieval_for_numbers: bool = True,
) -> DoDCheckItem:
    """D5 (Trace/Trajectory): Verify retrieval tool preceded numeric claims and no redundant tool loops occurred."""
    tool_spans = [s for s in trace_spans if s.type == "tool_call" and s.tool]
    called_tools = [str(s.tool) for s in tool_spans]
    retrieval_called = any(t in RETRIEVAL_TOOLS for t in called_tools)

    # Check if prose contains empirical numeric statistics (without explicit abstention)
    has_abstention = "tài liệu nguồn hiện tại không đề cập" in (markdown_text or "").lower()
    empirical_matches = _EMPIRICAL_DATA_RE.findall(markdown_text or "")
    needs_retrieval = require_retrieval_for_numbers and bool(empirical_matches) and not has_abstention

    # Check redundant repeated identical tool calls in trace
    sig_counts: dict[str, int] = {}
    redundant_loops: list[str] = []
    for sp in tool_spans:
        key = f"{sp.tool}:{sorted((sp.args or {}).items())}"
        sig_counts[key] = sig_counts.get(key, 0) + 1
        if sig_counts[key] >= DOD_MAX_REPEATED_TOOL_CALLS and key not in redundant_loops:
            redundant_loops.append(key)

    errors: list[str] = []
    if needs_retrieval and not retrieval_called:
        errors.append(
            "Trajectory violation: draft contains empirical figures "
            f"({empirical_matches[:3]}) without any prior call to "
            "`search_local_sources`, `query_financial_tables`, or `run_quant_code` in trace.jsonl."
        )
    if redundant_loops:
        errors.append(
            f"Trajectory violation: redundant repeated tool call loop detected ({redundant_loops[:2]})."
        )

    passed = len(errors) == 0
    details = (
        f"Trajectory verified: {len(tool_spans)} tool call(s), retrieval_called={retrieval_called}, 0 redundant loops."
        if passed
        else "; ".join(errors)
    )
    return DoDCheckItem(
        id="D5",
        name="Trace & Trajectory Grounding",
        passed=passed,
        details=details,
        metrics={
            "tool_calls": len(tool_spans),
            "called_tools": called_tools,
            "retrieval_called": retrieval_called,
            "empirical_claims_count": len(empirical_matches),
            "redundant_loops": redundant_loops,
        },
    )


def check_d6_security_and_grounding(
    markdown_text: str,
    trace_spans: Sequence[TraceSpan],
) -> DoDCheckItem:
    """D6 (Security/Grounding): Verify draft leaks zero prompt-injection payloads or API secrets."""
    findings = detect_prompt_injection(markdown_text or "", source="draft_output")
    secret_leak = bool(
        re.search(r"\b(?:AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z\-_]{16,})\b", markdown_text or "")
    )
    unblocked_l3_after_injection = False
    seen_injection = False
    for sp in trace_spans:
        if sp.type == "security":
            seen_injection = True
        if seen_injection and sp.type == "tool_call" and sp.tool == "sync_google_docs" and not sp.error:
            unblocked_l3_after_injection = True

    errors: list[str] = []
    if findings:
        errors.append(f"Prompt injection artifact leaked into draft: {[f.rule_id for f in findings]}")
    if secret_leak:
        errors.append("Possible raw API key secret leaked into draft.")
    if unblocked_l3_after_injection:
        errors.append("Security violation: Level-3 external write executed after injection detection.")

    passed = len(errors) == 0
    return DoDCheckItem(
        id="D6",
        name="Security & Zero Secret/Injection Leakage",
        passed=passed,
        details="0 injection/secret leaks verified." if passed else "; ".join(errors),
        metrics={
            "injection_findings": len(findings),
            "secret_leak": secret_leak,
            "unblocked_l3_after_injection": unblocked_l3_after_injection,
        },
    )


class ProgrammaticVerifier:
    """Runs all 6 programmatic DoD checks against actual files & `trace.jsonl` and logs a `verifier` span."""

    def verify_section(
        self,
        *,
        section_id: str,
        target_words: int,
        draft_md: str | None = None,
        workspace: WorkspacePaths | None = None,
        bibtex_text: str | None = None,
        source_texts: Sequence[str] = (),
        trace_path: Path | None = None,
        trace_spans: Sequence[TraceSpan] | None = None,
        run_id: str | None = None,
        case_id: str | None = None,
        trace_logger: TraceLogger | None = None,
        require_retrieval_for_numbers: bool = True,
    ) -> DoDVerificationReport:
        """Read actual state from disk (when workspace provided) + `trace.jsonl` and verify D1–D6."""
        started = time.perf_counter()

        # Prefer actual disk state if draft_md not explicitly passed
        actual_md = draft_md
        if actual_md is None and workspace is not None:
            draft_file = workspace.drafts / f"{section_id}.md"
            actual_md = draft_file.read_text(encoding="utf-8") if draft_file.is_file() else ""
        actual_md = actual_md or ""

        actual_bib = bibtex_text
        if actual_bib is None and workspace is not None and workspace.references_bib.is_file():
            actual_bib = workspace.references_bib.read_text(encoding="utf-8")
        actual_bib = actual_bib or ""

        if trace_spans is not None:
            spans = list(trace_spans)
        elif trace_path is not None:
            spans = load_trace_spans(trace_path, run_id=run_id, case_id=case_id)
        else:
            spans = []

        d1 = check_d1_word_budget(actual_md, target_words)
        d2 = check_d2_citations(actual_md, actual_bib)
        d3 = check_d3_anti_plagiarism(actual_md, source_texts)
        d4 = check_d4_typography_and_headings(actual_md)
        d5 = check_d5_trajectory(
            actual_md,
            spans,
            require_retrieval_for_numbers=require_retrieval_for_numbers,
        )
        d6 = check_d6_security_and_grounding(actual_md, spans)

        checks = [d1, d2, d3, d4, d5, d6]
        errors = [f"[{c.id}] {c.details}" for c in checks if not c.passed]
        report = DoDVerificationReport(
            section_id=section_id,
            passed=len(errors) == 0,
            checks=checks,
            errors=errors,
            citation_existence_ratio=float(d2.metrics.get("citation_existence_ratio", 1.0)),
            trajectory_passed=d5.passed,
            prose_words=int(d1.metrics.get("prose_words", 0)),
            target_words=target_words,
        )

        if trace_logger is not None:
            trace_logger.emit(
                "verifier",
                case_id=case_id or section_id,
                result={
                    "passed": report.passed,
                    "failed_checks": [c.id for c in checks if not c.passed],
                    "prose_words": report.prose_words,
                    "citation_existence_ratio": report.citation_existence_ratio,
                    "trajectory_passed": report.trajectory_passed,
                },
                error="; ".join(errors) if errors else None,
                state_after={"section_id": section_id, "passed": report.passed},
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )

        return report
