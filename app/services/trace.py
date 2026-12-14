"""Structured JSONL Trace & Audit Logger (`runs/<project_id>/trace.jsonl` & `audit.jsonl`).

Records every agentic harness span (`model_call`, `tool_call`, `verifier`, `approval_gate`,
`compaction`, `security`) with deterministic redaction of secrets/PII, plus fast summary
aggregators for UI Observability and Trajectory Verification (DoD D5).
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.services.security import redact_secrets_and_pii

TraceEventType = Literal[
    "model_call",
    "tool_call",
    "verifier",
    "approval_gate",
    "compaction",
    "security",
]

DEFAULT_VERSIONS: dict[str, str] = {
    "harness": "finecon-agentic-v1",
    "schema": "jsonl-trace-1.0",
}


class TraceSpan(BaseModel):
    """Canonical single-line JSONL span schema for `runs/<project_id>/trace.jsonl`."""

    run_id: str
    case_id: str = ""
    seq: int
    ts: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    type: TraceEventType
    tool: str | None = None
    args: dict[str, Any] | None = None
    result: Any = None
    error: str | None = None
    state_before: dict[str, Any] = Field(default_factory=dict)
    state_after: dict[str, Any] = Field(default_factory=dict)
    tokens_in: int = 0
    tokens_out: int = 0
    cached_tokens: int = 0
    versions: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_VERSIONS))
    duration_ms: float = 0.0


def get_project_run_dir(runs_dir: Path, project_id: str) -> Path:
    """Return `runs/<project_id>/` directory path."""
    safe_id = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in project_id) or "default"
    return runs_dir / safe_id


def get_trace_path(runs_dir: Path, project_id: str) -> Path:
    """Return `runs/<project_id>/trace.jsonl`."""
    return get_project_run_dir(runs_dir, project_id) / "trace.jsonl"


def get_audit_path(runs_dir: Path, project_id: str) -> Path:
    """Return `runs/<project_id>/audit.jsonl`."""
    return get_project_run_dir(runs_dir, project_id) / "audit.jsonl"


class TraceLogger:
    """Append-only JSONL span logger with automatic secret & PII redaction."""

    def __init__(
        self,
        *,
        project_id: str,
        runs_dir: Path,
        run_id: str | None = None,
        case_id: str = "",
        versions: dict[str, str] | None = None,
    ) -> None:
        self.project_id = project_id
        self.runs_dir = Path(runs_dir)
        self.run_id = run_id or f"run-{uuid.uuid4().hex[:10]}"
        self.case_id = case_id
        self.versions = {**DEFAULT_VERSIONS, **(versions or {})}
        self.trace_path = get_trace_path(self.runs_dir, project_id)
        self.audit_path = get_audit_path(self.runs_dir, project_id)
        self._seq = 0

    def emit(
        self,
        event_type: TraceEventType,
        *,
        tool: str | None = None,
        args: dict[str, Any] | None = None,
        result: Any = None,
        error: str | None = None,
        state_before: dict[str, Any] | None = None,
        state_after: dict[str, Any] | None = None,
        tokens_in: int = 0,
        tokens_out: int = 0,
        cached_tokens: int = 0,
        duration_ms: float = 0.0,
        case_id: str | None = None,
    ) -> TraceSpan:
        """Append one redacted `TraceSpan` JSON line to `trace.jsonl`."""
        self._seq += 1
        span = TraceSpan(
            run_id=self.run_id,
            case_id=case_id if case_id is not None else self.case_id,
            seq=self._seq,
            type=event_type,
            tool=tool,
            args=redact_secrets_and_pii(args) if args is not None else None,
            result=redact_secrets_and_pii(result) if result is not None else None,
            error=redact_secrets_and_pii(error) if error is not None else None,
            state_before=redact_secrets_and_pii(state_before or {}),
            state_after=redact_secrets_and_pii(state_after or {}),
            tokens_in=max(0, int(tokens_in)),
            tokens_out=max(0, int(tokens_out)),
            cached_tokens=max(0, int(cached_tokens)),
            versions=dict(self.versions),
            duration_ms=round(max(0.0, float(duration_ms)), 2),
        )
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(span.model_dump_json() + "\n")
        return span

    def emit_audit(self, event_type: str, details: dict[str, Any]) -> None:
        """Append a redacted security/approval event line to `audit.jsonl`."""
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "case_id": self.case_id,
            "project_id": self.project_id,
            "event_type": event_type,
            "details": redact_secrets_and_pii(details),
        }
        with self.audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_trace_spans(
    trace_path: Path,
    *,
    run_id: str | None = None,
    case_id: str | None = None,
) -> list[TraceSpan]:
    """Read and parse `trace.jsonl` spans, optionally filtered by `run_id` or `case_id`."""
    if not trace_path.is_file():
        return []
    spans: list[TraceSpan] = []
    for raw_line in trace_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            span = TraceSpan.model_validate_json(line)
        except Exception:
            continue
        if run_id and span.run_id != run_id:
            continue
        if case_id and span.case_id != case_id:
            continue
        spans.append(span)
    return spans


def load_audit_events(audit_path: Path) -> list[dict[str, Any]]:
    """Read and parse `audit.jsonl` records."""
    if not audit_path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for raw_line in audit_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                events.append(parsed)
        except Exception:
            continue
    return events


def summarize_project_observability(
    *,
    runs_dir: Path,
    project_id: str,
    pending_approvals_count: int = 0,
) -> dict[str, Any]:
    """Aggregate compact observability metrics directly from `trace.jsonl` & `audit.jsonl` for the UI."""
    trace_path = get_trace_path(runs_dir, project_id)
    audit_path = get_audit_path(runs_dir, project_id)
    spans = load_trace_spans(trace_path)
    audit_events = load_audit_events(audit_path)

    total_tokens_in = 0
    total_tokens_out = 0
    total_cached_tokens = 0
    tool_calls = 0
    tool_errors = 0
    model_calls = 0
    verifier_runs = 0
    verifier_blocks = 0
    verifier_self_repairs = 0
    compactions = 0
    approval_gates = 0
    injection_blocks = 0

    verifier_failed_sections: set[str] = set()
    recent_spans: list[dict[str, Any]] = []
    peak_context_tokens = 0
    by_case: dict[str, dict[str, int]] = {}

    for span in spans:
        total_tokens_in += span.tokens_in
        total_tokens_out += span.tokens_out
        total_cached_tokens += span.cached_tokens

        case_key = span.case_id or "global"
        cstats = by_case.setdefault(
            case_key,
            {
                "model_calls": 0,
                "tool_calls": 0,
                "tokens_in": 0,
                "tokens_out": 0,
                "peak_context_tokens": 0,
            },
        )
        cstats["tokens_in"] += span.tokens_in
        cstats["tokens_out"] += span.tokens_out

        if span.type == "model_call":
            model_calls += 1
            cstats["model_calls"] += 1
            if span.tokens_in > peak_context_tokens:
                peak_context_tokens = span.tokens_in
            if span.tokens_in > cstats["peak_context_tokens"]:
                cstats["peak_context_tokens"] = span.tokens_in
        elif span.type == "tool_call":
            tool_calls += 1
            cstats["tool_calls"] += 1
            if span.error:
                tool_errors += 1
        elif span.type == "compaction":
            compactions += 1
        elif span.type == "approval_gate":
            approval_gates += 1
        elif span.type == "security":
            if span.error or (
                isinstance(span.result, dict) and span.result.get("injection_blocked")
            ):
                injection_blocks += 1
        elif span.type == "verifier":
            verifier_runs += 1
            sec_key = span.case_id or (
                span.state_after.get("section_id")
                if isinstance(span.state_after, dict)
                else ""
            )
            passed = (
                bool(span.result.get("passed"))
                if isinstance(span.result, dict)
                else (span.error is None)
            )
            if not passed:
                verifier_blocks += 1
                if sec_key:
                    verifier_failed_sections.add(str(sec_key))
            elif sec_key and str(sec_key) in verifier_failed_sections:
                verifier_self_repairs += 1
                verifier_failed_sections.discard(str(sec_key))

    for ev in audit_events:
        etype = str(ev.get("event_type", ""))
        if etype in {
            "prompt_injection_detected",
            "user_prompt_injection_detected",
            "injection_tool_blocked",
        }:
            injection_blocks += 1

    for span in spans[-15:]:
        recent_spans.append(
            {
                "seq": span.seq,
                "ts": span.ts,
                "type": span.type,
                "tool": span.tool,
                "error": span.error,
                "tokens_in": span.tokens_in,
                "tokens_out": span.tokens_out,
                "cached_tokens": span.cached_tokens,
                "duration_ms": span.duration_ms,
            }
        )

    total_tokens = total_tokens_in + total_tokens_out
    cache_hit_ratio = (
        round((total_cached_tokens / total_tokens_in) * 100.0, 1)
        if total_tokens_in > 0
        else 0.0
    )

    return {
        "project_id": project_id,
        "trace_path": str(trace_path),
        "audit_path": str(audit_path),
        "total_spans": len(spans),
        "model_calls": model_calls,
        "total_tokens": total_tokens,
        "tokens_in": total_tokens_in,
        "tokens_out": total_tokens_out,
        "cached_tokens": total_cached_tokens,
        "peak_context_tokens": peak_context_tokens,
        "cache_hit_ratio_pct": cache_hit_ratio,
        "by_case": by_case,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "verifier_runs": verifier_runs,
        "verifier_blocks": verifier_blocks,
        "verifier_self_repairs": verifier_self_repairs,
        "compactions": compactions,
        "injection_blocks": injection_blocks,
        "approval_gates": approval_gates,
        "pending_approvals": pending_approvals_count,
        "recent_spans": list(reversed(recent_spans)),
    }
