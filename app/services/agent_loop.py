"""Bounded ReAct AgentLoop with Hard Budgets, Loop Detector, Selective Compaction & JSONL Tracing.

Implements Part 1.2 of the Agentic Engineering architecture (`Agent = Model + Harness`):
1. Hard Budgets (enforced deterministically in Python code after every iteration):
   - `max_steps = 8`
   - `max_tokens_per_section = 25000`
   - `max_seconds = 120.0`
   - `max_cost_usd = 0.50`
2. Loop Detector (3 failure-mode breakers):
   - (a) Repeated `(tool_name, canonical_args)` call within a 3-step window (or 3 times total);
   - (b) Identical `observation` received 2 consecutive times;
   - (c) No measurable progress (no new findings, cite keys, or draft update) after 3 steps.
3. Tool Hallucination Prevention:
   - Strictly validates tool name against `ToolRegistry.allowlist` and arguments via Pydantic;
     returns structured error + `hint` so the model self-corrects without crashing.
4. Prompt Caching + Selective Compaction:
   - Uses `PromptCacheBuilder` (Static Prefix / Dynamic Suffix) and records `cached_tokens`.
   - Truncates tool observations to <= 1,200 chars; compacts history > 6,000 tokens into
     a `StructuredCheckpoint` JSON preserving verified numbers and cite keys.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.services.agent_tools import (
    ErrorCategory,
    ToolRegistry,
    ToolResult,
    canonical_args_hash,
)
from app.services.memory_manager import (
    COMPACTION_TOKEN_THRESHOLD,
    MAX_OBSERVATION_CHARS,
    PromptCacheBuilder,
    StructuredCheckpoint,
    compact_history_to_checkpoint,
    estimate_messages_tokens,
    estimate_tokens,
    truncate_observation,
)
from app.services.trace import TraceLogger

# Default Hard Execution Budgets
DEFAULT_MAX_STEPS = 8
DEFAULT_MAX_TOKENS_PER_SECTION = 25_000
DEFAULT_MAX_SECONDS = 120.0
DEFAULT_MAX_COST_USD = 0.50

# Approximate blended cost per 1K tokens (used for hard cost ceiling enforcement)
DEFAULT_COST_PER_1K_INPUT_USD = 0.0005
DEFAULT_COST_PER_1K_OUTPUT_USD = 0.0015
DEFAULT_COST_PER_1K_CACHED_USD = 0.000125

StopReason = Literal[
    "completed",
    "max_steps_reached",
    "max_tokens_reached",
    "max_seconds_reached",
    "max_cost_reached",
    "loop_detected_repeated_tool",
    "loop_detected_identical_observation",
    "loop_detected_no_progress",
    "approval_gate_interrupt",
    "auth_permission_halt",
    "model_error",
]


class AgentBudget(BaseModel):
    """Hard deterministic execution limits enforced by the Harness."""

    max_steps: int = Field(default=DEFAULT_MAX_STEPS, ge=1, le=50)
    max_tokens_per_section: int = Field(default=DEFAULT_MAX_TOKENS_PER_SECTION, ge=500)
    max_seconds: float = Field(default=DEFAULT_MAX_SECONDS, gt=0.1)
    max_cost_usd: float = Field(default=DEFAULT_MAX_COST_USD, gt=0.0)
    compaction_token_threshold: int = Field(default=COMPACTION_TOKEN_THRESHOLD, ge=500)
    max_observation_chars: int = Field(default=MAX_OBSERVATION_CHARS, ge=120)


class AgentAction(BaseModel):
    """Structured decision emitted by the model at each ReAct turn."""

    thought: str = ""
    action_type: Literal["tool_call", "final_answer"] = "final_answer"
    tool_name: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)
    final_content: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    cached_tokens: int = 0


class AgentStepRecord(BaseModel):
    """Compact step record returned inside `AgentLoopResult` for inspection."""

    step: int
    action_type: str
    tool_name: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)
    tool_ok: bool | None = None
    observation_preview: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    cached_tokens: int = 0


class AgentLoopResult(BaseModel):
    """Outcome of running `AgentLoop.run()` for one section or task."""

    completed: bool
    stop_reason: StopReason
    final_content: str = ""
    steps_executed: int = 0
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    total_cached_tokens: int = 0
    estimated_cost_usd: float = 0.0
    elapsed_seconds: float = 0.0
    compactions_performed: int = 0
    checkpoint: StructuredCheckpoint | None = None
    pending_approval_ticket: dict[str, Any] | None = None
    tools_called: list[str] = Field(default_factory=list)
    steps: list[AgentStepRecord] = Field(default_factory=list)
    warning_message: str = ""


ModelStepFn = Callable[
    [str, str, int],
    AgentAction | dict[str, Any] | Awaitable[AgentAction | dict[str, Any]],
]

_CITE_RE = re.compile(r"\[@([A-Za-z][A-Za-z0-9_:\-]*)")
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?")


class LoopDetector:
    """Detects 3 agentic failure loops: repeated `(tool, args)`, identical consecutive observations, or no progress."""

    def __init__(
        self,
        *,
        tool_window: int = 3,
        max_identical_tool_calls: int = 3,
        max_consecutive_same_obs: int = 2,
        max_stagnant_steps: int = 3,
    ) -> None:
        self.tool_window = max(2, int(tool_window))
        self.max_identical_tool_calls = max(2, int(max_identical_tool_calls))
        self.max_consecutive_same_obs = max(2, int(max_consecutive_same_obs))
        self.max_stagnant_steps = max(2, int(max_stagnant_steps))

        self._recent_tool_sigs: deque[str] = deque(maxlen=self.tool_window)
        self._tool_sig_counts: dict[str, int] = {}
        self._last_obs_hash: str | None = None
        self._consecutive_same_obs: int = 0
        self._known_progress_tokens: set[str] = set()
        self._stagnant_steps: int = 0

    def record_tool_call(self, tool_name: str, args: dict[str, Any]) -> StopReason | None:
        """Record a `(tool_name, args)` pair and check Condition (a): repeated call in 3-step window / 3 times."""
        sig = canonical_args_hash(tool_name, args)
        prior_in_window = sum(1 for item in self._recent_tool_sigs if item == sig)
        self._recent_tool_sigs.append(sig)
        self._tool_sig_counts[sig] = self._tool_sig_counts.get(sig, 0) + 1

        # Trigger if called 3 times in a 3-step window OR 3 identical calls overall
        if self._tool_sig_counts[sig] >= self.max_identical_tool_calls:
            return "loop_detected_repeated_tool"
        if prior_in_window >= (self.tool_window - 1):
            return "loop_detected_repeated_tool"
        return None

    def record_observation(self, observation_text: str, *, ok: bool) -> StopReason | None:
        """Record an observation and check Condition (b) identical obs 2x consecutively & (c) 3 stagnant steps."""
        normalized = " ".join((observation_text or "").split()).strip()
        obs_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()

        if self._last_obs_hash is not None and obs_hash == self._last_obs_hash:
            self._consecutive_same_obs += 1
        else:
            self._last_obs_hash = obs_hash
            self._consecutive_same_obs = 1

        if self._consecutive_same_obs >= self.max_consecutive_same_obs:
            return "loop_detected_identical_observation"

        # Measure progress via newly discovered cite keys, numeric tokens, or successful non-duplicate data hashes
        new_tokens: set[str] = set()
        if ok:
            new_tokens.update(f"cite:{k}" for k in _CITE_RE.findall(normalized))
            new_tokens.update(f"num:{n}" for n in _NUM_RE.findall(normalized)[:25])
            if normalized and f"obs:{obs_hash[:12]}" not in self._known_progress_tokens:
                # Only count observation itself as progress if it is not an empty/abstain/error payload
                low = normalized.lower()
                if '"abstain":true' not in low and '"count":0' not in low and '"results":[]' not in low:
                    new_tokens.add(f"obs:{obs_hash[:12]}")

        unseen = new_tokens - self._known_progress_tokens
        if unseen:
            self._known_progress_tokens.update(unseen)
            self._stagnant_steps = 0
        else:
            self._stagnant_steps += 1
            if self._stagnant_steps >= self.max_stagnant_steps:
                return "loop_detected_no_progress"

        return None


def _estimate_cost_usd(tokens_in: int, tokens_out: int, cached_tokens: int) -> float:
    billable_in = max(0, tokens_in - cached_tokens)
    cost = (
        (billable_in / 1000.0) * DEFAULT_COST_PER_1K_INPUT_USD
        + (cached_tokens / 1000.0) * DEFAULT_COST_PER_1K_CACHED_USD
        + (tokens_out / 1000.0) * DEFAULT_COST_PER_1K_OUTPUT_USD
    )
    return round(cost, 6)


class AgentLoop:
    """Bounded ReAct harness executing `(Model + Tools + Memory + Security + Tracing)` for one section."""

    def __init__(
        self,
        *,
        tool_registry: ToolRegistry,
        trace_logger: TraceLogger | None = None,
        budget: AgentBudget | None = None,
        prompt_cache_builder: PromptCacheBuilder | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.tool_registry = tool_registry
        self.trace_logger = trace_logger
        self.budget = budget or AgentBudget()
        self.prompt_cache = prompt_cache_builder or PromptCacheBuilder()
        self._clock = clock_fn

    async def run(
        self,
        *,
        goal: str,
        system_rules: str,
        model_step_fn: ModelStepFn,
        agents_md_text: str = "",
        retrieved_memory: Sequence[str] = (),
        constraints: Sequence[str] = (),
        initial_history: Sequence[dict[str, Any]] = (),
        case_id: str = "",
    ) -> AgentLoopResult:
        """Execute bounded ReAct loop until `final_answer` or any deterministic stopping guard fires."""
        started = self._clock()
        history: list[dict[str, Any]] = [dict(m) for m in initial_history]
        checkpoint: StructuredCheckpoint | None = None
        compactions_performed = 0

        detector = LoopDetector(
            tool_window=3,
            max_identical_tool_calls=3,
            max_consecutive_same_obs=2,
            max_stagnant_steps=3,
        )

        tool_schemas = self.tool_registry.export_prompt_schemas()
        steps_records: list[AgentStepRecord] = []
        tools_called: list[str] = []
        total_tokens_in = 0
        total_tokens_out = 0
        total_cached_tokens = 0
        estimated_cost = 0.0

        def _make_result(
            *,
            completed: bool,
            stop_reason: StopReason,
            final_content: str = "",
            warning: str = "",
            pending_ticket: dict[str, Any] | None = None,
        ) -> AgentLoopResult:
            return AgentLoopResult(
                completed=completed,
                stop_reason=stop_reason,
                final_content=final_content,
                steps_executed=len(steps_records),
                total_tokens_in=total_tokens_in,
                total_tokens_out=total_tokens_out,
                total_cached_tokens=total_cached_tokens,
                estimated_cost_usd=round(estimated_cost, 6),
                elapsed_seconds=round(max(0.0, self._clock() - started), 3),
                compactions_performed=compactions_performed,
                checkpoint=checkpoint,
                pending_approval_ticket=pending_ticket,
                tools_called=tools_called,
                steps=steps_records,
                warning_message=warning,
            )

        for step_idx in range(1, self.budget.max_steps + 1):
            # Pre-step Hard Wall-Clock Budget Check
            elapsed = self._clock() - started
            if elapsed >= self.budget.max_seconds:
                return _make_result(
                    completed=False,
                    stop_reason="max_seconds_reached",
                    warning=f"Stopped: exceeded hard wall-clock budget ({self.budget.max_seconds}s).",
                )

            # Selective Compaction when section history exceeds 6,000 tokens
            if estimate_messages_tokens(history) > self.budget.compaction_token_threshold:
                comp_t0 = time.perf_counter()
                checkpoint, history = compact_history_to_checkpoint(
                    goal=goal,
                    constraints=constraints,
                    history=history,
                    current_state=f"step_{step_idx}",
                    next_action="continue_with_verified_findings",
                    existing_checkpoint=checkpoint,
                )
                compactions_performed += 1
                if self.trace_logger is not None:
                    self.trace_logger.emit(
                        "compaction",
                        case_id=case_id,
                        state_before={"tokens": checkpoint.tokens_before},
                        state_after={
                            "tokens": checkpoint.tokens_after,
                            "verified_findings": len(checkpoint.verified_findings),
                            "used_cite_keys": len(checkpoint.used_cite_keys),
                        },
                        duration_ms=(time.perf_counter() - comp_t0) * 1000.0,
                    )

            # Build Prompt-Cache-Friendly Static Prefix + Dynamic Suffix
            prompt_pkg = self.prompt_cache.build_prompt(
                system_rules=system_rules,
                agents_md_text=agents_md_text,
                tool_schemas=tool_schemas,
                retrieved_memory=retrieved_memory,
                section_goal=goal,
                checkpoint=checkpoint,
                tool_history=history,
            )

            # Model Invocation
            model_t0 = time.perf_counter()
            state_before = {
                "step": step_idx,
                "tools_called_count": len(tools_called),
                "history_turns": len(history),
            }
            try:
                raw_action = model_step_fn(
                    prompt_pkg.static_prefix, prompt_pkg.dynamic_suffix, step_idx
                )
                if inspect.isawaitable(raw_action):
                    raw_action = await raw_action
                action = (
                    raw_action
                    if isinstance(raw_action, AgentAction)
                    else AgentAction.model_validate(raw_action)
                )
            except Exception as exc:
                if self.trace_logger is not None:
                    self.trace_logger.emit(
                        "model_call",
                        case_id=case_id,
                        error=str(exc),
                        state_before=state_before,
                        state_after={"step": step_idx, "error": True},
                        duration_ms=(time.perf_counter() - model_t0) * 1000.0,
                    )
                return _make_result(
                    completed=False,
                    stop_reason="model_error",
                    warning=f"Model step failed cleanly: {exc}",
                )

            step_in = action.tokens_in or (prompt_pkg.prefix_tokens + prompt_pkg.suffix_tokens)
            step_out = action.tokens_out or estimate_tokens(
                action.final_content or json.dumps(action.tool_args, ensure_ascii=False)
            )
            step_cached = action.cached_tokens or prompt_pkg.estimated_cached_tokens
            total_tokens_in += step_in
            total_tokens_out += step_out
            total_cached_tokens += step_cached
            estimated_cost += _estimate_cost_usd(step_in, step_out, step_cached)

            if self.trace_logger is not None:
                self.trace_logger.emit(
                    "model_call",
                    case_id=case_id,
                    tool=action.tool_name,
                    args=action.tool_args if action.action_type == "tool_call" else None,
                    result={"action_type": action.action_type, "thought": action.thought[:200]},
                    state_before=state_before,
                    state_after={
                        "step": step_idx,
                        "action_type": action.action_type,
                        "total_tokens": total_tokens_in + total_tokens_out,
                    },
                    tokens_in=step_in,
                    tokens_out=step_out,
                    cached_tokens=step_cached,
                    duration_ms=(time.perf_counter() - model_t0) * 1000.0,
                )

            # Final answer path
            if action.action_type == "final_answer":
                steps_records.append(
                    AgentStepRecord(
                        step=step_idx,
                        action_type="final_answer",
                        tokens_in=step_in,
                        tokens_out=step_out,
                        cached_tokens=step_cached,
                    )
                )
                return _make_result(
                    completed=True,
                    stop_reason="completed",
                    final_content=action.final_content,
                )

            # Tool call path
            tool_name = (action.tool_name or "").strip()
            tool_args = dict(action.tool_args or {})

            # Loop Detector (a): check repeated `(tool_name, args)` before executing
            repeat_stop = detector.record_tool_call(tool_name, tool_args)
            if repeat_stop is not None:
                steps_records.append(
                    AgentStepRecord(
                        step=step_idx,
                        action_type="tool_call",
                        tool_name=tool_name,
                        tool_args=tool_args,
                        tool_ok=False,
                        observation_preview="LoopDetector halted repeated (tool, args) call.",
                        tokens_in=step_in,
                        tokens_out=step_out,
                        cached_tokens=step_cached,
                    )
                )
                if self.trace_logger is not None:
                    self.trace_logger.emit(
                        "verifier",
                        case_id=case_id,
                        tool=tool_name,
                        args=tool_args,
                        error=f"LoopDetector triggered: {repeat_stop}",
                        result={"passed": False, "stop_reason": repeat_stop},
                    )
                return _make_result(
                    completed=False,
                    stop_reason=repeat_stop,
                    warning=f"LoopDetector halted execution: repeated call to ({tool_name}, {tool_args}).",
                )

            # Execute via ToolRegistry (Allowlist + Pydantic + SecurityGuard + Error Classification)
            tool_result: ToolResult = await self.tool_registry.execute(tool_name, tool_args)
            tools_called.append(tool_name)

            obs_str = truncate_observation(
                tool_result.to_envelope_dict(),
                max_chars=self.budget.max_observation_chars,
            )

            steps_records.append(
                AgentStepRecord(
                    step=step_idx,
                    action_type="tool_call",
                    tool_name=tool_name,
                    tool_args=tool_args,
                    tool_ok=tool_result.ok,
                    observation_preview=obs_str[:240],
                    tokens_in=step_in,
                    tokens_out=step_out,
                    cached_tokens=step_cached,
                )
            )

            history.append(
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {"thought": action.thought, "tool_name": tool_name, "tool_args": tool_args},
                        ensure_ascii=False,
                    ),
                }
            )
            history.append(
                {
                    "role": "tool",
                    "content": obs_str,
                    "meta": {"failed_attempt": not tool_result.ok},
                }
            )

            # Immediate halt on Approval Gate Interrupt or 401/403 Auth failure
            if tool_result.approval_required:
                return _make_result(
                    completed=False,
                    stop_reason="approval_gate_interrupt",
                    pending_ticket=tool_result.approval_ticket,
                    warning=tool_result.error or "Paused at Side-Effect Level 3 Approval Gate.",
                )
            if tool_result.error_category == ErrorCategory.AUTH_PERMISSION:
                return _make_result(
                    completed=False,
                    stop_reason="auth_permission_halt",
                    warning=tool_result.error or "Halted due to 401/403 authorization error.",
                )

            # Loop Detector (b) identical observation 2x & (c) 3 stagnant steps
            obs_stop = detector.record_observation(obs_str, ok=tool_result.ok)
            if obs_stop is not None:
                if self.trace_logger is not None:
                    self.trace_logger.emit(
                        "verifier",
                        case_id=case_id,
                        tool=tool_name,
                        error=f"LoopDetector triggered: {obs_stop}",
                        result={"passed": False, "stop_reason": obs_stop},
                    )
                return _make_result(
                    completed=False,
                    stop_reason=obs_stop,
                    warning=f"LoopDetector halted execution: {obs_stop}.",
                )

            # Post-step Hard Budgets enforced in code: tokens, wall-clock, cost
            if (total_tokens_in + total_tokens_out) >= self.budget.max_tokens_per_section:
                return _make_result(
                    completed=False,
                    stop_reason="max_tokens_reached",
                    warning=(
                        f"Stopped: token total {total_tokens_in + total_tokens_out} reached hard cap "
                        f"{self.budget.max_tokens_per_section}."
                    ),
                )
            if (self._clock() - started) >= self.budget.max_seconds:
                return _make_result(
                    completed=False,
                    stop_reason="max_seconds_reached",
                    warning=f"Stopped: exceeded hard time cap {self.budget.max_seconds}s.",
                )
            if estimated_cost >= self.budget.max_cost_usd:
                return _make_result(
                    completed=False,
                    stop_reason="max_cost_reached",
                    warning=(
                        f"Stopped: estimated cost ${estimated_cost:.4f} reached hard cap "
                        f"${self.budget.max_cost_usd:.4f}."
                    ),
                )

        return _make_result(
            completed=False,
            stop_reason="max_steps_reached",
            warning=f"Stopped: reached hard step limit max_steps={self.budget.max_steps}.",
        )
