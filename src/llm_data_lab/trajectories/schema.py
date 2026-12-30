"""Canonical trajectory models, deterministic hashes, and signals."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from enum import Enum
from typing import Any, Literal

from blake3 import blake3
from pydantic import BaseModel, ConfigDict, Field, model_validator

HASH_LENGTH = 32


class Verdict(str, Enum):
    GENUINE_PASS = "GENUINE_PASS"
    GENUINE_FAIL = "GENUINE_FAIL"
    PENDING = "PENDING"
    VOID = "VOID"
    INFRA = "INFRA"
    STALE = "STALE"


QUARANTINED_VERDICTS = frozenset(
    {Verdict.PENDING, Verdict.VOID, Verdict.INFRA, Verdict.STALE}
)


class _Model(BaseModel):
    # Validation errors must never echo trace contents.
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True, validate_assignment=True)


class ToolCall(_Model):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    valid_schema: bool = True
    # Original text, kept only when the arguments are not a JSON object.
    raw_arguments: str | None = None


class Step(_Model):
    idx: int
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    thinking: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    loss_mask: Literal[0, 1] = 1
    latency_ms: int | None = None


class TrajectorySignals(_Model):
    schema_valid: bool = True
    tool_compliant: bool = True
    has_env_error: bool = False
    has_secret_leak: bool = False
    has_recovery: bool = False
    last_result_is_env_error: bool = False
    turn_count: int = 0
    action_skeleton_hash: str = ""


class Trajectory(_Model):
    trajectory_id: str
    source: str
    task_hash: str = ""
    declared_tools: list[str] = Field(default_factory=list)
    steps: list[Step] = Field(default_factory=list)
    verdict: Verdict = Verdict.PENDING
    reward: float | None = Field(default=None, allow_inf_nan=False)
    signals: TrajectorySignals = Field(default_factory=TrajectorySignals)
    rejection_reasons: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def enforce_quarantine_reward_none(self) -> Trajectory:
        if self.verdict in QUARANTINED_VERDICTS:
            # Write through __dict__: normal assignment would re-enter this validator.
            self.__dict__["reward"] = None
        return self

    def model_copy(
        self, *, update: Mapping[str, Any] | None = None, deep: bool = False
    ) -> Trajectory:
        """Copy, validating updates (Pydantic's own ``update`` skips validation)."""
        copied = super().model_copy(deep=deep)
        # Apply the verdict first so a reward supplied with it is kept.
        for name, value in sorted((update or {}).items(), key=lambda item: item[0] != "verdict"):
            setattr(copied, name, value)
        return copied


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(text: str) -> str:
    return blake3(text.encode("utf-8")).hexdigest()[:HASH_LENGTH]


def compute_task_hash(steps: list[Step]) -> str:
    """Hash the first user message, or return "" when it has no text.

    An empty value means "unknown task"; such trajectories must not be grouped.
    """
    for step in steps:
        if step.role == "user":
            normalized = " ".join((step.content or "").split()).lower()
            return _digest(normalized) if normalized else ""
    return ""


def compute_action_skeleton_hash(task_hash: str, steps: list[Step]) -> str:
    calls = [
        [call.name, call.arguments]
        if call.raw_arguments is None
        else [call.name, None, call.raw_arguments]
        for step in steps
        for call in step.tool_calls
    ]
    return _digest(f"{task_hash}|{canonical_json(calls)}")


ENV_ERROR_RE = re.compile(
    r"""
    \b(?:HTTP(?:/\d(?:\.\d)?)?|status(?:[ _-]?code)?|error(?:[ _-]?code)?)
        ["']?[^\S\n]*[:=]?[^\S\n]*["']?(?:429|5\d\d)\b
    | \b429\s+Too\s+Many\s+Requests | \btoo\s+many\s+requests\b
    | \b(?:500\s+)?internal\s+server\s+error\b
    | \b(?:502\s+)?bad\s+gateway\b
    | \b503\s+service\s+unavailable\b | \bservice\s+(?:is\s+)?temporarily\s+unavailable\b
    | \bgateway\s+time-?out\b
    | captcha
    | \btimed\s+out\b | \btimeout\s*(?:error|expired|exceeded)\b | \bETIMEDOUT\b
    """,
    re.IGNORECASE | re.VERBOSE,
)
# A tool reports its own failure first. Further in, the same words are almost always file
# contents, such as a test that returns status 500.
ENV_ERROR_WINDOW = 200
TOOL_ERROR_RE = re.compile(
    r"\s*(?:\w*(?:error|exception)\b|traceback \(most recent call last\))", re.IGNORECASE
)


def _reports_env_error(content: str) -> bool:
    # Searching all of a long output to look at its start is the slowest part of curation.
    # A match beyond this cut would need over 1,800 spaces inside it.
    match = ENV_ERROR_RE.search(content, 0, ENV_ERROR_WINDOW + 1800)
    if match and match.end() == ENV_ERROR_WINDOW + 1800:  # The cut may have ended a longer word.
        match = ENV_ERROR_RE.search(content)
    return match is not None and match.start() < ENV_ERROR_WINDOW


def observation_failed(trajectory: Trajectory, step: Step) -> bool:
    """Whether a tool observation reports an error."""
    content = step.content or ""
    metadata = trajectory.extra.get("step_metadata", {}).get(str(step.idx), {})
    return bool(
        metadata.get("is_error") is True
        or _reports_env_error(content)
        or TOOL_ERROR_RE.match(content)
    )


FINAL_TOOLS = {"finish", "submit"}
NO_SUCH_TOOL_RE = re.compile(
    r"\btool\b.*\b(?:does\s+not\s+exists?|not\s+found|is\s+not\s+available)\b"
    r"|\b(?:unknown|no\s+such|invalid)\s+(?:tool|function)\b",
    re.IGNORECASE,
)


def _listed_in_prompt(name: str, steps: list[Step]) -> bool:
    """Whether a system prompt defines this exact tool, as in ``{"name": "search"}``."""
    spellings = {json.dumps(name), json.dumps(name, ensure_ascii=False)}
    pattern = re.compile(r'"name"\s*:\s*(?:' + "|".join(map(re.escape, spellings)) + ")")
    return any(step.role == "system" and pattern.search(step.content or "") for step in steps)


def _unknown_tool_step(trajectory: Trajectory, declared: set[str]) -> int | None:
    """Return the first step that calls a tool the agent did not have, or None.

    Some logs list a tool in the prompt but not in the ``tools`` field. Such a call is
    accepted only when the prompt defines the tool and the tool gave a real answer.
    """
    waiting: dict[str, int] = {}
    listed: dict[str, bool] = {}
    for step in trajectory.steps:
        for call in step.tool_calls:
            if call.name in declared:
                continue
            if call.name not in listed:
                listed[call.name] = bool(call.name) and _listed_in_prompt(
                    call.name, trajectory.steps
                )
            if not listed[call.name]:
                return step.idx
            waiting[call.id] = step.idx
        if step.role == "tool" and step.tool_call_id in waiting:
            answer = (step.content or "").strip()
            called_at = waiting.pop(step.tool_call_id)
            if not answer or NO_SUCH_TOOL_RE.search(answer[:200]):
                return called_at
    return min(waiting.values(), default=None)


def tool_problem(trajectory: Trajectory) -> tuple[str, int] | None:
    """Return what is wrong with the tool calls and at which step, or None when they are sound."""
    declared = set(trajectory.declared_tools)
    if declared and (unknown := _unknown_tool_step(trajectory, declared)) is not None:
        return "undeclared_tool", unknown
    unanswered: dict[str, str] = {}
    answered_names: set[str] = set()
    called_at: dict[str, int] = {}
    for step in trajectory.steps:
        for call in step.tool_calls:
            if not call.id or call.id in unanswered:
                return "missing_or_repeated_call_id", step.idx
            unanswered[call.id] = call.name
            called_at[call.id] = step.idx
        if step.role == "tool":
            if step.tool_call_id not in unanswered:
                return "answer_without_call", step.idx
            answered_names.add(unanswered.pop(step.tool_call_id))
    if not unanswered:
        return None
    # A run may end with a call that nothing answers, such as "finish" or "submit". A tool that
    # was answered earlier in the run is different: there the run was cut off.
    last = {call.id for call in trajectory.steps[-1].tool_calls}
    # Some agents submit twice, and only the first gets a reply asking them to check their work.
    cut_off = answered_names & set(unanswered.values()) - FINAL_TOOLS
    if answered_names and unanswered.keys() == last and not cut_off:
        return None
    return "unanswered_call", min(called_at[call_id] for call_id in unanswered)


def _errors(trajectory: Trajectory) -> tuple[bool, bool]:
    """Return whether there was an environment error, and whether the run recovered.

    An environment error is recovered only when the same tool later succeeds with the same
    arguments, and every one of them must be. Without environment errors, a failure is
    recovered by any later success, because the fix is usually a different call.
    """
    calls: dict[str, str] = {}
    unresolved: set[str] = set()
    has_env_error = failed_before = later_success = False
    for step in trajectory.steps:
        for call in step.tool_calls:
            calls[call.id] = canonical_json([call.name, call.arguments, call.raw_arguments])
        if step.role != "tool":
            continue
        # An answer without a known call can never be matched to a retry.
        action = calls.get(step.tool_call_id or "", f"unknown:{step.idx}")
        if _reports_env_error(step.content or ""):
            has_env_error = True
            unresolved.add(action)
        elif not observation_failed(trajectory, step):
            unresolved.discard(action)
            later_success = later_success or failed_before
        failed_before = failed_before or observation_failed(trajectory, step)
    return has_env_error, not unresolved if has_env_error else later_success


def _last_result_is_env_error(steps: list[Step]) -> bool:
    """Whether the last tool result is an environment error, even if the agent then replied."""
    last = next((step for step in reversed(steps) if step.role == "tool"), None)
    return last is not None and _reports_env_error(last.content or "")


def compute_signals(trajectory: Trajectory) -> TrajectorySignals:
    """Derive signals from the steps, keeping the scrubber's secret-leak flag."""
    has_env_error, has_recovery = _errors(trajectory)
    return TrajectorySignals(
        schema_valid=all(c.valid_schema for s in trajectory.steps for c in s.tool_calls),
        tool_compliant=tool_problem(trajectory) is None,
        has_env_error=has_env_error,
        has_secret_leak=trajectory.signals.has_secret_leak,
        has_recovery=has_recovery,
        last_result_is_env_error=_last_result_is_env_error(trajectory.steps),
        turn_count=sum(step.role != "system" for step in trajectory.steps),
        action_skeleton_hash=compute_action_skeleton_hash(
            trajectory.task_hash, trajectory.steps
        ),
    )


def finalize_trajectory(trajectory: Trajectory) -> Trajectory:
    """Fill in hashes and signals. Call this after scrubbing."""
    trajectory.task_hash = compute_task_hash(trajectory.steps)
    trajectory.signals = compute_signals(trajectory)
    return trajectory
