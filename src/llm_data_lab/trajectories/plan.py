"""Decide what happens to each record from a small summary, without keeping its text in memory."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from blake3 import blake3

from llm_data_lab.trajectories.schema import Step, Trajectory, Verdict, canonical_json

TASK_ID_FIELDS = ("task_id", "instance_id", "task_name")


def exact_steps_hash(steps: list[Step]) -> str:
    """Hash step contents, ignoring latency, loss masks, and generated call ids."""
    call_numbers: dict[str, int] = {}
    canonical = []
    for step in steps:
        calls = [
            [call_numbers.setdefault(call.id, len(call_numbers)), call.name, call.arguments,
             call.raw_arguments]
            for call in step.tool_calls
        ]
        answers = call_numbers.get(step.tool_call_id, -1) if step.tool_call_id else None
        canonical.append([step.role, step.content, step.thinking, calls, answers])
    return blake3(canonical_json(canonical).encode("utf-8")).hexdigest()


def has_ambiguous_task(trajectory: Trajectory) -> bool:
    """Whether equal task hashes may hide different tasks.

    This happens when there is no user text, or when redaction removed the part
    of the prompt that told two tasks apart.
    """
    prompt = next((step.content for step in trajectory.steps if step.role == "user"), None)
    return not trajectory.task_hash or "[REDACTED:" in (prompt or "")


def divide(trajectory: Trajectory) -> tuple[list[Step], list[Step]]:
    """Separate the prompt from everything starting at the first assistant step."""
    for index, step in enumerate(trajectory.steps):
        if step.role == "assistant":
            return trajectory.steps[:index], trajectory.steps[index:]
    return trajectory.steps, []


def task_ids(trajectory: Trajectory) -> dict[str, Any]:
    """Collect the source's own task ids, from the record or an object directly inside it."""
    nested = [value for value in trajectory.extra.values() if isinstance(value, dict)]
    return {
        name: source[name]
        for source in (*nested, trajectory.extra)
        for name in TASK_ID_FIELDS
        if isinstance(source.get(name), (str, int))
    }


@dataclass(slots=True)
class Entry:
    """What is needed to pair or export one trajectory, apart from its text."""

    trajectory_id: str
    verdict: Verdict
    task_hash: str
    reward: float | None
    turn_count: int
    ambiguous_task: bool
    has_trainable_step: bool
    context: str = ""
    """Hash of the prompt and tools."""
    task_ids: dict[str, Any] = field(default_factory=dict)
    completion: str = ""
    """Hash of everything from the first assistant step, or "" without one."""


def plan_sft(entries: list[Entry]) -> tuple[list[int], dict[int, str]]:
    """Return the positions to export, and why other passes are not."""
    chosen, reasons = [], {}
    for index, entry in enumerate(entries):
        if entry.verdict is not Verdict.GENUINE_PASS:
            continue
        if entry.has_trainable_step:
            chosen.append(index)
        else:
            reasons[index] = "no_trainable_steps"
    return chosen, reasons


def plan_pairs(entries: list[Entry]) -> tuple[list[tuple[int, int]], dict[int, str]]:
    """Pair every GENUINE_FAIL with the best GENUINE_PASS for the same prompt.

    Returns (chosen, rejected) positions, and why a failure has no pair. The best pass
    has the highest reward, then the fewest turns, then comes first.
    """
    passes: dict[str, list[int]] = {}
    for index, entry in enumerate(entries):
        if entry.verdict is Verdict.GENUINE_PASS:
            passes.setdefault(entry.task_hash, []).append(index)

    pairs: list[tuple[int, int]] = []
    reasons: dict[int, str] = {}
    for number, rejected in enumerate(entries):
        if rejected.verdict is not Verdict.GENUINE_FAIL:
            continue
        candidates = passes.get(rejected.task_hash, [])
        if not candidates:
            reasons[number] = "no_passing_trajectory"
            continue
        if rejected.ambiguous_task:
            reasons[number] = "ambiguous_task"
            continue
        # A shared task hash does not imply the same system prompt or tools.
        candidates = [i for i in candidates if entries[i].context == rejected.context]
        if not candidates:
            reasons[number] = "different_prompt_or_tools"
            continue
        # Different tasks can open with the same words, such as "I need help with my order".
        # An id that only one side has proves nothing, so the ids must be equal.
        candidates = [i for i in candidates if entries[i].task_ids == rejected.task_ids]
        if not candidates:
            reasons[number] = "different_task_id"
            continue
        candidates = [
            i for i in candidates if entries[i].completion not in ("", rejected.completion)
        ]
        if not candidates or not rejected.completion:
            reasons[number] = "empty_or_identical_completion"
            continue
        best = min(
            candidates,
            key=lambda i: (
                float("inf") if entries[i].reward is None else -entries[i].reward,
                entries[i].turn_count,
            ),
        )
        pairs.append((best, number))
    return pairs, reasons


def count_reasons(reasons: dict[int, str]) -> Counter[str]:
    return Counter(reasons.values())
