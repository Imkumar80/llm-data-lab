"""Deduplication that never compares trajectories with different verdicts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

from blake3 import blake3

from llm_data_lab.trajectories.schema import Step, Trajectory, canonical_json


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


def _reward(trajectory: Trajectory) -> float:
    return float("-inf") if trajectory.reward is None else trajectory.reward


# Lower sorts first. min() keeps the earliest trajectory when keys are equal.
_RANKS: dict[str, Callable[[Trajectory], Any]] = {
    "shortest_passing": lambda t: (t.signals.turn_count, -_reward(t)),
    "highest_reward": lambda t: -_reward(t),
    "first": lambda t: 0,
}


def deduplicate(
    trajectories: list[Trajectory], *, mode: str, keep: str
) -> tuple[list[Trajectory], Counter[str]]:
    """Return survivors in input order and the number dropped per verdict.

    Structural mode leaves trajectories with an ambiguous task alone, because
    equal hashes do not show that they are the same task.
    """
    if mode not in {"exact", "structural"}:
        raise ValueError("dedup mode must be 'exact' or 'structural'")
    if keep not in _RANKS:
        raise ValueError(f"dedup keep must be one of {', '.join(_RANKS)}")
    groups: dict[tuple[str, str], list[int]] = {}
    for index, trajectory in enumerate(trajectories):
        if mode == "exact":
            key = exact_steps_hash(trajectory.steps)
        elif has_ambiguous_task(trajectory):
            key = f"unique:{index}"
        else:
            key = trajectory.signals.action_skeleton_hash
        groups.setdefault((trajectory.verdict.value, key), []).append(index)

    rank = _RANKS[keep]
    kept: set[int] = set()
    dropped: Counter[str] = Counter()
    for (verdict, _), indices in groups.items():
        kept.add(min(indices, key=lambda index: rank(trajectories[index])))
        if len(indices) > 1:
            dropped[verdict] += len(indices) - 1
    return [t for index, t in enumerate(trajectories) if index in kept], dropped
