"""Deduplication that never compares trajectories with different verdicts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

from llm_data_lab.trajectories.plan import exact_steps_hash, has_ambiguous_task
from llm_data_lab.trajectories.schema import Trajectory


def _reward(trajectory: Trajectory) -> float:
    return float("-inf") if trajectory.reward is None else trajectory.reward


# Lower sorts first. min() keeps the earliest trajectory when keys are equal.
_RANKS: dict[str, Callable[[Trajectory], Any]] = {
    "shortest_passing": lambda t: (t.signals.turn_count, -_reward(t)),
    "highest_reward": lambda t: -_reward(t),
    "first": lambda t: 0,
}


def dedup_key(trajectory: Trajectory, mode: str) -> str | None:
    """Return a key shared by duplicates, or None when the trajectory must be left alone."""
    if mode == "exact":
        return exact_steps_hash(trajectory.steps)
    # Equal hashes of an ambiguous task do not show that two tasks are the same.
    return None if has_ambiguous_task(trajectory) else trajectory.signals.action_skeleton_hash


def rank(trajectory: Trajectory, keep: str) -> Any:
    """Return a sort key; the lowest one in a group is kept."""
    return _RANKS[keep](trajectory)


def find_duplicates(items: list[tuple[str, str | None, Any]]) -> dict[int, int]:
    """Map the position of each dropped item to the one kept in its place.

    Each item is its verdict, ``dedup_key``, and ``rank``.
    """
    groups: dict[tuple[str, str], list[int]] = {}
    for index, (verdict, key, _) in enumerate(items):
        if key is not None:
            groups.setdefault((verdict, key), []).append(index)
    replaced = {}
    for indices in groups.values():
        kept = min(indices, key=lambda index: items[index][2])
        replaced.update({index: kept for index in indices if index != kept})
    return replaced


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
    replaced = find_duplicates(
        [(t.verdict.value, dedup_key(t, mode), rank(t, keep)) for t in trajectories]
    )
    dropped = Counter(trajectories[index].verdict.value for index in replaced)
    return [t for index, t in enumerate(trajectories) if index not in replaced], dropped
