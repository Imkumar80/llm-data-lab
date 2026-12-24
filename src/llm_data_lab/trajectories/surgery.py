"""Step-level edits: loss masking, retry trimming, and thinking removal."""

from __future__ import annotations

from collections import Counter

from llm_data_lab.trajectories.schema import (
    Step,
    Trajectory,
    canonical_json,
    finalize_trajectory,
    observation_failed,
)


def _failed_round(trajectory: Trajectory, start: int) -> tuple[int, str] | None:
    """Describe the failing tool-call round at ``start``.

    Returns the index after the round and a key covering its calls and errors,
    or None when the step does not begin a fully answered, fully failing round.
    """
    steps = trajectory.steps
    calls = steps[start].tool_calls
    end = start + 1 + len(calls)
    answers = steps[start + 1 : end]
    if not calls or len(answers) != len(calls):
        return None
    positions = {call.id: number for number, call in enumerate(calls)}
    observations: dict[int, str | None] = {}
    for step in answers:
        number = positions.get(step.tool_call_id or "")
        if step.role != "tool" or number is None or not observation_failed(trajectory, step):
            return None
        observations[number] = step.content
    if len(observations) != len(calls):
        return None
    key = canonical_json(
        [
            [call.name, call.arguments, call.raw_arguments, observations[number]]
            for number, call in enumerate(calls)
        ]
    )
    return end, key


def _trim_retries(trajectory: Trajectory) -> tuple[list[Step], int]:
    """Drop a failing round when the next round repeats it exactly."""
    kept: list[Step] = []
    trimmed_rounds = index = 0
    steps = trajectory.steps
    while index < len(steps):
        current = _failed_round(trajectory, index)
        if current:
            following = _failed_round(trajectory, current[0]) if current[0] < len(steps) else None
            if following and following[1] == current[1]:
                trimmed_rounds += 1
                index = current[0]
                continue
        kept.append(steps[index])
        index += 1
    return kept, trimmed_rounds


def operate(
    trajectory: Trajectory,
    *,
    mask_tool_observations: bool = True,
    trim_identical_retries: bool = False,
    strip_thinking: bool = False,
) -> tuple[Trajectory, Counter[str]]:
    """Return an edited copy with refreshed signals, and counts of the changes."""
    result = trajectory.model_copy(deep=True)
    changes: Counter[str] = Counter()
    if trim_identical_retries:
        steps, rounds = _trim_retries(result)
        if rounds:
            changes["trimmed_rounds"] = rounds
            changes["trimmed_steps"] = len(result.steps) - len(steps)
            metadata = result.extra.get("step_metadata", {})
            renumbered = {}
            for index, step in enumerate(steps):
                if str(step.idx) in metadata:
                    renumbered[str(index)] = metadata[str(step.idx)]
                step.idx = index
            result.steps = steps
            if metadata:
                result.extra["step_metadata"] = renumbered
    for step in result.steps:
        if mask_tool_observations:
            step.loss_mask = 1 if step.role == "assistant" else 0
        if strip_thinking and step.thinking is not None:
            step.thinking = None
            changes["thinking_steps_stripped"] += 1
    return finalize_trajectory(result), changes
