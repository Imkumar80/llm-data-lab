"""Read Harbor's ATIF v1 trajectories and the outcome of each trial in a job folder."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from llm_data_lab.trajectories.adapters.shapes import describe_fields

SOURCES = {"system": "system", "user": "user", "agent": "assistant"}


def is_atif(row: dict[str, Any]) -> bool:
    version = row.get("schema_version")
    return isinstance(version, str) and version.startswith("ATIF-")


def _results(step: dict[str, Any]) -> list[dict[str, Any]]:
    observation = step.get("observation")
    results = observation.get("results") if isinstance(observation, dict) else None
    return [item for item in results or [] if isinstance(item, dict)]


def convert_atif(row: dict[str, Any]) -> tuple[dict[str, Any], set[int]]:
    """Return an OpenAI-style record and the positions of messages to leave out of the loss.

    Harbor marks steps copied from an earlier trajectory, which must not be trained on
    twice, and steps that no model wrote.
    """
    version = row["schema_version"]
    if not version.startswith("ATIF-v1."):
        name = version if len(version) <= 12 else "this ATIF version"
        raise ValueError(f"{name} is not supported yet; only ATIF v1 files can be read")
    steps = row.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"'steps' must be a non-empty list; {describe_fields(row)}")

    messages: list[dict[str, Any]] = []
    untrained: set[int] = set()
    for number, step in enumerate(steps, 1):
        source = step.get("source") if isinstance(step, dict) else None
        if source not in SOURCES:
            raise ValueError(f"step {number}: source must be one of {', '.join(SOURCES)}")
        message = {"role": SOURCES[source], "content": step.get("message")}
        if step.get("reasoning_content"):
            message["reasoning_content"] = step["reasoning_content"]
        calls = step.get("tool_calls") or []
        if not isinstance(calls, list) or not all(isinstance(call, dict) for call in calls):
            raise ValueError(f"step {number}: tool_calls must be a list of objects")
        if calls:
            message["tool_calls"] = [
                {
                    "id": call.get("tool_call_id"),
                    "type": "function",
                    "function": {
                        "name": call.get("function_name"), "arguments": call.get("arguments")
                    },
                }
                for call in calls
            ]
        if step.get("is_copied_context") or step.get("llm_call_count") == 0:
            untrained.add(len(messages))
        messages.append(message)

        results = _results(step)
        ids = [result.get("source_call_id") for result in results]
        if calls and len(results) == len(calls) and not any(ids):
            ids = [call.get("tool_call_id") for call in calls]
        for call_id, result in zip(ids, results):
            if call_id:
                messages.append(
                    {"role": "tool", "content": result.get("content"), "tool_call_id": call_id}
                )
            elif result.get("content"):
                # Terminal output for an agent without tool calls, which reads it as a message.
                messages.append({"role": "user", "content": result["content"]})

    known = {"schema_version", "steps", "agent", "subagent_trajectories"}
    record = {name: value for name, value in row.items() if name not in known}
    agent = dict(row["agent"]) if isinstance(row.get("agent"), dict) else {}
    tools = agent.pop("tool_definitions", None)
    if tools:
        record["tools"] = tools
    if row.get("subagent_trajectories"):
        record["subagents_not_exported"] = len(row["subagent_trajectories"])
    record.update(schema_version=version, agent=agent, messages=messages)
    return record, untrained


def _outcome(result: dict[str, Any]) -> dict[str, Any]:
    """Read the label from a trial's, or one of its steps', result.

    Harbor counts a reward of 1 as a pass. Anything between 0 and 1 is left unlabelled, so
    that ``--pass-reward`` can decide.
    """
    verifier = result.get("verifier_result")
    rewards = verifier.get("rewards") if isinstance(verifier, dict) else None
    rewards = rewards if isinstance(rewards, dict) else {}
    reward = rewards.get("reward", next(iter(rewards.values())) if len(rewards) == 1 else None)
    if isinstance(reward, bool) or not isinstance(reward, (int, float)):
        reward = None
    elif not math.isfinite(reward):
        reward = None

    error = result.get("exception_info")
    error = error if isinstance(error, dict) else {}
    valid = result.get("reward_valid")
    if valid is None and error:  # Step results have no flag of their own.
        policy = error.get("policy")
        valid = policy.get("has_valid_reward") if isinstance(policy, dict) else None
    fields: dict[str, Any] = {"harbor_rewards": rewards}
    if isinstance(error.get("exception_type"), str):
        fields["harbor_exception"] = error["exception_type"]
    if error and (reward is None or valid is False):
        return {**fields, "verdict": "INFRA", "reward": reward}
    if reward is None or (error and valid is None):
        return fields  # No verifier ran, or an old file does not say if its reward counts.
    fields["reward"] = reward
    if reward == 1:
        fields["verdict"] = "pass"
    elif reward <= 0:
        fields["verdict"] = "fail"
    return fields


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, RecursionError):
        raise ValueError(f"{path.name} is not valid JSON") from None
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must hold one JSON object")
    return value


def job_files(folder: Path) -> list[Path]:
    """List the main trajectory of every run in a job, trial, or multi-step trial folder.

    Continuations (``trajectory.cont-1.json``) are included; summarizer side runs are not.
    """
    return sorted(
        path
        for path in folder.rglob("trajectory*.json")
        if path.parent.name == "agent"
        and (path.name == "trajectory.json" or path.name.startswith("trajectory.cont-"))
    )


def result_file(trajectory: Path) -> tuple[Path, str | None]:
    """Return the trial's result file, and the step name in a multi-step trial."""
    run = trajectory.parent.parent
    if run.parent.name == "steps":
        return run.parent.parent / "result.json", run.name
    return run / "result.json", None


def iter_job(
    folder: Path, on_error: Callable[[str], None] | None
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``(place, record)`` for every trajectory in a Harbor folder."""
    files = job_files(folder)
    if not files:
        raise ValueError(f"{folder}: no agent/trajectory.json files, so not a Harbor job folder")
    for path in files:
        place = path.relative_to(folder).as_posix()
        try:
            row = _read_object(path)
            if not is_atif(row):
                raise ValueError(f"not an ATIF trajectory; {describe_fields(row)}")
            result_path, step_name = result_file(path)
            if result_path.exists():
                result = _read_object(result_path)
                row["task_name"] = result.get("task_name")
                if step_name is not None:
                    steps = result.get("step_results") or []
                    result = next((s for s in steps if s.get("step_name") == step_name), {})
                row.update(_outcome(result))
        except (OSError, TypeError, ValueError) as exc:
            message = f"{place}: {type(exc).__name__ if isinstance(exc, OSError) else exc}"
            if on_error is None:
                raise ValueError(message) from None
            on_error(message)
            continue
        # Ids inside the files may repeat between trials, but paths cannot.
        run = path.parent.parent.relative_to(folder).as_posix()
        name = folder.resolve().name if run == "." else run
        suffix = path.name.removeprefix("trajectory").removesuffix(".json")
        row["trajectory_id"] = name + suffix
        yield place, row
