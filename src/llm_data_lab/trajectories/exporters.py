"""Export curated trajectories as TRL conversational SFT and DPO data."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from llm_data_lab.pipeline import read_jsonl, write_jsonl
from llm_data_lab.trajectories.dedup import exact_steps_hash, has_ambiguous_task
from llm_data_lab.trajectories.schema import Step, Trajectory, Verdict, canonical_json

# Tool arguments and tool definitions have no fixed shape, so Parquet stores them
# as JSON strings. JSONL keeps arguments as objects.
_MESSAGES = pa.list_(
    pa.struct(
        [
            ("role", pa.string()),
            ("content", pa.string()),
            ("reasoning_content", pa.string()),
            (
                "tool_calls",
                pa.list_(
                    pa.struct(
                        [
                            ("id", pa.string()),
                            ("type", pa.string()),
                            (
                                "function",
                                pa.struct([("name", pa.string()), ("arguments", pa.string())]),
                            ),
                        ]
                    )
                ),
            ),
            ("tool_call_id", pa.string()),
        ]
    )
)
_MASKS = pa.list_(pa.int8())
SCHEMAS = {
    "sft_trl": pa.schema(
        [
            ("trajectory_id", pa.string()),
            ("task_hash", pa.string()),
            ("messages", _MESSAGES),
            ("tools", pa.string()),
            ("loss_masks", _MASKS),
        ]
    ),
    "dpo_pairs": pa.schema(
        [
            ("task_hash", pa.string()),
            ("chosen_trajectory_id", pa.string()),
            ("rejected_trajectory_id", pa.string()),
            ("prompt", _MESSAGES),
            ("chosen", _MESSAGES),
            ("rejected", _MESSAGES),
            ("tools", pa.string()),
            ("chosen_loss_masks", _MASKS),
            ("rejected_loss_masks", _MASKS),
        ]
    ),
}


def _message(step: Step) -> dict[str, Any]:
    message: dict[str, Any] = {"role": step.role, "content": step.content}
    if step.thinking is not None:
        message["reasoning_content"] = step.thinking
    if step.tool_calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": (
                        call.arguments if call.raw_arguments is None else call.raw_arguments
                    ),
                },
            }
            for call in step.tool_calls
        ]
    if step.tool_call_id is not None:
        message["tool_call_id"] = step.tool_call_id
    return message


def _tools(trajectory: Trajectory) -> str | None:
    """Return tool definitions as JSON, which TRL accepts for the ``tools`` column.

    Tool names without definitions are not exported: a schema cannot be invented.
    """
    definitions = []
    for tool in trajectory.extra.get("tools") or []:
        if "function" not in tool and "input_schema" in tool:  # Anthropic format.
            function = {"name": tool["name"], "parameters": tool["input_schema"]}
            if "description" in tool:
                function["description"] = tool["description"]
            tool = {"type": "function", "function": function}
        definitions.append(tool)
    return json.dumps(definitions, ensure_ascii=False) if definitions else None


def _with_tools(row: dict[str, Any], trajectory: Trajectory) -> dict[str, Any]:
    tools = _tools(trajectory)
    return row if tools is None else {**row, "tools": tools}


def build_sft_rows(trajectories: list[Trajectory]) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Build one conversation per GENUINE_PASS trajectory; other verdicts are ignored."""
    rows, skipped = [], Counter()
    for trajectory in trajectories:
        if trajectory.verdict is not Verdict.GENUINE_PASS:
            continue
        if not any(step.role == "assistant" and step.loss_mask for step in trajectory.steps):
            skipped["no_trainable_steps"] += 1
            continue
        row = {
            "trajectory_id": trajectory.trajectory_id,
            "task_hash": trajectory.task_hash,
            "messages": [_message(step) for step in trajectory.steps],
            "loss_masks": [step.loss_mask for step in trajectory.steps],
        }
        rows.append(_with_tools(row, trajectory))
    return rows, skipped


def _divide(trajectory: Trajectory) -> tuple[list[Step], list[Step]]:
    """Separate the prompt from everything starting at the first assistant step."""
    for index, step in enumerate(trajectory.steps):
        if step.role == "assistant":
            return trajectory.steps[:index], trajectory.steps[index:]
    return trajectory.steps, []


TASK_ID_FIELDS = ("task_id", "instance_id", "task_name")


def _task_ids(trajectory: Trajectory) -> dict[str, Any]:
    """Collect the source's own task ids, from the record or an object directly inside it."""
    nested = [value for value in trajectory.extra.values() if isinstance(value, dict)]
    return {
        name: source[name]
        for source in (*nested, trajectory.extra)
        for name in TASK_ID_FIELDS
        if isinstance(source.get(name), (str, int))
    }


def _same_task(first: Trajectory, second: Trajectory) -> bool:
    """Whether both sides have the same task ids; one that only one side has proves nothing."""
    return _task_ids(first) == _task_ids(second)


def build_dpo_rows(trajectories: list[Trajectory]) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Pair every GENUINE_FAIL with the best GENUINE_PASS for the same prompt.

    The best pass has the highest reward, then the fewest turns, then comes first.
    Skip counts say why a failing trajectory has no pair.
    """
    passes: dict[str, list[Trajectory]] = {}
    failures = []
    for trajectory in trajectories:
        if trajectory.verdict is Verdict.GENUINE_PASS:
            passes.setdefault(trajectory.task_hash, []).append(trajectory)
        elif trajectory.verdict is Verdict.GENUINE_FAIL:
            failures.append(trajectory)

    def context(trajectory: Trajectory) -> str:
        prompt, _ = _divide(trajectory)
        return canonical_json(
            [[_message(step) for step in prompt], _tools(trajectory), trajectory.declared_tools]
        )

    rows, skipped = [], Counter()
    for rejected in failures:
        prompt, rejected_steps = _divide(rejected)
        candidates = passes.get(rejected.task_hash, [])
        if not candidates:
            skipped["no_passing_trajectory"] += 1
            continue
        if has_ambiguous_task(rejected):
            skipped["ambiguous_task"] += 1
            continue
        # A shared task hash does not imply the same system prompt or tools.
        candidates = [item for item in candidates if context(item) == context(rejected)]
        if not candidates:
            skipped["different_prompt_or_tools"] += 1
            continue
        # Different tasks can open with the same words, such as "I need help with my order".
        candidates = [item for item in candidates if _same_task(item, rejected)]
        if not candidates:
            skipped["different_task_id"] += 1
            continue
        rejected_hash = exact_steps_hash(rejected_steps)
        candidates = [
            item
            for item in candidates
            if _divide(item)[1] and exact_steps_hash(_divide(item)[1]) != rejected_hash
        ]
        if not candidates or not rejected_steps:
            skipped["empty_or_identical_completion"] += 1
            continue
        chosen = min(
            candidates,
            key=lambda item: (
                float("inf") if item.reward is None else -item.reward,
                item.signals.turn_count,
            ),
        )
        chosen_steps = _divide(chosen)[1]
        row = {
            "task_hash": rejected.task_hash,
            "chosen_trajectory_id": chosen.trajectory_id,
            "rejected_trajectory_id": rejected.trajectory_id,
            "prompt": [_message(step) for step in prompt],
            "chosen": [_message(step) for step in chosen_steps],
            "rejected": [_message(step) for step in rejected_steps],
            "chosen_loss_masks": [step.loss_mask for step in chosen_steps],
            "rejected_loss_masks": [step.loss_mask for step in rejected_steps],
        }
        rows.append(_with_tools(row, chosen))
    return rows, skipped


BUILDERS = {"sft_trl": build_sft_rows, "dpo_pairs": build_dpo_rows}


def _parquet_message(message: dict[str, Any]) -> dict[str, Any]:
    if "tool_calls" not in message:
        return message
    calls = []
    for call in message["tool_calls"]:
        arguments = call["function"]["arguments"]
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        calls.append({**call, "function": {**call["function"], "arguments": arguments}})
    return {**message, "tool_calls": calls}


def write_rows(path: Path, export_format: str, rows: list[dict[str, Any]]) -> None:
    """Write rows as Parquet or JSONL, chosen by the file suffix."""
    if path.suffix == ".jsonl":
        write_jsonl(path, iter(rows))
        return
    encoded = [
        {
            name: [_parquet_message(message) for message in value]
            if name in {"messages", "prompt", "chosen", "rejected"}
            else value
            for name, value in row.items()
        }
        for row in rows
    ]
    pq.write_table(pa.Table.from_pylist(encoded, schema=SCHEMAS[export_format]), path)


def read_columns(path: Path, columns: list[str]) -> list[dict[str, Any]]:
    """Read selected columns back from an export, for verification."""
    if path.suffix == ".jsonl":
        return [{name: row[name] for name in columns} for row in read_jsonl(path)]
    return pq.read_table(path, columns=columns).to_pylist()
