"""Export curated trajectories as TRL conversational SFT and DPO data."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from blake3 import blake3

from llm_data_lab.pipeline import read_jsonl
from llm_data_lab.trajectories.plan import (
    Entry,
    count_reasons,
    divide,
    exact_steps_hash,
    has_ambiguous_task,
    plan_pairs,
    plan_sft,
    task_ids,
)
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


def message(step: Step) -> dict[str, Any]:
    result: dict[str, Any] = {"role": step.role, "content": step.content}
    if step.thinking is not None:
        result["reasoning_content"] = step.thinking
    if step.tool_calls:
        result["tool_calls"] = [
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
        result["tool_call_id"] = step.tool_call_id
    return result


def tool_definitions(trajectory: Trajectory) -> str | None:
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
    tools = tool_definitions(trajectory)
    return row if tools is None else {**row, "tools": tools}


def describe(trajectory: Trajectory) -> Entry:
    """Summarize a trajectory for ``plan_sft`` and ``plan_pairs``."""
    entry = Entry(
        trajectory_id=trajectory.trajectory_id,
        verdict=trajectory.verdict,
        task_hash=trajectory.task_hash,
        reward=trajectory.reward,
        turn_count=trajectory.signals.turn_count,
        ambiguous_task=has_ambiguous_task(trajectory),
        has_trainable_step=any(s.role == "assistant" and s.loss_mask for s in trajectory.steps),
    )
    if trajectory.verdict in (Verdict.GENUINE_PASS, Verdict.GENUINE_FAIL):
        prompt, completion = divide(trajectory)
        context = [
            [message(step) for step in prompt], tool_definitions(trajectory),
            trajectory.declared_tools,
        ]
        entry.context = blake3(canonical_json(context).encode("utf-8")).hexdigest()
        entry.task_ids = task_ids(trajectory)
        entry.completion = exact_steps_hash(completion) if completion else ""
    return entry


def sft_row(trajectory: Trajectory) -> dict[str, Any]:
    row = {
        "trajectory_id": trajectory.trajectory_id,
        "task_hash": trajectory.task_hash,
        "messages": [message(step) for step in trajectory.steps],
        "loss_masks": [step.loss_mask for step in trajectory.steps],
    }
    return _with_tools(row, trajectory)


def dpo_row(chosen: Trajectory, rejected: Trajectory) -> dict[str, Any]:
    prompt, rejected_steps = divide(rejected)
    chosen_steps = divide(chosen)[1]
    row = {
        "task_hash": rejected.task_hash,
        "chosen_trajectory_id": chosen.trajectory_id,
        "rejected_trajectory_id": rejected.trajectory_id,
        "prompt": [message(step) for step in prompt],
        "chosen": [message(step) for step in chosen_steps],
        "rejected": [message(step) for step in rejected_steps],
        "chosen_loss_masks": [step.loss_mask for step in chosen_steps],
        "rejected_loss_masks": [step.loss_mask for step in rejected_steps],
    }
    return _with_tools(row, chosen)


def build_sft_rows(trajectories: list[Trajectory]) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Build one conversation per GENUINE_PASS trajectory; other verdicts are ignored."""
    chosen, reasons = plan_sft([describe(item) for item in trajectories])
    return [sft_row(trajectories[index]) for index in chosen], count_reasons(reasons)


def build_dpo_rows(trajectories: list[Trajectory]) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Build a preference pair for every GENUINE_FAIL that ``plan_pairs`` can match.

    Skip counts say why a failing trajectory has no pair.
    """
    pairs, reasons = plan_pairs([describe(item) for item in trajectories])
    rows = [dpo_row(trajectories[chosen], trajectories[rejected]) for chosen, rejected in pairs]
    return rows, count_reasons(reasons)


def _parquet_message(item: dict[str, Any]) -> dict[str, Any]:
    if "tool_calls" not in item:
        return item
    calls = []
    for call in item["tool_calls"]:
        arguments = call["function"]["arguments"]
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        calls.append({**call, "function": {**call["function"], "arguments": arguments}})
    return {**item, "tool_calls": calls}


class RowWriter:
    """Writes export rows in batches as Parquet or JSONL, chosen by the file suffix."""

    def __init__(self, path: Path, export_format: str, *, batch_chars: int = 16_000_000) -> None:
        self.rows = 0
        self._schema = SCHEMAS[export_format]
        self._batch_chars = batch_chars
        self._chars = 0
        self._waiting: list[dict[str, Any]] = []
        self._parquet = None if path.suffix == ".jsonl" else pq.ParquetWriter(path, self._schema)
        self._lines = None if self._parquet else path.open("w", encoding="utf-8", newline="\n")

    def __enter__(self) -> RowWriter:
        return self

    def __exit__(self, exc_type: object, *_: object) -> None:
        try:
            if exc_type is None:
                self._flush()
        finally:
            (self._parquet or self._lines).close()

    def write(self, row: dict[str, Any]) -> None:
        self.rows += 1
        if self._lines:
            self._lines.write(json.dumps(row, ensure_ascii=False) + "\n")
            return
        encoded = {}
        for name, value in row.items():
            if name in {"messages", "prompt", "chosen", "rejected"}:
                value = [_parquet_message(item) for item in value]
                self._chars += sum(
                    len(item.get("content") or "")
                    + sum(len(c["function"]["arguments"]) for c in item.get("tool_calls", ()))
                    for item in value
                )
            encoded[name] = value
        self._waiting.append(encoded)
        if self._chars >= self._batch_chars:
            self._flush()

    def _flush(self) -> None:
        if self._parquet and self._waiting:
            table = pa.Table.from_pylist(self._waiting, schema=self._schema)
            self._parquet.write_table(table)
        self._waiting, self._chars = [], 0


def write_rows(path: Path, export_format: str, rows: list[dict[str, Any]]) -> None:
    """Write rows as Parquet or JSONL, chosen by the file suffix."""
    with RowWriter(path, export_format) as writer:
        for row in rows:
            writer.write(row)


def read_columns(path: Path, columns: list[str]) -> list[dict[str, Any]]:
    """Read selected columns back from an export, for verification."""
    if path.suffix == ".jsonl":
        return [{name: row[name] for name in columns} for row in read_jsonl(path)]
    return pq.read_table(path, columns=columns).to_pylist()
