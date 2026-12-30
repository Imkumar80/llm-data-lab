"""Say what happened to every input record, and collect facts about it for display."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from llm_data_lab.trajectories.curate import Trace
from llm_data_lab.trajectories.schema import (
    Trajectory,
    Verdict,
    canonical_json,
    observation_failed,
    tool_problem,
)

PREVIEW_LENGTH = 160
REPEAT_LIMIT = 3


@dataclass(slots=True)
class Details:
    """Facts about one record before retries are trimmed."""

    preview: str
    assistant_messages: int
    characters: dict[str, int]
    tools: dict[str, list[int]]
    """Results and failed results per tool name."""
    repeats_a_call: bool
    problem: tuple[str, int] | None
    """What is wrong with the tool calls, and the step."""
    last_result: int | None
    removed_steps: int


def inspect(original: Trajectory, edited: Trajectory) -> Details:
    """Collect facts in a worker process; pass this to ``curate_catalog``."""
    characters: Counter[str] = Counter()
    calls: Counter[str] = Counter()
    tools: dict[str, list[int]] = {}
    names: dict[str, str] = {}
    preview, problem, last_result = "", None, None
    for step in original.steps:
        characters[step.role] += len(step.content or "")
        characters["thinking"] += len(step.thinking or "")
        if step.role == "user" and not preview:
            preview = " ".join((step.content or "")[: PREVIEW_LENGTH * 4].split())[:PREVIEW_LENGTH]
        for call in step.tool_calls:
            arguments = call.raw_arguments
            if arguments is None:
                arguments = canonical_json(call.arguments)
            characters[step.role] += len(arguments)
            calls[f"{call.name}\0{arguments}"] += 1
            names[call.id] = call.name
            if not call.valid_schema and problem is None:
                problem = ("invalid_arguments", step.idx)
        if step.role == "tool":
            last_result = step.idx
            counts = tools.setdefault(names.get(step.tool_call_id or "", ""), [0, 0])
            counts[0] += 1
            counts[1] += observation_failed(original, step)
    return Details(
        preview=preview,
        assistant_messages=sum(step.role == "assistant" for step in original.steps),
        characters=dict(characters),
        tools=tools,
        repeats_a_call=any(number >= REPEAT_LIMIT for number in calls.values()),
        problem=problem or tool_problem(original),
        last_result=last_result,
        removed_steps=len(original.steps) - len(edited.steps),
    )


@dataclass(slots=True)
class Record:
    """One input record and its single outcome."""

    number: int
    outcome: str
    reason: str
    trajectory_id: str = ""
    position: int | None = None
    """Its place in the ingested catalog, or None when it was never read."""
    split: str | None = None
    step: int | None = None
    """The step that caused the outcome."""
    linked: list[int] = field(default_factory=list)
    """Positions of the kept duplicate, or of the other side of its pairs."""
    details: Details | None = None


OUTCOMES = (
    "sft", "pass_unused", "fail_paired", "fail_unused", "broken", "server_error",
    "duplicate", "unlabelled", "stale", "unreadable",
)
REASONS = {
    "invalid_arguments": "A tool call has arguments that are not a JSON object.",
    "undeclared_tool": "It calls a tool that is not in the record's tool list.",
    "missing_or_repeated_call_id": "A tool call has no id, or reuses one that is still open.",
    "answer_without_call": "A tool result does not match any call.",
    "unanswered_call": "A tool call never got a result.",
    "no_trainable_steps": "There is no assistant message to train on.",
    "no_passing_trajectory": "No passing run of the same task.",
    "ambiguous_task": "Redaction or missing text hides which task this is.",
    "different_prompt_or_tools": "The passing run has a different system prompt or tools.",
    "different_task_id": "The passing run opens the same way but has a different task id.",
    "empty_or_identical_completion": "One side is empty, or both sides are the same.",
}


def build_records(read: list[tuple[int, str | None, str | None]], trace: Trace) -> list[Record]:
    """Combine what ``ingest_traces`` reported to ``on_record`` with a curation trace."""
    partners: dict[int, list[int]] = {}
    chosen = {good for good, _ in trace.pairs}
    for good, bad in trace.pairs:
        partners.setdefault(good, []).append(bad)
        partners.setdefault(bad, []).append(good)
    records, position = [], 0
    for number, trajectory_id, problem in read:
        if problem is not None:
            reason = problem.removeprefix(f"Record {number}: ")
            reason = f"{reason[:1].upper()}{reason[1:]}."
            records.append(Record(number, "unreadable", reason))
            continue
        item, index = trace.examined[position], position
        position += 1
        record = Record(
            number, "", "", trajectory_id or "", index, trace.splits.get(index),
            linked=partners.get(index, []), details=item.details,
        )
        records.append(record)
        verdict = item.entry.verdict
        rules = ", ".join(item.rules_matched)
        if index in trace.duplicate_of:
            record.outcome = "duplicate"
            record.reason = "Another record has the same conversation."
            record.linked = [trace.duplicate_of[index]]
        elif verdict is Verdict.GENUINE_PASS and index in trace.exported:
            record.outcome = "sft"
            record.reason = "Passed the checks."
            if index in chosen:
                record.reason += " Also the preferred side of a DPO pair."
        elif verdict is Verdict.GENUINE_PASS:
            record.outcome = "pass_unused"
            record.reason = REASONS[trace.skipped[index]]
        elif verdict is Verdict.GENUINE_FAIL and index in partners:
            record.outcome = "fail_paired"
            record.reason = "A failed run, used as the rejected side of a DPO pair."
        elif verdict is Verdict.GENUINE_FAIL:
            record.outcome = "fail_unused"
            record.reason = REASONS[trace.skipped[index]]
        elif verdict is Verdict.VOID:
            record.outcome = "broken"
            found = item.details.problem if item.details else None
            if found:
                record.reason, record.step = REASONS[found[0]], found[1]
            else:
                record.reason = f"Matched the rule {rules}." if rules else "Marked VOID."
        elif verdict is Verdict.INFRA:
            record.outcome = "server_error"
            record.reason = "The last tool result is a timeout, rate limit or server error."
            record.step = item.details.last_result if item.details else None
        elif verdict is Verdict.STALE:
            record.outcome = "stale"
            record.reason = f"Matched the rule {rules}." if rules else "Marked stale in the logs."
        else:
            record.outcome = "unlabelled"
            record.reason = "Nothing says whether this run passed or failed."
    return records


def summarize_records(records: list[Record], pairs: list[tuple[int, int]]) -> dict[str, Any]:
    """Count the outcomes and the facts shown on the overview page."""
    outcomes = Counter(record.outcome for record in records)
    readable = [record for record in records if record.details]
    lengths: dict[str, list[int]] = {}
    characters: Counter[str] = Counter()
    tools: dict[str, list[int]] = {}
    for record in readable:
        lengths.setdefault(record.outcome, []).append(record.details.assistant_messages)
        characters.update(record.details.characters)
        for name, (results, failed) in record.details.tools.items():
            counts = tools.setdefault(name, [0, 0, 0])
            counts[0] += results
            counts[1] += failed
            counts[2] += 1
    return {
        "records": len(records),
        "outcomes": {name: outcomes[name] for name in OUTCOMES},
        "reasons": [
            {"outcome": outcome, "reason": reason, "records": number}
            for (outcome, reason), number in Counter(
                (r.outcome, r.reason) for r in records if r.outcome != "sft"
            ).most_common()
        ],
        "sft_splits": dict(Counter(r.split for r in records if r.outcome == "sft")),
        "pairs": len(pairs),
        "lengths": {
            name: {"records": len(values), **_quartiles(values)}
            for name, values in lengths.items()
        },
        "characters": dict(characters),
        "tools": [
            {"name": name, "results": results, "failed": failed, "records": used_in}
            for name, (results, failed, used_in) in sorted(
                tools.items(), key=lambda item: -item[1][0]
            )
        ],
        "repeating_records": sum(record.details.repeats_a_call for record in readable),
        "readable": len(readable),
    }


def _quartiles(values: list[int]) -> dict[str, float]:
    values = sorted(values)

    def at(share: float) -> float:
        place = share * (len(values) - 1)
        low = int(place)
        high = min(low + 1, len(values) - 1)
        return values[low] + (values[high] - values[low]) * (place - low)

    return {"low": at(0.25), "median": at(0.5), "high": at(0.75)}


def shared_tasks(trace: Trace) -> int:
    """Count opening messages that have both a passing and a failing run after the rules."""
    found: dict[str, set[Verdict]] = {}
    for item in trace.examined:
        if item.entry.task_hash:
            found.setdefault(item.entry.task_hash, set()).add(item.entry.verdict)
    both = {Verdict.GENUINE_PASS, Verdict.GENUINE_FAIL}
    return sum(both <= verdicts for verdicts in found.values())
