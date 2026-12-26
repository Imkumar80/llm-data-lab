"""Summarize saved attempts: ``python examples/tool_sim/report.py traces/pilot.jsonl``."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from checker import outcome_passed


def _rate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Strict passes, and passes ignoring the RESULT line for requests that can be done."""
    strict = [row["verdict"] == "GENUINE_PASS" for row in rows]
    outcomes = [outcome_passed(row["task_type"], row["problems"]) for row in rows]
    doable = [passed for passed in outcomes if passed is not None]
    return {
        "attempts": len(rows),
        "strict": sum(strict),
        "strict_rate": round(sum(strict) / len(strict), 3) if strict else None,
        "non_refusal_attempts": len(doable),
        "outcome": sum(doable),
        "outcome_rate": round(sum(doable) / len(doable), 3) if doable else None,
    }


def call_sequence(row: dict[str, Any]) -> str:
    """The tool calls of an attempt, in order, without the wording around them."""
    return json.dumps(
        [
            [call["function"]["name"], call["function"]["arguments"]]
            for message in row["messages"]
            for call in message.get("tool_calls", [])
        ],
        sort_keys=True,
    )


def _spread(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    last = len(ordered) - 1
    return {
        "median": ordered[round(last * 0.5)],
        "p95": ordered[round(last * 0.95)],
        "max": ordered[-1],
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Report on the attempts that ran; INFRA attempts are only counted."""
    ran = [row for row in rows if row["verdict"] != "INFRA"]
    if not ran:
        raise ValueError("No finished attempts")
    by_type, by_task, sequences = defaultdict(list), defaultdict(list), defaultdict(set)
    calls: Counter[str] = Counter()
    for row in ran:
        by_type[row["task_type"]].append(row)
        by_task[row["task_id"]].append(row["verdict"])
        sequences[row["task_id"]].add(call_sequence(row))
        for message in row["messages"]:
            if message["role"] == "tool":
                problem = message.get("call_problem")
                calls["total"] += 1
                calls["malformed"] += problem == "malformed"
                calls["undeclared_tool"] += bool(problem and problem.startswith("unknown tool"))
                calls["schema_valid"] += problem is None
    verdict_sets = [set(verdicts) for verdicts in by_task.values()]
    return {
        "attempts": len(rows),
        "infra": len(rows) - len(ran),
        "overall": _rate(ran),
        "by_type": {
            name: {
                **_rate(items),
                "with_faults": _rate([row for row in items if row["fault_rate"]]),
                "without_faults": _rate([row for row in items if not row["fault_rate"]]),
            }
            for name, items in sorted(by_type.items())
        },
        "fault_tasks": _rate([row for row in ran if row["fault_rate"]]),
        "other_tasks": _rate([row for row in ran if not row["fault_rate"]]),
        "attempts_hit_by_a_fault": _rate([row for row in ran if row["injected_faults"]]),
        "tasks": {
            "total": len(by_task),
            "pass_and_fail": sum(len(verdicts) == 2 for verdicts in verdict_sets),
            "only_passes": sum(verdicts == {"GENUINE_PASS"} for verdicts in verdict_sets),
            "mean_unique_call_sequences": round(
                sum(map(len, sequences.values())) / len(sequences), 2
            ),
            "only_failures": sum(verdicts == {"GENUINE_FAIL"} for verdicts in verdict_sets),
        },
        "problems": dict(Counter(p for row in ran for p in row["problems"]).most_common()),
        "stops": dict(Counter(row["stop"] for row in ran).most_common()),
        "tool_calls": dict(calls),
        "turns": _spread([sum(m["role"] == "assistant" for m in r["messages"]) for r in ran]),
        "final_prompt_tokens": _spread([row["prompt_token_count"] for row in ran]),
        "generated_tokens": _spread([row["generated_token_count"] for row in ran]),
        "seconds_per_attempt": round(sum(row["seconds"] for row in ran) / len(ran), 2),
    }


if __name__ == "__main__":
    lines = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
    print(json.dumps(summarize([json.loads(line) for line in lines]), indent=2))
