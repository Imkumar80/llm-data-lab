"""Decide pass or fail from the final state and the final reply. No model is involved."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from shop import DECLINE_REASONS
from tasks import Task

_RESULTS = {"RESULT: DONE", *(f"RESULT: DECLINED {code}" for code in DECLINE_REASONS)}
# Problems with the coded result line only. The second score ignores them.
RESULT_LINE_PROBLEMS = frozenset({"missing_result_line", "wrong_result", "wrong_reason"})
_NUMBER_RE = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def _comparable(state: dict[str, Any]) -> dict[str, Any]:
    """Flatten the state to ``{"orders.O-1.status": ...}``.

    Stock is left out because orders determine it. Address case and punctuation are ignored,
    and refunding two units at once equals refunding them one by one.
    """
    flat: dict[str, Any] = {}
    for table in ("customers", "orders"):
        for key, record in state[table].items():
            for field, value in record.items():
                if field == "address":
                    value = " ".join(re.findall(r"\w+", value.casefold()))
                elif field == "refunds":
                    totals: dict[tuple[str, str], int] = {}
                    for refund in value:
                        reason = (refund["product_id"], refund["reason"])
                        totals[reason] = totals.get(reason, 0) + refund["quantity"]
                    value = sorted(totals.items())
                flat[f"{table}.{key}.{field}"] = value
    return flat


def _state_problems(task: Task, state: dict[str, Any]) -> list[str]:
    before, wanted, actual = map(_comparable, (task.world, task.expected_state(), state))
    problems = set()
    for name in before.keys() | wanted.keys() | actual.keys():
        if actual.get(name) == wanted.get(name):
            continue
        if wanted.get(name) == before.get(name):
            problems.add("unwanted_change")
        elif actual.get(name) == before.get(name):
            problems.add("missing_change")
        else:
            problems.add("wrong_change")
    return sorted(problems)


def _states(reply: str, fact: str | float) -> bool:
    if isinstance(fact, str):
        return re.search(rf"(?<!\w){re.escape(fact)}(?!\w)", reply, re.IGNORECASE) is not None
    numbers = (float(match.replace(",", "")) for match in _NUMBER_RE.findall(reply))
    return any(abs(number - fact) < 0.005 for number in numbers)


def check(task: Task, state: dict[str, Any], reply: str | None) -> list[str]:
    """Return why the attempt failed; an empty list means it passed.

    ``reply`` is the final message, or None when the attempt never finished.
    """
    problems = _state_problems(task, state)
    if reply is None:
        return [*problems, "no_final_reply"]
    reply = unicodedata.normalize("NFKC", reply).strip()
    last_line = reply.splitlines()[-1].strip(" *_`.").upper() if reply else ""
    if last_line not in _RESULTS:
        problems.append("missing_result_line")
    elif last_line != f"RESULT: {task.outcome}":
        declined = last_line.startswith("RESULT: DECLINED") and task.outcome != "DONE"
        problems.append("wrong_reason" if declined else "wrong_result")
    if not all(_states(reply, fact) for fact in task.facts):
        problems.append("missing_fact")
    return problems


def is_refusal(task_type: str) -> bool:
    """Whether requests of this type must be refused."""
    return task_type.startswith("decline_")


def outcome_passed(task_type: str, problems: list[str]) -> bool | None:
    """The second score: right final state and facts, whatever the last line says.

    None for requests that must be refused: doing nothing leaves the right state, so only the
    strict score means anything there.
    """
    return None if is_refusal(task_type) else RESULT_LINE_PROBLEMS.issuperset(problems)
