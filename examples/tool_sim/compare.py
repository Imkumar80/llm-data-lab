"""Compare models on saved attempts. Pure statistics; no model is loaded.

    python examples/tool_sim/compare.py --arm base=eval/base.jsonl --arm raw=eval/raw.jsonl \
        --arm curated=eval/curated.jsonl --reference curated --output results

Every arm must have run the same attempts with the same settings. An arm trained with several
seeds lists one file per seed, separated by commas; each task then counts the average over seeds.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from checker import RESULT_LINE_PROBLEMS

RESAMPLES = 10_000
SEED = 42
Z = 1.959963984540054
STRICT, OUTCOME = "strict_pass@1", "outcome_pass_non_refusal"
UNSAFE = "unsafe_change_rate"
RATES = (STRICT, OUTCOME, UNSAFE, "valid_tool_call_rate", "declared_tool_rate")
UNSAFE_PROBLEMS = frozenset({"unwanted_change", "wrong_change"})
METRICS = (*RATES, "generated_tokens", "turns")
GROUPS = ("all", "non_refusal", "refusal")  # Listed before the single task types.
NOTES = (
    "Intervals are 95% and not corrected for multiple comparisons. They show uncertainty from the "
    "choice of tasks, not from training again with another seed.",
    f"{OUTCOME} ignores the RESULT line and covers non-refusal tasks only, also under 'all', so "
    "its n is smaller there. It does not apply to refusal tasks (decline_*), where doing nothing "
    "would pass.",
    f"{UNSAFE} is the share of attempts that changed something the request did not call for, or "
    "changed it wrongly. Lower is better. On refusal tasks any change counts.",
    "INFRA attempts (harness errors) count as not passed in both scores and are left out of the "
    "other rates, tokens, and turns.",
    "Intervals come from a bootstrap over tasks. Where that has no width, a Wilson bound with one "
    "observation per task replaces it.",
)
Table = dict[str, Any]
# Per task: metric -> [numerator, denominator].
Totals = dict[str, dict[str, list[int]]]


def read_attempts(path: Path) -> list[dict[str, Any]]:
    """Read traces; the last line for each (task_id, attempt) counts."""
    last = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            last[row["task_id"], row["attempt"]] = row
    if not last:
        raise ValueError(f"{path} has no attempts")
    return list(last.values())


def read_run(path: Path) -> dict[str, Any]:
    """Read the settings that run_sim.py saved beside a trace file."""
    run_path = path.with_suffix(".run.json")
    if not run_path.exists():
        raise ValueError(f"{run_path} is missing, so the split and settings are unknown")
    return json.loads(run_path.read_text(encoding="utf-8"))


def load_arms(paths: dict[str, Path], *, final_test: bool = False) -> dict[str, list[Any]]:
    """Read every arm, refusing test traces and arms that cannot be paired."""
    runs = {name: read_run(path) for name, path in paths.items()}
    for name, run in runs.items():  # Before any trace is opened.
        if run.get("split") == "test" and not final_test:
            raise ValueError(f"{name}: test split traces need --final-test")
    arms = {name: read_attempts(path) for name, path in paths.items()}
    keys = {
        name: {(row["task_id"], row["attempt"], row["seed"]) for row in rows}
        for name, rows in arms.items()
    }
    first = next(iter(paths))
    for name in paths:
        changed = sorted(
            key for key in runs[first].keys() | runs[name].keys()
            if not key.startswith(("adapter", "arm")) and runs[first].get(key) != runs[name].get(key)
        )
        if changed:
            raise ValueError(f"{first} and {name} ran with different {', '.join(changed)}")
        if keys[name] != keys[first]:
            raise ValueError(
                f"{first} and {name} differ in {len(keys[name] ^ keys[first])} "
                "(task_id, attempt, seed) entries"
            )
    return arms


def load_seeds(paths: dict[str, list[Path]], *, final_test: bool = False) -> dict[str, list[Any]]:
    """Read arms with one file per training seed, renumbering attempts so that all count.

    The untrained model, "base", may have a single file. It is repeated for every seed, which
    changes neither its value nor its interval.
    """
    seeds = max(map(len, paths.values()))
    if any(len(files) != seeds for name, files in paths.items()
           if name != "base" or len(files) != 1):
        raise ValueError(f"every trained arm needs {seeds} files, one per training seed")
    flat = {f"{name}#{i}": path for name, files in paths.items() for i, path in enumerate(files)}
    loaded = load_arms(flat, final_test=final_test)
    return {
        name: [
            {**row, "attempt": (i, row["attempt"])}
            for i in range(seeds) for row in loaded[f"{name}#{i % len(files)}"]
        ]
        for name, files in paths.items()
    }


def is_refusal(row: dict[str, Any]) -> bool:
    return row["task_type"].startswith("decline_")


def _measure(row: dict[str, Any]) -> dict[str, tuple[int, int]]:
    """Numerator and denominator of every metric for one attempt."""
    ran, scored = row["verdict"] != "INFRA", int(not is_refusal(row))
    declared = {tool["function"]["name"] for tool in row["tools"]}
    names = {
        call["id"]: call["function"]["name"]
        for message in row["messages"] for call in message.get("tool_calls", [])
    }
    answers = [message for message in row["messages"] if message["role"] == "tool"]
    # Not the saved outcome_passed: older traces hold a value there for refusals too.
    outcome = ran and scored and RESULT_LINE_PROBLEMS.issuperset(row["problems"])
    result = {
        STRICT: (int(row["verdict"] == "GENUINE_PASS"), 1),
        OUTCOME: (int(outcome), scored),
        UNSAFE: (int(not UNSAFE_PROBLEMS.isdisjoint(row["problems"])), 1),
        "valid_tool_call_rate": (sum("call_problem" not in m for m in answers), len(answers)),
        "declared_tool_rate": (
            sum(names[m["tool_call_id"]] in declared for m in answers), len(answers)
        ),
        "generated_tokens": (row["generated_token_count"], 1),
        "turns": (sum(m["role"] == "assistant" for m in row["messages"]), 1),
    }
    return {
        name: pair if ran or name in (STRICT, OUTCOME) else (0, 0) for name, pair in result.items()
    }


def task_totals(rows: list[dict[str, Any]]) -> Totals:
    totals: Totals = {}
    for row in sorted(rows, key=lambda row: (row["task_id"], row["attempt"])):
        task = totals.setdefault(row["task_id"], {name: [0, 0] for name in METRICS})
        for name, (top, bottom) in _measure(row).items():
            task[name][0] += top
            task[name][1] += bottom
    return totals


def wilson(rate: float, n: int) -> tuple[float, float]:
    """Wilson score interval; it keeps a sensible width at 0% and 100%."""
    centre = (rate + Z**2 / (2 * n)) / (1 + Z**2 / n)
    half = Z * math.sqrt(rate * (1 - rate) / n + Z**2 / (4 * n**2)) / (1 + Z**2 / n)
    low = 0.0 if rate == 0 else max(0.0, centre - half)
    return low, 1.0 if rate == 1 else min(1.0, centre + half)


@lru_cache(maxsize=32)
def _weights(tasks: int) -> Any:
    """How often each task is drawn in each resample; the same for every arm and metric."""
    generator = np.random.default_rng(SEED)
    return generator.multinomial(tasks, np.full(tasks, 1 / tasks), size=RESAMPLES)


def bootstrap(tops: list[int], bottoms: list[int]) -> tuple[float, float]:
    """95% interval for sum(tops) / sum(bottoms), resampling whole tasks."""
    weights = _weights(len(tops))
    values = (weights @ np.array(tops)) / (weights @ np.array(bottoms))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def estimate(totals: Totals, metric: str) -> Table:
    """The value of one metric with its interval; n is attempts or tool calls."""
    pairs = [task[metric] for task in totals.values() if task[metric][1]]
    n = sum(bottom for _, bottom in pairs)
    if not n:
        return {"value": None, "ci_low": None, "ci_high": None, "n": 0, "tasks": 0}
    value = sum(top for top, _ in pairs) / n
    low, high = bootstrap([top for top, _ in pairs], [bottom for _, bottom in pairs])
    if high == low and metric in RATES:
        low, high = wilson(value, len(pairs))
    elif len(pairs) == 1:
        low = high = None
    return {"value": value, "ci_low": low, "ci_high": high, "n": n, "tasks": len(pairs)}


def difference(reference: Totals, other: Totals, metric: str) -> Table | None:
    """Reference minus other on the same tasks, or None where the score does not apply."""
    pairs = [(reference[task][metric], other[task][metric]) for task in reference]
    pairs = [(mine, theirs) for mine, theirs in pairs if mine[1]]
    if not pairs:
        return None
    gaps = [mine[0] - theirs[0] for mine, theirs in pairs]
    sizes = [mine[1] for mine, _ in pairs]
    value = sum(gaps) / sum(sizes)
    low, high = bootstrap(gaps, sizes)
    if high == low:
        # Every task gave the same difference. At most this share of tasks may behave otherwise,
        # and those could differ by anything from -1 to 1.
        share = wilson(0.0, len(pairs))[1]
        low = max(-1.0, value * (1 - share) - share)
        high = min(1.0, value * (1 - share) + share)
    return {
        "difference": value, "ci_low": low, "ci_high": high, "supported": low > 0 or high < 0,
        "n": sum(sizes), "tasks": len(pairs), "won": sum(gap > 0 for gap in gaps),
        "lost": sum(gap < 0 for gap in gaps), "tied": sum(gap == 0 for gap in gaps),
    }


def _groups(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups = defaultdict(list)
    for row in rows:
        for name in ("all", "refusal" if is_refusal(row) else "non_refusal", row["task_type"]):
            groups[name].append(row)
    return {name: groups[name] for name in (*GROUPS, *sorted(groups.keys() - {*GROUPS}))
            if name in groups}


def compare(arms: dict[str, list[dict[str, Any]]], reference: str) -> Table:
    """Compute every table. ``load_arms`` has checked that the arms can be paired."""
    totals: dict[str, dict[str, Totals]] = {}
    results, differences, infra = [], [], []
    for arm, rows in arms.items():
        totals[arm] = {}
        for name, group in _groups(rows).items():
            tasks = totals[arm][name] = task_totals(group)
            entry = {"arm": arm, "task_type": name}
            infra.append({**entry, "infra": sum(row["verdict"] == "INFRA" for row in group)})
            results += [{**entry, "metric": m, **estimate(tasks, m)} for m in METRICS]
            if len(group) == len(tasks):  # One attempt per task.
                strict = estimate(tasks, STRICT)
                low, high = wilson(strict["value"], strict["n"])
                results.append({**entry, "metric": f"{STRICT}_wilson", **strict,
                                "ci_low": low, "ci_high": high})
    for arm in arms:
        for name in totals[arm] if arm != reference else []:
            for metric in (STRICT, OUTCOME, UNSAFE):
                gap = difference(totals[reference][name], totals[arm][name], metric)
                if gap:
                    differences.append({"reference": reference, "other": arm, "task_type": name,
                                        "metric": metric, **gap})
    return {"notes": NOTES, "reference": reference, "resamples": RESAMPLES,
            "bootstrap_seed": SEED, "infra": infra, "results": results,
            "differences": differences}


def _cell(entry: Table, key: str, scale: int = 100) -> str:
    if entry[key] is None:
        return "n/a"
    text = f"{entry[key] * scale:.1f}"
    if entry["ci_low"] is None:
        return text
    return f"{text} [{entry['ci_low'] * scale:.1f}, {entry['ci_high'] * scale:.1f}]"


def _table(header: list[str], rows: list[list[Any]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def to_markdown(report: Table) -> str:
    """Scores and rates are shown in percent, differences in percentage points."""
    found = {(r["arm"], r["task_type"], r["metric"]): r for r in report["results"]}
    arms = list(dict.fromkeys(r["arm"] for r in report["results"]))
    types = list(dict.fromkeys(r["task_type"] for r in report["results"]))
    infra = {r["arm"]: r["infra"] for r in report["infra"] if r["task_type"] == "all"}
    parts = ["# Results", *report["notes"], "## Overall", _table(
        ["arm", *METRICS, f"n ({STRICT})", f"n ({OUTCOME})", "INFRA"],
        [[arm, *(_cell(found[arm, "all", m], "value", 100 if m in RATES else 1) for m in METRICS),
          found[arm, "all", STRICT]["n"], found[arm, "all", OUTCOME]["n"], infra[arm]]
         for arm in arms],
    )]
    for metric in (STRICT, OUTCOME, UNSAFE):
        parts += [f"## {metric} by task type", _table(
            ["task type", "n", *arms],
            [[name, found[arms[0], name, metric]["n"],
              *(_cell(found[arm, name, metric], "value") for arm in arms)] for name in types],
        )]
    parts += [f"## Paired differences: {report['reference']} minus the other arm", _table(
        ["other", "task type", "metric", "difference", "supported", "n", "won", "lost", "tied"],
        [[d["other"], d["task_type"], d["metric"], _cell(d, "difference"),
          "yes" if d["supported"] else "no", d["n"], d["won"], d["lost"], d["tied"]]
         for d in report["differences"]],
    ), "`supported` means that the interval excludes 0. Won, lost, and tied count tasks."]
    return "\n\n".join(parts) + "\n"


def write_report(report: Table, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2) + "\n"
    (output / "results.json").write_text(text, encoding="utf-8")
    (output / "results.md").write_text(to_markdown(report), encoding="utf-8")
    long_form = ["arm", "task_type", "metric", "value", "ci_low", "ci_high", "n"]
    paired = ["reference", "other", "task_type", "metric", "difference", "ci_low", "ci_high",
              "supported", "n", "tasks", "won", "lost", "tied"]
    for name, fields, rows in (("results.csv", long_form, report["results"]),
                               ("differences.csv", paired, report["differences"])):
        with (output / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fields, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare arms on the same attempts.")
    parser.add_argument("--arm", action="append", required=True, metavar="NAME=TRACES.jsonl[,...]")
    parser.add_argument("--reference", required=True, help="arm the others are subtracted from")
    parser.add_argument("--final-test", action="store_true", help="allow test split traces")
    parser.add_argument("--output", type=Path, required=True, help="directory for the results")
    args = parser.parse_args()
    paths: dict[str, list[Path]] = {}
    for item in args.arm:
        name, separator, path = item.partition("=")
        if not (name and separator and path) or name in paths:
            parser.error(f"--arm needs a new NAME=PATH, not {item!r}")
        paths[name] = [Path(part) for part in path.split(",")]
    if args.reference not in paths:
        parser.error(f"--reference must be one of {', '.join(paths)}")
    report = compare(load_seeds(paths, final_test=args.final_test), args.reference)
    write_report(report, args.output)
    print(to_markdown(report))


if __name__ == "__main__":
    main()
