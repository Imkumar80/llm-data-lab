"""Build the training sets of the experiment ("arms") from one file of attempts.

    python examples/tool_sim/make_arms.py --traces traces/train.jsonl \
        --config examples/tool_sim/curate.yaml --model Qwen/Qwen3-4B --revision MODEL_COMMIT \
        --max-length 8192 --output arms

raw: every attempt, trained on assistant and tool messages. raw_part: a random part of raw with
about as many trained-on tokens as curated. passes: passing attempts, assistant messages only.
passes_part: a random part of passes, cut like raw_part.
curated and pairs: the SFT and DPO exports of the real ingest and curate steps. Validation tasks
are chosen once and are in none of them.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import shutil
import sys
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml
from compare import read_attempts, read_run
from run_sim import visible_messages

from llm_data_lab.pipeline import sha256_file, write_jsonl
from llm_data_lab.trajectories.curate import curate_catalog
from llm_data_lab.trajectories.ingest import ingest_traces
from llm_data_lab.trajectories.schema import Step, compute_task_hash

_TRL = str(Path(__file__).parents[1] / "trl_integrations")
sys.path.insert(0, _TRL)
try:
    from agent_data import ConversationEncoder, encode_dpo, encode_sft, read_rows
finally:
    sys.path.remove(_TRL)

Row = dict[str, Any]
Sizes = list[tuple[int, int, int]]  # Per row: length to compare with the limit, all tokens, trained.


def task_hash(trace: Row) -> str:
    """The hash that ingest gives this task."""
    message = next(m["content"] for m in trace["messages"] if m["role"] == "user")
    return compute_task_hash([Step(idx=0, role="user", content=message)])


def pick_val_tasks(traces: list[Row], count: int, seed: int) -> set[str]:
    """Pick random tasks, giving each type its share of ``count``."""
    by_type = defaultdict(set)
    for trace in traces:
        by_type[trace["task_type"]].add(trace["task_id"])
    total = sum(map(len, by_type.values()))
    if not 0 < count < total:
        raise ValueError(f"--val-tasks must be between 1 and {total - 1}")
    shares = {name: count * len(ids) / total for name, ids in by_type.items()}
    sizes = {name: int(share) for name, share in shares.items()}
    by_remainder = sorted(shares, key=lambda name: (sizes[name] - shares[name], name))
    for name in by_remainder[: count - sum(sizes.values())]:
        sizes[name] += 1
    picked = set()
    for name, ids in by_type.items():
        picked.update(random.Random(f"val:{seed}:{name}").sample(sorted(ids), sizes[name]))
    return picked


def make_row(trace: Row, trained_roles: set[str]) -> Row:
    """One training row with exactly what the model saw and wrote."""
    return {
        "trajectory_id": trace["trajectory_id"],
        "task_hash": task_hash(trace),
        "messages": visible_messages(trace["messages"]),
        "tools": trace["tools"],
        "loss_masks": [int(message["role"] in trained_roles) for message in trace["messages"]],
    }


def token_sizes(name: str, rows: list[Row], encoder: ConversationEncoder) -> Sizes:
    """Measure rows with the training encoder, in parts to limit memory."""
    sizes: Sizes = []
    for start in range(0, len(rows), 256):
        part = rows[start : start + 256]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                if "chosen" in part[0]:
                    items, _ = encode_dpo(part, encoder, sys.maxsize)
                else:
                    items, _ = encode_sft(part, encoder, sys.maxsize, train_on_tool_outputs=True)
        except ValueError as exc:
            raise ValueError(f"{name}, rows after {start}: {exc}") from exc
        if len(items) != len(part):
            raise ValueError(f"{name}, rows after {start}: a row has nothing to train on")
        for item in items:
            if "input_ids" in item:
                length = len(item["input_ids"])
                sizes.append((length, length, sum(item["assistant_masks"])))
            else:
                prompt = len(item["prompt_ids"])
                sides = [len(item["chosen_ids"]), len(item["rejected_ids"])]
                trained = sum(item["chosen_mask"]) + sum(item["rejected_mask"])
                sizes.append((prompt + max(sides), 2 * prompt + sum(sides), trained))
    return sizes


def pick_part(
    sizes: Sizes, target: int, max_length: int, seed: int, name: str = "raw_part"
) -> list[int]:
    """Pick random rows that together have about ``target`` trained-on tokens.

    Rows are taken in random order until the next one would pass the target. Then the one
    remaining row that ends closest to it is added, if any improves the match.
    """
    order = [i for i, (length, _, _) in enumerate(sizes) if length <= max_length]
    random.Random(f"{name}:{seed}").shuffle(order)
    picked, missing = [], target
    while order and sizes[order[0]][2] <= missing:
        picked.append(order.pop(0))
        missing -= sizes[picked[-1]][2]
    if order:
        last = min(order, key=lambda i: abs(missing - sizes[i][2]))
        if abs(missing - sizes[last][2]) < missing:
            picked.append(last)
    return sorted(picked)


def run_curation(traces: list[Row], name: str, config: Path, folder: Path) -> dict[str, Any]:
    """Run the real ingest and curate steps; return both exports and the audit report."""
    source, catalog = folder / f"{name}_traces.jsonl", folder / f"{name}_catalog.parquet"
    write_jsonl(source, iter(traces))
    ingest_traces(source, catalog, adapter="openai_jsonl")
    report = curate_catalog(catalog, config, folder / name)
    result: dict[str, Any] = {"report": report}
    for file, details in report["outputs"].items():
        if details["format"] != "catalog":
            path = folder / name / file
            result[details["format"]] = (path, read_rows(path) if details["rows"] else [])
    if missing := {"sft_trl", "dpo_pairs"} - result.keys():
        raise ValueError(f"the curation config has no {' or '.join(sorted(missing))} target")
    return result


def cleaning_steps(result: dict[str, Any]) -> dict[str, Any]:
    """Counts after each cleaning step, from curate's audit report."""
    report = result["report"]
    return {
        "attempts": report["input"]["trajectories"],
        "verdicts_before": report["verdicts"]["before"],
        "rule_hits": report["rule_hits"],
        "after_rules": report["verdicts"]["after_rules"],
        "after_dedup": report["verdicts"]["after_dedup"],
        "surgery": report["surgery"],
        "sft_rows": len(result["sft_trl"][1]),
        "dpo_pairs": len(result["dpo_pairs"][1]),
        "skipped": {name: details["skipped"] for name, details in report["outputs"].items()
                    if "skipped" in details},
    }


def describe(rows: list[Row], sizes: Sizes, verdicts: dict[str, str], max_length: int) -> Row:
    """Summarize one set. Token totals cover the rows that fit, as training drops the others."""
    ids = [row[key] for row in rows for key in
           ("trajectory_id", "chosen_trajectory_id", "rejected_trajectory_id") if key in row]
    lengths = sorted(length for length, _, _ in sizes)
    fitting = [size for size in sizes if size[0] <= max_length]
    last = len(lengths) - 1
    return {
        "rows": len(rows),
        "rows_dropped_for_length": len(rows) - len(fitting),
        "distinct_tasks": len({row["task_hash"] for row in rows}),
        "verdicts": dict(sorted(Counter(verdicts[i] for i in ids).items())),
        "total_tokens": sum(total for _, total, _ in fitting),
        "trained_tokens": sum(trained for _, _, trained in fitting),
        "length": {"median": lengths[round(last * 0.5)], "p95": lengths[round(last * 0.95)],
                   "max": lengths[-1]} if lengths else None,
        "lengths_above_max": dict(Counter(n for n in lengths if n > max_length)),
    }


def build(traces: list[Row], config: Path, encoder: ConversationEncoder, folder: Path, *,
          val_tasks: int, seed: int, max_length: int) -> dict[str, Any]:
    """Write every arm into ``folder`` and return the summary."""
    val_ids = pick_val_tasks(traces, val_tasks, seed)
    train = [trace for trace in traces if trace["task_id"] not in val_ids]
    val = [trace for trace in traces if trace["task_id"] in val_ids]
    val_hashes = set(map(task_hash, val))
    if val_hashes & set(map(task_hash, train)):
        raise ValueError("a task_hash is in both the training and the validation tasks")

    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    settings.setdefault("export", {})["val_ratio"] = 0
    derived = folder / "curate.yaml"
    derived.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    curated = run_curation(train, "curated", derived, folder)
    validation = run_curation(val, "curated_val", derived, folder)

    usable = [t for t in train if any(m["role"] == "assistant" for m in t["messages"])]
    passes = [t for t in usable if t["verdict"] == "GENUINE_PASS"]
    raw = [make_row(trace, {"assistant", "tool"}) for trace in usable]
    raw_sizes = token_sizes("raw", raw, encoder)
    curated_sizes = token_sizes("curated", curated["sft_trl"][1], encoder)
    target = sum(trained for length, _, trained in curated_sizes if length <= max_length)
    part = pick_part(raw_sizes, target, max_length, seed)
    passed = [make_row(trace, {"assistant"}) for trace in passes]
    passed_sizes = token_sizes("passes", passed, encoder)
    passed_part = pick_part(passed_sizes, target, max_length, seed, "passes_part")
    sets: dict[str, tuple[Path, list[Row], Sizes | None]] = {
        "raw": (folder / "raw.jsonl", raw, raw_sizes),
        "raw_part": (folder / "raw_part.jsonl", [raw[i] for i in part],
                     [raw_sizes[i] for i in part]),
        "passes": (folder / "passes.jsonl", passed, passed_sizes),
        "passes_part": (folder / "passes_part.jsonl", [passed[i] for i in passed_part],
                        [passed_sizes[i] for i in passed_part]),
        "curated": (*curated["sft_trl"], curated_sizes),
        "pairs": (*curated["dpo_pairs"], None),
        "val_sft": (*validation["sft_trl"], None),
        "val_pairs": (*validation["dpo_pairs"], None),
    }
    verdicts = {trace["trajectory_id"]: trace["verdict"] for trace in traces}
    described = {}
    for name, (path, rows, sizes) in sets.items():
        is_val = name.startswith("val_")
        if any((row["task_hash"] in val_hashes) != is_val for row in rows):
            raise ValueError(f"{name} has rows from the wrong side of the validation split")
        if path.parent == folder:
            write_jsonl(path, iter(rows))
        if sizes is None:
            sizes = token_sizes(name, rows, encoder)
        described[name] = {"file": str(path.relative_to(folder)), "sha256": sha256_file(path),
                           **describe(rows, sizes, verdicts, max_length)}
    return {
        "attempts": len(traces),
        "training_attempts": len(train),
        "skipped_without_assistant_message": len(train) - len(usable),
        "val_task_ids": sorted(val_ids),
        "arms": {name: item for name, item in described.items() if not name.startswith("val_")},
        "validation": {name: item for name, item in described.items() if name.startswith("val_")},
        "cleaning": {"train": cleaning_steps(curated), "val": cleaning_steps(validation)},
    }


def make_arms(traces: Path, config: Path, encoder: ConversationEncoder, output: Path, *,
              val_tasks: int, seed: int, max_length: int, **details: Any) -> dict[str, Any]:
    """Build everything beside ``output`` and move it into place when it is complete."""
    if (split := read_run(traces).get("split")) != "train":
        raise ValueError(f"{traces} comes from the {split} split; only train may be trained on")
    settings = {"val_tasks": val_tasks, "seed": seed, "max_length": max_length}
    header = {
        "settings": {**details, **settings},
        "inputs": {str(path): sha256_file(path) for path in (traces, config)},
    }
    if output.exists():
        summary_path = output / "arms.json"
        previous = json.loads(summary_path.read_text("utf-8")) if summary_path.exists() else {}
        if any(previous.get(name) != value for name, value in header.items()):
            raise ValueError(f"{output} already exists; choose a new directory")
        print(f"{output} was already built from the same inputs")
        return previous
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp")
    staging.mkdir()
    try:
        summary = {
            **header,
            **build(read_attempts(traces), config, encoder, staging, **settings),
        }
        text = json.dumps(summary, indent=2) + "\n"
        (staging / "arms.json").write_text(text, encoding="utf-8")
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the training arms from saved attempts.")
    parser.add_argument("--traces", type=Path, required=True, help="train traces from run_sim.py")
    parser.add_argument("--config", type=Path, required=True, help="curation config")
    parser.add_argument("--model", required=True, help="model whose tokenizer is used")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--val-tasks", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, required=True,
                        help="the same limit as in training; longer rows are dropped there")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    from transformers import AutoTokenizer

    encoder = ConversationEncoder(
        AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    )
    summary = make_arms(
        args.traces, args.config, encoder, args.output, val_tasks=args.val_tasks, seed=args.seed,
        max_length=args.max_length, model=args.model, revision=args.revision,
    )
    for name, item in {**summary["arms"], **summary["validation"]}.items():
        print(f"{name}: {item['rows']} rows, {item['distinct_tasks']} tasks, "
              f"{item['trained_tokens']} trained-on tokens, "
              f"{item['rows_dropped_for_length']} too long")


if __name__ == "__main__":
    main()
