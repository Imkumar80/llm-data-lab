"""Turn raw agent logs into training files in one step."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from llm_data_lab.trajectories.curate import curate_catalog
from llm_data_lab.trajectories.ingest import ingest_traces
from llm_data_lab.trajectories.parallel import choose_workers

DEFAULT_CONFIG = Path(__file__).with_name("default_curate.yaml")


def prepare_traces(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    config_path: str | Path | None = None,
    adapter: str = "openai_jsonl",
    scrub: str = "redact",
    pass_reward: float | None = None,
    unlabelled: str = "skip",
    label_field: str | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """Ingest and curate logs, skipping unusable records, and return the audit report."""
    with tempfile.TemporaryDirectory(prefix="llm-data-lab-") as folder:
        catalog = Path(folder) / "catalog.parquet"
        source = ingest_traces(
            input_path, catalog, adapter=adapter, scrub=scrub, on_error="skip",
            pass_reward=pass_reward, unlabelled=unlabelled, label_field=label_field,
            workers=workers,
        )
        del source["output"]  # The intermediate catalog is not kept.
        return curate_catalog(
            catalog, config_path or DEFAULT_CONFIG, output_dir, source_report=source,
            workers=choose_workers(workers, input_path),
        )


def exported_rows(report: dict[str, Any]) -> int:
    return sum(item["rows"] for item in report["outputs"].values() if item["format"] != "catalog")


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def summarize(report: dict[str, Any], output_dir: str | Path) -> str:
    """Describe a run in plain words, including why anything was left out."""
    source = report["source"]
    verdicts = report["verdicts"]
    before, after = verdicts["before"], verdicts["after_rules"]
    skipped = source["skipped_records"]
    pending = before.get("PENDING", 0)

    lines = [f"Read {_count(report['input']['trajectories'], 'conversation')} "
             f"from {source['input']['path']}"]
    lines.append(f"  {before.get('GENUINE_PASS', 0)} passed, "
                 f"{before.get('GENUINE_FAIL', 0)} failed, {pending} without a label")
    left_out = []
    if skipped["count"]:
        left_out.append(f"{_count(skipped['count'], 'unreadable record')}")
    for verdict, reason in (
        ("INFRA", "whose last tool result is a timeout or server error"),
        ("VOID", "with broken or undeclared tool calls"),
        ("STALE", "marked stale"),
    ):
        if after.get(verdict):
            left_out.append(f"{after[verdict]} {reason}")
    if after.get("PENDING"):
        left_out.append(f"{after['PENDING']} without a pass or fail label")
    if report["dedup"]["dropped"]:
        left_out.append(_count(report["dedup"]["dropped"], "duplicate"))
    if left_out:
        lines += ["", "Left out:", *(f"  {item}" for item in left_out)]
    lines += [f"    {message}" for message in skipped["examples"][:5]]
    carried_on = source["env_error_carried_on"]
    if carried_on:
        lines += ["", f"{_count(carried_on, 'conversation')} hit a timeout or server error earlier "
                  "but carried on. That alone does not leave them out."]
    found = source["scrubbing"]["findings_by_type"]
    if found and source["scrubbing"]["mode"] == "redact":
        lines += ["", "Redacted: " + ", ".join(f"{n} {kind}" for kind, n in found.items())
                  + ". Check the files before sharing them."]

    lines += ["", f"Wrote to {output_dir}:"]
    width = max(len(name) for name in report["outputs"])
    for name, item in report["outputs"].items():
        if item["format"] != "catalog":
            lines.append(f"  {name:<{width}}  {_count(item['rows'], 'row')}")
    lines.append(f"  {'audit_report.json':<{width}}  full details")

    tips = []
    if after.get("PENDING"):
        if source["unlabelled_with_reward"]:
            tips.append("Some unlabelled conversations have a reward. Use --pass-reward 1 to count "
                        "a reward of 1 or more as a pass and anything lower as a fail.")
        tips.append("If a field in your logs says whether the run succeeded, name it with "
                    "--label-field.")
        tips.append('Add "verdict": "pass" or "verdict": "fail" to each record, or use '
                    "--unlabelled pass if every unlabelled conversation is a good example.")
    rows = {kind: sum(i["rows"] for i in report["outputs"].values() if i["format"] == kind)
            for kind in ("sft_trl", "dpo_pairs")}
    if rows["sft_trl"] and not rows["dpo_pairs"]:
        tips.append("There are no DPO pairs. They need a pass and a fail that start with the same "
                    "system prompt, user message, and tools.")
    if not exported_rows(report):
        lines += ["", "No training rows were produced."]
    if tips:
        lines += ["", "Tips:", *(f"  - {tip}" for tip in tips)]
    return "\n".join(lines)
