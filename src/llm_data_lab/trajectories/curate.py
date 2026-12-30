"""Curate a trajectory catalog into training exports with an audit report."""

from __future__ import annotations

import json
import shutil
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from llm_data_lab.leakage import split_by_group
from llm_data_lab.pipeline import _software_environment
from llm_data_lab.token_stats import _identity
from llm_data_lab.trajectories.catalog import CatalogWriter, read_catalog, trajectory_to_row
from llm_data_lab.trajectories.cel_engine import (
    CATALOG_NAME,
    REPORT_NAME,
    RuleEngine,
    load_config,
)
from llm_data_lab.trajectories.dedup import deduplicate
from llm_data_lab.trajectories.exporters import BUILDERS, write_rows
from llm_data_lab.trajectories.manifest import blake3_file, step_token_counts, verify_exports
from llm_data_lab.trajectories.schema import QUARANTINED_VERDICTS, Trajectory, Verdict
from llm_data_lab.trajectories.surgery import operate


def _verdict_counts(trajectories: list[Trajectory]) -> dict[str, int]:
    return dict(sorted(Counter(t.verdict.value for t in trajectories).items()))


def _check_replaceable(output: Path) -> None:
    """Allow replacing an empty directory or one holding only a previous run's files."""
    if not output.exists():
        return
    if not output.is_dir():
        raise ValueError(f"{output}: output path is not a directory")
    present = {entry.name for entry in output.iterdir()}
    if not present:
        return
    try:
        previous = json.loads((output / REPORT_NAME).read_text(encoding="utf-8"))
        owned = {REPORT_NAME, *previous["outputs"]}
    except (OSError, ValueError, KeyError, TypeError):
        owned = set()
    if present - owned:
        raise ValueError(f"{output}: contains files that curate did not create; use a new directory")


def _publish(staging: Path, output: Path) -> None:
    """Swap the finished directory into place, restoring the old one on failure."""
    if not output.exists():
        staging.rename(output)
        return
    backup = output.with_name(f".{output.name}.{uuid.uuid4().hex}.old")
    output.rename(backup)
    try:
        staging.rename(output)
    except BaseException:
        backup.rename(output)
        raise
    shutil.rmtree(backup, ignore_errors=True)


def curate_catalog(
    catalog_path: str | Path,
    config_path: str | Path,
    output_dir: str | Path,
    *,
    tokenizer: Any | None = None,
    tokenizer_identifier: str | None = None,
    tokenizer_revision: str | None = None,
    source_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply rules, dedup, surgery, splitting, and exports; return the audit report.

    The catalog is held in memory. Outputs are built beside ``output_dir`` and
    moved into place only after they have been verified. ``source_report`` describes
    where a temporary catalog came from, and is recorded in the audit report.
    """
    catalog, config_file = Path(catalog_path), Path(config_path)
    output = Path(output_dir).resolve()
    for path in (catalog, config_file):
        if output in path.resolve().parents:
            raise ValueError("Input files must not be inside the output directory")
    config = load_config(config_file)
    engine = RuleEngine(config.rules.quarantine_if)
    _check_replaceable(output)
    input_checksum = blake3_file(catalog)

    original = list(read_catalog(catalog))
    ruled = [engine.apply(item, number) for number, item in enumerate(original, 1)]
    survivors, dropped = ruled, Counter()
    if config.dedup:
        survivors, dropped = deduplicate(ruled, mode=config.dedup.mode, keep=config.dedup.keep)
    curated, changes = [], Counter()
    for item in survivors:
        edited, edits = operate(item, **config.surgery.model_dump())
        curated.append(edited)
        changes.update(edits)

    # Tasks without a passing trajectory cannot produce any export, so leave them
    # out of the split instead of spending validation groups on them.
    passing = {t.task_hash for t in curated if t.verdict is Verdict.GENUINE_PASS}
    trainable = [t for t in curated if t.verdict not in QUARANTINED_VERDICTS]
    eligible = [t for t in trainable if t.task_hash in passing]
    export = config.export
    if export.val_ratio:
        train, val = split_by_group(
            eligible, lambda item: item.task_hash, export.val_ratio, export.seed
        )
        splits = {"train": train, "val": val}
    else:
        splits = {"all": eligible}

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp")
    staging.mkdir()
    try:
        with CatalogWriter(staging / CATALOG_NAME) as writer:
            for item in curated:
                writer.write_row(trajectory_to_row(item))
        exports: dict[str, dict[str, Any]] = {}
        for target in export.targets:
            for split, name in export.file_names(target).items():
                rows, skipped = BUILDERS[target.format](splits[split])
                write_rows(staging / name, target.format, rows)
                exports[name] = {
                    "format": target.format,
                    "split": split,
                    "rows": len(rows),
                    "skipped": dict(sorted(skipped.items())),
                }
        overlap = verify_exports(staging, exports, curated)
        outputs = {CATALOG_NAME: {"format": "catalog", "rows": len(curated)}, **exports}
        for name, details in outputs.items():
            details["blake3"] = blake3_file(staging / name)

        report = {
            "schema_version": 1,
            "input": {
                "path": str(catalog),
                "blake3": input_checksum,
                "trajectories": len(original),
            },
            "config": {
                "path": str(config_file),
                "blake3": blake3_file(config_file),
                "resolved": config.model_dump(mode="json"),
            },
            "outputs": outputs,
            "verdicts": {
                "before": _verdict_counts(original),
                "after_rules": _verdict_counts(ruled),
                "after_dedup": _verdict_counts(curated),
            },
            "rule_hits": dict(engine.hits),
            "dedup": {
                "dropped": sum(dropped.values()),
                "dropped_by_verdict": dict(sorted(dropped.items())),
            },
            "surgery": {
                name: changes[name]
                for name in ("trimmed_rounds", "trimmed_steps", "thinking_steps_stripped")
            },
            "split": {
                "group_key": export.split_by,
                "groups": {
                    name: len({t.task_hash for t in items}) for name, items in splits.items()
                },
                "trajectories": {name: len(items) for name, items in splits.items()},
                "failures_without_passing_task": len(trainable) - len(eligible),
                "task_hash_overlap": overlap,
            },
            "step_token_counts": {
                "token_counter": (
                    {"identifier": "whitespace_words", "revision": None}
                    if tokenizer is None
                    else _identity(tokenizer, tokenizer_identifier, tokenizer_revision)
                ),
                "input": step_token_counts(original, tokenizer),
                "exportable": step_token_counts(eligible, tokenizer),
            },
            "software": _software_environment(),
        }
        if source_report is not None:
            report["source"] = source_report
            report["input"]["path"] = source_report["input"]["path"]
            # The catalog is temporary, so only the checksum of the source file is useful.
            del report["input"]["blake3"]
        (staging / REPORT_NAME).write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        _publish(staging, output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return report
