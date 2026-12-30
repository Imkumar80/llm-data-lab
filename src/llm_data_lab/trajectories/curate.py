"""Curate a trajectory catalog into training exports with an audit report."""

from __future__ import annotations

import contextlib
import json
import shutil
import tempfile
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

from llm_data_lab.leakage import split_by_group
from llm_data_lab.pipeline import _software_environment
from llm_data_lab.token_stats import _identity
from llm_data_lab.trajectories.catalog import (
    CatalogWriter,
    read_catalog_rows,
    row_to_trajectory,
    trajectory_to_row,
)
from llm_data_lab.trajectories.cel_engine import (
    CATALOG_NAME,
    REPORT_NAME,
    CurateConfig,
    RuleEngine,
    load_config,
)
from llm_data_lab.trajectories.dedup import dedup_key, find_duplicates, rank
from llm_data_lab.trajectories.exporters import RowWriter, describe, dpo_row, sft_row
from llm_data_lab.trajectories.manifest import (
    add_counts,
    blake3_file,
    step_token_counts,
    verify_exports,
)
from llm_data_lab.trajectories.parallel import choose_workers, ordered_map
from llm_data_lab.trajectories.plan import Entry, count_reasons, plan_pairs, plan_sft
from llm_data_lab.trajectories.schema import QUARANTINED_VERDICTS, Trajectory, Verdict
from llm_data_lab.trajectories.surgery import operate


@dataclass(slots=True)
class Examined:
    """One catalog record after the rules and edits, without its text."""

    entry: Entry
    verdict_before: str
    rules_matched: list[str]
    dedup_key: str | None
    rank: Any
    changes: Counter[str]
    details: Any = None


@dataclass
class Trace:
    """What happened to every catalog record, by position in the catalog."""

    examined: list[Examined]
    duplicate_of: dict[int, int]
    splits: dict[int, str]
    """The split of each record that could be exported."""
    exported: set[int]
    pairs: list[tuple[int, int]]
    skipped: dict[int, str]
    """Why a pass was not exported, or a failure has no pair."""


@lru_cache(maxsize=4)
def _load(config_json: str) -> tuple[CurateConfig, RuleEngine]:
    config = CurateConfig.model_validate_json(config_json)
    return config, RuleEngine(config.rules.quarantine_if)


def _edit(config: CurateConfig, engine: RuleEngine, number: int, row: dict[str, Any]):
    original = row_to_trajectory(row)
    engine.hits.clear()
    ruled = engine.apply(original, number)
    edited, changes = operate(ruled, **config.surgery.model_dump())
    return original, ruled, edited, changes


def _examine(
    config_json: str,
    tokenizer: Any,
    inspect: Callable[[Trajectory, Trajectory], Any] | None,
    batch: tuple[int, list[dict[str, Any]]],
) -> tuple[list[Examined], dict[str, Any]]:
    """First pass: apply the rules and edits, and keep only what the decisions need."""
    config, engine = _load(config_json)
    start, rows = batch
    result, originals = [], []
    for number, row in enumerate(rows, start + 1):
        original, ruled, edited, changes = _edit(config, engine, number, row)
        originals.append(original)
        result.append(
            Examined(
                entry=describe(edited),
                verdict_before=original.verdict.value,
                rules_matched=sorted(engine.hits),
                dedup_key=dedup_key(ruled, config.dedup.mode) if config.dedup else None,
                rank=rank(ruled, config.dedup.keep) if config.dedup else None,
                changes=changes,
                details=inspect(original, edited) if inspect else None,
            )
        )
    return result, step_token_counts(originals, tokenizer)


def _build(
    config_json: str,
    tokenizer: Any,
    batch: list[tuple[int, dict[str, Any], bool, bool, bool]],
) -> tuple[list[tuple[int, dict[str, Any], Any, str | None]], dict[str, Any]]:
    """Second pass: make the catalog row, SFT row, and any text needed for a pair."""
    config, engine = _load(config_json)
    result, exportable = [], []
    for index, row, is_eligible, is_sft, in_pair in batch:
        edited = _edit(config, engine, index + 1, row)[2]
        if is_eligible:
            exportable.append(edited)
        result.append(
            (
                index,
                trajectory_to_row(edited),
                sft_row(edited) if is_sft else None,
                edited.model_dump_json() if in_pair else None,
            )
        )
    return result, step_token_counts(exportable, tokenizer)


def _numbered(batches: Iterable[list[dict[str, Any]]]) -> Iterator[tuple[int, list[Any]]]:
    start = 0
    for rows in batches:
        yield start, rows
        start += len(rows)


class _Spool:
    """Keeps the trajectories used in pairs on disk, for reading back in any order."""

    def __init__(self, folder: Path) -> None:
        self._file = tempfile.TemporaryFile(dir=folder)
        self._places: dict[int, tuple[int, int]] = {}

    def add(self, index: int, text: str) -> None:
        data = text.encode("utf-8")
        self._places[index] = (self._file.tell(), len(data))
        self._file.write(data)

    def get(self, index: int) -> Trajectory:
        offset, size = self._places[index]
        self._file.seek(offset)
        return Trajectory.model_validate_json(self._file.read(size))

    def close(self) -> None:
        self._file.close()


def _counts(values: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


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
    workers: int | None = 1,
    inspect: Callable[[Trajectory, Trajectory], Any] | None = None,
    on_trace: Callable[[Trace], None] | None = None,
    on_progress: Callable[[str, int], None] | None = None,
) -> dict[str, Any]:
    """Apply rules, dedup, surgery, splitting, and exports; return the audit report.

    The catalog is read twice, and only a short summary of each record stays in memory.
    Outputs are built beside ``output_dir`` and moved into place only after they have been
    verified. ``source_report`` describes where a temporary catalog came from, and is
    recorded in the audit report.

    ``workers`` processes share the work; None picks a number. ``inspect`` is called with
    each record before and after curation, and its result is kept in ``Examined.details``.
    ``on_trace`` receives what happened to every record before the outputs are written.
    ``on_progress`` receives "checking" or "writing" and the number of records done.
    """
    catalog, config_file = Path(catalog_path), Path(config_path)
    output = Path(output_dir).resolve()
    for path in (catalog, config_file):
        if output in path.resolve().parents:
            raise ValueError("Input files must not be inside the output directory")
    config = load_config(config_file)
    config_json = config.model_dump_json()
    engine = RuleEngine(config.rules.quarantine_if)  # Report an invalid rule before starting.
    _check_replaceable(output)
    input_checksum = None if source_report else blake3_file(catalog)
    # A tokenizer may not survive the trip to another process.
    processes = 1 if tokenizer is not None else choose_workers(workers, catalog)
    progress = on_progress or (lambda *_: None)

    examined: list[Examined] = []
    input_counts = step_token_counts([], None)
    for batch, counts in ordered_map(
        partial(_examine, config_json, tokenizer, inspect),
        _numbered(read_catalog_rows(catalog)),
        processes,
    ):
        examined += batch
        add_counts(input_counts, counts)
        progress("checking", len(examined))

    entries = [item.entry for item in examined]
    hits = Counter({rule.name: 0 for rule in engine.rules})
    hits.update(name for item in examined for name in item.rules_matched)
    duplicate_of: dict[int, int] = {}
    if config.dedup:
        duplicate_of = find_duplicates(
            [(item.entry.verdict.value, item.dedup_key, item.rank) for item in examined]
        )
    dropped = Counter(entries[index].verdict.value for index in duplicate_of)
    curated = [index for index in range(len(entries)) if index not in duplicate_of]
    changes: Counter[str] = Counter()
    for index in curated:
        changes.update(examined[index].changes)

    # Tasks without a passing trajectory cannot produce any export, so leave them
    # out of the split instead of spending validation groups on them.
    passing = {
        entries[i].task_hash for i in curated if entries[i].verdict is Verdict.GENUINE_PASS
    }
    trainable = [i for i in curated if entries[i].verdict not in QUARANTINED_VERDICTS]
    eligible = [i for i in trainable if entries[i].task_hash in passing]
    export = config.export
    if export.val_ratio:
        train, val = split_by_group(
            eligible, lambda i: entries[i].task_hash, export.val_ratio, export.seed
        )
        splits = {"train": train, "val": val}
    else:
        splits = {"all": eligible}
    split_of = {index: name for name, members in splits.items() for index in members}

    sft: dict[int, str] = {}
    pairs: list[tuple[int, int]] = []
    skipped: dict[str, dict[str, dict[int, str]]] = {"sft_trl": {}, "dpo_pairs": {}}
    for split, members in splits.items():
        group = [entries[i] for i in members]
        chosen, reasons = plan_sft(group)
        sft.update((members[i], split) for i in chosen)
        skipped["sft_trl"][split] = {members[i]: why for i, why in reasons.items()}
        matched, reasons = plan_pairs(group)
        pairs += [(members[good], members[bad]) for good, bad in matched]
        skipped["dpo_pairs"][split] = {members[i]: why for i, why in reasons.items()}
    in_pair = {index for pair in pairs for index in pair}

    if on_trace:
        why = {i: "no_passing_trajectory" for i in trainable if i not in split_of}
        for groups in skipped.values():
            for reasons in groups.values():
                why.update(reasons)
        on_trace(Trace(examined, duplicate_of, split_of, set(sft), pairs, why))

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp")
    staging.mkdir()
    try:
        exports: dict[str, dict[str, Any]] = {}
        writers: dict[tuple[str, str], list[RowWriter]] = {}
        exportable_counts = step_token_counts([], None)
        keep = set(curated)

        def selected() -> Iterator[list[tuple[int, dict[str, Any], bool, bool, bool]]]:
            for start, rows in _numbered(read_catalog_rows(catalog)):
                yield [
                    (i, row, i in split_of, i in sft, i in in_pair)
                    for i, row in enumerate(rows, start)
                    if i in keep
                ]

        with contextlib.ExitStack() as stack:
            spool = _Spool(staging)
            stack.callback(spool.close)
            for target in export.targets:
                for split, name in export.file_names(target).items():
                    writer = stack.enter_context(RowWriter(staging / name, target.format))
                    writers.setdefault((target.format, split), []).append(writer)
                    exports[name] = {"format": target.format, "split": split}
            written = 0
            with CatalogWriter(staging / CATALOG_NAME) as catalog_writer:
                for rows, counts in ordered_map(
                    partial(_build, config_json, tokenizer), selected(), processes
                ):
                    add_counts(exportable_counts, counts)
                    for index, row, exported, text in rows:
                        catalog_writer.write_row(row)
                        if exported is not None:
                            for writer in writers.get(("sft_trl", sft[index]), ()):
                                writer.write(exported)
                        if text is not None:
                            spool.add(index, text)
                    written += len(rows)
                    progress("writing", written)
            for good, bad in pairs:
                targets = writers.get(("dpo_pairs", split_of[bad]), ())
                if targets:
                    row = dpo_row(spool.get(good), spool.get(bad))
                    for writer in targets:
                        writer.write(row)
        for (kind, split), group in writers.items():
            names = [n for n, d in exports.items() if (d["format"], d["split"]) == (kind, split)]
            for name, writer in zip(names, group):
                exports[name]["rows"] = writer.rows
                exports[name]["skipped"] = dict(
                    sorted(count_reasons(skipped[kind][split]).items())
                )
        overlap = verify_exports(staging, exports, [entries[i] for i in curated])
        outputs = {CATALOG_NAME: {"format": "catalog", "rows": len(curated)}, **exports}
        for name, details in outputs.items():
            details["blake3"] = blake3_file(staging / name)

        report = {
            "schema_version": 1,
            "input": {
                "path": str(catalog),
                "blake3": input_checksum,
                "trajectories": len(examined),
            },
            "config": {
                "path": str(config_file),
                "blake3": blake3_file(config_file),
                "resolved": config.model_dump(mode="json"),
            },
            "outputs": outputs,
            "verdicts": {
                "before": _counts(item.verdict_before for item in examined),
                "after_rules": _counts(entry.verdict.value for entry in entries),
                "after_dedup": _counts(entries[i].verdict.value for i in curated),
            },
            "rule_hits": dict(hits),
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
                    name: len({entries[i].task_hash for i in items}) for name, items in splits.items()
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
                "input": input_counts,
                "exportable": exportable_counts,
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
