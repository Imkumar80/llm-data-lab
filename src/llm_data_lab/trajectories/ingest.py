"""Ingest raw traces into a scrubbed, canonical Parquet catalog."""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from llm_data_lab.pipeline import _ensure_distinct_paths, _software_environment, sha256_file
from llm_data_lab.trajectories import SCRUB_MODES, UNLABELLED_MODES
from llm_data_lab.trajectories.adapters import get_adapter
from llm_data_lab.trajectories.adapters.harbor import job_files, result_file
from llm_data_lab.trajectories.adapters.shapes import describe_fields
from llm_data_lab.trajectories.catalog import (
    CATALOG_SCHEMA_VERSION,
    CatalogWriter,
    trajectory_to_row,
)
from llm_data_lab.trajectories.parallel import choose_workers, ordered_map
from llm_data_lab.trajectories.schema import Trajectory, Verdict, finalize_trajectory
from llm_data_lab.trajectories.scrubber import scrub_trajectory

LABELS = {"true": True, "pass": True, "false": False, "fail": False}


class LabelError(ValueError):
    """An unusable label. The message never contains the value."""


def _input_checksum(source: Path) -> str:
    """Hash a file, or the names and contents of the files read from a job folder."""
    if not source.is_dir():
        return sha256_file(source)
    files = job_files(source)
    files += {path for path in (result_file(item)[0] for item in files) if path.exists()}
    lines = [f"{sha256_file(path)}  {path.relative_to(source).as_posix()}" for path in files]
    return hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()


def _find_field(extra: dict[str, Any], name: str) -> Any:
    """Look up a source field, following dots into nested objects."""
    if name in extra:
        return extra[name]
    value: Any = extra
    for part in name.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _apply_label(
    trajectory: Trajectory, pass_reward: float | None, unlabelled: str, label: Any = None
) -> Trajectory:
    """Give a trajectory without a verdict one from its label, reward, or the chosen default."""
    if trajectory.verdict is not Verdict.PENDING:
        return trajectory
    reward = trajectory.extra.get("source_reward")
    if label is not None:
        passed = LABELS.get(label.lower()) if isinstance(label, str) else label
        if passed not in (True, False):  # 1 and 0 are equal to these.
            raise LabelError("label must be true or false, or pass or fail")
        verdict = Verdict.GENUINE_PASS if passed else Verdict.GENUINE_FAIL
        if isinstance(reward, bool) or not isinstance(reward, (int, float)):
            reward = None
    elif pass_reward is not None and reward is not None:
        if not isinstance(reward, (int, float)) or not math.isfinite(reward):
            raise ValueError("reward must be a number")
        verdict = Verdict.GENUINE_PASS if reward >= pass_reward else Verdict.GENUINE_FAIL
    elif unlabelled == "pass":
        verdict = Verdict.GENUINE_PASS
    else:
        return trajectory
    extra = {name: value for name, value in trajectory.extra.items() if name != "source_reward"}
    return trajectory.model_copy(update={"verdict": verdict, "reward": reward, "extra": extra})


@dataclass(frozen=True)
class _Settings:
    adapter: str
    scrub: str
    pass_reward: float | None
    unlabelled: str
    label_field: str | None


@dataclass
class _Outcome:
    """What a worker made of one record. Exactly one of ``row`` and ``error`` is set."""

    record_number: int
    trajectory_id: str | None = None
    row: dict[str, Any] | None = None
    error: Exception | None = None
    findings: Counter[str] = field(default_factory=Counter)
    labelled: bool = False
    has_tools: bool = False
    has_source_reward: bool = False
    unsupported_blocks: int = 0
    field_names: tuple[str, ...] = ()


def _process(settings: _Settings, records: list[tuple[int, str, Any]]) -> list[_Outcome]:
    """Convert, label, and scrub a batch of records."""
    return [_process_one(settings, *record) for record in records]


def _process_one(settings: _Settings, record_number: int, place: str, record: Any) -> _Outcome:
    outcome = _Outcome(record_number)
    try:
        trajectory = get_adapter(settings.adapter).convert(record_number, place, record)
    except (TypeError, ValueError) as exc:
        outcome.error = type(exc)(str(exc))
        return outcome
    outcome.trajectory_id = trajectory.trajectory_id
    try:
        label = None
        if settings.label_field is not None:
            label = _find_field(trajectory.extra, settings.label_field)
            outcome.field_names = tuple(trajectory.extra)
        trajectory = _apply_label(trajectory, settings.pass_reward, settings.unlabelled, label)
        outcome.labelled = label is not None
        trajectory, outcome.findings = scrub_trajectory(trajectory, settings.scrub)
        outcome.row = trajectory_to_row(finalize_trajectory(trajectory))
    except Exception as exc:
        # Drop the original error: its message could quote the record.
        reason = exc if isinstance(exc, LabelError) else type(exc).__name__
        outcome.error = ValueError(f"Record {record_number}: could not be processed ({reason})")
        return outcome
    outcome.has_tools = bool(trajectory.declared_tools)
    outcome.has_source_reward = "source_reward" in trajectory.extra
    outcome.unsupported_blocks = trajectory.extra.get("unsupported_content_blocks", 0)
    return outcome


def _batches(
    records: Iterable[tuple[int, str, Any]], max_records: int = 200, max_bytes: int = 4_000_000
) -> Iterator[list[tuple[int, str, Any]]]:
    batch: list[tuple[int, str, Any]] = []
    size = 0
    for item in records:
        batch.append(item)
        size += len(item[2]) if isinstance(item[2], bytes) else 0
        if len(batch) >= max_records or size >= max_bytes:
            yield batch
            batch, size = [], 0
    if batch:
        yield batch


def ingest_traces(
    input_path: str | Path,
    output_path: str | Path,
    *,
    adapter: str = "openai_jsonl",
    scrub: str = "redact",
    on_error: str = "raise",
    pass_reward: float | None = None,
    unlabelled: str = "skip",
    label_field: str | None = None,
    workers: int | None = 1,
    on_progress: Callable[[int, int], None] | None = None,
    on_record: Callable[[int, str | None, str | None], None] | None = None,
) -> dict[str, Any]:
    """Convert traces to a Parquet catalog and return an aggregate report.

    Source verdicts are kept, except that ``scrub="quarantine"`` marks records
    with findings as VOID. The output is only replaced when every record succeeds.

    ``on_error="skip"`` leaves out unusable records and reports them instead. Trajectories
    without a verdict pass when their reward is at least ``pass_reward`` and fail otherwise;
    ``unlabelled="pass"`` passes those that are still without one. ``label_field`` names a
    source field holding true or false, or pass or fail, which is used before the reward.

    ``workers`` processes share the work when ``on_error`` is "skip"; None picks a number.
    ``on_progress`` receives the records and the approximate characters of text done so far.
    ``on_record`` receives each record's number, id, and the reason if it was left out.
    """
    if on_error not in ("raise", "skip"):
        raise ValueError("on_error must be 'raise' or 'skip'")
    if unlabelled not in UNLABELLED_MODES:
        raise ValueError(f"unlabelled must be one of {', '.join(UNLABELLED_MODES)}")
    if scrub not in SCRUB_MODES:
        raise ValueError(f"scrub mode must be one of {', '.join(SCRUB_MODES)}")
    reader = get_adapter(adapter)
    _ensure_distinct_paths(input_path, output_path)
    source, destination = Path(input_path), Path(output_path)
    input_checksum = _input_checksum(source)
    destination.parent.mkdir(parents=True, exist_ok=True)

    seen_ids: set[str] = set()
    verdicts: Counter[str] = Counter()
    signals: Counter[str] = Counter()
    findings: Counter[str] = Counter()
    with_findings = without_tools = unsupported_blocks = unlabelled_with_reward = 0
    env_error_carried_on = 0
    problems: list[str] = []
    labels_found = 0
    fields_seen: dict[str, Any] = {}
    characters = 0

    def skip_record(message: str, record_number: int | None = None) -> None:
        problems.append(message)
        if on_record:
            on_record(record_number or 0, None, message)

    skip = skip_record if on_error == "skip" else None
    skip_unread = (lambda message: skip_record(message)) if skip else None
    # In strict mode, reading ahead could report a later error first.
    processes = choose_workers(workers, source) if skip else 1
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with CatalogWriter(temporary) as writer:
            settings = _Settings(adapter, scrub, pass_reward, unlabelled, label_field)
            batches = _batches(reader.iter_records(source, skip_unread))
            done = ordered_map(partial(_process, settings), batches, processes)
            for outcome in (item for batch in done for item in batch):
                error = outcome.error
                if outcome.trajectory_id is not None and outcome.trajectory_id in seen_ids:
                    error = ValueError(f"Record {outcome.record_number}: duplicate trajectory_id")
                fields_seen.update(dict.fromkeys(outcome.field_names))
                if error is not None:
                    if skip is None:
                        raise error
                    skip(str(error), outcome.record_number)
                    continue
                row = outcome.row
                seen_ids.add(outcome.trajectory_id)
                writer.write_row(row)
                if on_record:
                    on_record(outcome.record_number, outcome.trajectory_id, None)
                labels_found += outcome.labelled
                verdicts[row["verdict"]] += 1
                unlabelled_with_reward += row["verdict"] == "PENDING" and outcome.has_source_reward
                env_error_carried_on += (
                    row["has_env_error"] and not row["last_result_is_env_error"]
                )
                findings.update(outcome.findings)
                with_findings += bool(outcome.findings)
                without_tools += not outcome.has_tools
                unsupported_blocks += outcome.unsupported_blocks
                signals["schema_invalid"] += not row["schema_valid"]
                signals["tool_noncompliant"] += not row["tool_compliant"]
                for name in ("has_env_error", "has_secret_leak", "has_recovery"):
                    signals[name] += row[name]
                characters += len(row["steps"])
                if on_progress:
                    on_progress(len(seen_ids) + len(problems), characters)
        if problems and not seen_ids:
            raise ValueError(f"no usable records in {source}. {problems[0]}")
        if label_field is not None and seen_ids and not labels_found:
            raise ValueError(
                f"no record has a true/false or pass/fail value in the --label-field; "
                f"{describe_fields(fields_seen)}"
            )
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    report = {
        "schema_version": 1,
        "input": {
            "path": str(source),
            "sha256": input_checksum,
            "trajectories": len(seen_ids),
        },
        "output": {
            "path": str(destination),
            "sha256": sha256_file(destination),
            "trajectories": len(seen_ids),
            "catalog_schema_version": CATALOG_SCHEMA_VERSION,
        },
        "verdicts": dict(sorted(verdicts.items())),
        "signals": dict(signals),
        "scrubbing": {
            "mode": scrub,
            "trajectories_with_findings": with_findings,
            "findings_by_type": dict(sorted(findings.items())),
        },
        "trajectories_without_declared_tools": without_tools,
        "unsupported_content_blocks": unsupported_blocks,
        "configuration": {"adapter": adapter, "scrub": scrub},
        "software": _software_environment(),
        "scope_note": "Pattern-based scrubbing is best effort; review data before sharing it.",
    }
    if skip:
        report["env_error_carried_on"] = env_error_carried_on
        report["skipped_records"] = {"count": len(problems), "examples": problems[:20]}
        report["unlabelled_with_reward"] = unlabelled_with_reward
        report["configuration"].update(
            pass_reward=pass_reward, unlabelled=unlabelled, label_field=label_field
        )
    return report
