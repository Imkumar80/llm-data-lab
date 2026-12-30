"""Ingest raw traces into a scrubbed, canonical Parquet catalog."""

from __future__ import annotations

import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from llm_data_lab.pipeline import _ensure_distinct_paths, _software_environment, sha256_file
from llm_data_lab.trajectories import SCRUB_MODES, UNLABELLED_MODES
from llm_data_lab.trajectories.adapters import get_adapter
from llm_data_lab.trajectories.catalog import (
    CATALOG_SCHEMA_VERSION,
    CatalogWriter,
    trajectory_to_row,
)
from llm_data_lab.trajectories.schema import Trajectory, Verdict, finalize_trajectory
from llm_data_lab.trajectories.scrubber import scrub_trajectory


def _apply_label(trajectory: Trajectory, pass_reward: float | None, unlabelled: str) -> Trajectory:
    """Give a trajectory without a verdict one from its reward or the chosen default."""
    if trajectory.verdict is not Verdict.PENDING:
        return trajectory
    reward = trajectory.extra.get("source_reward")
    if pass_reward is not None and reward is not None:
        if not isinstance(reward, (int, float)) or not math.isfinite(reward):
            raise ValueError("reward must be a number")
        verdict = Verdict.GENUINE_PASS if reward >= pass_reward else Verdict.GENUINE_FAIL
    elif unlabelled == "pass":
        verdict = Verdict.GENUINE_PASS
    else:
        return trajectory
    extra = {name: value for name, value in trajectory.extra.items() if name != "source_reward"}
    return trajectory.model_copy(update={"verdict": verdict, "reward": reward, "extra": extra})


def ingest_traces(
    input_path: str | Path,
    output_path: str | Path,
    *,
    adapter: str = "openai_jsonl",
    scrub: str = "redact",
    on_error: str = "raise",
    pass_reward: float | None = None,
    unlabelled: str = "skip",
) -> dict[str, Any]:
    """Convert traces to a Parquet catalog and return an aggregate report.

    Source verdicts are kept, except that ``scrub="quarantine"`` marks records
    with findings as VOID. The output is only replaced when every record succeeds.

    ``on_error="skip"`` leaves out unusable records and reports them instead. Trajectories
    without a verdict pass when their reward is at least ``pass_reward`` and fail otherwise;
    ``unlabelled="pass"`` passes those that are still without one.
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
    input_checksum = sha256_file(source)
    destination.parent.mkdir(parents=True, exist_ok=True)

    seen_ids: set[str] = set()
    verdicts: Counter[str] = Counter()
    signals: Counter[str] = Counter()
    findings: Counter[str] = Counter()
    with_findings = without_tools = unsupported_blocks = unlabelled_with_reward = 0
    problems: list[str] = []
    skip = problems.append if on_error == "skip" else None
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with CatalogWriter(temporary) as writer:
            for record_number, trajectory in reader.iter_trajectories(source, skip):
                if trajectory.trajectory_id in seen_ids:
                    message = f"Record {record_number}: duplicate trajectory_id"
                    if skip:
                        skip(message)
                        continue
                    raise ValueError(message)
                try:
                    trajectory = _apply_label(trajectory, pass_reward, unlabelled)
                    trajectory, found = scrub_trajectory(trajectory, scrub)
                    row = trajectory_to_row(finalize_trajectory(trajectory))
                except Exception as exc:
                    # Drop the original error: its message could quote the record.
                    message = (
                        f"Record {record_number}: could not be processed ({type(exc).__name__})"
                    )
                    if skip:
                        skip(message)
                        continue
                    raise ValueError(message) from None
                seen_ids.add(trajectory.trajectory_id)
                writer.write_row(row)
                verdicts[row["verdict"]] += 1
                unlabelled_with_reward += (
                    row["verdict"] == "PENDING" and "source_reward" in trajectory.extra
                )
                findings.update(found)
                with_findings += bool(found)
                without_tools += not trajectory.declared_tools
                unsupported_blocks += trajectory.extra.get("unsupported_content_blocks", 0)
                signals["schema_invalid"] += not row["schema_valid"]
                signals["tool_noncompliant"] += not row["tool_compliant"]
                for name in ("has_env_error", "has_secret_leak", "has_recovery"):
                    signals[name] += row[name]
        if problems and not seen_ids:
            raise ValueError(f"no usable records in {source}. {problems[0]}")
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
        report["skipped_records"] = {"count": len(problems), "examples": problems[:20]}
        report["unlabelled_with_reward"] = unlabelled_with_reward
        report["configuration"].update(pass_reward=pass_reward, unlabelled=unlabelled)
    return report
