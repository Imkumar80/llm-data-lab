"""Ingest raw traces into a scrubbed, canonical Parquet catalog."""

from __future__ import annotations

import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from llm_data_lab.pipeline import _ensure_distinct_paths, _software_environment, sha256_file
from llm_data_lab.trajectories import SCRUB_MODES
from llm_data_lab.trajectories.adapters import get_adapter
from llm_data_lab.trajectories.catalog import (
    CATALOG_SCHEMA_VERSION,
    CatalogWriter,
    trajectory_to_row,
)
from llm_data_lab.trajectories.schema import finalize_trajectory
from llm_data_lab.trajectories.scrubber import scrub_trajectory


def ingest_traces(
    input_path: str | Path,
    output_path: str | Path,
    *,
    adapter: str = "openai_jsonl",
    scrub: str = "redact",
) -> dict[str, Any]:
    """Convert traces to a Parquet catalog and return an aggregate report.

    Source verdicts are kept, except that ``scrub="quarantine"`` marks records
    with findings as VOID. The output is only replaced when every record succeeds.
    """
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
    with_findings = without_tools = unsupported_blocks = 0
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with CatalogWriter(temporary) as writer:
            for record_number, trajectory in reader.iter_trajectories(source):
                if trajectory.trajectory_id in seen_ids:
                    raise ValueError(f"Record {record_number}: duplicate trajectory_id")
                seen_ids.add(trajectory.trajectory_id)
                try:
                    trajectory, found = scrub_trajectory(trajectory, scrub)
                    row = trajectory_to_row(finalize_trajectory(trajectory))
                except Exception as exc:
                    # Drop the original error: its message could quote the record.
                    raise ValueError(
                        f"Record {record_number}: could not be processed ({type(exc).__name__})"
                    ) from None
                writer.write_row(row)
                verdicts[row["verdict"]] += 1
                findings.update(found)
                with_findings += bool(found)
                without_tools += not trajectory.declared_tools
                unsupported_blocks += trajectory.extra.get("unsupported_content_blocks", 0)
                signals["schema_invalid"] += not row["schema_valid"]
                signals["tool_noncompliant"] += not row["tool_compliant"]
                for name in ("has_env_error", "has_secret_leak", "has_recovery"):
                    signals[name] += row[name]
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    return {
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
