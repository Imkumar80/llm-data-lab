"""Checksums, step/token counts, and verification for the curation audit report."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from blake3 import blake3

from llm_data_lab.token_stats import _token_ids
from llm_data_lab.trajectories.exporters import read_columns
from llm_data_lab.trajectories.plan import Entry
from llm_data_lab.trajectories.schema import (
    QUARANTINED_VERDICTS,
    Step,
    Trajectory,
    canonical_json,
)

_ID_COLUMNS = {
    "sft_trl": ["trajectory_id"],
    "dpo_pairs": ["chosen_trajectory_id", "rejected_trajectory_id"],
}


def blake3_file(path: str | Path) -> str:
    digest = blake3()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _step_text(step: Step) -> str:
    parts = [step.thinking, step.content]
    for call in step.tool_calls:
        arguments = call.raw_arguments
        parts += [call.name, canonical_json(call.arguments) if arguments is None else arguments]
    return "\n".join(part for part in parts if part)


def step_token_counts(trajectories: Iterable[Trajectory], tokenizer: Any | None) -> dict[str, Any]:
    """Count steps and tokens per role, split by loss mask.

    Counts cover message text only, not chat-template markup. Without a tokenizer
    they are whitespace-separated words, a rough stand-in for tokens.
    """
    counts = {
        role: {"trainable_steps": 0, "masked_steps": 0, "trainable_tokens": 0, "masked_tokens": 0}
        for role in ("system", "user", "assistant", "tool")
    }
    for trajectory in trajectories:
        for step in trajectory.steps:
            text = _step_text(step)
            if tokenizer is None:
                tokens = len(text.split())
            else:
                try:
                    tokens = len(_token_ids(tokenizer, text)) if text.strip() else 0
                except Exception as exc:
                    raise ValueError(f"Tokenizer failed ({type(exc).__name__})") from None
            kind = "trainable" if step.loss_mask else "masked"
            counts[step.role][f"{kind}_steps"] += 1
            counts[step.role][f"{kind}_tokens"] += tokens
    return counts


def add_counts(total: dict[str, Any], more: dict[str, Any]) -> None:
    """Add one ``step_token_counts`` result to another, in place."""
    for role, counts in more.items():
        for name, number in counts.items():
            total[role][name] += number


def verify_exports(
    directory: Path,
    files: dict[str, dict[str, Any]],
    curated: Iterable[Trajectory | Entry],
) -> int:
    """Re-read written exports and check them; return the train/val task overlap.

    Raises if a row count is wrong, a quarantined trajectory was exported, or a
    task appears in both splits.
    """
    trainable = {t.trajectory_id for t in curated if t.verdict not in QUARANTINED_VERDICTS}
    tasks: dict[str, set[str]] = {"train": set(), "val": set(), "all": set()}
    for name, details in files.items():
        id_columns = _ID_COLUMNS[details["format"]]
        rows = read_columns(directory / name, ["task_hash", *id_columns])
        if len(rows) != details["rows"]:
            raise ValueError(f"{name}: row count does not match the export")
        if any(row[column] not in trainable for row in rows for column in id_columns):
            raise ValueError(f"{name}: contains a trajectory that is not trainable")
        tasks[details["split"]].update(row["task_hash"] for row in rows)
    overlap = len(tasks["train"] & tasks["val"])
    if overlap:
        raise ValueError(f"{overlap} tasks appear in both train and validation exports")
    return overlap
