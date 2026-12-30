"""Parquet storage for canonical trajectories.

Scalar fields are real columns so they can be filtered cheaply; nested fields
are JSON strings.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from llm_data_lab.trajectories.schema import Trajectory, TrajectorySignals, compute_signals

CATALOG_SCHEMA_VERSION = 1
_VERSION_KEY = b"llm_data_lab.trajectory_schema_version"
_JSON_COLUMNS = ("declared_tools", "steps", "rejection_reasons", "extra")
_SIGNAL_COLUMNS = tuple(TrajectorySignals.model_fields)

CATALOG_SCHEMA = pa.schema(
    [
        pa.field("trajectory_id", pa.string(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("task_hash", pa.string(), nullable=False),
        pa.field("verdict", pa.string(), nullable=False),
        pa.field("reward", pa.float64()),
        pa.field("schema_valid", pa.bool_(), nullable=False),
        pa.field("tool_compliant", pa.bool_(), nullable=False),
        pa.field("has_env_error", pa.bool_(), nullable=False),
        pa.field("has_secret_leak", pa.bool_(), nullable=False),
        pa.field("has_recovery", pa.bool_(), nullable=False),
        pa.field("last_result_is_env_error", pa.bool_(), nullable=False),
        pa.field("turn_count", pa.int64(), nullable=False),
        pa.field("action_skeleton_hash", pa.string(), nullable=False),
        *(pa.field(name, pa.string(), nullable=False) for name in _JSON_COLUMNS),
    ],
    metadata={_VERSION_KEY: str(CATALOG_SCHEMA_VERSION).encode()},
)


def trajectory_to_row(trajectory: Trajectory) -> dict[str, Any]:
    row = trajectory.model_dump()
    row["verdict"] = trajectory.verdict.value
    row.update(row.pop("signals"))
    for name in _JSON_COLUMNS:
        row[name] = json.dumps(row[name], ensure_ascii=False)
    for value in row.values():
        if isinstance(value, str):
            value.encode("utf-8")  # Fail on lone surrogates here, while the record is known.
    return row


def row_to_trajectory(row: dict[str, Any]) -> Trajectory:
    fields = dict(row)
    # Catalogs written before a signal was added do not have its column.
    missing = [name for name in _SIGNAL_COLUMNS if name not in fields]
    fields["signals"] = {name: fields.pop(name) for name in _SIGNAL_COLUMNS if name in fields}
    for name in _JSON_COLUMNS:
        fields[name] = json.loads(fields[name])
    trajectory = Trajectory.model_validate(fields)
    if missing:
        computed = compute_signals(trajectory)
        for name in missing:
            setattr(trajectory.signals, name, getattr(computed, name))
    return trajectory


class CatalogWriter:
    """Writes rows in batches so memory use does not grow with the catalog.

    A batch ends after ``batch_size`` rows or about ``batch_chars`` characters of text.
    """

    def __init__(
        self, path: str | Path, *, batch_size: int = 500, batch_chars: int = 16_000_000
    ) -> None:
        self._writer = pq.ParquetWriter(path, CATALOG_SCHEMA)
        self._batch_size = batch_size
        self._batch_chars = batch_chars
        self._chars = 0
        self._rows: list[dict[str, Any]] = []

    def __enter__(self) -> CatalogWriter:
        return self

    def __exit__(self, exc_type: object, *_: object) -> None:
        try:
            if exc_type is None:
                self._flush()
        finally:
            self._writer.close()

    def write_row(self, row: dict[str, Any]) -> None:
        self._rows.append(row)
        self._chars += sum(len(row[name]) for name in _JSON_COLUMNS)
        if len(self._rows) >= self._batch_size or self._chars >= self._batch_chars:
            self._flush()

    def _flush(self) -> None:
        if self._rows:
            self._writer.write_table(pa.Table.from_pylist(self._rows, schema=CATALOG_SCHEMA))
            self._rows = []
            self._chars = 0


def read_catalog(path: str | Path) -> Iterator[Trajectory]:
    """Yield trajectories from a catalog written by this version of the schema."""
    for rows in read_catalog_rows(path):
        for row in rows:
            yield row_to_trajectory(row)


def read_catalog_rows(path: str | Path, batch_bytes: int = 4_000_000) -> Iterator[list[dict[str, Any]]]:
    """Yield batches of undecoded rows of about ``batch_bytes``, for ``row_to_trajectory``."""
    with pq.ParquetFile(path) as parquet:
        version = (parquet.schema_arrow.metadata or {}).get(_VERSION_KEY)
        if version != str(CATALOG_SCHEMA_VERSION).encode():
            raise ValueError(f"{path}: not a version {CATALOG_SCHEMA_VERSION} trajectory catalog")
        metadata = parquet.metadata
        size = sum(metadata.row_group(i).total_byte_size for i in range(metadata.num_row_groups))
        batch_size = min(200, max(1, batch_bytes * metadata.num_rows // max(1, size)))
        for batch in parquet.iter_batches(batch_size=batch_size):
            yield batch.to_pylist()
