"""The interface every trace adapter implements."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Protocol

from llm_data_lab.trajectories.schema import Trajectory


class IngressAdapter(Protocol):
    name: str

    def iter_trajectories(
        self, path: str | Path, on_error: Callable[[str], None] | None = None
    ) -> Iterator[tuple[int, Trajectory]]:
        """Yield ``(record_number, trajectory)`` pairs, numbered from 1.

        Adapters only map fields. Scrubbing, hashes, and signals are applied by
        the ingest pipeline. Errors name the record and never include contents.
        With ``on_error``, unusable records are passed to it and skipped, and records
        are numbered by line.
        """
        ...
