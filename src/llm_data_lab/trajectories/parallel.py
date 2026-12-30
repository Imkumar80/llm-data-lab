"""Run a function over batches in several processes, in order and with bounded memory."""

from __future__ import annotations

import multiprocessing
import os
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, TypeVar

Item = TypeVar("Item")
Result = TypeVar("Result")

MAX_AUTO_WORKERS = 8
# Starting processes takes longer than reading a small file.
SMALL_INPUT_BYTES = 20_000_000


def choose_workers(workers: int | None, source: str | Path) -> int:
    """Return ``workers``, or a number that suits the input and leaves most CPU cores free."""
    if workers is not None:
        if workers < 1:
            raise ValueError("workers must be at least 1")
        return workers
    path = Path(source)
    if path.is_file() and path.stat().st_size < SMALL_INPUT_BYTES:
        return 1
    return max(1, min(MAX_AUTO_WORKERS, (os.cpu_count() or 1) // 2))


def ordered_map(
    function: Callable[[Item], Result],
    items: Iterable[Item],
    workers: int,
) -> Iterator[Result]:
    """Yield ``function(item)`` in input order.

    At most two items per worker are in flight, so a slow consumer also slows the reader.
    With one worker everything runs in this process.
    """
    if workers == 1:
        yield from map(function, items)
        return
    # "spawn" is the only start method that is safe when this process already has threads.
    pool = ProcessPoolExecutor(workers, multiprocessing.get_context("spawn"))
    waiting: deque[Any] = deque()
    try:
        for item in items:
            waiting.append(pool.submit(function, item))
            if len(waiting) >= 2 * workers:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()
    except BrokenProcessPool:
        raise ValueError(
            "a worker process stopped, probably because memory ran out; try fewer workers"
        ) from None
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
