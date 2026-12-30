"""Token counts for the training files, using the tokenizer of a chosen model.

Only ``tokenizer.json`` is read, and no code that comes with a model is run. The file is downloaded
from Hugging Face when a person picks a model that is not on this computer yet. Nothing about the
log is sent.
"""

from __future__ import annotations

import heapq
import json
import os
import re
import threading
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from llm_data_lab.pipeline import sha256_file
from llm_data_lab.token_stats import _quantile

PARTS = ("system", "user", "assistant", "thinking", "calls", "tool", "definitions")
MAX_TOKENIZER_BYTES = 200_000_000
ROWS = 16
MISSING = (
    'Counting tokens needs one more package. Run pip install "llm-data-lab[trajectories]" and '
    "start the studio again."
)
# One model for each family; the others in a family nearly always share its tokenizer.
# The last item says whether Hugging Face asks for a login.
POPULAR = (
    ("Qwen 3", "Qwen/Qwen3-4B", False),
    ("Qwen 3.5", "Qwen/Qwen3.5-4B", False),
    ("Llama 3", "meta-llama/Llama-3.1-8B-Instruct", True),
    ("Gemma 4", "google/gemma-4-E4B-it", False),
    ("Ministral 3", "mistralai/Ministral-3-8B-Instruct-2512", False),
    ("DeepSeek V3", "deepseek-ai/DeepSeek-V3", False),
    ("gpt-oss", "openai/gpt-oss-20b", False),
    ("Phi 4", "microsoft/phi-4", False),
    ("GLM 4.7", "zai-org/GLM-4.7", False),
    ("Granite 4", "ibm-granite/granite-4.0-micro", False),
    ("OLMo 3", "allenai/Olmo-3-7B-Instruct", False),
    ("SmolLM 3", "HuggingFaceTB/SmolLM3-3B", False),
)
LONGEST = 10


def find_tokenizers() -> dict[str, Path]:
    """Find tokenizers that Hugging Face tools have already saved here, by model name."""
    home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    hub = Path(os.environ.get("HF_HUB_CACHE") or home / "hub")
    found: dict[str, Path] = {}
    try:
        paths = sorted(
            hub.glob("models--*/snapshots/*/tokenizer.json"), key=lambda p: p.stat().st_mtime
        )
    except OSError:
        return {}
    for path in paths:  # The newest copy of each model wins.
        found[path.parts[-4].removeprefix("models--").replace("--", "/")] = path
    return dict(sorted(found.items(), key=lambda item: item[0].lower()))


def model_name(text: str) -> str:
    """Turn what a person typed or pasted into a model name such as ``Qwen/Qwen3-4B``."""
    name = re.sub(r"^(https?://)?(www\.)?(huggingface\.co|hf\.co)/", "", text.strip())
    name = "/".join(name.split("?")[0].rstrip("/").split("/")[:2])
    if len(name) > 200 or not re.fullmatch(r"[A-Za-z0-9][\w.-]*(/[A-Za-z0-9][\w.-]*)?", name, re.A):
        raise ValueError("Type a model name as it is on Hugging Face, such as Qwen/Qwen3-4B.")
    return name


def download_tokenizer(name: str) -> Path:
    """Fetch one model's ``tokenizer.json`` into the usual Hugging Face folder."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    try:
        from huggingface_hub import errors, hf_hub_download
    except ImportError:
        raise ValueError(MISSING) from None
    own_file = "You can also download its tokenizer.json yourself and choose that file."
    try:
        return Path(hf_hub_download(name, "tokenizer.json"))
    except errors.GatedRepoError:
        raise ValueError(
            f"{name} asks you to accept its licence first. Accept it on huggingface.co, run "
            f"hf auth login in a terminal, and try again. {own_file}"
        ) from None
    except errors.RepositoryNotFoundError:
        raise ValueError(
            f"There is no public model called {name} on Hugging Face. Check the spelling."
        ) from None
    except (errors.LocalEntryNotFoundError, errors.OfflineModeIsEnabled):
        raise ValueError(
            f"Hugging Face could not be reached, and the tokenizer of {name} is not on this "
            "computer yet. Check the connection, or choose a tokenizer.json file."
        ) from None
    except errors.EntryNotFoundError:
        raise ValueError(
            f"{name} has no tokenizer.json file. Choose another model of the same family."
        ) from None
    except errors.HfHubHTTPError:
        raise ValueError(f"Hugging Face refused the download. Try again later. {own_file}") from None


def load_tokenizer(path: Path) -> Any:
    # The library uses every CPU core unless this is set before its first use.
    os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, min(8, (os.cpu_count() or 1) // 2))))
    try:
        from tokenizers import Tokenizer
    except ImportError:
        raise ValueError(MISSING) from None
    try:
        tokenizer = Tokenizer.from_file(str(path))
    except Exception:  # The library raises plain Exception.
        raise ValueError("This is not a tokenizer.json file that can be read.") from None
    # Some files ask for long texts to be cut or short ones filled up, which would falsify counts.
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def _rows(path: Path) -> Iterator[list[dict[str, Any]]]:
    if path.suffix == ".parquet":
        with pq.ParquetFile(path) as table:
            for batch in table.iter_batches(batch_size=ROWS):
                yield batch.to_pylist()
        return
    with path.open(encoding="utf-8") as lines:
        batch = []
        for line in lines:
            batch.append(json.loads(line))
            if len(batch) == ROWS:
                yield batch
                batch = []
        if batch:
            yield batch


def _texts(message: dict[str, Any]) -> Iterator[tuple[str, str]]:
    if message.get("reasoning_content"):
        yield "thinking", message["reasoning_content"]
    if message.get("content"):
        yield message["role"], message["content"]
    for call in message.get("tool_calls") or []:
        arguments = call["function"]["arguments"]
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        yield "calls", call["function"]["name"]
        yield "calls", arguments


def _definitions(row: dict[str, Any]) -> list[tuple[str, str]]:
    return [("definitions", row["tools"])] if row.get("tools") else []


def _spread(lengths: Counter[int]) -> dict[str, int]:
    total = sum(lengths.values())
    result = {name: _quantile(lengths, total, p) for name, p in
              (("p50", 0.5), ("p90", 0.9), ("p95", 0.95), ("p99", 0.99))}
    return {"min": min(lengths, default=0), **result, "max": max(lengths, default=0)}


def count_tokens(
    tokenizer: Any,
    files: list[tuple[str, Path]],
    numbers: dict[str, list[int]],
    on_progress: Callable[[int], None] = lambda _: None,
) -> tuple[dict[str, Any], dict[int, tuple[int, int]]]:
    """Count the tokens in exported ``(format, path)`` files.

    ``numbers`` gives the record numbers for each trajectory id, in file order. Returns the
    summary and ``(all tokens, trained-on tokens)`` for each record number.
    """
    waiting = {name: deque(items) for name, items in numbers.items()}
    tokens: Counter[str] = Counter()
    trained: Counter[str] = Counter()
    lengths: Counter[int] = Counter()
    pair_lengths: Counter[int] = Counter()
    pair_tokens: Counter[str] = Counter()
    each: dict[int, tuple[int, int]] = {}
    characters = rows_done = pairs = 0

    def measure(texts: list[str]) -> list[int]:
        return [len(item) for item in tokenizer.encode_batch(texts, add_special_tokens=False)]

    for file_format, path in files:
        for rows in _rows(path):
            # (row, part, is it trained on, text)
            pieces: list[tuple[int, str, bool, str]] = []
            for index, row in enumerate(rows):
                pieces += [(index, part, False, text) for part, text in _definitions(row)]
                if file_format == "sft_trl":
                    for message, mask in zip(row["messages"], row["loss_masks"], strict=True):
                        pieces += [(index, part, bool(mask), t) for part, t in _texts(message)]
                else:
                    for side in ("prompt", "chosen", "rejected"):
                        for message in row[side]:
                            pieces += [(index, side, False, text) for _, text in _texts(message)]
            sums: defaultdict[int, Counter[str]] = defaultdict(Counter)
            counts = measure([piece[3] for piece in pieces])
            for (index, part, mask, text), count in zip(pieces, counts, strict=True):
                sums[index][part] += count
                if file_format == "sft_trl":
                    characters += len(text)
                    tokens[part] += count
                    if mask:
                        trained[part] += count
                        sums[index]["trained"] += count
            for index, row in enumerate(rows):
                here = sums[index]
                if file_format == "sft_trl":
                    length = sum(here.values()) - here["trained"]
                    lengths[length] += 1
                    known = waiting.get(row["trajectory_id"])
                    if known:
                        each[known.popleft()] = (length, here["trained"])
                else:
                    pairs += 1
                    pair_tokens.update({s: here[s] for s in ("prompt", "chosen", "rejected")})
                    shared = here["definitions"] + here["prompt"]
                    pair_lengths[shared + max(here["chosen"], here["rejected"])] += 1
            rows_done += len(rows)
            on_progress(rows_done)
    total = tokens.total()
    longest = heapq.nlargest(LONGEST, each.items(), key=lambda item: item[1][0])
    summary = {
        "conversations": lengths.total(),
        "tokens": total,
        "trained": trained.total(),
        "characters": characters,
        "parts": {p: {"tokens": tokens[p], "trained": trained[p]} for p in PARTS if tokens[p]},
        "spread": _spread(lengths) if lengths else None,
        "lengths": sorted(lengths.items()),
        "longest": [{"number": n, "tokens": a, "trained": t} for n, (a, t) in longest],
        "pairs": {
            "count": pairs, "tokens": dict(pair_tokens), "lengths": sorted(pair_lengths.items()),
            "spread": _spread(pair_lengths),
        } if pairs else None,
    }
    return summary, each


class Stopped(Exception):
    pass


class TokenCount:
    """One count of a checked file, made in the background."""

    def __init__(
        self, name: str, path: Path | None, files: list[tuple[str, Path]],
        numbers: dict[str, list[int]], rows: int, report: Path,
    ) -> None:
        self.name, self.path, self.files, self.numbers = name, path, files, numbers
        self.rows, self.report = rows, report
        # Without a path, the tokenizer has to be downloaded first.
        self.stage, self.done = "counting" if path else "downloading", 0
        self.error: str | None = None
        self.summary: dict[str, Any] = {}
        self.each: dict[int, tuple[int, int]] = {}
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def _progress(self, done: int) -> None:
        self.done = done
        if self._stop.is_set():
            raise Stopped

    def _work(self) -> None:
        try:
            if self.path is None:
                self.path = download_tokenizer(self.name)
                with self._lock:
                    if self._stop.is_set():
                        raise Stopped
                    self.stage = "counting"
            tokenizer = load_tokenizer(self.path)
            snapshot = self.path.parent
            summary, self.each = count_tokens(
                tokenizer, self.files, self.numbers, self._progress
            )
            self.summary = {
                "tokenizer": {
                    "name": self.name,
                    "revision": snapshot.name if snapshot.parent.name == "snapshots" else None,
                    "sha256": sha256_file(self.path),
                    "vocabulary": tokenizer.get_vocab_size(),
                },
                "counted": "message text, thinking, tool calls and tool definitions, without the "
                "markers that a chat template adds",
                **summary,
            }
            self.report.write_text(json.dumps(self.summary, indent=2) + "\n", encoding="utf-8")
            self.stage = "done"
        except Stopped:
            self.stage = "stopped"
        except (OSError, ValueError) as exc:
            self.stage, self.error = "failed", str(exc)
        except MemoryError:
            self.stage, self.error = "failed", "There is not enough memory to count this file."
        except BaseException as exc:  # The library's own failures are not ordinary exceptions.
            self.stage = "failed"
            self.error = f"The tokenizer could not count this file ({type(exc).__name__})."

    def stop(self) -> None:
        """Stop and wait, so that the files can be replaced or deleted."""
        with self._lock:
            self._stop.set()
            reading = self.stage != "downloading"
        if reading:  # A download does not touch the files, and may take a while to give up.
            self._thread.join()

    def status(self) -> dict[str, Any]:
        return {
            "stage": self.stage, "done": self.done, "rows": self.rows, "error": self.error,
            "name": self.name, **({"result": self.summary} if self.stage == "done" else {}),
        }
