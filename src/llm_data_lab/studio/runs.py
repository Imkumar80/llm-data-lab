"""Files opened in the studio: receiving, checking, and reading them back."""

from __future__ import annotations

import json
import re
import secrets
import shutil
import threading
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, BinaryIO

import pyarrow.compute as pc
import pyarrow.parquet as pq

from llm_data_lab.studio.tokens import (
    MAX_TOKENIZER_BYTES,
    POPULAR,
    TokenCount,
    find_tokenizers,
    load_tokenizer,
    model_name,
)
from llm_data_lab.trajectories.adapters import get_adapter
from llm_data_lab.trajectories.catalog import row_to_trajectory
from llm_data_lab.trajectories.cel_engine import load_config
from llm_data_lab.trajectories.curate import Trace, curate_catalog
from llm_data_lab.trajectories.ingest import LABELS, ingest_traces
from llm_data_lab.trajectories.outcomes import (
    OUTCOMES,
    Record,
    build_records,
    inspect,
    shared_tasks,
    summarize_records,
)
from llm_data_lab.trajectories.parallel import choose_workers
from llm_data_lab.trajectories.prepare import DEFAULT_CONFIG
from llm_data_lab.trajectories.schema import Trajectory, observation_failed
from llm_data_lab.trajectories.surgery import operate

SUFFIXES = (".jsonl", ".json", ".parquet")
SAMPLE = 300
CHUNK = 1024 * 1024
SPARE_BYTES = 1_000_000_000
# A field with one of these names is suggested as the label.
LABEL_NAMES = {
    "resolved", "success", "successful", "is_correct", "correct", "passed", "is_success",
    "target", "label", "solved",
}
STAGES = ("receiving", "opening", "ready", "reading", "checking", "writing", "done")


class StudioError(ValueError):
    """A problem that can be shown to the user as it is."""


class Cancelled(Exception):
    pass


def safe_name(name: str) -> str:
    """Turn a browser's file name into a plain one that cannot leave its folder."""
    name = re.sub(r"[^A-Za-z0-9._ -]+", "_", re.split(r"[/\\]", name)[-1]).strip(". ")
    if Path(name).suffix.lower() not in SUFFIXES or not Path(name).stem:
        raise StudioError("Choose a .jsonl, .json or .parquet file.")
    return name[-120:]


class Run:
    """One opened file and, once checked, its results."""

    def __init__(self, folder: Path, name: str, source: Path | None = None) -> None:
        self.id = secrets.token_urlsafe(9)
        self.name = name
        self.folder = folder / self.id
        self.folder.mkdir(parents=True)
        self.source = source or self.folder / name
        self.size = 0
        self.example = False
        self.stage = "receiving"
        self.done = 0
        self.error: str | None = None
        self.seconds: dict[str, float] = {}
        self.labels: dict[str, Any] = {}
        self.options: dict[str, Any] = {}
        self.records: list[Record] = []
        self.trace: Trace | None = None
        self.summary: dict[str, Any] = {}
        self.report: dict[str, Any] = {}
        self.cancelled = threading.Event()
        self.tokens: TokenCount | None = None
        self._by_position: list[Record] = []
        self._searches: dict[str, set[int]] = {}
        self._stage_started = time.monotonic()

    def _enter(self, stage: str) -> None:
        now = time.monotonic()
        if self.stage not in ("ready", "done"):  # Do not count time spent waiting for a person.
            self.seconds[self.stage] = round(now - self._stage_started, 2)
        self.stage, self._stage_started, self.done = stage, now, 0

    def _progress(self, done: int) -> None:
        self.done = done
        if self.cancelled.is_set():
            raise Cancelled

    def status(self) -> dict[str, Any]:
        return {
            "id": self.id, "name": self.name, "size": self.size, "stage": self.stage,
            "done": self.done, "error": self.error, "seconds": self.seconds,
            "elapsed": round(time.monotonic() - self._stage_started, 1),
            "labels": self.labels, "options": self.options,
            "example": self.example,
        }

    # Opening

    def receive(self, stream: BinaryIO, length: int) -> None:
        """Copy an uploaded file into the private folder."""
        free = shutil.disk_usage(self.folder).free
        if length * 2 + SPARE_BYTES > free:
            raise StudioError(
                f"This file needs about {(length * 2 + SPARE_BYTES) / 1e9:.1f} GB of free disk "
                f"space, and {free / 1e9:.1f} GB is free. Start the studio with --work-dir on "
                "a larger disk."
            )
        remaining = length
        with self.source.open("xb") as output:
            while remaining:
                block = stream.read(min(CHUNK, remaining))
                if not block:
                    raise StudioError("The upload stopped before the whole file arrived.")
                output.write(block)
                remaining -= len(block)
                self._progress(length - remaining)

    def open(self) -> None:
        """Look at the first records and find fields that could say pass or fail."""
        self._enter("opening")
        if not self.source.is_dir():
            self.size = self.source.stat().st_size
        if self.source.suffix.lower() == ".parquet":
            self.source = self._parquet_to_jsonl()
        problems: list[str] = []
        records = get_adapter("openai_jsonl").iter_trajectories(self.source, problems.append)
        sample = []
        for _, trajectory in records:
            sample.append(trajectory)
            if len(sample) >= SAMPLE or len(problems) >= SAMPLE:
                break
        if not sample:
            raise StudioError(explain(problems[0] if problems else ""))
        self.labels = find_labels(sample)
        self._enter("ready")

    def _parquet_to_jsonl(self) -> Path:
        target = self.folder / f"{self.source.stem}.from-parquet.jsonl"
        try:
            with pq.ParquetFile(self.source) as table, target.open("w", encoding="utf-8") as out:
                count = 0
                for batch in table.iter_batches(batch_size=50):
                    for row in batch.to_pylist():
                        out.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                        count += 1
                    self._progress(count)
        except (OSError, ValueError) as exc:  # Arrow errors are ValueErrors.
            raise StudioError(f"This is not a readable Parquet file ({type(exc).__name__}).") from None
        return target

    # Checking

    def check(self, options: dict[str, Any], workers: int | None) -> None:
        """Run the same steps as ``prepare`` and keep what happened to each record."""
        self.options = options
        read: list[tuple[int, str | None, str | None]] = []
        catalog = self.folder / "catalog.parquet"
        config = self.folder / "curate.yaml"
        text = DEFAULT_CONFIG.read_text(encoding="utf-8")
        if options["format"] == "jsonl":
            text = re.sub(r"(out: \w+)\.parquet", r"\1.jsonl", text)
        config.write_text(text, encoding="utf-8")
        self._enter("reading")
        try:
            source = ingest_traces(
                self.source, catalog, on_error="skip",
                label_field=options["label_field"], pass_reward=options["pass_reward"],
                unlabelled=options["unlabelled"], workers=workers,
                on_progress=lambda count, _: self._progress(count),
                on_record=lambda *item: read.append(item),
            )
            del source["output"]
            source["input"]["path"] = self.name
            self._enter("checking")

            def progress(stage: str, count: int) -> None:
                if stage != self.stage:
                    self._enter(stage)
                self._progress(count)

            def keep(trace: Trace) -> None:
                self.trace = trace

            self.report = curate_catalog(
                catalog, config, self.folder / "output", source_report=source,
                workers=choose_workers(workers, self.source), inspect=inspect,
                on_trace=keep, on_progress=progress,
            )
        except Cancelled:
            catalog.unlink(missing_ok=True)
            raise
        # Messages about records the reader could not open may arrive early.
        self.records = build_records(read, self.trace)
        self._by_position = [r for r in self.records if r.position is not None]
        self.summary = {
            **summarize_records(self.records, self.trace.pairs),
            "shared_tasks": shared_tasks(self.trace),
            "pair_tasks": len({self.trace.examined[b].entry.task_hash for _, b in self.trace.pairs}),
            "redactions": self.report["source"]["scrubbing"]["findings_by_type"],
            "carried_on": self.report["source"]["env_error_carried_on"],
        }
        self._enter("done")

    # Reading back

    def overview(self) -> dict[str, Any]:
        files = [
            {
                "name": name, "rows": item["rows"], "format": item["format"],
                "split": item.get("split"),
                "size": (self.folder / "output" / name).stat().st_size,
            }
            for name, item in self.report["outputs"].items()
        ]
        return {**self.summary, "files": files, "command": self.command()}

    # Tokens

    def count_tokens(self, name: str, tokenizer: Path | None) -> None:
        outputs = [
            (item["format"], self.folder / "output" / file, item["rows"])
            for file, item in self.report["outputs"].items()
            if item["format"] in ("sft_trl", "dpo_pairs")
        ]
        if not any(kind == "sft_trl" and rows for kind, _, rows in outputs):
            raise StudioError("Nothing was exported for SFT, so there are no tokens to count.")
        numbers: dict[str, list[int]] = {}
        for record in self.records:
            if record.outcome == "sft":
                numbers.setdefault(record.trajectory_id, []).append(record.number)
        self.stop_tokens()
        self.tokens = TokenCount(
            name, tokenizer, [(kind, path) for kind, path, _ in outputs], numbers,
            sum(rows for *_, rows in outputs), self.folder / "output" / "token_report.json",
        )

    def stop_tokens(self) -> None:
        if self.tokens:
            self.tokens.stop()
            self.tokens = None
        (self.folder / "output" / "token_report.json").unlink(missing_ok=True)

    def command(self) -> str:
        parts = ["llm-data-lab prepare", f'"{self.name}"' if " " in self.name else self.name]
        if self.options["label_field"]:
            parts.append(f"--label-field {self.options['label_field']}")
        if self.options["pass_reward"] is not None:
            parts.append(f"--pass-reward {self.options['pass_reward']:g}")
        if self.options["unlabelled"] == "pass":
            parts.append("--unlabelled pass")
        return " ".join([*parts, "-o training_data"])

    def _row(self, record: Record) -> dict[str, Any]:
        details = record.details
        return {
            "number": record.number, "id": record.trajectory_id, "outcome": record.outcome,
            "reason": record.reason, "position": record.position, "split": record.split,
            "preview": details.preview if details else "",
            "messages": details.assistant_messages if details else None,
            "tools": sum(results for results, _ in details.tools.values()) if details else 0,
            "failed": sum(failed for _, failed in details.tools.values()) if details else 0,
        }

    def find(
        self, outcome: str = "", tool: str = "", reason: str = "", query: str = "",
        offset: int = 0, limit: int = 50,
    ) -> dict[str, Any]:
        """List records that match every filter, one page at a time."""
        if outcome and outcome not in OUTCOMES:
            raise StudioError("Unknown outcome.")
        matches = self._search(query) if query else None
        found = [
            record for record in self.records
            if (not outcome or record.outcome == outcome)
            and (not reason or record.reason == reason)
            and (not tool or (record.details and tool in record.details.tools))
            and (matches is None or record.position in matches)
        ]
        return {"total": len(found), "records": [self._row(r) for r in found[offset:offset + limit]]}

    def _search(self, query: str) -> set[int]:
        if query not in self._searches:
            # Steps are stored as JSON, so the query has to be escaped in the same way.
            needle = json.dumps(query, ensure_ascii=False)[1:-1]
            lowered = query.lower()
            found = {
                r.position for r in self._by_position if lowered in r.trajectory_id.lower()
            }
            start = 0
            with pq.ParquetFile(self.folder / "catalog.parquet") as table:
                for group in range(table.num_row_groups):
                    column = table.read_row_group(group, columns=["steps"]).column(0)
                    mask = pc.match_substring(column, needle, ignore_case=True).to_pylist()
                    found.update(start + i for i, hit in enumerate(mask) if hit)
                    start += len(mask)
            if len(self._searches) > 20:
                self._searches.clear()
            self._searches[query] = found
        return self._searches[query]

    def _load(self, position: int) -> tuple[Trajectory, Trajectory]:
        """Return one record as it was read, and as it is after editing."""
        with pq.ParquetFile(self.folder / "catalog.parquet") as table:
            for group in range(table.num_row_groups):
                rows = table.metadata.row_group(group).num_rows
                if position < rows:
                    (row,) = table.read_row_group(group).slice(position, 1).to_pylist()
                    break
                position -= rows
        original = row_to_trajectory(row)
        surgery = load_config(self.folder / "curate.yaml").surgery
        return original, operate(original, **surgery.model_dump())[0]

    def record(self, number: int) -> dict[str, Any]:
        record = next((r for r in self.records if r.number == number), None)
        if record is None:
            raise StudioError("There is no record with this number.")
        result = {**self._row(record), "step": record.step, "steps": [], "linked": []}
        if self.tokens and number in self.tokens.each:
            result["tokens"], result["trained_tokens"] = self.tokens.each[number]
        for position in record.linked[:50]:
            other = self._by_position[position]
            result["linked"].append(
                {"number": other.number, "id": other.trajectory_id, "outcome": other.outcome}
            )
        if record.position is None:
            return result
        original, edited = self._load(record.position)
        exported = record.outcome in ("sft", "fail_paired")
        # Exported records are shown exactly as written; others as they were read.
        shown = edited if exported else original
        result.update(
            exported=exported,
            removed_steps=record.details.removed_steps if exported else 0,
            steps=[_step(shown, step) for step in shown.steps],
            declared_tools=shown.declared_tools,
        )
        return result

    def pairs(self, offset: int = 0, limit: int = 50) -> dict[str, Any]:
        pairs = self.trace.pairs
        rows = []
        for index, (good, bad) in enumerate(pairs[offset:offset + limit], offset):
            chosen, rejected = self._by_position[good], self._by_position[bad]
            rows.append(
                {"index": index, "chosen": self._row(chosen), "rejected": self._row(rejected)}
            )
        return {"total": len(pairs), "pairs": rows}

    def file(self, name: str) -> Path:
        """Return an output file; only names listed in the report are accepted."""
        if name == "audit_report.json" or name in self.report.get("outputs", {}):
            return self.folder / "output" / name
        if name == "token_report.json" and self.tokens and self.tokens.stage == "done":
            return self.tokens.report
        raise StudioError("There is no such file.")

    def archive(self) -> Path:
        path = self.folder / "training_data.zip"
        if not path.exists():
            partial = path.with_suffix(f".{secrets.token_hex(4)}.part")
            names = [n for n, d in self.report["outputs"].items() if d["format"] != "catalog"]
            with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as archive:
                for name in [*names, "audit_report.json"]:
                    archive.write(self.folder / "output" / name, f"training_data/{name}")
            partial.replace(path)
        return path


def explain(problem: str) -> str:
    """Say why no conversation was found, and what the studio needs instead."""
    if "no conversation found" not in problem:
        return f"No conversations could be read. {problem or 'It is empty.'}"
    fields = problem.rpartition("fields found: ")[2]
    names = re.split(r"[^a-z]+", fields.lower())
    if {"instruction", "question", "prompt"} & set(names):
        kind = "It looks like a question-and-answer dataset, which the studio cannot open. "
    else:
        kind = ""
    return (
        f"No conversations could be read, so this does not look like an agent log. {kind}"
        "The studio needs a list of messages in each record, in a field called messages, "
        f"trajectory, conversations or steps. The first record has: {fields}"
    )


def _step(trajectory: Trajectory, step: Any) -> dict[str, Any]:
    return {
        "index": step.idx, "role": step.role, "content": step.content,
        "thinking": step.thinking, "trained": bool(step.loss_mask),
        "failed": step.role == "tool" and observation_failed(trajectory, step),
        "calls": [
            {
                "name": call.name, "valid": call.valid_schema,
                "arguments": call.raw_arguments
                if call.raw_arguments is not None
                else json.dumps(call.arguments, ensure_ascii=False, indent=2),
            }
            for call in step.tool_calls
        ],
    }


def _as_label(value: Any) -> bool | None:
    if isinstance(value, str):
        return LABELS.get(value.lower())
    return bool(value) if value in (True, False) else None


def find_labels(sample: list[Trajectory]) -> dict[str, Any]:
    """Find what the sampled records offer as a pass or fail label."""
    fields: dict[str, Counter[bool]] = {}
    rewards = labelled = 0
    for trajectory in sample:
        labelled += trajectory.verdict.value in ("GENUINE_PASS", "GENUINE_FAIL")
        rewards += isinstance(trajectory.extra.get("source_reward"), (int, float))
        values = []
        for name, value in trajectory.extra.items():
            if name in ("step_metadata", "source_reward", "unsupported_content_blocks"):
                continue
            values.append((name, value))
            if isinstance(value, dict):
                values += [(f"{name}.{inner}", item) for inner, item in value.items()]
        for name, value in values:
            if isinstance(value, (bool, str, int, float)):
                label = _as_label(value)
                if label is not None:
                    fields.setdefault(name, Counter())[label] += 1
    found = [
        {
            "name": name, "passed": counts[True], "failed": counts[False],
            "suggested": name.rpartition(".")[2].lower() in LABEL_NAMES,
        }
        for name, counts in fields.items()
        if len(name) <= 80 and counts.total() * 2 >= len(sample)
    ]
    found.sort(key=lambda item: (not item["suggested"], item["name"]))
    return {"sample": len(sample), "fields": found[:20], "labelled": labelled, "rewards": rewards}


class Workspace:
    """All files opened since the studio started. One is processed at a time."""

    def __init__(self, folder: Path, workers: int | None = None) -> None:
        self.folder = folder
        self.workers = workers
        self.runs: dict[str, Run] = {}
        self._chosen: dict[str, Path] = {}
        self._busy = threading.Lock()

    def add(self, name: str, source: Path | None = None) -> Run:
        run = Run(self.folder, safe_name(name) if source is None else name, source)
        self.runs[run.id] = run
        return run

    def get(self, run_id: str) -> Run:
        if run_id not in self.runs:
            raise StudioError("This file is no longer open. Go back and choose it again.")
        return self.runs[run_id]

    def tokenizers(self) -> dict[str, Any]:
        """The major models, then any others whose tokenizer is on this computer."""
        saved, major = find_tokenizers(), {name for _, name, _ in POPULAR}
        return {
            "popular": [
                {"label": label, "name": name, "saved": name in saved, "login": login}
                for label, name, login in POPULAR
            ],
            "saved": [*self._chosen, *(name for name in saved if name not in major)],
        }

    def find_tokenizer(self, text: Any) -> tuple[str, Path | None]:
        """Return a tokenizer's name, and its file unless it has to be downloaded."""
        if not isinstance(text, str):
            raise StudioError("Choose a model.")
        if text in self._chosen:
            return text, self._chosen[text]
        try:
            name = model_name(text)
        except ValueError as exc:
            raise StudioError(str(exc)) from None
        # Hugging Face does not care about capitals, but the folder names on disk do.
        for known, path in find_tokenizers().items():
            if known.lower() == name.lower():
                return known, path
        return name, None

    def add_tokenizer(self, stream: BinaryIO, length: int) -> str:
        if length > MAX_TOKENIZER_BYTES:
            raise StudioError("This file is too large to be a tokenizer.json.")
        folder = self.folder / "tokenizers"
        folder.mkdir(exist_ok=True)
        path = folder / f"{secrets.token_hex(8)}.json"
        path.write_bytes(stream.read(length))
        try:
            size = load_tokenizer(path).get_vocab_size()
        except ValueError as exc:
            path.unlink()
            raise StudioError(str(exc)) from None
        name = f"Your file {len(self._chosen) + 1} ({size:,} tokens in its vocabulary)"
        self._chosen[name] = path
        return name

    def background(self, run: Run, work: Any, *arguments: Any) -> None:
        threading.Thread(target=self._guard, args=(run, work, *arguments), daemon=True).start()

    def _guard(self, run: Run, work: Any, *arguments: Any) -> None:
        try:
            with self._busy:
                work(*arguments)
        except Cancelled:
            run.stage, run.error = "ready", None
            run.cancelled.clear()
        except MemoryError:
            run.stage, run.error = "failed", "There is not enough memory for this file."
        except (OSError, TypeError, ValueError) as exc:
            run.stage = "ready" if run.labels else "failed"
            run.error = str(exc)
        except Exception as exc:
            run.stage, run.error = "failed", f"Something went wrong ({type(exc).__name__})."

    def start(self, run: Run, options: dict[str, Any]) -> None:
        if run.stage not in ("ready", "done"):
            raise StudioError("This file is already being processed.")
        if any(r.stage in ("reading", "checking", "writing") for r in self.runs.values()):
            raise StudioError("Another file is being processed. Wait for it, or cancel it.")
        chosen = parse_options(options)
        run.stop_tokens()
        run.error, run.records, run.trace = None, [], None
        run._searches.clear()
        (run.folder / "training_data.zip").unlink(missing_ok=True)
        run.stage, run.done = "reading", 0
        self.background(run, run.check, chosen, self.workers)

    def close(self, run: Run) -> None:
        if run.stage in ("receiving", "opening", "reading", "checking", "writing"):
            raise StudioError("Cancel this file before removing it.")
        run.stop_tokens()
        del self.runs[run.id]
        shutil.rmtree(run.folder, ignore_errors=True)


def parse_options(options: Any) -> dict[str, Any]:
    if not isinstance(options, dict):
        raise StudioError("The options must be an object.")
    label, reward = options.get("label_field") or None, options.get("pass_reward")
    if label is not None and (not isinstance(label, str) or len(label) > 200):
        raise StudioError("The label field must be a name.")
    if reward is not None and (isinstance(reward, bool) or not isinstance(reward, (int, float))):
        raise StudioError("The pass reward must be a number.")
    unlabelled, file_format = options.get("unlabelled", "skip"), options.get("format", "parquet")
    if unlabelled not in ("skip", "pass") or file_format not in ("parquet", "jsonl"):
        raise StudioError("Unknown option.")
    return {"label_field": label, "pass_reward": reward, "unlabelled": unlabelled,
            "format": file_format}
