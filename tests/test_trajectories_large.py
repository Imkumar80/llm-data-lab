"""Large files: the same result with several processes, and memory that does not grow."""

import json
import sys

import pytest

pytest.importorskip("pydantic")
pytest.importorskip("blake3")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("yaml")
if sys.version_info < (3, 11):
    pytest.skip("the CEL library needs Python 3.11", allow_module_level=True)

from llm_data_lab.trajectories import catalog as catalog_module  # noqa: E402
from llm_data_lab.trajectories.parallel import choose_workers, ordered_map  # noqa: E402
from llm_data_lab.trajectories.prepare import prepare_traces  # noqa: E402
from llm_data_lab.trajectories.schema import (  # noqa: E402
    ENV_ERROR_RE,
    ENV_ERROR_WINDOW,
    _reports_env_error,
)


def write_logs(path, records):
    with path.open("w", encoding="utf-8") as handle:
        for number in range(records):
            task, attempt = divmod(number, 3)
            if number % 50 == 49:
                handle.write("{broken\n")
                continue
            call = {"id": "c", "function": {"name": "look", "arguments": json.dumps({"n": task})}}
            answers = ["HTTP 503 Service Unavailable" if number % 17 == 0 else f"row {number}"]
            handle.write(json.dumps({
                "ok": attempt != 1, "task_id": f"task-{task}",
                "messages": [
                    {"role": "user", "content": f"Question {task}"},
                    {"role": "assistant", "tool_calls": [call]},
                    *({"role": "tool", "tool_call_id": "c", "content": a} for a in answers),
                    {"role": "assistant", "content": f"Answer {number % 5}"},
                ],
            }) + "\n")
    return path


def test_several_processes_give_the_same_files(tmp_path):
    source = write_logs(tmp_path / "logs.jsonl", 900)
    reports = [
        prepare_traces(source, tmp_path / str(n), label_field="ok", workers=n) for n in (1, 3)
    ]
    assert reports[0]["outputs"]["dpo_pairs.train.parquet"]["rows"] > 100
    assert reports[0] == reports[1]  # Includes the checksum of every file.


def test_small_batches_change_nothing_but_the_file_layout(tmp_path, monkeypatch):
    source = write_logs(tmp_path / "logs.jsonl", 300)
    prepare_traces(source, tmp_path / "a", label_field="ok", workers=1)
    monkeypatch.setattr(catalog_module.CatalogWriter.__init__, "__kwdefaults__",
                        {"batch_size": 7, "batch_chars": 1_000})
    prepare_traces(source, tmp_path / "b", label_field="ok", workers=1)
    files = sorted((tmp_path / "a").glob("*.parquet"))
    assert len(files) == 5
    for path in files:
        assert pq.read_table(path).equals(pq.read_table(tmp_path / "b" / path.name))


def test_the_reader_waits_for_a_slow_consumer():
    taken = []

    def items():
        for number in range(1000):
            taken.append(number)
            yield number

    results = ordered_map(abs, items(), 2)
    assert next(results) == 0
    assert len(taken) <= 4
    results.close()


def test_worker_counts():
    assert choose_workers(3, "missing") == 3
    with pytest.raises(ValueError, match="at least 1"):
        choose_workers(0, "missing")


@pytest.mark.parametrize("start", [0, 150, 199, 200, 201, 1990, 2000, 5000])
@pytest.mark.parametrize("error", ["HTTP 503", "status code: 500", "timed out", "error 5001"])
def test_looking_only_at_the_start_finds_the_same_errors(start, error):
    for text in (" " * start + error, "x " * (start // 2) + error + " tail" * 600):
        match = ENV_ERROR_RE.search(text)
        assert _reports_env_error(text) == (match is not None and match.start() < ENV_ERROR_WINDOW)
