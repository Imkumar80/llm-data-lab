"""The one-step command, on the kinds of logs people actually have."""

import json
import sys

import pytest

pytest.importorskip("pydantic")
pytest.importorskip("blake3")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("yaml")

from llm_data_lab import cli  # noqa: E402
from llm_data_lab.trajectories.ingest import ingest_traces  # noqa: E402

pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 11), reason="the CEL library needs Python 3.11"
)
CITIES = ("Mysuru", "Delhi", "Pune", "Goa")


def record(city, answer="31C and sunny.", **fields):
    return {
        "messages": [
            {"role": "user", "content": f"Weather in {city}?"},
            {"role": "assistant", "content": answer},
        ],
        **fields,
    }


def write(path, *lines):
    path.write_bytes(b"".join(
        (line if isinstance(line, bytes) else json.dumps(line).encode()) + b"\n" for line in lines
    ))
    return path


def prepare(monkeypatch, capsys, source, output, *options):
    """Return the exit code, printed text, audit report, and rows per format."""
    monkeypatch.setattr(
        "sys.argv", ["llm-data-lab", "prepare", str(source), "-o", str(output), *options]
    )
    code = 0
    try:
        cli.main()
    except SystemExit as exc:
        code = exc.code
    rows = {
        kind: sum((pq.read_table(path).to_pylist() for path in output.glob(f"{kind}.*")), [])
        for kind in ("sft_trl", "dpo_pairs")
    }
    report = json.loads((output / "audit_report.json").read_text(encoding="utf-8"))
    return code, capsys.readouterr().out, report, rows


def test_logs_without_labels_explain_the_empty_result(tmp_path, monkeypatch, capsys):
    source = write(tmp_path / "logs.jsonl", *(record(city) for city in CITIES))
    code, text, _, rows = prepare(monkeypatch, capsys, source, tmp_path / "out")
    assert code == 1 and not rows["sft_trl"]
    assert "No training rows" in text and "--unlabelled pass" in text
    assert "--pass-reward" not in text
    code, _, _, rows = prepare(
        monkeypatch, capsys, source, tmp_path / "out", "--unlabelled", "pass"
    )
    assert code == 0 and len(rows["sft_trl"]) == 4


def test_rewards_can_stand_in_for_labels(tmp_path, monkeypatch, capsys):
    lines = [record(city, reward=1) for city in CITIES]
    lines += [record(city, "It is snowing.", reward=0.5) for city in CITIES]
    # A verdict always beats the reward.
    lines.append(record("Agra", reward=1.0, verdict="FAIL"))
    source = write(tmp_path / "logs.jsonl", *lines)
    code, text, _, _ = prepare(monkeypatch, capsys, source, tmp_path / "out")
    assert code == 1 and "--pass-reward 1" in text
    code, _, report, rows = prepare(
        monkeypatch, capsys, source, tmp_path / "out", "--pass-reward", "1"
    )
    assert code == 0 and len(rows["sft_trl"]) == len(rows["dpo_pairs"]) == 4
    assert report["verdicts"]["before"] == {"GENUINE_FAIL": 5, "GENUINE_PASS": 4}


def test_unusable_records_are_skipped_and_named(tmp_path, monkeypatch, capsys):
    source = write(
        tmp_path / "logs.jsonl",
        b"\xef\xbb\xbf" + json.dumps(record("Goa", verdict="pass", trajectory_id="a")).encode(),
        b"{PRIVATE",
        b"",
        b'{"messages": "\xff"}',
        b"[]",
        {"messages": "PRIVATE"},
        record("Pune", verdict="pass", trajectory_id="a"),
        record("Pune", reward="PRIVATE"),
        record("Delhi", verdict="pass"),
    )
    code, text, report, rows = prepare(
        monkeypatch, capsys, source, tmp_path / "out", "--pass-reward", "1"
    )
    assert code == 0 and len(rows["sft_trl"]) == 2
    skipped = report["source"]["skipped_records"]
    assert skipped["count"] == 6
    assert [item.partition(":")[0] for item in skipped["examples"]] == [
        f"Record {line}" for line in (2, 4, 5, 6, 7, 8)
    ]
    assert "6 unreadable records" in text and "PRIVATE" not in text + json.dumps(report)


def test_a_file_without_usable_records_keeps_the_previous_output(tmp_path, monkeypatch, capsys):
    good = write(tmp_path / "good.jsonl", record("Goa", verdict="pass"))
    prepare(monkeypatch, capsys, good, tmp_path / "out")
    before = (tmp_path / "out/audit_report.json").read_bytes()
    bad = write(tmp_path / "bad.jsonl", b"not json")
    monkeypatch.setattr("sys.argv", ["x", "prepare", str(bad), "-o", str(tmp_path / "out")])
    with pytest.raises(SystemExit, match="no usable records"):
        cli.main()
    assert (tmp_path / "out/audit_report.json").read_bytes() == before


def test_secrets_are_redacted_and_the_report_points_at_the_source(tmp_path, monkeypatch, capsys):
    key = "sk-proj-" + "a1B2" * 12
    source = write(tmp_path / "logs.jsonl", record("Goa", f"Use {key}", verdict="pass"))
    _, text, report, rows = prepare(monkeypatch, capsys, source, tmp_path / "out")
    assert "Redacted: 1 OPENAI_KEY" in text and key not in json.dumps(rows)
    assert report["input"]["path"] == str(source)
    assert report["source"]["input"]["sha256"]


def test_ingest_stays_strict_by_default(tmp_path):
    source = write(tmp_path / "logs.jsonl", record("Goa"), b"{broken")
    with pytest.raises(ValueError, match="invalid JSON"):
        ingest_traces(source, tmp_path / "catalog.parquet")
