import json
import subprocess
import sys
from pathlib import Path

import pytest

SAMPLES = Path(__file__).parent / "fixtures" / "sample_traces.jsonl"


def test_missing_optional_dependencies_give_install_message(tmp_path):
    """Core commands must work, and ingest must explain itself, without the extra."""
    script = (
        "import sys\n"
        "for name in ('pydantic', 'blake3', 'pyarrow', 'yaml', 'cel'): sys.modules[name] = None\n"
        "from llm_data_lab import cli\n"
        "cli.main()\n"
    )
    source = tmp_path / "raw.jsonl"
    source.write_text('{"text": "hello"}\n', encoding="utf-8")

    def run(*arguments):
        return subprocess.run(
            [sys.executable, "-c", script, *map(str, arguments)], capture_output=True, text=True
        )

    assert run("stats", "--input", source).returncode == 0
    for command in (
        ("ingest", source, "--adapter", "openai_jsonl", "-o", tmp_path / "x.parquet"),
        ("curate", source, "-c", source, "-o", tmp_path / "out"),
    ):
        result = run(*command)
        assert result.returncode == 1
        assert f"The {command[0]} command needs optional dependencies" in result.stderr
        assert "[trajectories]" in result.stderr
        assert "Traceback" not in result.stderr


for module in ("pydantic", "blake3", "pyarrow"):
    pytest.importorskip(module)

from llm_data_lab import cli  # noqa: E402
from llm_data_lab.trajectories.adapters import get_adapter  # noqa: E402
from llm_data_lab.trajectories.catalog import (  # noqa: E402
    CatalogWriter,
    read_catalog,
    trajectory_to_row,
)
from llm_data_lab.trajectories.ingest import ingest_traces  # noqa: E402
from llm_data_lab.trajectories.schema import Trajectory  # noqa: E402


def write_jsonl(path, *records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


def ingest(tmp_path, *records, **options):
    source = write_jsonl(tmp_path / "raw.jsonl", *records)
    report = ingest_traces(source, tmp_path / "catalog.parquet", **options)
    return list(read_catalog(tmp_path / "catalog.parquet")), report


def openai_call(arguments, call_id="c1", name="search"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def user(content="question"):
    return {"role": "user", "content": content}


def test_sample_traces_in_redact_mode(tmp_path):
    report = ingest_traces(SAMPLES, tmp_path / "catalog.parquet")
    rows = {t.trajectory_id: t for t in read_catalog(tmp_path / "catalog.parquet")}
    assert {name: (t.verdict.value, t.reward) for name, t in rows.items()} == {
        "traj_pass_001": ("GENUINE_PASS", 1.0),
        "traj_fail_002": ("GENUINE_FAIL", 0.0),
        "traj_infra_003": ("PENDING", None),
        "traj_void_004": ("PENDING", None),
        "traj_secret_005": ("GENUINE_PASS", 1.0),
    }
    passed, failed = rows["traj_pass_001"], rows["traj_fail_002"]
    assert passed.task_hash == failed.task_hash
    assert passed.signals.action_skeleton_hash != failed.signals.action_skeleton_hash
    assert [name for name, t in rows.items() if t.signals.has_env_error] == ["traj_infra_003"]
    assert [name for name, t in rows.items() if not t.signals.tool_compliant] == ["traj_void_004"]
    assert all(t.signals.schema_valid and t.signals.turn_count == 4 for t in rows.values())
    assert not any(t.signals.has_secret_leak for t in rows.values())
    assert rows["traj_secret_005"].steps[2].content == (
        "200 OK; debug_header=Bearer [REDACTED:OPENAI_KEY]; b64=[REDACTED:OPENAI_KEY]"
    )
    assert report["scrubbing"]["findings_by_type"] == {"OPENAI_KEY": 2}
    assert report["output"]["trajectories"] == 5


def test_sample_traces_in_quarantine_mode(tmp_path):
    ingest_traces(SAMPLES, tmp_path / "catalog.parquet", scrub="quarantine")
    rows = {t.trajectory_id: t for t in read_catalog(tmp_path / "catalog.parquet")}
    secret = rows.pop("traj_secret_005")
    assert (secret.verdict.value, secret.reward) == ("VOID", None)
    assert secret.signals.has_secret_leak
    assert not any(t.signals.has_secret_leak for t in rows.values())
    assert rows["traj_pass_001"].verdict.value == "GENUINE_PASS"


def test_anthropic_blocks(tmp_path):
    (trajectory,), report = ingest(
        tmp_path,
        {
            "system": [{"type": "text", "text": "Be brief."}],
            "tools": [{"name": "search", "input_schema": {"type": "object"}}],
            "messages": [
                user([{"type": "text", "text": "Find it"}, {"type": "image", "source": {}}]),
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "I should search", "signature": "x"},
                        {"type": "text", "text": "Searching"},
                        {"type": "tool_use", "id": "a", "name": "search", "input": {"q": 1}},
                        {"type": "tool_use", "id": "b", "name": "search", "input": {"q": 2}},
                    ],
                },
                user(
                    [
                        {"type": "tool_result", "tool_use_id": "a", "content": "no", "is_error": True},
                        {
                            "type": "tool_result",
                            "tool_use_id": "b",
                            "content": [{"type": "text", "text": "yes"}],
                        },
                        {"type": "text", "text": "Go on"},
                    ]
                ),
                {"role": "assistant", "content": "Found"},
            ],
        },
    )
    assert [step.role for step in trajectory.steps] == [
        "system", "user", "assistant", "tool", "tool", "user", "assistant",
    ]
    assert [step.idx for step in trajectory.steps] == list(range(7))
    assistant = trajectory.steps[2]
    assert (assistant.content, assistant.thinking) == ("Searching", "I should search")
    assert [call.arguments for call in assistant.tool_calls] == [{"q": 1}, {"q": 2}]
    assert [step.content for step in trajectory.steps[3:6]] == ["no", "yes", "Go on"]
    assert trajectory.declared_tools == ["search"]
    assert trajectory.extra["tools"][0]["input_schema"] == {"type": "object"}
    assert trajectory.signals.tool_compliant and trajectory.signals.has_recovery
    assert trajectory.signals.turn_count == 6
    assert trajectory.steps[1].content == "Find it\n[UNSUPPORTED_CONTENT]"
    assert report["unsupported_content_blocks"] == 1


def test_openai_tools_reasoning_and_unmapped_fields(tmp_path):
    (trajectory,), report = ingest(
        tmp_path,
        {
            "model": "some-model",
            "tools": [{"type": "function", "function": {"name": "search"}}],
            "messages": [
                {"role": "developer", "content": "rules"},
                user(),
                {
                    "role": "assistant",
                    "content": "hi",
                    "reasoning_content": "think",
                    "refusal": None,
                    "name": "bot",
                    "latency_ms": 12,
                },
            ],
        },
    )
    assert trajectory.trajectory_id == "record-000001"
    assert trajectory.source == "openai_jsonl"
    assert trajectory.verdict.value == "PENDING"
    assert trajectory.declared_tools == ["search"]
    assert trajectory.steps[0].role == "system"
    assert (trajectory.steps[2].thinking, trajectory.steps[2].latency_ms) == ("think", 12)
    assert trajectory.extra["model"] == "some-model"
    assert trajectory.extra["step_metadata"] == {"2": {"name": "bot"}}
    assert report["trajectories_without_declared_tools"] == 0


@pytest.mark.parametrize("arguments", ['{"q": ', "[1, 2]", '"text"', 7, ["x"]])
def test_malformed_arguments_are_kept_and_flagged(tmp_path, arguments):
    record = {
        "messages": [user(), {"role": "assistant", "tool_calls": [openai_call(arguments)]}],
    }
    (trajectory,), report = ingest(tmp_path, record)
    call = trajectory.steps[1].tool_calls[0]
    assert (call.arguments, call.valid_schema) == ({}, False)
    expected = arguments if isinstance(arguments, str) else json.dumps(arguments)
    assert call.raw_arguments == expected
    assert not trajectory.signals.schema_valid
    assert report["signals"]["schema_invalid"] == 1


def test_malformed_arguments_are_scrubbed(tmp_path):
    broken = '{"key": "sk-' + 'proj-FAKEKEY1234567890abcdef"'
    record = {"messages": [user(), {"role": "assistant", "tool_calls": [openai_call(broken)]}]}
    (trajectory,), _ = ingest(tmp_path, record)
    assert trajectory.steps[1].tool_calls[0].raw_arguments == '{"key": "[REDACTED:OPENAI_KEY]"'


def test_unknown_tool_call_shape_is_preserved(tmp_path):
    custom = {"id": "c1", "type": "custom", "custom": {"name": "run", "input": "ls"}}
    record = {"messages": [user(), {"role": "assistant", "tool_calls": [custom]}]}
    (trajectory,), _ = ingest(tmp_path, record)
    call = trajectory.steps[1].tool_calls[0]
    assert not call.valid_schema
    assert json.loads(call.raw_arguments) == [custom]


def test_missing_tool_result_is_noncompliant(tmp_path):
    record = {
        "messages": [
            user(),
            {"role": "assistant", "tool_calls": [openai_call("{}", "a"), openai_call("{}", "b")]},
            {"role": "tool", "tool_call_id": "a", "content": "ok"},
        ],
    }
    (trajectory,), _ = ingest(tmp_path, record)
    assert trajectory.signals.schema_valid
    assert not trajectory.signals.tool_compliant


def test_reward_without_a_trainable_verdict_is_kept_as_source_data(tmp_path):
    (trajectory,), _ = ingest(tmp_path, {"messages": [user()], "reward": 0.5})
    assert trajectory.reward is None
    assert trajectory.extra["source_reward"] == 0.5


def test_parquet_round_trips_every_field(tmp_path):
    full = Trajectory.model_validate(
        {
            "trajectory_id": "ಕನ್ನಡ-1",
            "source": "s",
            "task_hash": "abc",
            "declared_tools": ["x", "y"],
            "steps": [
                {
                    "idx": 0,
                    "role": "assistant",
                    "content": "line\nಪಠ್ಯ 🎉",
                    "thinking": "hmm",
                    "tool_calls": [
                        {"id": "1", "name": "x", "arguments": {"n": [1, 2.5, None, True, 2**70]}},
                        {"id": "2", "name": "y", "valid_schema": False, "raw_arguments": "{"},
                    ],
                    "tool_call_id": "z",
                    "loss_mask": 0,
                    "latency_ms": 5,
                }
            ],
            "verdict": "GENUINE_FAIL",
            "reward": -0.25,
            "signals": {
                "schema_valid": False,
                "tool_compliant": False,
                "has_env_error": True,
                "has_secret_leak": True,
                "has_recovery": True,
                "turn_count": 9,
                "action_skeleton_hash": "def",
            },
            "rejection_reasons": ["why"],
            "extra": {"nested": {"a": []}},
        }
    )
    minimal = Trajectory(trajectory_id="2", source="s")
    path = tmp_path / "catalog.parquet"
    with CatalogWriter(path, batch_size=2) as writer:
        for trajectory in (full, minimal, full):  # Crosses a batch boundary.
            writer.write_row(trajectory_to_row(trajectory))
    assert list(read_catalog(path)) == [full, minimal, full]


def test_read_catalog_rejects_other_parquet_files(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"a": [1]}), tmp_path / "other.parquet")
    with pytest.raises(ValueError, match="trajectory catalog"):
        list(read_catalog(tmp_path / "other.parquet"))


SECRET = "PRIVATE-CONTENT"


@pytest.mark.parametrize(
    "bad",
    [
        {"messages": SECRET},
        {"messages": [SECRET]},
        {"messages": [{"role": SECRET, "content": "x"}]},
        {"messages": [{"role": "user", "content": 5}], "note": SECRET},
        {"messages": [{"role": "assistant", "tool_calls": SECRET}]},
        {"messages": [user()], "verdict": SECRET},
        {"messages": [user()], "verdict": "GENUINE_PASS", "reward": SECRET},
        {"messages": [user()], "trajectory_id": [SECRET]},
        {"messages": [user()], "tools": [{"type": SECRET}]},
        {"messages": [user(SECRET + "\ud800")]},
        {"messages": [user()], "note": SECRET + "\ud800"},
        {"messages": [user()], "trajectory_id": "same"},
    ],
)
def test_errors_name_the_record_and_hide_contents(tmp_path, monkeypatch, capsys, bad):
    source = write_jsonl(
        tmp_path / "raw.jsonl", {"messages": [user()], "trajectory_id": "same"}, bad
    )
    output = tmp_path / "out" / "catalog.parquet"
    output.parent.mkdir()
    output.write_bytes(b"previous")
    monkeypatch.setattr(
        "sys.argv",
        ["llm-data-lab", "ingest", str(source), "--adapter", "openai_jsonl", "-o", str(output)],
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert "Record 2" in str(error.value)
    assert SECRET not in str(error.value)
    assert SECRET not in capsys.readouterr().out
    assert output.read_bytes() == b"previous"  # Failed runs leave existing output alone.
    assert list(output.parent.iterdir()) == [output]


def test_cli_ingest_writes_catalog_and_report(tmp_path, monkeypatch, capsys):
    output = tmp_path / "new" / "catalog.parquet"
    monkeypatch.setattr(
        "sys.argv",
        [
            "llm-data-lab", "ingest", str(SAMPLES), "--adapter", "openai_jsonl",
            "-o", str(output), "--scrub", "off",
        ],
    )
    cli.main()
    report = json.loads(capsys.readouterr().out)
    assert report["configuration"] == {"adapter": "openai_jsonl", "scrub": "off"}
    assert len(list(read_catalog(output))) == 5


def test_unknown_adapter_is_rejected():
    with pytest.raises(ValueError, match="Unknown trajectory adapter"):
        get_adapter("nope")
