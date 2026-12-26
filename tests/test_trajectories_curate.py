import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("pydantic")
pytest.importorskip("blake3")
pytest.importorskip("pyarrow")
pytest.importorskip("yaml")

from blake3 import blake3

from llm_data_lab import cli
from llm_data_lab.leakage import split_by_group
from llm_data_lab.trajectories import curate as curate_module
from llm_data_lab.trajectories.catalog import CatalogWriter, read_catalog, trajectory_to_row
from llm_data_lab.trajectories.cel_engine import Rule, RuleEngine, load_config
from llm_data_lab.trajectories.curate import curate_catalog
from llm_data_lab.trajectories.dedup import deduplicate
from llm_data_lab.trajectories.ingest import ingest_traces
from llm_data_lab.trajectories.schema import Step, ToolCall, Trajectory, finalize_trajectory
from llm_data_lab.trajectories.surgery import operate

FIXTURES = Path(__file__).parent / "fixtures"
CONFIG = FIXTURES / "curate.example.yaml"
needs_cel = pytest.mark.skipif(
    sys.version_info < (3, 11), reason="the CEL library needs Python 3.11"
)


def attempt(call_id, observation, query="x", **fields):
    call = ToolCall(id=call_id, name="search", arguments={"q": query})
    return [
        Step(idx=0, role="assistant", tool_calls=[call], **fields),
        Step(idx=0, role="tool", tool_call_id=call_id, content=observation),
    ]


def make(name, verdict="GENUINE_PASS", *, reward=None, task="task", steps=None, extra=None):
    steps = [Step(idx=0, role="user", content=task), *(steps or attempt("c", "ok"))]
    for index, step in enumerate(steps):
        step.idx = index
    return finalize_trajectory(
        Trajectory(
            trajectory_id=name, source="s", verdict=verdict, reward=reward, steps=steps,
            extra=extra or {},
        )
    )


def ids(trajectories):
    return [trajectory.trajectory_id for trajectory in trajectories]


def write_catalog(path, *trajectories):
    with CatalogWriter(path) as writer:
        for trajectory in trajectories:
            writer.write_row(trajectory_to_row(trajectory))
    return path


def write_config(path, text="version: 1\n"):
    path.write_text(text, encoding="utf-8")
    return path


def rule(expression, name="r", verdict="VOID"):
    return Rule(name=name, cel=expression, set_verdict=verdict)


# Rules


@needs_cel
def test_rules_record_every_match_and_first_match_sets_verdict():
    engine = RuleEngine(
        [
            rule("signals.turn_count > 100", "never"),
            rule('verdict == "GENUINE_PASS"', "first", "INFRA"),
            rule('"search" in declared_tools || reward > 0.5', "second", "VOID"),
        ]
    )
    original = make("a", reward=1.0)
    result = engine.apply(original, 1)
    assert (result.verdict.value, result.reward) == ("INFRA", None)
    assert result.rejection_reasons == ["first", "second"]
    assert engine.hits == {"never": 0, "first": 1, "second": 1}
    assert (original.verdict.value, original.reward) == ("GENUINE_PASS", 1.0)


@needs_cel
def test_unmatched_trajectories_are_unchanged():
    original = make("a", reward=1.0)
    assert RuleEngine([rule("signals.turn_count < 3")]).apply(original, 1) == original


@needs_cel
def test_rules_can_inspect_steps_with_local_variables():
    engine = RuleEngine([rule('steps.exists(item, item.role == "tool" && item.content == "ok")')])
    assert engine.apply(make("a"), 1).verdict.value == "VOID"


@needs_cel
@pytest.mark.parametrize(
    "expression, message",
    [
        ("signals.turn_count <", "invalid CEL"),
        ("", "invalid CEL"),
        ("signals.turn_cuont < 3", "unknown field signals.turn_cuont"),
        ("has(signals.typo)", "unknown field signals.typo"),
        ("turns < 3", "unknown field turns"),
        ("missing_function(verdict)", "unknown function"),
        ("signals.turn_count", "must return true or false"),
    ],
)
def test_invalid_rules_fail_when_compiled(expression, message):
    with pytest.raises(ValueError, match=message) as error:
        RuleEngine([rule(expression, "my_rule")])
    assert "my_rule" in str(error.value)


@needs_cel
def test_runtime_rule_errors_name_the_record_without_contents():
    engine = RuleEngine([rule("extra.score > 1")])
    with pytest.raises(ValueError, match="Record 7: rule 'r' could not be evaluated") as error:
        engine.apply(make("a", extra={"score": "PRIVATE"}), 7)
    assert "PRIVATE" not in str(error.value)


@pytest.mark.skipif(sys.version_info >= (3, 11), reason="only older Pythons lack CEL")
def test_rules_explain_the_python_requirement():
    with pytest.raises(ValueError, match="Python 3.11"):
        RuleEngine([rule("true")])


# Config


@pytest.mark.parametrize(
    "text, message",
    [
        ("version: 2", "version"),
        ("version: 1\ninput: x", "input: unknown key"),
        ("version: 1\ndedup: {mode: exact, kep: first}", "dedup.kep: unknown key"),
        ("version: 1\ndedup: {mode: fuzzy}", "dedup.mode"),
        ("version: 1\nexport: {val_ratio: 1}", "export.val_ratio"),
        (
            "version: 1\nrules: {quarantine_if: [{name: a, cel: 'true', set_verdict: GENUINE_FAIL}]}",
            "set_verdict must be PENDING",
        ),
        (
            "version: 1\nrules: {quarantine_if: ["
            "{name: a, cel: 'true', set_verdict: VOID}, {name: a, cel: 'true', set_verdict: VOID}]}",
            "rule names must be unique",
        ),
        ("version: 1\nexport: {targets: [{format: sft_trl, out: ../x.jsonl}]}", "plain file name"),
        ("version: 1\nexport: {targets: [{format: sft_trl, out: x.csv}]}", "plain file name"),
        (
            "version: 1\nexport: {val_ratio: 0, targets: [{format: sft_trl, out: curated.parquet}]}",
            "distinct",
        ),
        (
            "version: 1\nexport: {targets: "
            "[{format: sft_trl, out: x.jsonl}, {format: dpo_pairs, out: X.jsonl}]}",
            "distinct",
        ),
        (
            "version: 1\nexport: {targets: "
            "[{format: sft_trl, include_verdicts: [VOID], out: x.jsonl}]}",
            "include_verdicts",
        ),
        ("- a", "must be a mapping"),
        ("a: [PRIVATE", "invalid YAML at line"),
    ],
)
def test_invalid_config_fails_clearly(tmp_path, text, message):
    with pytest.raises(ValueError, match=message) as error:
        load_config(write_config(tmp_path / "c.yaml", text))
    assert "PRIVATE" not in str(error.value)


# Dedup


@pytest.mark.parametrize("mode", ["exact", "structural"])
@pytest.mark.parametrize("keep", ["shortest_passing", "highest_reward", "first"])
def test_dedup_never_compares_different_verdicts(mode, keep):
    trajectories = [make("pass", reward=1.0), make("fail", "GENUINE_FAIL"), make("void", "VOID")]
    assert len({t.signals.action_skeleton_hash for t in trajectories}) == 1
    survivors, dropped = deduplicate(trajectories, mode=mode, keep=keep)
    assert survivors == trajectories
    assert not dropped


@pytest.mark.parametrize(
    "keep, winner", [("shortest_passing", "short"), ("highest_reward", "best"), ("first", "first")]
)
def test_dedup_tie_breakers(keep, winner):
    final = [Step(idx=0, role="assistant", content="done")]
    trajectories = [
        make("first", steps=attempt("a", "ok") + final),
        make("best", reward=0.9, steps=attempt("b", "ok") + final),
        make("best-later", reward=0.9, steps=attempt("b", "ok") + final),
        make("short-low", reward=0.1),
        make("short", reward=0.2),
        make("other-task", task="another"),
    ]
    survivors, dropped = deduplicate(trajectories, mode="structural", keep=keep)
    assert ids(survivors) == [winner, "other-task"]
    assert dropped == {"GENUINE_PASS": 4}


def test_exact_dedup_ignores_generated_ids_and_latency_only():
    trajectories = [
        make("a", steps=attempt("id-1", "ok")),
        make("b", steps=attempt("id-2", "ok", latency_ms=9)),
        make("c", steps=attempt("id-3", "different")),
    ]
    assert ids(deduplicate(trajectories, mode="exact", keep="first")[0]) == ["a", "c"]


@pytest.mark.parametrize("task", ["", "Email [REDACTED:EMAIL]"])
def test_structural_dedup_keeps_trajectories_with_ambiguous_tasks(task):
    trajectories = [make("a", task=task), make("b", task=task)]
    assert len(deduplicate(trajectories, mode="structural", keep="first")[0]) == 2


# Surgery


def test_loss_masks_train_only_on_assistant_steps():
    trajectory = make("a", steps=[Step(idx=0, role="system"), *attempt("c", "ok")])
    result, _ = operate(trajectory)
    assert [(s.role, s.loss_mask) for s in result.steps] == [
        ("user", 0), ("system", 0), ("assistant", 1), ("tool", 0),
    ]
    assert operate(trajectory, mask_tool_observations=False)[0].steps == trajectory.steps


def test_masked_assistant_steps_stay_masked():
    steps = [
        Step(idx=0, role="user", content="task"),
        Step(idx=1, role="assistant", content="wrong", loss_mask=0),
        Step(idx=2, role="assistant", content="right"),
    ]
    result, _ = operate(make("a", steps=steps), mask_tool_observations=True)
    masks = {step.content: step.loss_mask for step in result.steps if step.role == "assistant"}
    assert masks == {"wrong": 0, "right": 1}


def test_identical_failing_retries_collapse_to_the_final_attempt():
    trajectory = make(
        "a",
        steps=[
            *attempt("1", "Error: busy"),
            *attempt("2", "Error: busy"),
            *attempt("3", "Error: busy"),
            *attempt("4", "found it"),
        ],
        extra={"step_metadata": {"1": {"n": 1}, "5": {"n": 5}, "7": {"n": 7}}},
    )
    result, changes = operate(trajectory, trim_identical_retries=True)
    assert [s.tool_calls[0].id for s in result.steps if s.tool_calls] == ["3", "4"]
    assert [s.idx for s in result.steps] == list(range(5))
    assert result.extra["step_metadata"] == {"1": {"n": 5}, "3": {"n": 7}}
    assert changes == {"trimmed_rounds": 2, "trimmed_steps": 4}
    assert result.signals.turn_count == 5
    assert result.signals.has_recovery and result.signals.tool_compliant
    assert len(trajectory.steps) == 9
    assert operate(trajectory)[0].steps[1:] != result.steps[1:]


@pytest.mark.parametrize(
    "second",
    [
        attempt("2", "Error: busy", query="changed"),
        attempt("2", "Error: something else"),
        attempt("2", "ok"),
        [Step(idx=0, role="user", content="try again"), *attempt("2", "Error: busy")],
    ],
)
def test_retries_that_differ_are_kept(second):
    trajectory = make("a", steps=[*attempt("1", "Error: busy"), *second])
    result, changes = operate(trajectory, trim_identical_retries=True)
    assert len(result.steps) == len(trajectory.steps)
    assert not changes


def test_repeated_successes_are_not_trimmed():
    trajectory = make("a", steps=[*attempt("1", "ok"), *attempt("2", "ok")])
    assert len(operate(trajectory, trim_identical_retries=True)[0].steps) == 5


def test_strip_thinking():
    trajectory = make("a", steps=attempt("1", "ok", thinking="hmm"))
    assert operate(trajectory)[0].steps[1].thinking == "hmm"
    result, changes = operate(trajectory, strip_thinking=True)
    assert result.steps[1].thinking is None
    assert changes == {"thinking_steps_stripped": 1}


# Splitting


@pytest.mark.parametrize("groups", [0, 1, 2, 3, 10, 57])
@pytest.mark.parametrize("ratio", [0.0, 0.01, 0.1, 0.5, 0.99])
def test_split_by_group_never_shares_groups(groups, ratio):
    records = [{"task": f"t{g}", "n": n} for g in range(groups) for n in range(3)]
    train, val = split_by_group(records, "task", ratio, seed=1)
    train_groups, val_groups = ({r["task"] for r in part} for part in (train, val))
    assert not train_groups & val_groups
    assert len(train) + len(val) == len(records)
    assert bool(val) == (ratio > 0 and groups > 1)
    assert bool(train) == (groups > 0)
    reordered = split_by_group(records[::-1], lambda r: r["task"], ratio, seed=1)
    assert {r["task"] for r in reordered[1]} == val_groups


def test_split_by_group_seed_and_validation():
    records = [{"task": str(n)} for n in range(50)]
    assert len(split_by_group(records, "task", 0.1)[1]) == 5
    assert split_by_group(records, "task", 0.1, 1) != split_by_group(records, "task", 0.1, 2)
    with pytest.raises(ValueError, match="val_ratio"):
        split_by_group(records, "task", 1.0)
    with pytest.raises(TypeError, match="Record 1"):
        split_by_group(records, "missing", 0.1)


# Pipeline and CLI


@needs_cel
def test_sample_traces_end_to_end(tmp_path, monkeypatch, capsys):
    catalog, output = tmp_path / "catalog.parquet", tmp_path / "out"
    ingest_traces(FIXTURES / "sample_traces.jsonl", catalog)
    monkeypatch.setattr(
        "sys.argv", ["llm-data-lab", "curate", str(catalog), "-c", str(CONFIG), "-o", str(output)]
    )
    cli.main()
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads((output / "audit_report.json").read_text(encoding="utf-8"))

    rows = {t.trajectory_id: t for t in read_catalog(output / "curated.parquet")}
    assert {n: (t.verdict.value, t.reward, t.rejection_reasons) for n, t in rows.items()} == {
        "traj_pass_001": ("GENUINE_PASS", 1.0, []),
        "traj_fail_002": ("GENUINE_FAIL", 0.0, []),
        "traj_infra_003": ("INFRA", None, ["infra_failure"]),
        "traj_void_004": ("VOID", None, ["broken_schema_or_tools"]),
        "traj_secret_005": ("GENUINE_PASS", 1.0, []),
    }
    assert report["verdicts"]["before"] == {"GENUINE_FAIL": 1, "GENUINE_PASS": 2, "PENDING": 2}
    assert report["verdicts"]["after_dedup"] == {
        "GENUINE_FAIL": 1, "GENUINE_PASS": 2, "INFRA": 1, "VOID": 1,
    }
    assert report["rule_hits"] == {
        "infra_failure": 1, "broken_schema_or_tools": 1, "too_few_turns": 0,
    }
    assert report["dedup"]["dropped"] == 0
    assert report["split"]["groups"] == {"train": 1, "val": 1}
    assert report["split"]["task_hash_overlap"] == 0
    outputs = report["outputs"]
    assert sum(d["rows"] for d in outputs.values() if d["format"] == "sft_trl") == 2
    assert sum(d["rows"] for d in outputs.values() if d["format"] == "dpo_pairs") == 1

    # The report describes exactly the files on disk.
    assert {p.name for p in output.iterdir()} == {*outputs, "audit_report.json"}
    for name, details in outputs.items():
        assert details["blake3"] == blake3((output / name).read_bytes()).hexdigest()
    assert report["input"]["blake3"] == blake3(catalog.read_bytes()).hexdigest()
    assert report["config"]["blake3"] == blake3(CONFIG.read_bytes()).hexdigest()

    # Repeating the run replaces the directory with identical outputs.
    assert curate_catalog(catalog, CONFIG, output) == report
    assert sorted(p.name for p in tmp_path.iterdir()) == ["catalog.parquet", "out"]


def test_token_counts_separate_trainable_from_masked(tmp_path):
    class Characters:
        name_or_path = "fixture"

        def encode(self, text, *, add_special_tokens):
            return list(text)

    steps = attempt("c", "one two three", content="a b")
    catalog = write_catalog(tmp_path / "c.parquet", make("a", task="hi", steps=steps))
    config = write_config(tmp_path / "c.yaml")
    counts = curate_catalog(catalog, config, tmp_path / "out")["step_token_counts"]
    assert counts["token_counter"]["identifier"] == "whitespace_words"
    assert counts["input"]["tool"]["trainable_tokens"] == 3
    assert counts["exportable"]["tool"] == {
        "trainable_steps": 0, "masked_steps": 1, "trainable_tokens": 0, "masked_tokens": 3,
    }
    assert counts["exportable"]["assistant"]["trainable_tokens"] == 4  # a b search {"q":"x"}
    report = curate_catalog(catalog, config, tmp_path / "out2", tokenizer=Characters())
    assert report["step_token_counts"]["token_counter"]["identifier"] == "fixture"
    assert report["step_token_counts"]["exportable"]["tool"]["masked_tokens"] == 13


def test_failed_run_keeps_previous_output(tmp_path, monkeypatch):
    catalog = write_catalog(tmp_path / "c.parquet", make("a"))
    config = write_config(tmp_path / "c.yaml")
    output = tmp_path / "out"
    curate_catalog(catalog, config, output)
    before = {p.name: p.read_bytes() for p in output.iterdir()}

    def fail(*_):
        raise ValueError("late failure")

    monkeypatch.setattr(curate_module, "verify_exports", fail)
    for target in (output, tmp_path / "fresh"):
        with pytest.raises(ValueError, match="late failure"):
            curate_catalog(catalog, config, target)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["c.parquet", "c.yaml", "out"]


def test_output_directory_with_other_files_is_refused(tmp_path):
    catalog = write_catalog(tmp_path / "c.parquet", make("a"))
    config = write_config(tmp_path / "c.yaml")
    output = tmp_path / "out"
    curate_catalog(catalog, config, output)
    (output / "notes.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(ValueError, match="did not create"):
        curate_catalog(catalog, config, output)
    assert (output / "notes.txt").read_text(encoding="utf-8") == "mine"
    with pytest.raises(ValueError, match="must not be inside"):
        curate_catalog(catalog, config, tmp_path)


@pytest.mark.parametrize("problem", ["catalog", "config", "missing"])
def test_cli_reports_bad_inputs_without_traceback(tmp_path, monkeypatch, problem):
    catalog = write_catalog(tmp_path / "c.parquet", make("a"))
    config = write_config(tmp_path / "c.yaml", "version: 1\nextra: 1" if problem == "config" else "version: 1")
    if problem == "catalog":
        catalog.write_bytes(b"not parquet")
    if problem == "missing":
        catalog.unlink()
    monkeypatch.setattr(
        "sys.argv",
        ["llm-data-lab", "curate", str(catalog), "-c", str(config), "-o", str(tmp_path / "out")],
    )
    with pytest.raises(SystemExit, match="curate failed: "):
        cli.main()
    assert not (tmp_path / "out").exists()
