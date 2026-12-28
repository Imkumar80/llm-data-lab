"""CPU checks of the experiment queue, with small shell commands in place of GPU jobs."""

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "examples/tool_sim"))
try:
    import run_experiment
    from run_experiment import Queue, Stage
finally:
    sys.path.pop(0)

# Windows has no sh of its own, but Git for Windows provides one.
needs_sh = pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX shell")


@pytest.fixture
def queue(tmp_path, monkeypatch):
    monkeypatch.setattr(run_experiment.time, "sleep", lambda _: None)
    monkeypatch.setattr(Queue, "wait_for_gpu", lambda self: None)
    return Queue(SimpleNamespace(root=tmp_path, log=None, min_free=[], eval_split="dev", seeds=[1, 2],
                                 stall_minutes=10, time_limit=[]))


def stage(root, name, script, needs=()):
    # sh treats the backslashes of a Windows path as escapes.
    script = script.replace(str(root), root.as_posix())
    return Stage(name, ["sh", "-c", script], root / f"{name}.out", list(needs))


@needs_sh
def test_failed_stages_are_retried_and_only_block_what_needs_them(queue, tmp_path):
    flaky = f"echo x >> {tmp_path}/tries; [ $(wc -l < {tmp_path}/tries) -ge 2 ] && touch {{}}"
    stages = [
        stage(tmp_path, "flaky", flaky.format(f"{tmp_path}/flaky.out")),
        stage(tmp_path, "broken", "exit 3"),
        stage(tmp_path, "silent", "true"),  # Exit 0 without the output is a failure too.
        stage(tmp_path, "blocked", f"touch {tmp_path}/blocked.out", ["broken"]),
        stage(tmp_path, "free", f"echo run >> {tmp_path}/free.out", ["flaky"]),
    ]
    assert not queue.run(stages)
    log = (tmp_path / "queue.log").read_text()
    assert "FAILED flaky (exit 1, try 1 of 2)" in log and "done flaky" in log
    assert log.count("FAILED broken (exit 3") == 2 and log.count("FAILED silent (exit 0") == 2
    assert "SKIPPED blocked: needs broken" in log and "gaps" in log
    # Running again repeats only what did not finish.
    assert not queue.run(stages)
    assert (tmp_path / "free.out").read_text() == "run\n"
    assert not (tmp_path / "blocked.out").exists()


def test_low_disk_stops_the_queue(queue, tmp_path):
    queue.args.min_free = [f"{tmp_path}=100000000"]
    assert not queue.run([stage(tmp_path, "any", f"touch {tmp_path}/any.out")])
    assert "STOPPED before any" in (tmp_path / "queue.log").read_text()
    assert not (tmp_path / "any.out").exists()


def test_every_arm_gets_the_same_settings(tmp_path):
    args = SimpleNamespace(
        root=tmp_path, checkpoints_root=tmp_path / "ck", model="m", revision="r", train_tasks=9,
        val_tasks=2, attempts=4, temperature=0.7, eval_temperature=0.7, eval_split="dev",
        eval_tasks=200, eval_attempts=1, seeds=[1, 2], max_length=99, epochs=3, learning_rate=1e-4,
        batch_size=2, accumulation=4, dpo_epochs=1, dpo_learning_rate=1e-5, dpo_batch_size=1,
        dpo_accumulation=1,
        extras=True,
    )
    stages = {item.name: item for item in run_experiment.build_stages(args)}
    assert not any("test" in item.command for item in stages.values())

    def settings(name, *own):
        command = stages[name].command
        skip = {command.index(flag) + 1 for flag in own if flag in command}
        return [part for i, part in enumerate(command)
                if i not in skip and part not in (*own, "--train-on-tool-outputs")]

    own = ("--prepared", "--output-dir")
    first = settings("train-raw-1", *own)
    for arm in run_experiment.SFT_ARMS:
        assert settings(f"train-{arm}-1", *own) == first
        assert ("--train-on-tool-outputs" in stages[f"train-{arm}-1"].command) == (
            arm in ("raw", "raw_part")
        )
    base = settings("eval-base", "--output", "--adapter")
    for arm in run_experiment.ARMS[1:]:
        assert settings(f"eval-{arm}-2", "--output", "--adapter") == base
        adapter = stages[f"eval-{arm}-2"].command[-1]
        assert adapter == str(tmp_path / "ck" / arm / "seed-2")
    args.eval_split = "test"
    assert "--final-test" in {i.name: i for i in run_experiment.build_stages(args)}["eval-base"].command


def test_curves_use_the_nearest_checkpoint_and_empty_validation_is_left_out(queue, tmp_path):
    folder = tmp_path / "adapter"
    for step in (10, 20, 30, 40):
        (folder / f"checkpoint-{step}").mkdir(parents=True)
    (folder / "run_manifest.json").write_text(json.dumps({"steps": 40}))
    item = Stage("eval-curve-raw-1-50", ["run", "--adapter", str(folder)], tmp_path / "x")
    assert queue.adjust(item)[-1].endswith("checkpoint-20")
    (tmp_path / "data").mkdir()
    for rows in (0, 2):
        (tmp_path / "data/arms.json").write_text(
            json.dumps({"validation": dict.fromkeys(
                ("val_pairs", "val_sft"), {"rows": rows, "rows_dropped_for_length": 0})})
        )
        for name, file in (("curated_dpo", "dpo_pairs"), ("raw", "sft_trl")):
            command = queue.adjust(Stage(f"train-{name}-1", ["train"], tmp_path / "x"))
            assert ("--val-prepared" in command) == bool(rows)
            assert not rows or Path(command[-1]).parts[-2:] == ("curated_val", f"{file}.parquet")


def test_comparison_uses_only_seeds_that_every_arm_finished(queue, tmp_path):
    (tmp_path / "eval").mkdir()

    def finish(*names):
        for name in names:
            (tmp_path / f"eval/{name}.jsonl").touch()
            (tmp_path / f"stages/eval-{name}.json").touch()

    def arms():
        command = queue.compare_command("eval", tmp_path / "out")
        chosen = [command[i + 1] for i, part in enumerate(command) if part == "--arm"]
        return {item.partition("=")[0]: item.count(".jsonl") for item in chosen}

    trained = run_experiment.ARMS[1:]
    finish("base", "curated-1", "raw-1")
    assert arms() == {"base": 1, "raw": 1, "curated": 1}
    finish(*(f"{arm}-1" for arm in trained), "curated-2")
    assert arms() == dict.fromkeys(run_experiment.ARMS, 1)
    finish(*(f"{arm}-2" for arm in trained))
    assert arms() == {"base": 1, **dict.fromkeys(trained, 2)}


@needs_sh
def test_an_error_before_a_stage_does_not_end_the_queue(queue, tmp_path):
    broken = Stage("train-raw-1", ["true"], tmp_path / "x")  # arms.json does not exist.
    assert not queue.run([broken, stage(tmp_path, "later", f"touch {tmp_path}/later.out")])
    log = (tmp_path / "queue.log").read_text()
    assert log.count("FAILED train-raw-1 before starting") == 2 and "done later" in log


@needs_sh
def test_remaining_harness_errors_are_reported(queue, tmp_path):
    row = {"task_id": "t", "attempt": 0, "verdict": "INFRA"}
    text = json.dumps(row) + "\\n"
    item = Stage("eval-base", ["sh", "-c", f"printf '{text}' > {tmp_path.as_posix()}/e.jsonl"],
                 tmp_path / "e.jsonl")
    assert queue.run([item])
    assert "WARNING eval-base: 1 attempts" in (tmp_path / "queue.log").read_text()


@needs_sh
@pytest.mark.parametrize("stall, limit, reason", [
    (0.005, [], "no progress for 0.005 minutes"),
    (10, ["eval=0.005"], "still running after 0.005 minutes"),
])
def test_a_stuck_stage_is_stopped_retried_once_and_does_not_block_others(
    queue, tmp_path, stall, limit, reason
):
    queue.args.stall_minutes, queue.args.time_limit = stall, limit
    stages = [
        stage(tmp_path, "eval-stuck", f"echo x >> {tmp_path}/starts; exec sleep 60"),
        stage(tmp_path, "eval-needs", f"touch {tmp_path}/eval-needs.out", ["eval-stuck"]),
        stage(tmp_path, "eval-free", f"touch {tmp_path}/eval-free.out"),
    ]
    assert not queue.run(stages)
    log = (tmp_path / "queue.log").read_text()
    assert log.count(f"ALARM eval-stuck: {reason}; stopped") == 2
    assert (tmp_path / "starts").read_text() == "x\nx\n"
    assert "SKIPPED eval-needs" in log and "done eval-free" in log


@needs_sh
def test_a_stage_that_keeps_writing_is_not_stuck(queue, tmp_path):
    queue.args.stall_minutes = 0.01
    script = f"for i in 1 2 3 4 5 6; do echo $i; sleep 0.3; done; touch {tmp_path}/eval-a.out"
    assert queue.run([stage(tmp_path, "eval-a", script)])
    assert "ALARM" not in (tmp_path / "queue.log").read_text()


def test_the_long_curated_arm_takes_as_many_steps_as_passes(queue, tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data/arms.json").write_text(json.dumps(
        {"validation": {"val_sft": {"rows": 0, "rows_dropped_for_length": 0}}}))
    (tmp_path / "passes/seed-1").mkdir(parents=True)
    (tmp_path / "passes/seed-1/run_manifest.json").write_text(json.dumps({"steps": 48}))
    for arm, extra in (("curated_long", ["--max-steps", "48"]), ("curated", [])):
        output = tmp_path / arm / "seed-1" / "adapter_model.safetensors"
        assert queue.adjust(Stage(f"train-{arm}-1", ["train"], output)) == ["train", *extra]
