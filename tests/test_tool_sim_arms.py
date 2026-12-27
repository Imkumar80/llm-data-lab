"""CPU checks of the experiment's training arms and of the comparison between models."""

import copy
import json
import sys
from pathlib import Path

import pytest

for module in ("pydantic", "blake3", "pyarrow", "yaml", "numpy", "cel"):
    pytest.importorskip(module)

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "examples/tool_sim"))
try:
    import compare
    import make_arms
    import run_sim
    import tasks
finally:
    sys.path.pop(0)

CONFIG = ROOT / "examples/tool_sim/curate.yaml"
RUN = {"model": "scripted", "revision": "none", "split": "train", "run_seed": 1}
LIMIT = 1_000_000


def play(task, number, outputs, retry=0):
    """Run one attempt with fixed model outputs; an exception in the list is raised."""
    replies = iter(outputs)

    def generate(requests):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return [(reply, False, 1, 7)]

    attempt = run_sim.Attempt(task, number, run_seed=1, fault_rate=0.0, max_turns=15, retry=retry)
    return next(run_sim.run_attempts(iter([attempt]), generate, batch_size=1, run=RUN))


def solve(task, note=""):
    calls = [
        f"<tool_call>\n{json.dumps({'name': name, 'arguments': arguments})}\n</tool_call>"
        for name, arguments in task.solution
    ]
    facts = ", ".join(map(str, task.facts))
    return [*calls, f"{note}Details: {facts}\nRESULT: {task.outcome}"]


def write_traces(path, traces, **changes):
    path.write_text("".join(json.dumps(trace) + "\n" for trace in traces), encoding="utf-8")
    path.with_suffix(".run.json").write_text(json.dumps({**RUN, **changes}), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def encoder():
    """The training encoder on a byte-level tokenizer."""
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|im_end|>")
    tokenizer.chat_template = run_sim.TEMPLATE.read_text(encoding="utf-8")
    return make_arms.ConversationEncoder(tokenizer)


@pytest.fixture(scope="module")
def traces():
    """Per task: a pass, a longer pass, a failure, and an INFRA attempt that is retried."""
    rows = []
    for task in tasks.load_split("train", 44):
        look = solve(task)[0]
        lost = RuntimeError("lost")
        rows += [
            play(task, 0, solve(task)),
            play(task, 1, solve(task, "All sorted. ")),
            play(task, 2, [look, "I could not do it."]),
            play(task, 3, [look, lost]),
            play(task, 4, [lost]),
            play(task, 3, [look, "Sorry."], retry=1),
        ]
    # One task keeps an INFRA attempt that got as far as a tool call.
    return [*rows, play(tasks.load_split("train", 1)[0], 3, [look, RuntimeError("lost")], retry=2)]


@pytest.fixture(scope="module")
def built(traces, encoder, tmp_path_factory):
    folder = tmp_path_factory.mktemp("arms")
    path = write_traces(folder / "traces.jsonl", traces)
    summary = make_arms.make_arms(
        path, CONFIG, encoder, folder / "out", val_tasks=11, seed=42, max_length=LIMIT
    )
    rows = {
        name: make_arms.read_rows(folder / "out" / item["file"])
        for name, item in {**summary["arms"], **summary["validation"]}.items()
    }
    return folder, summary, rows


def test_no_validation_task_is_in_any_arm(built, traces):
    folder, summary, rows = built
    val_ids = set(summary["val_task_ids"])
    chosen = {trace["task_id"]: trace for trace in traces if trace["task_id"] in val_ids}
    assert len(chosen) == 11 and len({t["task_type"] for t in chosen.values()}) == 11
    val_hashes = {make_arms.task_hash(trace) for trace in chosen.values()}
    for name, items in rows.items():
        assert items
        assert ({row["task_hash"] for row in items} <= val_hashes) == name.startswith("val_")
    for name in summary["arms"]:
        assert not val_hashes & {row["task_hash"] for row in rows[name]}
        text = json.dumps(rows[name])
        assert not any(task_id in text for task_id in val_ids)


def test_arms_hold_the_same_attempts_and_the_last_retry_wins(built, traces):
    folder, summary, rows = built
    kept = {trace["trajectory_id"]: trace for trace in compare.read_attempts(
        folder / "traces.jsonl")}
    assert len(kept) == 44 * 5 and summary["training_attempts"] == 33 * 5
    ids = {
        name: {row[key] for row in items for key in
               ("trajectory_id", "chosen_trajectory_id", "rejected_trajectory_id") if key in row}
        for name, items in rows.items()
    }
    assert all(found <= kept.keys() for found in ids.values())
    assert ids["passes_part"] <= ids["passes"]
    assert ids["raw_part"] | ids["passes"] | ids["curated"] | ids["pairs"] <= ids["raw"]
    assert ids["curated"] <= ids["passes"]
    assert not any(name.endswith("-a3") for name in ids["raw"])
    assert any(name.endswith("-a3-r1") for name in ids["raw"])
    # Attempt 4 failed before the model said anything.
    assert summary["skipped_without_assistant_message"] == 33
    assert summary["arms"]["raw"]["rows"] == 33 * 4
    assert summary["arms"]["passes"]["verdicts"] == {"GENUINE_PASS": 66}
    assert summary["cleaning"]["train"]["attempts"] == 33 * 5
    for name, item in {**summary["arms"], **summary["validation"]}.items():
        assert item["sha256"] == make_arms.sha256_file(folder / "out" / item["file"])


def test_only_the_raw_arms_train_on_tool_outputs(built, encoder):
    _, _, rows = built
    for name in ("raw", "raw_part", "passes", "passes_part", "curated"):
        wanted = {"assistant", "tool"} if name.startswith("raw") else {"assistant"}
        for row in rows[name]:
            assert {m["role"] for m, mask in zip(row["messages"], row["loss_masks"]) if mask} == (
                wanted
            )
            for message in row["messages"]:
                allowed = {"role", "content", "tool_calls", "tool_call_id"}
                assert {key for key, value in message.items() if value is not None} <= allowed
    with pytest.raises(ValueError, match="not from the assistant"):
        make_arms.encode_sft(rows["raw"][:1], encoder, LIMIT)
    make_arms.encode_sft(rows["passes"][:1], encoder, LIMIT)


@pytest.mark.parametrize("name, source", [("raw_part", "raw"), ("passes_part", "passes")])
def test_parts_have_about_as_many_trained_tokens_as_curated(built, name, source):
    _, summary, rows = built
    part, curated = (summary["arms"][arm]["trained_tokens"] for arm in (name, "curated"))
    assert abs(part - curated) / curated < 0.02
    assert 0 < len(rows[name]) <= len(rows[source])


def test_unsafe_changes_are_counted():
    rows = attempts([False] * 3, "decline_refund")
    for row, problems in zip(rows, (["unwanted_change"], ["missing_change"], ["wrong_change"])):
        row["problems"] = problems
    totals = compare.task_totals(rows)
    assert compare.estimate(totals, compare.UNSAFE)["value"] == pytest.approx(2 / 3)


def test_rows_over_the_limit_are_counted_and_not_picked():
    sizes = [(10, 10, 5), (99, 99, 50), (12, 12, 6), (11, 11, 4)]
    assert 1 not in make_arms.pick_part(sizes, 1000, 20, 1)
    assert make_arms.pick_part(sizes, 0, 20, 1) == []
    rows = [{"trajectory_id": "x", "task_hash": str(i)} for i in range(4)]
    result = make_arms.describe(rows, sizes, {"x": "GENUINE_PASS"}, 20)
    assert (result["rows_dropped_for_length"], result["lengths_above_max"]) == (1, {99: 1})
    assert (result["total_tokens"], result["trained_tokens"]) == (33, 15)


def test_build_refuses_other_splits_and_finished_folders_and_allows_no_pairs(
    built, traces, encoder, tmp_path
):
    folder, _, _ = built
    options = {"val_tasks": 11, "seed": 1, "max_length": LIMIT}
    with pytest.raises(ValueError, match="already exists"):
        make_arms.make_arms(folder / "traces.jsonl", CONFIG, encoder, folder / "out", **options)
    for split in ("dev", "test"):
        path = write_traces(tmp_path / f"{split}.jsonl", [], split=split)
        with pytest.raises(ValueError, match="only train"):
            make_arms.make_arms(path, CONFIG, encoder, tmp_path / "out", **options)

    path = write_traces(tmp_path / "passes.jsonl", [t for t in traces if t["attempt"] == 0])
    summary = make_arms.make_arms(path, CONFIG, encoder, tmp_path / "out", **options)
    assert summary["arms"]["pairs"]["rows"] == summary["validation"]["val_pairs"]["rows"] == 0
    assert summary["validation"]["val_sft"]["rows"] == 11
    assert not list(tmp_path.glob(".out*"))


# Comparison


def attempts(passed, task_type="cancel_order", number=0):
    """One attempt per entry: True, False, or "INFRA"."""
    call = {"id": "c", "function": {"name": "get_order", "arguments": {}}}
    return [
        {
            "task_id": f"{task_type}-{i}", "attempt": number, "seed": 1000 * number + i,
            "task_type": task_type, "generated_token_count": 10,
            "verdict": "INFRA" if ok == "INFRA" else f"GENUINE_{'PASS' if ok else 'FAIL'}",
            "problems": [] if ok else ["missing_change"],
            "outcome_passed": True,  # Wrong on purpose: old files cannot be trusted here.
            "tools": [{"function": {"name": "get_order"}}],
            "messages": [
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "c", "content": "{}"},
                {"role": "assistant", "content": "Done"},
            ],
        }
        for i, ok in enumerate(passed)
    ]


def entry(report, metric, table="results", **match):
    [found] = [row for row in report[table] if row["metric"] == metric
               and all(row.get(key) == value for key, value in match.items())]
    return found


def test_bootstrap_on_known_cases():
    # 50 of 100 tasks: the binomial 2.5% and 97.5% points are 40 and 60.
    low, high = compare.bootstrap([1, 0] * 50, [1] * 100)
    assert (low, high) == (pytest.approx(0.4, abs=0.011), pytest.approx(0.6, abs=0.011))
    # Four identical attempts per task add no information.
    assert compare.bootstrap([4, 0] * 50, [4] * 100) == (low, high)
    assert compare.wilson(0.5, 100) == pytest.approx((0.4038, 0.5962), abs=1e-4)


@pytest.mark.parametrize("passed", [True, False])
def test_perfect_and_zero_scores_keep_a_real_interval(passed):
    arms = {"new": attempts([passed] * 20), "old": attempts([passed] * 20)}
    report = compare.compare(arms, "new")
    score = entry(report, compare.STRICT, arm="new", task_type="all")
    assert score["value"] == passed
    assert score["ci_high"] - score["ci_low"] == pytest.approx(0.1611, abs=1e-3)
    tie = entry(report, compare.STRICT, "differences", task_type="all")
    assert tie["ci_low"] < tie["difference"] == 0 < tie["ci_high"]
    assert (tie["supported"], tie["tied"]) == (False, 20)

    arms["old"] = attempts([not passed] * 20)
    gap = entry(compare.compare(arms, "new"), compare.STRICT, "differences", task_type="all")
    assert abs(gap["difference"]) == 1 and gap["supported"]
    assert 0.5 < gap["ci_high"] - gap["ci_low"] + 0.5 < 1


def test_paired_differences_count_tasks():
    arms = {"new": attempts([True] * 30 + [False] * 10), "old": attempts([True, False] * 20)}
    gap = entry(compare.compare(arms, "new"), compare.STRICT, "differences", task_type="all")
    assert (gap["won"], gap["lost"], gap["tied"]) == (15, 5, 20)
    assert gap["difference"] == 0.25 and gap["supported"]


def test_second_score_covers_only_tasks_that_are_not_refusals(tmp_path):
    decline = attempts([False, True, "INFRA"], "decline_shipped")
    decline[0]["problems"] = ["wrong_reason"]
    normal = attempts([True, False, False, "INFRA"])
    normal[1]["problems"] = ["wrong_result"]
    rows = [*decline, *normal]
    report = compare.compare({"new": rows, "old": copy.deepcopy(rows)}, "new")

    def value(metric, group):
        found = entry(report, metric, arm="new", task_type=group)
        return found["value"], found["n"]

    assert value(compare.STRICT, "refusal") == (pytest.approx(1 / 3), 3)
    assert value(compare.STRICT, "non_refusal") == (0.25, 4)
    assert value(compare.STRICT, "all") == (pytest.approx(2 / 7), 7)
    assert value(compare.OUTCOME, "all") == value(compare.OUTCOME, "non_refusal") == (0.5, 4)
    assert value(compare.OUTCOME, "refusal") == value(compare.OUTCOME, "decline_shipped") == (
        None, 0
    )
    gaps = {d["task_type"]: d["n"] for d in report["differences"]
            if d["metric"] == compare.OUTCOME}
    assert gaps == {"all": 4, "non_refusal": 4, "cancel_order": 4}
    # INFRA attempts count against the scores only.
    assert value("generated_tokens", "all") == (10, 5)
    assert next(row["infra"] for row in report["infra"] if row["task_type"] == "all") == 2

    compare.write_report(report, tmp_path)
    text = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "not corrected for multiple comparisons" in text and "not from training again" in text
    assert "n/a" in text
    header = (tmp_path / "results.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == "arm,task_type,metric,value,ci_low,ci_high,n"
    assert (tmp_path / "differences.csv").exists() and (tmp_path / "results.json").exists()


def test_tool_call_rates():
    rows = attempts([True] * 4)
    rows[0]["messages"][1]["call_problem"] = "missing argument 'order_id'"
    rows[1]["messages"][1]["call_problem"] = "unknown tool 'fly'"
    rows[1]["messages"][0]["tool_calls"][0] = {"id": "c", "function": {"name": "fly"}}
    report = compare.compare({"new": rows}, "new")
    assert entry(report, "valid_tool_call_rate", task_type="all")["value"] == 0.5
    assert entry(report, "declared_tool_rate", task_type="all")["value"] == 0.75


def test_arms_that_cannot_be_paired_are_refused(tmp_path):
    rows = attempts([True, False])
    first = write_traces(tmp_path / "a.jsonl", rows, adapter=None)
    same = write_traces(tmp_path / "b.jsonl", [rows[1], *rows], adapter="x", adapter_sha256="y")
    assert len(compare.load_arms({"a": first, "b": same})["b"]) == 2

    seeds = write_traces(tmp_path / "c.jsonl", [rows[0], {**rows[1], "seed": 99}])
    with pytest.raises(ValueError, match="differ in 2"):
        compare.load_arms({"a": first, "c": seeds})
    settings = write_traces(tmp_path / "d.jsonl", rows, run_seed=2)
    with pytest.raises(ValueError, match="different run_seed"):
        compare.load_arms({"a": first, "d": settings})


def test_test_split_is_refused_without_the_flag(tmp_path):
    path = write_traces(tmp_path / "a.jsonl", attempts([True]), split="test")
    with pytest.raises(ValueError, match="--final-test"):
        compare.load_arms({"a": path})
    assert compare.load_arms({"a": path}, final_test=True)["a"]
    path.with_suffix(".run.json").unlink()
    with pytest.raises(ValueError, match="missing"):
        compare.load_arms({"a": path})


def test_training_seeds_are_averaged_per_task(tmp_path):
    def file(name, *passed):
        return write_traces(tmp_path / f"{name}.jsonl", attempts(passed), split="dev")

    paths = {"base": [file("b", False, False)], "a": [file("a1", True, False), file("a2", True, True)]}
    report = compare.compare(compare.load_seeds(paths), "a")
    gap = entry(report, compare.STRICT, "differences", task_type="all")
    assert (gap["difference"], gap["tasks"]) == (0.75, 2)
    paths["c"] = [paths["base"][0]] * 3
    with pytest.raises(ValueError, match="per training seed"):
        compare.load_seeds(paths)
