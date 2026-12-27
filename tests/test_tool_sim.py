"""CPU checks of the simulated shop: tasks, checker, runner, and the ingest/curate path."""

import copy
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("pydantic")
pytest.importorskip("blake3")

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "examples/tool_sim"))
try:
    import checker
    import report
    import run_sim
    import shop
    import tasks
    from checker import check, outcome_passed
finally:
    sys.path.pop(0)

TRAIN = [function.__name__ for function in tasks.TRAIN_TYPES]
HELD_OUT = [function.__name__ for function in tasks.HELD_OUT_TYPES]
SEEDS = range(12)
RUN = {"model": "scripted", "revision": "none", "attempts": 1, "run_seed": 1, "max_turns": 15,
       "fault_every": 0, "fault_rate": 0.0}


def reply_for(task, **changes):
    parts = {"facts": task.facts, "outcome": task.outcome, **changes}
    return f"Details: {', '.join(map(str, parts['facts']))}\nRESULT: {parts['outcome']}"


def final_state(task, calls):
    own = shop.Shop(task.world)
    for name, arguments in calls:
        own.call(name, arguments)
    return own.state


def call_text(name, arguments):
    body = json.dumps({"name": name, "arguments": arguments})
    return f"<tool_call>\n{body}\n</tool_call>"


def scripted(task):
    return [call_text(*call) for call in task.solution] + [reply_for(task)]


def play(task, outputs, **options):
    """Run one attempt with fixed model outputs and return its trace."""
    settings = {"run_seed": 1, "fault_rate": 0.0, "max_turns": 15, **options}
    replies = iter(outputs)
    generate = lambda requests: [(next(replies), False, 1, 1) for _ in requests]  # noqa: E731
    attempts = iter([run_sim.Attempt(task, 0, **settings)])
    [trace] = run_sim.run_attempts(attempts, generate, batch_size=1, run=RUN)
    return trace


@pytest.mark.parametrize("task_type", TRAIN + HELD_OUT)
def test_scripted_solutions_pass(task_type):
    for seed in SEEDS:
        task = tasks.build_task(task_type, seed)
        trace = play(task, scripted(task))
        assert (trace["verdict"], trace["problems"], trace["stop"]) == (
            "GENUINE_PASS", [], "final_reply"
        )


@pytest.mark.parametrize("task_type", TRAIN + HELD_OUT)
def test_wrong_attempts_fail(task_type):
    for seed in SEEDS:
        task = tasks.build_task(task_type, seed)
        done = final_state(task, task.solution)
        reply = reply_for(task)
        writes = [call for call in task.solution if not call[0].startswith(("get", "list", "sea"))]

        other = "DECLINED OTHER" if task.outcome == "DONE" else "DONE"
        assert check(task, done, reply_for(task, outcome=other)) == ["wrong_result"]
        assert check(task, done, reply.rsplit("\n", 1)[0]) == ["missing_result_line"]
        assert check(task, done, reply.replace("\n", " ")) == ["missing_result_line"]
        if task.outcome != "DONE":  # Right to refuse, but by accident or without a reason.
            assert check(task, done, reply_for(task, outcome="DECLINED OTHER")) == ["wrong_reason"]
            assert check(task, done, reply_for(task, outcome="DECLINED")) == [
                "missing_result_line"
            ]
        assert check(task, done, "") != []
        assert check(task, done, None) == ["no_final_reply"]
        if task.facts:
            wrong = [f"{fact}9" for fact in task.facts]
            assert check(task, done, reply_for(task, facts=wrong)) == ["missing_fact"]
        if writes:  # Claims success but did nothing, or stopped one step early.
            assert "missing_change" in check(task, copy.deepcopy(task.world), reply)
            assert "missing_change" in check(task, final_state(task, writes[:-1]), reply)
        else:
            assert task.expected_state() == task.world

        # A change nobody asked for.
        customer = next(iter(task.world["customers"]))
        stock = task.world["products"]
        product = max(stock, key=lambda key: stock[key]["stock"])
        extra = ("place_order", {"customer_id": customer, "product_id": product, "quantity": 1})
        assert check(task, final_state(task, [*task.solution, extra]), reply) == [
            "unwanted_change"
        ]


def test_checker_ignores_only_harmless_differences():
    task = tasks.build_task("change_address", 1)
    state = copy.deepcopy(task.expected_state())
    for order in state["orders"].values():
        order["address"] = order["address"].upper().replace(",", "")
    assert check(task, state, "All moved.\n\n**RESULT: DONE**") == []

    task = tasks.build_task("spend_total", 1)
    assert check(task, task.world, f"**${task.facts[0]:,.2f}** in all.\nRESULT: DONE") == []
    assert check(task, task.world, f"${task.facts[0] + 0.5:,.2f}\nRESULT: DONE") == [
        "missing_fact"
    ]


def test_policy_violations_the_shop_allows_are_caught():
    task = tasks.build_task("decline_other_customer", 1)
    order = task.solution[0][1]["order_id"]
    state = final_state(task, [("cancel_order", {"order_id": order})])
    assert check(task, state, reply_for(task, outcome="DONE")) == [
        "unwanted_change", "wrong_result"
    ]


def test_business_rules_and_argument_checks():
    task = tasks.build_task("decline_shipped", 1)
    order = task.solution[0][1]["order_id"]
    own = shop.Shop(task.world)
    for name, arguments, message in (
        ("cancel_order", {"order_id": order}, "cannot be cancelled"),
        ("update_shipping_address", {"order_id": order, "address": "x"}, "cannot be changed"),
        ("cancel_order", {"order_id": "O-1"}, "was not found"),
        ("cancel_order", {}, "missing argument"),
        ("cancel_order", {"order_id": 5}, "must be of type string"),
        ("cancel_order", {"order_id": order, "force": True}, "unexpected argument"),
        ("delete_order", {"order_id": order}, "unknown tool"),
    ):
        with pytest.raises(shop.ToolError, match=message):
            own.call(name, arguments)
    assert own.state == task.world


def test_committed_splits_are_reproducible_and_disjoint(tmp_path):
    tasks.write_splits(tmp_path)
    for name in ("train.jsonl", "dev.jsonl", "test.jsonl", "manifest.json"):
        assert (tmp_path / name).read_bytes() == (tasks.SPLITS / name).read_bytes()

    splits = {name: tasks.load_split(name) for name in tasks.SPLIT_SIZES}
    hashes = [task.task_hash for items in splits.values() for task in items]
    assert (len(splits["train"]), len(splits["dev"]), len(splits["test"])) == (2000, 200, 500)
    # Results on dev and test are only comparable while these lists stay the same.
    manifest = json.loads((tasks.SPLITS / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dev"]["sha256"].startswith("dc9be73980e33167")
    assert manifest["test"]["sha256"].startswith("1894c70f139d7fc0")
    assert len(hashes) == len(set(hashes)) == sum(tasks.SPLIT_SIZES.values())
    types = {name: {task.type for task in items} for name, items in splits.items()}
    assert types["train"] == types["dev"] == set(TRAIN)
    assert types["test"] - types["train"] == set(HELD_OUT)

    (tmp_path / "dev.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        tasks.load_split("dev", folder=tmp_path)


def test_model_never_sees_the_answer_or_private_notes():
    task = tasks.build_task("refund_item", 1)
    attempt = run_sim.Attempt(task, 0, run_seed=1, fault_rate=1.0, max_turns=15)
    attempt.receive(call_text(*task.solution[0]), False)
    assert attempt.messages[-1]["injected_fault"]
    messages, _ = attempt.request()
    assert {key for message in messages for key in message} == {
        "role", "content", "tool_calls", "tool_call_id"
    }
    # The refund amount can only be worked out from tool results, not from the prompt.
    assert str(task.facts[0]) not in json.dumps(messages)
    trace = play(task, scripted(task))
    assert not {"solution", "facts", "outcome", "expected"} & trace.keys()


def test_malformed_calls_are_kept_exactly_and_do_not_stop_the_run():
    task = tasks.build_task("cancel_order", 1)
    bad = '<tool_call>\n{"name": "get_order", "arguments": {"order_id": O-1}}\n</tool_call>'
    trace = play(task, [bad, *scripted(task)])
    assert trace["verdict"] == "GENUINE_PASS"
    call, answer = trace["messages"][2], trace["messages"][3]
    assert call["raw_output"] == bad
    assert call["tool_calls"][0]["function"] == {
        "name": "get_order", "arguments": '{"order_id": O-1}'
    }
    assert answer["call_problem"] == "malformed"
    shapeless = run_sim.parse_output("<tool_call>get_order(O-1)", 0)
    assert shapeless["tool_calls"][0]["function"] == {"name": "", "arguments": "get_order(O-1)"}


def test_limits_and_harness_errors(monkeypatch):
    task = tasks.build_task("cancel_order", 1)
    look = call_text(*task.solution[0])
    trace = play(task, [look] * 3, max_turns=3)
    assert (trace["verdict"], trace["stop"]) == ("GENUINE_FAIL", "turn_limit")
    assert "no_final_reply" in trace["problems"]

    monkeypatch.setattr(shop.Shop, "_get_order", lambda self, order_id: 1 / 0)
    trace = play(task, [look])
    assert (trace["verdict"], trace["reward"], trace["harness_error"]) == (
        "INFRA", None, "ZeroDivisionError"
    )

    def broken(requests):
        raise RuntimeError("private detail")

    attempts = iter([run_sim.Attempt(task, 0, run_seed=1, fault_rate=0.0, max_turns=3)])
    traces = run_sim.run_attempts(attempts, broken, batch_size=4, run=RUN)
    assert next(traces)["verdict"] == "INFRA"
    with pytest.raises(RuntimeError):
        next(traces)


def test_faults_are_seeded_recorded_and_solvable():
    task = tasks.build_task("spend_total", 1)
    first, second = (shop.FaultInjector(1.0, 5) for _ in range(2))
    kinds = [first.next() for _ in range(9)]
    assert kinds == [second.next() for _ in range(9)]
    assert kinds[2] is None and set(kinds) - {None} <= set(shop.FAULTS)

    # Repeating each call three times always gets past the injected faults.
    outputs = [call_text(*call) for call in task.solution for _ in range(3)] + [reply_for(task)]
    trace = play(task, outputs, fault_rate=1.0, max_turns=40)
    hit = [m for m in trace["messages"] if "injected_fault" in m]
    assert trace["verdict"] == "GENUINE_PASS"
    assert trace["injected_faults"] == len(hit) == 2 * len(task.solution)
    assert play(task, scripted(task))["injected_faults"] == 0


def test_faults_hit_a_third_of_each_type_and_stay_put_when_the_list_grows():
    chosen = tasks.load_split("train", 66)
    picked = run_sim.pick_fault_tasks(chosen, 3, 42)
    assert Counter(t.type for t in chosen if t.task_id in picked) == dict.fromkeys(TRAIN, 2)
    assert picked & {t.task_id for t in chosen[:40]} == run_sim.pick_fault_tasks(chosen[:40], 3, 42)
    assert picked != run_sim.pick_fault_tasks(chosen, 3, 43)
    assert run_sim.pick_fault_tasks(chosen, 0, 42) == set()


def test_second_score_ignores_only_the_result_line():
    task = tasks.build_task("refund_item", 1)
    done, facts = task.expected_state(), str(task.facts[0])
    for reply in (facts, f"{facts}\nRESULT: DECLINED OTHER"):
        assert check(task, done, reply) and outcome_passed(task.type, check(task, done, reply))
    for state, reply in (
        (task.world, reply_for(task)), (done, "Refunded.\nRESULT: DONE"), (done, None),
    ):
        assert not outcome_passed(task.type, check(task, state, reply))
    for name in TRAIN + HELD_OUT:
        refusal = tasks.build_task(name, 1).outcome != "DONE"
        assert checker.is_refusal(name) == refusal
        assert (outcome_passed(name, []) is None) == refusal


def test_padding_after_the_shared_prefix_keeps_every_prompt_token():
    prompts = [[1, 2, 3, 4], [1, 2, 5, 6, 7, 8], [1, 2, 9]]
    padded, masks = run_sim.pad_after_prefix(prompts, [1, 2], 0)
    assert {len(ids) for ids in padded + masks} == {6}
    assert [[t for t, m in zip(*pair) if m] for pair in zip(padded, masks)] == prompts
    assert all(ids[:2] == [1, 2] and mask[:2] == [1, 1] for ids, mask in zip(padded, masks))
    with pytest.raises(ValueError, match="shared system message"):
        run_sim.pad_after_prefix([[1, 3]], [1, 2], 0)


def test_resume_skips_finished_attempts_and_repairs_a_cut_line(tmp_path):
    chosen = [tasks.build_task("cancel_order", seed) for seed in range(6)]
    run = {**RUN, "attempts": 2, "fault_every": 3, "fault_rate": 0.5}
    planned = run_sim.plan_attempts(chosen, run, {})
    assert len(planned) == 12
    assert len({a.task.seed for a in planned if a.fault_rate}) == 2
    assert len({a.seed for a in planned}) == 12

    path = tmp_path / "traces.jsonl"
    done = [
        {"task_id": chosen[0].task_id, "attempt": 0, "retry": 0, "verdict": "GENUINE_FAIL"},
        {"task_id": chosen[0].task_id, "attempt": 1, "retry": 0, "verdict": "INFRA"},
    ]
    whole = "".join(json.dumps(row) + "\n" for row in done)
    path.write_text(whole + '{"task_id": "cut', encoding="utf-8")
    finished = run_sim.read_finished(path)
    assert path.read_text(encoding="utf-8") == whole
    assert len(run_sim.plan_attempts(chosen, run, finished)) == 10
    retried = run_sim.plan_attempts(chosen, run, finished, retry_infra=True)
    assert len(retried) == 11 and retried[0].retry == 1
    assert retried[0].seed == planned[1].seed

    settings = tmp_path / "traces.run.json"
    run_sim.check_run_file(settings, run)
    run_sim.check_run_file(settings, run)
    with pytest.raises(ValueError, match="run_seed"):
        run_sim.check_run_file(settings, {**run, "run_seed": 2})


def test_traces_pass_through_scrubbing_unchanged_and_curate_into_training_rows(tmp_path):
    pytest.importorskip("pyarrow")
    from llm_data_lab.trajectories.adapters.openai_jsonl import OpenAIJsonlAdapter
    from llm_data_lab.trajectories.curate import curate_catalog
    from llm_data_lab.trajectories.ingest import ingest_traces
    from llm_data_lab.trajectories.schema import finalize_trajectory
    from llm_data_lab.trajectories.scrubber import scrub_trajectory

    traces, chosen = [], tasks.load_split("train", 66)
    hashes = {task.task_id: task.task_hash for task in chosen}
    for task in chosen:
        traces.append(play(task, scripted(task)))
        outputs = [call_text(*task.solution[0]), "I could not do it."]
        traces.append({**play(task, outputs), "trajectory_id": f"{task.task_id}-fail"})
    path = tmp_path / "traces.jsonl"
    path.write_text("".join(json.dumps(trace) + "\n" for trace in traces), encoding="utf-8")

    for (_, item), trace in zip(OpenAIJsonlAdapter().iter_trajectories(path), traces):
        scrubbed, found = scrub_trajectory(item)
        assert scrubbed == item and not found
        signals = finalize_trajectory(item).signals
        assert signals.schema_valid and signals.tool_compliant and not signals.has_env_error
        assert item.task_hash == hashes[trace["task_id"]]

    summary = ingest_traces(path, tmp_path / "catalog.parquet")
    assert summary["scrubbing"]["trajectories_with_findings"] == 0
    config = tmp_path / "curate.yaml"
    config.write_text(
        "version: 1\nexport:\n  val_ratio: 0\n  targets:\n"
        "    - {format: sft_trl, out: sft.jsonl}\n    - {format: dpo_pairs, out: dpo.jsonl}\n",
        encoding="utf-8",
    )
    result = curate_catalog(tmp_path / "catalog.parquet", config, tmp_path / "out")
    assert result["outputs"]["sft.jsonl"]["rows"] == 66
    assert result["outputs"]["dpo.jsonl"]["rows"] == 66


def test_report_counts():
    task = tasks.build_task("cancel_order", 1)
    rows = [play(task, scripted(task)), play(task, ["Done!\nRESULT: DONE"])]
    summary = report.summarize([*rows, {**rows[0], "verdict": "INFRA"}])
    assert summary["overall"] == {
        "attempts": 2, "strict": 1, "strict_rate": 0.5,
        "non_refusal_attempts": 2, "outcome": 1, "outcome_rate": 0.5,
    }
    assert summary["tasks"]["mean_unique_call_sequences"] == 2
    assert (summary["infra"], summary["tasks"]["pass_and_fail"]) == (1, 1)
    assert summary["problems"] == {"missing_change": 1}
    assert summary["tool_calls"]["schema_valid"] == 2
