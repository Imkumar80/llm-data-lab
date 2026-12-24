import json

import pytest

pytest.importorskip("pydantic")
pytest.importorskip("blake3")
pytest.importorskip("pyarrow")
pytest.importorskip("yaml")

import pyarrow.parquet as pq

from llm_data_lab.trajectories.catalog import CatalogWriter, trajectory_to_row
from llm_data_lab.trajectories.curate import curate_catalog
from llm_data_lab.trajectories.exporters import build_dpo_rows, build_sft_rows, write_rows
from llm_data_lab.trajectories.manifest import verify_exports
from llm_data_lab.trajectories.schema import (
    QUARANTINED_VERDICTS,
    Step,
    ToolCall,
    Trajectory,
    finalize_trajectory,
)
from llm_data_lab.trajectories.surgery import operate

OPENAI_TOOL = {
    "type": "function",
    "function": {"name": "search", "parameters": {"type": "object"}, "description": "Find"},
}


def make(name, verdict="GENUINE_PASS", *, task="task", answer="answer", reward=None,
         system="rules", turns=1, tools=(OPENAI_TOOL,), arguments=None):
    steps = [Step(idx=0, role="system", content=system), Step(idx=1, role="user", content=task)]
    for number in range(turns):
        call = ToolCall(id=f"{name}-{number}", name="search", arguments=arguments or {"q": number})
        steps.append(Step(idx=len(steps), role="assistant", tool_calls=[call], thinking="hmm"))
        steps.append(Step(idx=len(steps), role="tool", tool_call_id=call.id, content="ok"))
    steps.append(Step(idx=len(steps), role="assistant", content=answer))
    trajectory = Trajectory(
        trajectory_id=name, source="s", verdict=verdict, reward=reward, steps=steps,
        extra={"tools": list(tools)} if tools else {},
    )
    return operate(finalize_trajectory(trajectory))[0]


def pairs(rows):
    return [(row["chosen_trajectory_id"], row["rejected_trajectory_id"]) for row in rows]


def test_sft_row_schema():
    (row,), skipped = build_sft_rows([make("a")])
    assert not skipped
    assert row == {
        "trajectory_id": "a",
        "task_hash": make("a").task_hash,
        "messages": [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "task"},
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "hmm",
                "tool_calls": [
                    {
                        "id": "a-0",
                        "type": "function",
                        "function": {"name": "search", "arguments": {"q": 0}},
                    }
                ],
            },
            {"role": "tool", "content": "ok", "tool_call_id": "a-0"},
            {"role": "assistant", "content": "answer"},
        ],
        "loss_masks": [0, 0, 1, 0, 1],
        "tools": json.dumps([OPENAI_TOOL]),
    }


def test_anthropic_tools_are_converted_and_missing_tools_omitted():
    anthropic = {"name": "search", "description": "Find", "input_schema": {"type": "object"}}
    (row,), _ = build_sft_rows([make("a", tools=(anthropic,))])
    assert json.loads(row["tools"]) == [OPENAI_TOOL]
    assert "tools" not in build_sft_rows([make("a", tools=())])[0][0]


def test_sft_skips_trajectories_without_trainable_steps():
    empty = make("a")
    empty.steps = empty.steps[:2]
    assert build_sft_rows([empty]) == ([], {"no_trainable_steps": 1})


def test_parquet_keeps_arguments_of_different_shapes_separate(tmp_path):
    rows, _ = build_sft_rows(
        [make("a", arguments={"q": 1}), make("b", arguments={"url": ["x"]}, tools=())]
    )
    write_rows(tmp_path / "x.parquet", "sft_trl", rows)
    write_rows(tmp_path / "x.jsonl", "sft_trl", rows)
    loaded = pq.read_table(tmp_path / "x.parquet").to_pylist()
    arguments = [r["messages"][2]["tool_calls"][0]["function"]["arguments"] for r in loaded]
    assert [json.loads(value) for value in arguments] == [{"q": 1}, {"url": ["x"]}]
    assert [r["loss_masks"] for r in loaded] == [[0, 0, 1, 0, 1]] * 2
    assert loaded[1]["tools"] is None
    lines = (tmp_path / "x.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == rows


def test_dpo_row_schema(tmp_path):
    rows, skipped = build_dpo_rows([make("p"), make("f", "GENUINE_FAIL", answer="wrong")])
    assert not skipped
    (row,) = rows
    assert pairs(rows) == [("p", "f")]
    assert [m["role"] for m in row["prompt"]] == ["system", "user"]
    assert [m["role"] for m in row["chosen"]] == ["assistant", "tool", "assistant"]
    assert row["rejected"][-1]["content"] == "wrong"
    assert row["chosen_loss_masks"] == row["rejected_loss_masks"] == [1, 0, 1]
    write_rows(tmp_path / "x.parquet", "dpo_pairs", rows)
    (loaded,) = pq.read_table(tmp_path / "x.parquet").to_pylist()
    assert loaded["prompt"][1]["content"] == "task"
    assert loaded["chosen_trajectory_id"] == "p"


def test_each_failure_is_paired_with_the_best_pass():
    rows, _ = build_dpo_rows(
        [
            make("low", reward=0.5),
            make("long", reward=1.0, turns=3),
            make("best", reward=1.0),
            make("f1", "GENUINE_FAIL", answer="x"),
            make("f2", "GENUINE_FAIL", answer="y"),
        ]
    )
    assert pairs(rows) == [("best", "f1"), ("best", "f2")]


@pytest.mark.parametrize(
    "passing, failing, reason",
    [
        ({}, {"task": "other"}, "no_passing_trajectory"),
        ({}, {"system": "other rules"}, "different_prompt_or_tools"),
        ({}, {"tools": ()}, "different_prompt_or_tools"),
        ({}, {"answer": "answer"}, "empty_or_identical_completion"),
        (
            {"task": "Email [REDACTED:EMAIL]"},
            {"task": "Email [REDACTED:EMAIL]"},
            "ambiguous_task",
        ),
    ],
)
def test_unsafe_pairs_are_skipped_with_a_reason(passing, failing, reason):
    failing = {"answer": "wrong", **failing}
    rows, skipped = build_dpo_rows([make("p", **passing), make("f", "GENUINE_FAIL", **failing)])
    assert rows == []
    assert skipped == {reason: 1}


@pytest.mark.parametrize("suffix", ["parquet", "jsonl"])
def test_quarantined_trajectories_never_reach_exports(tmp_path, suffix):
    trajectories = [make(f"q-{verdict.value}", verdict) for verdict in QUARANTINED_VERDICTS]
    assert build_sft_rows(trajectories)[0] == build_dpo_rows(trajectories)[0] == []
    for number in range(6):
        task = f"task {number}"
        trajectories += [
            make(f"p{number}", task=task),
            make(f"f{number}", "GENUINE_FAIL", task=task, answer="wrong"),
            *(make(f"{v.value}{number}", v, task=task, answer="bad") for v in QUARANTINED_VERDICTS),
        ]
    trajectories.append(make("lonely", "GENUINE_FAIL", task="never solved"))
    catalog, config = tmp_path / "catalog.parquet", tmp_path / "config.yaml"
    with CatalogWriter(catalog) as writer:
        for trajectory in trajectories:
            writer.write_row(trajectory_to_row(trajectory))
    config.write_text(
        "version: 1\nexport:\n  val_ratio: 0.3\n  targets:\n"
        f"    - {{format: sft_trl, out: sft.{suffix}}}\n"
        f"    - {{format: dpo_pairs, out: dpo.{suffix}}}\n",
        encoding="utf-8",
    )
    report = curate_catalog(catalog, config, tmp_path / "out")

    def load(name):
        path = tmp_path / "out" / f"{name}.{suffix}"
        if suffix == "parquet":
            return pq.read_table(path).to_pylist()
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    tasks = {}
    for split, count in (("train", 4), ("val", 2)):
        sft, dpo = load(f"sft.{split}"), load(f"dpo.{split}")
        assert len(sft) == len(dpo) == count
        assert all(row["trajectory_id"].startswith("p") for row in sft)
        assert all(c.startswith("p") and r.startswith("f") for c, r in pairs(dpo))
        tasks[split] = {row["task_hash"] for row in sft + dpo}
        assert report["outputs"][f"sft.{split}.{suffix}"]["rows"] == count
    assert not tasks["train"] & tasks["val"]
    assert report["split"]["failures_without_passing_task"] == 1


def test_verification_rejects_quarantined_rows_leaks_and_wrong_counts(tmp_path):
    good, bad = make("good"), make("bad", "VOID")
    rows, _ = build_sft_rows([good])
    write_rows(tmp_path / "a.jsonl", "sft_trl", rows)
    write_rows(tmp_path / "b.jsonl", "sft_trl", rows)
    write_rows(tmp_path / "c.jsonl", "sft_trl", [{**rows[0], "trajectory_id": "bad"}])

    def details(split, count=1):
        return {"format": "sft_trl", "split": split, "rows": count}

    assert verify_exports(tmp_path, {"a.jsonl": details("train")}, [good, bad]) == 0
    with pytest.raises(ValueError, match="not trainable"):
        verify_exports(tmp_path, {"c.jsonl": details("train")}, [good, bad])
    with pytest.raises(ValueError, match="row count"):
        verify_exports(tmp_path, {"a.jsonl": details("train", 2)}, [good, bad])
    with pytest.raises(ValueError, match="both train and validation"):
        verify_exports(
            tmp_path, {"a.jsonl": details("train"), "b.jsonl": details("val")}, [good, bad]
        )
