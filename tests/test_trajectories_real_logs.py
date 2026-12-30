"""Layouts and mistakes found by running real public logs. All data here is made up."""

import json
import sys

import pytest

pytest.importorskip("pydantic")
pytest.importorskip("blake3")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("yaml")

from llm_data_lab import cli  # noqa: E402
from llm_data_lab.trajectories.catalog import read_catalog  # noqa: E402
from llm_data_lab.trajectories.ingest import ingest_traces  # noqa: E402
from llm_data_lab.trajectories.scrubber import scrub_text  # noqa: E402

needs_cel = pytest.mark.skipif(
    sys.version_info < (3, 11), reason="the CEL library needs Python 3.11"
)


def say(role, content, **fields):
    return {"role": role, "content": content, **fields}


def call(call_id, name="look", **arguments):
    function = {"name": name, "arguments": json.dumps(arguments)}
    return say("assistant", "", tool_calls=[
        {"id": call_id, "type": "function", "function": function}
    ])


def answer(call_id, content="ok"):
    return say("tool", content, tool_call_id=call_id)


def write(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def ingest(tmp_path, *rows, **options):
    source = write(tmp_path / "logs.jsonl", *rows)
    report = ingest_traces(source, tmp_path / "c.parquet", on_error="skip", **options)
    return list(read_catalog(tmp_path / "c.parquet")), report


def one(tmp_path, row, **options):
    (trajectory,), _ = ingest(tmp_path, row, **options)
    return trajectory


def outline(trajectory):
    return [(step.role, step.content) for step in trajectory.steps]


def prepare(monkeypatch, capsys, source, output, *options):
    argv = ["llm-data-lab", "prepare", str(source), "-o", str(output), *options]
    monkeypatch.setattr("sys.argv", argv)
    try:
        cli.main()
        code = 0
    except SystemExit as exc:
        code = exc.code
    report = json.loads((output / "audit_report.json").read_text(encoding="utf-8"))
    return code, capsys.readouterr().out, report


# Layouts


def test_conversation_under_trajectory(tmp_path):
    result = one(tmp_path, {"instance_id": "a-1", "trajectory": [
        {"role": "system", "system_prompt": "Be brief.", "text": None},
        {"role": "user", "text": "Fix it", "system_prompt": None},
        {"role": "ai", "text": "Done"},
    ]})
    assert outline(result) == [("system", "Be brief."), ("user", "Fix it"), ("assistant", "Done")]
    assert "trajectory" not in result.extra and result.extra["instance_id"] == "a-1"


def test_json_text_is_decoded_at_every_level(tmp_path):
    tool = {"type": "function", "function": {"name": "look", "parameters": {}}}
    messages = [say("user", "Hi"), call("a", x=1), answer("a"), say("assistant", "[1, 2]")]
    plain = one(tmp_path, {"messages": messages, "tools": [tool]})
    for row in (
        {"messages": json.dumps(messages), "tools": json.dumps([tool])},
        {"messages": [json.dumps(m) for m in messages], "tools": [json.dumps(tool)]},
    ):
        result = one(tmp_path, row)
        assert result.steps == plain.steps and result.extra["tools"] == [tool]
    assert plain.steps[-1].content == "[1, 2]"  # Message text is never decoded.


@pytest.mark.parametrize("text", ["null", " null", "null\n", " \t null \r\n"])
def test_the_text_null_means_no_tools_or_calls(tmp_path, text):
    messages = [say("user", "Hi"), say("assistant", "Hello")]
    missing = one(tmp_path, {"messages": messages})
    for tools in (None, text):
        result = one(tmp_path, {"messages": messages, "tools": tools})
        assert result.steps == missing.steps and result.declared_tools == []
        assert result.extra["tools"] is None
    for calls in (None, text):
        result = one(tmp_path, {"messages": [messages[0], {**messages[1], "tool_calls": calls}]})
        assert result.steps == missing.steps and result.extra == missing.extra


def test_the_text_null_does_not_hide_real_calls(tmp_path):
    """A null on one message must not stop the calls of another from being linked."""
    result = one(tmp_path, {"tools": "null", "messages": [
        say("user", "Hi"),
        say("assistant", "One moment", tool_calls="null"),
        say("assistant", "", tool_calls=[{"function": {"name": "look", "arguments": "{}"}}]),
        say("tool", "ok"),
    ]})
    assert [len(step.tool_calls) for step in result.steps] == [0, 0, 1, 0]
    assert result.steps[3].tool_call_id == result.steps[2].tool_calls[0].id
    assert result.signals.tool_compliant


def test_function_call_as_the_text_null_is_not_a_call(tmp_path):
    result = one(tmp_path, {"messages": [say("user", "Hi"),
                                         say("assistant", "Hello", function_call="null")]})
    assert result.steps[1].tool_calls == []


@pytest.mark.parametrize(
    "tools", ["None", "NULL", "nullable", "null null", '"null"', "SECRET words", "[broken", 5, True]
)
def test_other_unreadable_tools_are_still_refused(tmp_path, tools):
    source = write(tmp_path / "logs.jsonl", {"messages": [say("user", "Hi")], "tools": tools})
    with pytest.raises(TypeError, match="^Record 1: tools must be a list$"):
        ingest_traces(source, tmp_path / "c.parquet")


@pytest.mark.parametrize("tools", ["[null]", ["null"], [None]])
def test_null_inside_a_tool_list_is_still_refused(tmp_path, tools):
    source = write(tmp_path / "logs.jsonl", {"messages": [say("user", "Hi")], "tools": tools})
    with pytest.raises(TypeError, match="each tool definition must be an object"):
        ingest_traces(source, tmp_path / "c.parquet")


@pytest.mark.parametrize("calls", ["None", "SECRET words", "[broken"])
def test_other_unreadable_calls_are_still_refused(tmp_path, calls):
    row = {"messages": [say("user", "Hi"), say("assistant", "Hello", tool_calls=calls)]}
    source = write(tmp_path / "logs.jsonl", row)
    with pytest.raises(TypeError, match="^Record 1, message 2: tool_calls must be a list$"):
        ingest_traces(source, tmp_path / "c.parquet")


def test_older_function_calls_are_kept_and_linked_by_name(tmp_path):
    def old(name):
        return say("assistant", "", function_call=json.dumps({"name": name, "arguments": "{}"}))

    rows = [say("user", "Hi"), old("a"), old("b"), say("function", "B", name="b"),
            say("function", "A", name="a"), say("assistant", "Done")]
    result = one(tmp_path, {"messages": rows})
    calls = {c.id: c.name for step in result.steps for c in step.tool_calls}
    linked = {calls[s.tool_call_id]: s.content for s in result.steps if s.role == "tool"}
    assert linked == {"a": "A", "b": "B"} and result.signals.tool_compliant


def test_sharegpt_tool_tags_become_tool_calls(tmp_path):
    def tag(name, value):
        return f"<{name}>\n{json.dumps(value)}\n</{name}>"

    calls = "Checking.\n" + tag("tool_call", {"name": "look", "arguments": {"x": 1}})
    calls += "\n" + tag("tool_call", {"name": "find", "arguments": {}})
    turns = [("system", "Tools."), ("human", "Hi"), ("gpt", calls),
             ("tool", tag("tool_response", {"r": 1}) + "\n" + tag("tool_response", {"r": 2})),
             ("gpt", "Done")]
    row = {"conversations": [{"from": who, "value": text} for who, text in turns]}
    result = one(tmp_path, row)
    assert result.steps[2].content == "Checking."
    assert [(c.name, c.arguments) for c in result.steps[2].tool_calls] == [
        ("look", {"x": 1}), ("find", {})
    ]
    assert outline(result)[3:5] == [("tool", '{"r": 1}'), ("tool", '{"r": 2}')]
    assert result.signals.tool_compliant and result.signals.schema_valid

    # One answer too many, or a call that is not JSON, stays visible as broken.
    row["conversations"][3]["value"] += tag("tool_response", {"r": 3})
    assert not one(tmp_path, row).signals.tool_compliant
    row["conversations"][2]["value"] = "<tool_call>look(1)</tool_call>"
    assert not one(tmp_path, row).signals.schema_valid


def test_a_json_file_may_hold_one_record_or_a_list(tmp_path):
    rows = [{"messages": [say("user", "Hi"), say("assistant", name)]} for name in "ab"]
    for value, count in ((rows, 2), (rows[0], 1)):
        source = tmp_path / "logs.json"
        source.write_text(json.dumps(value, indent=2), encoding="utf-8")
        assert ingest_traces(source, tmp_path / "c.parquet")["input"]["trajectories"] == count


def test_unknown_layout_names_fields_but_not_contents(tmp_path):
    row = {"chat": "PRIVATE", "score": 1, "PRIVATE key with spaces": 2}
    with pytest.raises(ValueError, match="fields found: chat, score and 1 more") as error:
        ingest(tmp_path, row)
    assert "PRIVATE" not in str(error.value)


# Labels


@pytest.mark.parametrize(
    ("value", "verdict"),
    [(True, "GENUINE_PASS"), (0, "GENUINE_FAIL"), ("PASS", "GENUINE_PASS"),
     ("false", "GENUINE_FAIL"), (None, "PENDING")],
)
def test_label_field(tmp_path, value, verdict):
    base = {"messages": [say("user", "Hi"), say("assistant", "Yo")]}
    rows = [{**base, "meta": {"ok": value}}, {**base, "meta": {"ok": True}}]
    results, _ = ingest(tmp_path, *rows, label_field="meta.ok")
    assert results[0].verdict.value == verdict
    # Without the option, a success field is never guessed at.
    assert ingest(tmp_path, *rows)[0][0].verdict.value == "PENDING"


def test_label_field_problems_are_explained(tmp_path):
    base = {"messages": [say("user", "Hi")], "score": "PRIVATE", "ok": True}
    results, report = ingest(tmp_path, base, {**base, "score": True}, label_field="score")
    assert len(results) == 1
    (message,) = report["skipped_records"]["examples"]
    assert "label must be true or false" in message and "PRIVATE" not in message
    with pytest.raises(ValueError, match="fields found: score, ok"):
        ingest(tmp_path, base, label_field="resolved")


# Harbor


def atif(*steps, version="ATIF-v1.7", **fields):
    numbered = [{"step_id": n, **step} for n, step in enumerate(steps, 1)]
    return {"schema_version": version, "agent": {"name": "x"}, "steps": numbered, **fields}


def agent_step(text="", result=None, **fields):
    step = {"source": "agent", "message": text, **fields}
    if result is not None:
        step["tool_calls"] = [{"tool_call_id": "c", "function_name": "sh", "arguments": {}}]
        step["observation"] = {"results": [{"source_call_id": "c", "content": result}]}
    return step


ASK = {"source": "user", "message": "Make a file"}


def trial(root, name, result, document=None, where="agent/trajectory.json"):
    path = root / name / where
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document or atif(ASK, agent_step(name, "ok")), indent=2))
    if result is not None:
        result = {"task_name": "files", "trial_name": name, **result}
        (root / name / "result.json").write_text(json.dumps(result))


def reward(value, **fields):
    return {"verifier_result": {"rewards": {"reward": value}}, "reward_valid": True, **fields}


def test_atif_steps_and_untrained_steps(tmp_path):
    tools = [{"type": "function", "function": {"name": "sh", "parameters": {}}}]
    document = atif(
        ASK,
        agent_step("old", "ok", is_copied_context=True),
        agent_step("dispatch", llm_call_count=0),
        agent_step("run ls", reasoning_content="Think", observation={"results": [
            {"content": "file.txt"}
        ]}),
        agent_step("Done"),
    )
    document["agent"]["tool_definitions"] = tools
    source = tmp_path / "trajectory.json"
    source.write_text(json.dumps(document, indent=2), encoding="utf-8")
    ingest_traces(source, tmp_path / "c.parquet")
    (result,) = read_catalog(tmp_path / "c.parquet")
    assert [(s.role, s.content, s.loss_mask) for s in result.steps if s.role != "tool"] == [
        ("user", "Make a file", 1), ("assistant", "old", 0), ("assistant", "dispatch", 0),
        ("assistant", "run ls", 1), ("user", "file.txt", 1), ("assistant", "Done", 1),
    ]
    assert result.steps[4].thinking == "Think" and result.extra["tools"] == tools
    assert result.verdict.value == "PENDING"


def test_atif_v2_is_refused_clearly(tmp_path):
    source = tmp_path / "trajectory.json"
    source.write_text(json.dumps(atif(ASK, version="ATIF-v2.0")), encoding="utf-8")
    with pytest.raises(ValueError, match="ATIF-v2.0 is not supported yet; only ATIF v1"):
        ingest_traces(source, tmp_path / "c.parquet")
    write(source, {"type": "meta", "schema_version": "ATIF-v2.0"}, {"type": "step"})
    with pytest.raises(ValueError, match="ATIF-v2.0 is not supported yet"):
        ingest_traces(source, tmp_path / "c.parquet", on_error="skip")


def test_harbor_job_folder(tmp_path):
    job = tmp_path / "job"
    stopped = {"exception_type": "ApiError"}
    trial(job, "a__1", reward(1.0))
    trial(job, "a__2", reward(0))
    trial(job, "a__3", reward(0.5))
    trial(job, "a__4", None)
    trial(job, "a__5", reward(0, reward_valid=False, exception_info=stopped))
    trial(job, "a__6", {"exception_info": stopped, "reward_valid": False})
    # The agent ran out of time, but Harbor still counts the reward.
    trial(job, "a__7", reward(0, exception_info={"exception_type": "AgentTimeoutError"}))
    trial(job, "a__1", reward(1.0), where="agent/trajectory.cont-1.json")
    trial(job, "a__1", reward(1.0), where="agent/trajectory.summarization-1-summary.json")
    (job / "a__8/agent").mkdir(parents=True)
    (job / "a__8/agent/trajectory.json").write_text("{broken PRIVATE")
    report = ingest_traces(job, tmp_path / "c.parquet", on_error="skip")
    rows = {t.trajectory_id: t for t in read_catalog(tmp_path / "c.parquet")}
    assert {name: t.verdict.value for name, t in rows.items()} == {
        "a__1": "GENUINE_PASS", "a__1.cont-1": "GENUINE_PASS", "a__2": "GENUINE_FAIL",
        "a__3": "PENDING", "a__4": "PENDING", "a__5": "INFRA", "a__6": "INFRA",
        "a__7": "GENUINE_FAIL",
    }
    assert rows["a__1"].extra["task_name"] == "files"
    assert report["skipped_records"]["examples"] == [
        "a__8/agent/trajectory.json: trajectory.json is not valid JSON"
    ]
    first = report["input"]["sha256"]
    trial(job, "a__2", reward(1))  # The checksum covers the outcomes too.
    assert ingest_traces(job, tmp_path / "c.parquet", on_error="skip")["input"]["sha256"] != first


def test_harbor_steps_have_their_own_outcome(tmp_path):
    steps = [{"step_name": "one", **reward(1)}, {"step_name": "two", **reward(0)}]
    for name in ("one", "two"):
        trial(tmp_path / "job", "a__1", {"step_results": steps},
              where=f"steps/{name}/agent/trajectory.json")
    ingest_traces(tmp_path / "job", tmp_path / "c.parquet")
    assert {t.trajectory_id: t.verdict.value for t in read_catalog(tmp_path / "c.parquet")} == {
        "a__1/steps/one": "GENUINE_PASS", "a__1/steps/two": "GENUINE_FAIL"
    }


def test_a_folder_without_trials_is_refused(tmp_path):
    (tmp_path / "job").mkdir()
    with pytest.raises(ValueError, match="not a Harbor job folder"):
        ingest_traces(tmp_path / "job", tmp_path / "c.parquet", on_error="skip")


# Wrong decisions


def test_a_run_may_end_with_an_unanswered_final_call(tmp_path):
    start = [say("user", "Fix it"), call("a"), answer("a")]

    def compliant(*messages):
        return one(tmp_path, {"messages": [*start, *messages]}).signals.tool_compliant

    assert compliant(call("b", "finish"))
    # Asked to submit again after a review message.
    assert compliant(call("b", "submit"), answer("b", "Check first"), call("c", "submit"))
    assert not compliant(call("b", "look"))  # Cut off: this tool does answer.
    assert not compliant(call("b", "finish"), say("user", "Go on"))


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("Error: 503 Service Unavailable", True),
        ("  499\tdef test_down(self):\n" * 20 + "  520\t    reply(status=500)", False),
        ("  498\t    except KeyError as error:\n  500\t        raise", False),
        ("x" * 300 + "\n# Connection timed out, so retry", False),
    ],
)
def test_code_that_mentions_an_error_is_not_an_env_error(tmp_path, content, expected):
    row = {"messages": [say("user", "Hi"), call("a"), answer("a", content)]}
    assert one(tmp_path, row).signals.has_env_error is expected


@pytest.mark.parametrize(
    "text",
    [
        "token = self.make_token_v2('a')",
        "refresh_token=responses.fake_token_1(request)",
        "+@app.route\n+def index():",
        "+0000000016 00000 n",
    ],
)
def test_code_is_not_redacted(text):
    assert scrub_text(text)[0] == text


def test_values_next_to_code_are_still_redacted():
    for text in ("token = 'abcd1234efgh'", "token=abcd1234efgh", "password: abcd1234efgh (old)",
                 "+jane@app.test"):
        assert "[REDACTED:" in scrub_text(text)[0]


@needs_cel
def test_pairs_need_the_same_task_id(tmp_path, monkeypatch, capsys):
    def run(task, text, ok):
        messages = [say("user", "I need help with my order"), say("assistant", text)]
        return {"messages": messages, "ok": ok, "meta": {"task_id": task}}

    source = write(tmp_path / "logs.jsonl", run("1", "a", True), run("2", "b", False))
    code, _, report = prepare(monkeypatch, capsys, source, tmp_path / "out", "--label-field", "ok")
    pairs = [o for o in report["outputs"].values() if o["format"] == "dpo_pairs"]
    assert code == 0 and sum(o["rows"] for o in pairs) == 0
    assert any(o["skipped"] == {"different_task_id": 1} for o in pairs)
    write(source, run("1", "a", True), run("1", "b", False))
    _, _, report = prepare(monkeypatch, capsys, source, tmp_path / "out", "--label-field", "ok")
    assert sum(o["rows"] for o in report["outputs"].values() if o["format"] == "dpo_pairs") == 1


@needs_cel
@pytest.mark.parametrize(
    ("meta", "pairs"), [({"task_name": "shop", "task_id": "1"}, 1), ({"task_name": "shop"}, 0)]
)
def test_a_task_id_on_one_side_only_blocks_the_pair(tmp_path, monkeypatch, capsys, meta, pairs):
    def run(text, ok, meta):
        messages = [say("user", "I need help with my order"), say("assistant", text)]
        return {"messages": messages, "ok": ok, "meta": meta}

    good = run("a", True, {"task_name": "shop", "task_id": "1"})
    source = write(tmp_path / "logs.jsonl", good, run("b", False, meta))
    _, _, report = prepare(monkeypatch, capsys, source, tmp_path / "out", "--label-field", "ok")
    outputs = report["outputs"].values()
    assert sum(o["rows"] for o in outputs if o["format"] == "dpo_pairs") == pairs


@needs_cel
def test_prepare_reads_a_job_folder(tmp_path, monkeypatch, capsys):
    trial(tmp_path / "job", "a__1", reward(1))
    trial(tmp_path / "job", "a__2", reward(0))
    code, text, report = prepare(monkeypatch, capsys, tmp_path / "job", tmp_path / "out")
    assert code == 0 and "1 passed, 1 failed, 0 without a label" in text
    assert report["outputs"]["dpo_pairs.train.parquet"]["rows"] == 1


@pytest.mark.parametrize(
    ("messages", "hit", "last"),
    [
        ([call("a"), answer("a", "HTTP 503")], True, True),
        ([call("a"), answer("a", "HTTP 503"), say("assistant", "The service is down")], True, True),
        ([call("a"), answer("a", "HTTP 503"), call("b", "other"), answer("b")], True, False),
        ([call("a"), answer("a"), call("b"), answer("b", "Error: bad input")], False, False),
        ([say("assistant", "HTTP 503")], False, False),
    ],
)
def test_last_result_is_env_error(tmp_path, messages, hit, last):
    signals = one(tmp_path, {"messages": [say("user", "Hi"), *messages]}).signals
    assert (signals.has_env_error, signals.last_result_is_env_error) == (hit, last)


@needs_cel
def test_only_runs_that_stopped_at_a_server_error_are_infra(tmp_path, monkeypatch, capsys):
    def run(name, *messages):
        messages = [say("user", name), call("a"), answer("a", "HTTP 503"), *messages]
        return {"messages": [*messages, say("assistant", "Bye")], "verdict": "pass"}

    source = write(tmp_path / "logs.jsonl", run("x"), run("y", call("b", "other"), answer("b")))
    _, text, report = prepare(monkeypatch, capsys, source, tmp_path / "out")
    assert report["verdicts"]["after_rules"] == {"GENUINE_PASS": 1, "INFRA": 1}
    assert "1 whose last tool result is a timeout or server error" in text
    assert "1 conversation hit a timeout or server error earlier but carried on" in text


def test_a_catalog_without_the_newer_signal_can_be_read(tmp_path):
    row = {"messages": [say("user", "Hi"), call("a"), answer("a", "HTTP 503")]}
    expected = one(tmp_path, row)
    path = tmp_path / "c.parquet"
    table = pq.read_table(path)
    pq.write_table(table.drop_columns(["last_result_is_env_error"]), path)
    assert list(read_catalog(path)) == [expected]
    assert expected.signals.last_result_is_env_error


def test_tool_results_logged_as_user_messages(tmp_path):
    def result(*replies, calls=("a", "b")):
        messages = [say("user", "Hi")]
        for call_id, reply in zip(calls, replies):
            messages += [call(call_id), say("user", reply)]
        return one(tmp_path, {"messages": [*messages, say("assistant", "Done")]})

    fixed = result('{"found": 1}', "Order closed")
    assert [(s.role, s.tool_call_id) for s in fixed.steps if s.idx in (2, 4)] == [
        ("tool", "a"), ("tool", "b")
    ]
    assert fixed.signals.tool_compliant and fixed.steps[0].role == "user"
    # Nothing here shows that these are results, so a person may have written them.
    unsure = result("Any news?", "Hello?")
    assert not unsure.signals.tool_compliant
    assert {s.role for s in unsure.steps} == {"user", "assistant"}
    # Real tool messages elsewhere mean that the user messages are the user's.
    mixed = [say("user", "Hi"), call("a"), answer("a"), call("b"), say("user", '{"x": 1}')]
    assert not one(tmp_path, {"messages": mixed}).signals.tool_compliant
