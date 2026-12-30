import pytest

pytest.importorskip("pydantic")
pytest.importorskip("blake3")

from pydantic import ValidationError

from llm_data_lab.trajectories.schema import (
    QUARANTINED_VERDICTS,
    Step,
    ToolCall,
    Trajectory,
    Verdict,
    compute_action_skeleton_hash,
    compute_task_hash,
    finalize_trajectory,
)


def make(steps, **fields):
    return finalize_trajectory(
        Trajectory(
            trajectory_id="t",
            source="test",
            steps=[Step(idx=index, **step) for index, step in enumerate(steps)],
            **fields,
        )
    )


def call(call_id="c1", name="search", **fields):
    return ToolCall(id=call_id, name=name, **fields)


def tool_round(call_id, content):
    return [
        {"role": "assistant", "tool_calls": [call(call_id)]},
        {"role": "tool", "tool_call_id": call_id, "content": content},
    ]


@pytest.mark.parametrize("verdict", sorted(QUARANTINED_VERDICTS))
def test_quarantined_verdicts_never_carry_reward(verdict):
    assert Trajectory(trajectory_id="t", source="s", verdict=verdict, reward=0.0).reward is None

    reassigned = Trajectory(trajectory_id="t", source="s", verdict="GENUINE_PASS", reward=1.0)
    reassigned.verdict = verdict
    assert reassigned.reward is None
    reassigned.reward = 0.0
    assert reassigned.reward is None

    passing = Trajectory(trajectory_id="t", source="s", verdict="GENUINE_PASS", reward=1.0)
    assert passing.model_copy(update={"verdict": verdict}).reward is None
    assert passing.reward == 1.0


def test_trainable_verdicts_keep_reward():
    failed = Trajectory(trajectory_id="t", source="s", verdict="GENUINE_FAIL", reward=0.0)
    assert failed.reward == 0.0
    pending = Trajectory(trajectory_id="t", source="s")
    ratified = pending.model_copy(update={"reward": 1.0, "verdict": Verdict.GENUINE_PASS})
    assert ratified.reward == 1.0


def test_validation_errors_hide_input():
    with pytest.raises(ValidationError) as error:
        Trajectory(trajectory_id="t", source="s", reward="private-value")
    assert "private-value" not in str(error.value)


def test_task_hash_normalizes_first_user_message():
    first = [Step(idx=0, role="system", content="x"), Step(idx=1, role="user", content=" Do\n THIS ")]
    second = [Step(idx=0, role="user", content="do this"), Step(idx=1, role="user", content="more")]
    assert compute_task_hash(first) == compute_task_hash(second)
    assert len(compute_task_hash(first)) == 32
    assert compute_task_hash([Step(idx=0, role="assistant", content="hi")]) == ""


def test_action_skeleton_covers_names_arguments_and_order():
    def skeleton(*calls):
        return compute_action_skeleton_hash("task", [Step(idx=0, role="assistant", tool_calls=calls)])

    base = skeleton(call(arguments={"a": 1, "b": 2}))
    assert base == skeleton(call("other-id", arguments={"b": 2, "a": 1}))
    assert base != skeleton(call(arguments={"a": 1, "b": 3}))
    assert base != skeleton(call(name="fetch", arguments={"a": 1, "b": 2}))
    assert skeleton(call(name="a"), call(name="b")) != skeleton(call(name="b"), call(name="a"))
    assert skeleton(call(raw_arguments="{x")) != skeleton(call(raw_arguments="{y"))


def test_turn_count_excludes_system_steps():
    trajectory = make([{"role": "system"}, {"role": "user", "content": "q"}, {"role": "assistant"}])
    assert trajectory.signals.turn_count == 2


@pytest.mark.parametrize(
    "content",
    [
        "HTTP 429",
        "HTTP/1.1 503 Service Unavailable",
        '{"status_code": 502}',
        "Too Many Requests",
        "Please solve the CAPTCHA",
        "Request timed out",
        "TimeoutError: page load",
    ],
)
def test_env_errors_are_detected(content):
    assert make(tool_round("c1", content)).signals.has_env_error


@pytest.mark.parametrize(
    "content", ["HTTP 200 OK", "HTTP 404", "500 rows returned", "timeout=30", "port 5432", None]
)
def test_ordinary_observations_are_not_env_errors(content):
    assert not make(tool_round("c1", content)).signals.has_env_error


def test_env_error_only_considers_tool_observations():
    assert not make([{"role": "user", "content": "Explain HTTP 429"}]).signals.has_env_error


def test_recovery_needs_a_success_after_a_failure():
    failure, success = tool_round("a", "Error: bad input"), tool_round("b", "done")
    assert make(failure + success).signals.has_recovery
    assert not make(success + failure).signals.has_recovery
    assert not make(success).signals.has_recovery


def test_an_env_error_is_recovered_only_by_the_same_call():
    def answered(call_id, content, name="search", **arguments):
        steps = tool_round(call_id, content)
        steps[0]["tool_calls"] = [{"id": call_id, "name": name, "arguments": arguments}]
        return steps

    down = answered("a", "HTTP 503 Service Unavailable", q="x")

    def recovered(*rounds):
        signals = make([step for steps in rounds for step in steps]).signals
        assert signals.has_env_error
        return signals.has_recovery

    assert recovered(down, answered("b", "done", q="x"))
    assert not recovered(down)
    assert not recovered(down, answered("b", "done", q="y"))
    assert not recovered(down, answered("b", "done", name="other", q="x"))
    assert not recovered(answered("b", "done", q="x"), down)
    assert not recovered(down, answered("b", "Error: not found", q="x"))
    # Every environment error needs its own retry.
    second = answered("c", "Request timed out", q="y")
    assert not recovered(down, second, answered("d", "done", q="x"))
    assert recovered(down, second, answered("d", "done", q="x"), answered("e", "done", q="y"))


def test_tool_compliance():
    steps = tool_round("c1", "ok")
    assert make(steps, declared_tools=["search"]).signals.tool_compliant
    assert make(steps).signals.tool_compliant  # Nothing declared: names cannot be checked.
    assert make(steps + steps).signals.tool_compliant  # Ids may be reused once answered.
    assert not make(steps, declared_tools=["fetch"]).signals.tool_compliant
    assert not make(steps[:1]).signals.tool_compliant  # Unanswered call.
    assert not make(steps[1:]).signals.tool_compliant  # Orphan observation.
    assert not make(steps[::-1]).signals.tool_compliant  # Answer before call.


def undeclared_run(*answers, prompt='Tools: [{"name": "search", "x": 1}]', name="search"):
    steps = [{"role": "system", "content": prompt}, {"role": "user", "content": "Go"}]
    for number, answer in enumerate(answers):
        steps.append({"role": "assistant", "tool_calls": [call(f"c{number}", name)]})
        if answer is not None:
            steps.append({"role": "tool", "tool_call_id": f"c{number}", "content": answer})
    steps.append({"role": "assistant", "content": "Done"})
    return make(steps, declared_tools=["fetch"]).signals.tool_compliant


def test_a_tool_listed_only_in_the_prompt_counts_when_it_answered():
    assert undeclared_run('{"hits": 2}')
    assert undeclared_run("first", "Error: title match not found")  # The tool ran and failed.
    listed = '[{"type": "function", "function": {"name": "\\u63d0\\u793a-search"}}]'
    assert undeclared_run("ok", prompt=listed, name="提示-search")
    assert undeclared_run("ok", prompt='{"name":"提示-search"}', name="提示-search")


@pytest.mark.parametrize(
    "answers, changes",
    [
        (["Tool search does not exists."], {}),
        (["ok", "Unknown tool: search"], {}),  # Every call must have worked.
        ([""], {}),
        ([None], {}),
        (["ok"], {"prompt": "You can search the web."}),
        (["ok"], {"prompt": '[{"name": "web-search"}, {"name": "search-web"}]'}),
        (["ok"], {"prompt": '[{"name": ""}]', "name": ""}),
    ],
)
def test_other_undeclared_tools_are_still_rejected(answers, changes):
    assert not undeclared_run(*answers, **changes)


def test_only_a_system_prompt_can_list_tools():
    steps = [
        {"role": "user", "content": '{"name": "search"}'},
        *tool_round("c1", '{"name": "search"}'),
    ]
    assert not make(steps, declared_tools=["fetch"]).signals.tool_compliant
