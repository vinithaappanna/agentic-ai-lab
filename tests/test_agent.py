from agentlab.agent import Agent, extract_json
from agentlab.llm import MockLLM
from agentlab.tools import ToolRegistry


def make_registry():
    reg = ToolRegistry()

    @reg.register("add two numbers", {"a": "number", "b": "number"})
    def add(a, b):
        return a + b

    return reg


def test_extract_json_tolerates_surrounding_prose():
    assert extract_json('Sure! {"final": "42"} hope that helps') == {"final": "42"}
    assert extract_json("no json here") is None
    assert extract_json("[1, 2, 3]") is None  # only objects count


def test_agent_runs_tool_then_answers():
    llm = MockLLM([
        '{"thought": "need math", "action": "add", "action_input": {"a": 20, "b": 22}}',
        '{"thought": "have it", "final": "The answer is 42"}',
    ])
    result = Agent(llm, make_registry()).run("what is 20 + 22?")
    assert result.answer == "The answer is 42"
    assert result.stopped_reason == "final"
    assert len(result.steps) == 1
    assert result.steps[0].observation == "42"
    # the observation was fed back to the model
    assert "observation: 42" in llm.calls[1][-1]["content"]


def test_agent_recovers_from_invalid_json():
    llm = MockLLM([
        "let me think out loud",
        '{"thought": "retry", "final": "done"}',
    ])
    result = Agent(llm, make_registry()).run("hi")
    assert result.answer == "done"
    assert "not valid JSON" in llm.calls[1][-1]["content"]


def test_agent_survives_unknown_tool():
    llm = MockLLM([
        '{"thought": "x", "action": "teleport", "action_input": {}}',
        '{"thought": "x", "final": "fallback"}',
    ])
    result = Agent(llm, make_registry()).run("go")
    assert result.steps[0].observation.startswith("error: unknown tool")
    assert result.answer == "fallback"


def test_agent_stops_at_max_steps():
    llm = MockLLM([
        f'{{"thought": "loop", "action": "add", "action_input": {{"a": {i}, "b": 1}}}}'
        for i in range(10)  # varied args so the loop guard does not trip first
    ])
    result = Agent(llm, make_registry(), max_steps=3).run("keep adding")
    assert result.stopped_reason == "max_steps"
    assert result.answer is None
    assert len(result.steps) == 3


def test_agent_requires_positive_max_steps():
    import pytest
    with pytest.raises(ValueError):
        Agent(MockLLM([]), make_registry(), max_steps=0)


def test_mock_llm_fallback_terminates_loops():
    result = Agent(MockLLM([]), make_registry()).run("anything")
    assert result.answer == "no scripted answer"


def test_max_observation_chars_truncates_what_the_model_sees_but_not_the_step():
    import json
    import pytest
    from agentlab import Agent, MockLLM, ToolRegistry
    reg = ToolRegistry()

    @reg.register("big result", {})
    def big():
        return "x" * 100

    script = [json.dumps({"thought": "t", "action": "big", "action_input": {}}),
              json.dumps({"thought": "t", "final": "ok"})]
    llm = MockLLM(list(script))
    seen = []
    orig = llm.complete
    llm.complete = lambda system, messages: (seen.append([m["content"] for m in messages]), orig(system, messages))[1]
    res = Agent(llm, reg, max_observation_chars=30).run("go")
    assert res.answer == "ok" and res.steps[0].observation == "x" * 100                  # audit keeps the full text
    last = seen[-1][-1]
    assert last == "observation: " + "x" * 30 + " ... [truncated 70 of 100 chars]"
    full = Agent(MockLLM(list(script)), reg).run("go")                                   # default: no cap
    assert full.steps[0].observation == "x" * 100
    short_llm = MockLLM(list(script))
    assert Agent(short_llm, reg, max_observation_chars=100).run("go").answer == "ok"     # at the cap: unchanged
    with pytest.raises(ValueError):
        Agent(MockLLM([]), reg, max_observation_chars=5)


def test_non_string_action_is_not_coerced_to_a_registered_name():
    registry = ToolRegistry()
    calls = []
    registry.register('Synthetic lookup', name='7')(lambda: calls.append(True))
    llm = MockLLM(['{"action":7}', '{"action":"7"}', '{"final":"done"}'])
    result = Agent(llm, registry).run('Look up a synthetic record')
    assert len(result.steps) == len(calls) == 1
    assert 'action must be a non-empty string' in llm.calls[1][-1]['content']


def test_extract_json_keeps_literal_braces_and_escaped_quotes_in_model_text():
    import json

    reply = {'final': 'Synthetic note with } and an escaped quote: "'}
    assert extract_json('Result: ' + json.dumps(reply) + ' Done.') == reply


def test_agent_retries_non_string_and_blank_final_answers():
    llm = MockLLM(['{"final":null}', '{"final":"  "}', '{"final":"Synthetic lookup complete."}'])
    result = Agent(llm, make_registry()).run('Check a synthetic record')
    assert result.answer == 'Synthetic lookup complete.' and not result.steps
    assert 'final must be a non-empty string' in llm.calls[1][-1]['content']
    assert 'final must be a non-empty string' in llm.calls[2][-1]['content']


def test_agent_retries_a_reply_that_mixes_final_and_tool_action():
    llm = MockLLM(['{"final":"premature", "action":"add", "action_input":{"a":1,"b":2}}',
                   '{"final":"done"}'])
    result = Agent(llm, make_registry()).run('Synthetic calculation')
    assert result.answer == 'done' and result.steps == []
    assert 'choose either a final answer or a tool action' in llm.calls[1][-1]['content']


def test_non_object_arguments_are_rejected_before_approval():
    registry = ToolRegistry()
    calls = []
    registry.register('Synthetic lookup', name='lookup', sensitive=True)(lambda: calls.append('tool'))
    llm = MockLLM(['{"action":"lookup","action_input":[]}', '{"final":"done"}'])
    result = Agent(llm, registry, approver=lambda *_: calls.append('approval') or True).run('Synthetic lookup')
    assert result.steps == [] and calls == []
    assert 'action_input must be a JSON object' in llm.calls[1][-1]['content']


def test_agent_requires_integer_limits_before_running():
    import pytest

    for option in ({'max_steps': True}, {'max_steps': 2.5}, {'max_repeats': 2.5},
                   {'max_observation_chars': 30.5}, {'max_observation_chars': '30'}):
        with pytest.raises(ValueError, match='integer'):
            Agent(MockLLM([]), make_registry(), **option)
