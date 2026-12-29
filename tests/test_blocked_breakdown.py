import json

from agentlab import Agent, ToolRegistry
from agentlab.llm import MockLLM
from agentlab.trace import blocked_breakdown


def step(action, **inp):
    return json.dumps({"thought": "t", "action": action, "action_input": inp})


def test_separates_approver_refusals_from_calls_stopped_before_approval():
    tools = ToolRegistry()

    @tools.register("record a synthetic note", {"claim_id": "string"}, sensitive=True)
    def note(claim_id):
        return {"ok": True}

    llm = MockLLM([step("note", claim_id="NO"), step("note", wrong="x"), step("note", claim_id="OK"),
                       json.dumps({"thought": "t", "final": "done"})])
    result = Agent(llm, tools, approver=lambda name, args: args["claim_id"] == "OK").run("t")
    assert blocked_breakdown(result) == {"approval_denied": {"note": 1}, "stopped_before_approval": {"note": 1}}
