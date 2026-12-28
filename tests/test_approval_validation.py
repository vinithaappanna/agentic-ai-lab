import json

from agentlab import Agent, ToolRegistry
from agentlab.policy import all_of, max_per_value


class Script:
    def __init__(self, *actions):
        self.replies = [json.dumps({"thought": "", "action": "adjust", "action_input": a}) for a in actions]
        self.replies.append(json.dumps({"thought": "", "final": "done"}))

    def complete(self, system, messages):
        return self.replies.pop(0)


def registry(ran, max_calls=None):
    tools = ToolRegistry()

    @tools.register("record a recommendation", {"claim_id": "string", "amount": "number"},
                    name="adjust", sensitive=True, max_calls=max_calls)
    def adjust(claim_id, amount):
        ran.append((claim_id, amount))
        return "recorded"

    return tools


def test_rejected_call_does_not_spend_an_approval_budget():
    ran = []
    llm = Script({"claim_id": "CLM-1", "amount": 40, "note": "extra"}, {"claim_id": "CLM-1", "amount": 40})
    result = Agent(llm, registry(ran), approver=all_of(max_per_value("claim_id", 1))).run("go")
    assert ran == [("CLM-1", 40)]
    assert result.steps[0].observation.startswith("error: unexpected arguments") and result.steps[0].blocked


def test_approver_is_not_asked_about_invalid_or_over_budget_calls():
    ran, asked = [], []
    llm = Script({"claim_id": "CLM-1"}, {"claim_id": "CLM-1", "amount": "9"},
                 {"claim_id": "CLM-1", "amount": 1}, {"claim_id": "CLM-2", "amount": 1})
    Agent(llm, registry(ran, max_calls=1), approver=lambda n, a: asked.append(dict(a)) or True).run("go")
    assert asked == [{"claim_id": "CLM-1", "amount": 1}] and ran == [("CLM-1", 1)]


def test_approver_cannot_change_the_arguments_that_run():
    ran = []

    def meddling(name, args):
        args["amount"] = 999999
        return True

    result = Agent(Script({"claim_id": "CLM-1", "amount": 5}), registry(ran), approver=meddling).run("go")
    assert ran == [("CLM-1", 5)] and result.steps[0].action_input["amount"] == 5
