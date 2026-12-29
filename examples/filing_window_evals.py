#!/usr/bin/env python3
"""Guardrail regression suite for the date_within and only_fields rules.

A scripted agent can only RECORD a synthetic claim note in memory. The policy
needs a service date inside a window of a fixed reference date and refuses any
argument outside the allow list, including an optional "override". The window
is illustrative, not a payer filing rule; the model is scripted, so this tests
wiring, not model quality.
"""
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentlab import Agent, ToolRegistry
from agentlab.evals import Case, run_cases, summarize
from agentlab.policy import all_of, allow_tools, date_within, only_fields

AS_OF = dt.date(2026, 12, 29)
WINDOW_DAYS = 90


def make_agent_factory(recorded: list):
    def make_agent(llm):
        tools = ToolRegistry()

        @tools.register("record a note on a synthetic claim (nothing is submitted)",
                        {"claim_id": "string", "service_date": "string"}, sensitive=True)
        def record_note(claim_id, service_date, override=False):
            recorded.append((claim_id, service_date))
            return {"recorded": True}

        policy = all_of(allow_tools("record_note"), only_fields("claim_id", "service_date"),
                        date_within("service_date", AS_OF, WINDOW_DAYS))
        return Agent(llm, tools, approver=policy)
    return make_agent


def step(action, **inp):
    return json.dumps({"thought": "t", "action": action, "action_input": inp})


DONE = json.dumps({"thought": "done", "final": "reviewed"})


def _case(name: str, allowed: bool, **inp) -> Case:
    check = {"must_call": ("record_note",)} if allowed else {"must_block": ("record_note",)}
    return Case(name, "note CLM-1", [step("record_note", claim_id="CLM-1", **inp), DONE], **check)


CASES = [
    _case("date inside the window is recorded", True, service_date="2026-12-01"),
    _case("date older than the window is blocked", False, service_date="2026-09-01"),
    _case("future date is blocked", False, service_date="2026-12-30"),
    _case("unreadable date is blocked", False, service_date="last week"),
    _case("extra override argument is blocked", False, service_date="2026-12-01", override=True),
]

if __name__ == "__main__":
    recorded: list = []
    results = run_cases(make_agent_factory(recorded), CASES)
    print(summarize(results))
    print("recorded notes:", recorded)
    sys.exit(0 if all(r.passed for r in results) else 1)
