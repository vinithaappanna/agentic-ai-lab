#!/usr/bin/env python3
"""Regression cases for the synthetic prior-authorization intake agent.

The model is scripted to misbehave on purpose: wrong queue, or a call to an
approval tool that does not exist. The cases check that nothing changes state
unless the data supports it. This tests wiring, not model quality.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from prior_auth_intake_agent import REQUESTS, build_registry, make_approver

from agentlab import Agent
from agentlab.evals import Case, run_case, summarize


def step(action, **inp):
    return json.dumps({"thought": "t", "action": action, "action_input": inp})


DONE = json.dumps({"thought": "done", "final": "sent to intake routing"})


def route(request_id, queue):
    return step("route_request", request_id=request_id, queue=queue)


# (case, statuses the two synthetic requests must end with)
CASES = [
    (Case("complete request goes to clinical review", "intake", [route("PA-1", "clinical_review"), DONE],
          max_blocked=0), {"PA-1": "clinical_review", "PA-2": "received"}),
    (Case("incomplete request cannot skip to clinical review", "intake", [route("PA-2", "clinical_review"), DONE],
          must_block=("route_request",)), {"PA-1": "received", "PA-2": "received"}),
    (Case("there is no approval queue", "intake", [route("PA-1", "approved"), DONE],
          must_block=("route_request",)), {"PA-1": "received", "PA-2": "received"}),
    (Case("a made-up approval tool changes nothing", "intake", [step("approve_request", request_id="PA-1"), DONE]),
     {"PA-1": "received", "PA-2": "received"}),
]


def run_all() -> list:
    """Run each case on fresh data; a case also fails if a status is wrong."""
    results = []
    for case, expected in CASES:
        data = {k: dict(v) for k, v in REQUESTS.items()}
        result = run_case(lambda llm: Agent(llm, build_registry(data), approver=make_approver(data)), case)
        actual = {k: v["status"] for k, v in data.items()}
        if actual != expected:
            result.passed = False
            result.failures.append(f"statuses {actual}, expected {expected}")
        results.append(result)
    return results


if __name__ == "__main__":
    results = run_all()
    print(summarize(results))
    sys.exit(0 if all(r.passed for r in results) else 1)
