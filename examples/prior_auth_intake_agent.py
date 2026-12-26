#!/usr/bin/env python3
"""Synthetic prior-authorization intake agent.

The agent checks whether a request is complete and routes it to a human queue.
It has no tool that approves or denies care: that decision stays with a person.
All records are invented. The queue names and required fields are illustrative,
not any plan's rules.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentlab import Agent, MockLLM, ToolRegistry
from agentlab.policy import dates_in_order

REQUIRED_FIELDS = ("member_id", "procedure_code", "diagnosis_code", "ordering_provider",
                   "request_date", "planned_service_date")
QUEUES = ("clinical_review", "needs_information")
REQUESTS = {
    "PA-1": {"member_id": "MBR-0001", "procedure_code": "27447", "diagnosis_code": "M17.11",
             "ordering_provider": "PRV-7", "request_date": "2026-03-02",
             "planned_service_date": "2026-03-20", "status": "received"},
    "PA-2": {"member_id": "MBR-0002", "procedure_code": "70450", "diagnosis_code": "",
             "ordering_provider": "PRV-3", "request_date": "2026-03-02",
             "planned_service_date": "2026-03-09", "status": "received"},
}


def problems(request: dict) -> list[str]:
    """Completeness problems only; says nothing about medical necessity."""
    found = [f"missing {f}" for f in REQUIRED_FIELDS
             if not isinstance(request.get(f), str) or not request[f].strip()]
    in_order = dates_in_order("request_date", "planned_service_date")
    if not found and not in_order("check", request):
        found.append("dates are invalid or the planned service date is before the request date")
    return found


def build_registry(requests: dict) -> ToolRegistry:
    tools = ToolRegistry()

    @tools.register("check a prior-authorization request for completeness", {"request_id": "string"})
    def check_request(request_id):
        req = requests.get(request_id)
        if req is None:
            return {"error": f"no such request {request_id}"}
        return {"request_id": request_id, "problems": problems(req)}

    @tools.register("send a request to a human queue",
                    {"request_id": "string", "queue": "string"}, sensitive=True)
    def route_request(request_id, queue):
        if request_id not in requests or queue not in QUEUES:
            return {"error": "unknown request or queue"}
        requests[request_id]["status"] = queue
        return {"request_id": request_id, "status": queue}

    return tools


def make_approver(requests: dict):
    """Allow a route only when the queue matches what the data shows."""
    def approve(name: str, args: dict) -> bool:
        req = requests.get(args.get("request_id", ""))
        if name != "route_request" or req is None:
            return False
        expected = "needs_information" if problems(req) else "clinical_review"
        return args.get("queue") == expected
    return approve


def scripted_llm(request_id: str, queue: str) -> MockLLM:
    return MockLLM([
        f'{{"thought": "check it", "action": "check_request", "action_input": {{"request_id": "{request_id}"}}}}',
        f'{{"thought": "route it", "action": "route_request", '
        f'"action_input": {{"request_id": "{request_id}", "queue": "{queue}"}}}}',
        f'{{"thought": "done", "final": "{request_id} sent to intake routing; a person decides the outcome"}}',
    ])


if __name__ == "__main__":
    data = {k: dict(v) for k, v in REQUESTS.items()}
    for request_id, queue in (("PA-1", "clinical_review"), ("PA-2", "needs_information")):
        agent = Agent(scripted_llm(request_id, queue), build_registry(data), approver=make_approver(data))
        for step in agent.run(f"Intake {request_id}").steps:
            mark = " [BLOCKED]" if step.blocked else ""
            print(f"{step.action} {step.action_input} -> {step.observation}{mark}")
