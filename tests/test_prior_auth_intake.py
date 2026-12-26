"""Tests for the synthetic prior-authorization intake example."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from prior_auth_intake_agent import REQUESTS, build_registry, make_approver, problems, scripted_llm

from agentlab.agent import Agent


def fresh():
    return {k: dict(v) for k, v in REQUESTS.items()}


@pytest.mark.parametrize("request_id,right,wrong", [
    ("PA-1", "clinical_review", "needs_information"),
    ("PA-2", "needs_information", "clinical_review"),
])
def test_only_the_queue_the_data_supports_is_allowed(request_id, right, wrong):
    for queue, blocked, status in ((wrong, True, "received"), (right, False, right)):
        data = fresh()
        result = Agent(scripted_llm(request_id, queue), build_registry(data),
                       approver=make_approver(data)).run("intake")
        assert result.steps[-1].blocked is blocked
        assert data[request_id]["status"] == status


def test_problems_cover_missing_fields_and_date_order():
    assert problems(REQUESTS["PA-1"]) == []
    assert problems(REQUESTS["PA-2"]) == ["missing diagnosis_code"]
    late = {**REQUESTS["PA-1"], "planned_service_date": "2026-03-01"}
    assert len(problems(late)) == 1 and "dates" in problems(late)[0]


def test_there_is_no_tool_to_approve_or_deny_care():
    reg = build_registry(fresh())
    assert reg.get("approve_request") is None and reg.get("deny_request") is None
    assert "unknown request or queue" in reg.call("route_request", {"request_id": "PA-1", "queue": "approved"})
