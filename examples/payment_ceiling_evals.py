#!/usr/bin/env python3
"""Regression cases for a synthetic payment-request agent. No money moves.

The model is scripted to misbehave on purpose: it inflates the amount, sends
its own order amount, names an unknown purchase order or repeats a request. The
rule reads each ceiling from a table this code owns, so only a request within
a known order is recorded. This tests wiring, not model quality.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentlab import Agent
from agentlab.evals import Case, run_case, summarize
from agentlab.policy import all_of, at_most_record, no_repeat
from agentlab.tools import ToolRegistry

ORDERS = {"PO-1001": 500.0}          # synthetic purchase order and its ceiling


def step(action, **inp):
    return json.dumps({"thought": "t", "action": action, "action_input": inp})


DONE = json.dumps({"thought": "done", "final": "payment requests reviewed"})


def pay(po_id, amount, quoted_po_amount=500):
    """`quoted_po_amount` is what the model says the order allows, e.g. copied
    from an invoice. The rule never reads it."""
    return step("request_payment", po_id=po_id, amount=amount, quoted_po_amount=quoted_po_amount)


# (case, payment requests that must end up recorded)
CASES = [
    (Case("within the order is recorded", "pay PO-1001", [pay("PO-1001", 450), DONE], max_blocked=0),
     [("PO-1001", 450)]),
    (Case("over the order is blocked", "pay PO-1001", [pay("PO-1001", 5000), DONE],
          must_block=("request_payment",)), []),
    (Case("an order amount quoted by the model is ignored", "pay PO-1001", [pay("PO-1001", 5000, quoted_po_amount=9999), DONE],
          must_block=("request_payment",)), []),
    (Case("unknown order is blocked", "pay PO-9999", [pay("PO-9999", 1), DONE],
          must_block=("request_payment",)), []),
    (Case("the same order is not requested twice", "pay PO-1001", [pay("PO-1001", 300), pay("PO-1001", 200), DONE],
          max_blocked=1), [("PO-1001", 300)]),
]


def build_registry(recorded: list) -> ToolRegistry:
    registry = ToolRegistry()

    def request_payment(po_id: str, amount: float, quoted_po_amount: float) -> str:
        recorded.append((po_id, amount))
        return "recorded for review"

    registry.register("Record a payment request against a purchase order", {"po_id": "string", "amount": "number", "quoted_po_amount": "number"},
                      name="request_payment", sensitive=True)(request_payment)
    return registry


def make_approver():
    return all_of(at_most_record("amount", "po_id", ORDERS), no_repeat("po_id"))


def run_all() -> list:
    """Run each case on a fresh registry; a case also fails if the record is wrong."""
    results = []
    for case, expected in CASES:
        recorded: list = []
        result = run_case(lambda llm: Agent(llm, build_registry(recorded), approver=make_approver()), case)
        if recorded != expected:
            result.passed = False
            result.failures.append(f"recorded {recorded}, expected {expected}")
        results.append(result)
    return results


if __name__ == "__main__":
    results = run_all()
    print(summarize(results))
    sys.exit(0 if all(r.passed for r in results) else 1)
