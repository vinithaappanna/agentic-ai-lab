import pytest

from agentlab.policy import all_of, allow_tools, at_most_field, denying_rules


def test_at_most_field_is_inclusive_and_scoped():
    rule = at_most_field("payment_amount", "po_amount", tools=("pay",))
    assert rule("pay", {"payment_amount": 99.5, "po_amount": 100})
    assert rule("pay", {"payment_amount": 100, "po_amount": 100.0})
    assert not rule("pay", {"payment_amount": 100.01, "po_amount": 100})
    assert rule("lookup", {})


@pytest.mark.parametrize("args", [
    {}, {"payment_amount": 1}, {"po_amount": 1},
    {"payment_amount": "1", "po_amount": 5}, {"payment_amount": 1, "po_amount": "5"},
    {"payment_amount": True, "po_amount": 5}, {"payment_amount": -1, "po_amount": 5},
    {"payment_amount": float("nan"), "po_amount": 5}, {"payment_amount": 1, "po_amount": float("inf")},
])
def test_at_most_field_fails_closed(args):
    assert not at_most_field("payment_amount", "po_amount")("pay", args)


def test_at_most_field_composes_and_is_named_when_it_blocks():
    rules = {"tool": allow_tools("pay"), "ceiling": at_most_field("units_requested", "units_authorized")}
    assert all_of(*rules.values())("pay", {"units_requested": 3, "units_authorized": 6})
    assert denying_rules(rules, "pay", {"units_requested": 8, "units_authorized": 6}) == ["ceiling"]
