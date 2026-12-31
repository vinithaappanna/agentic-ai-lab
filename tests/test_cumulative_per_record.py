import pytest

from agentlab.policy import UnsupportedComposition, all_of, allow_tools, cumulative_per_record


def call(po, amount):
    return {"po_id": po, "amount": amount}


def test_part_payments_stop_at_each_records_ceiling():
    cap = cumulative_per_record("amount", "po_id", {"A": 0.3, "B": 100})
    rule = all_of(cap)
    assert rule("pay", call("A", 0.1)) and rule("pay", call("A", 0.2))      # exact decimal total
    assert not rule("pay", call("A", 0.01))
    assert rule("pay", call("B", 60)) and not rule("pay", call("B", 41)) and rule("pay", call("B", 40))
    assert cap.state == {"A": 0.3, "B": 100}


def test_a_call_denied_by_another_rule_spends_nothing():
    cap = cumulative_per_record("amount", "po_id", {"A": 100})
    rule = all_of(cap, allow_tools("pay"))
    assert not rule("refund", call("A", 100))
    assert cap.state == {} and rule("pay", call("A", 100))


@pytest.mark.parametrize("args", [{}, call("C", 1), call(["A"], 1), call("A", -1), call("A", "1"),
                                  call("A", True), call("A", float("nan")), {"po_id": "A"}])
def test_fails_closed(args):
    assert not all_of(cumulative_per_record("amount", "po_id", {"A": 100}))("pay", args)


def test_direct_call_and_bad_table_are_rejected():
    with pytest.raises(UnsupportedComposition):
        cumulative_per_record("amount", "po_id", {"A": 1})("pay", call("A", 1))
    with pytest.raises(ValueError):
        cumulative_per_record("amount", "po_id", {"A": float("inf")})
