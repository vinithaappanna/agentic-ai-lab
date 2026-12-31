import pytest

from agentlab.policy import all_of, at_most_record, no_repeat


def test_ceiling_comes_from_the_table_not_the_call():
    table = {"PO-1": 500}
    rule = at_most_record("payment_amount", "po_id", table, tools=("pay",))
    table["PO-1"] = 10_000_000                       # later edits do not change the rule
    assert rule("pay", {"po_id": "PO-1", "payment_amount": 500})
    assert not rule("pay", {"po_id": "PO-1", "payment_amount": 501, "po_amount": 9999})
    assert rule("lookup", {})


@pytest.mark.parametrize("args", [
    {}, {"po_id": "PO-1"}, {"payment_amount": 1}, {"po_id": "PO-2", "payment_amount": 1},
    {"po_id": ["PO-1"], "payment_amount": 1}, {"po_id": "PO-1", "payment_amount": "1"},
    {"po_id": "PO-1", "payment_amount": -1}, {"po_id": "PO-1", "payment_amount": float("nan")},
])
def test_fails_closed(args):
    assert not at_most_record("payment_amount", "po_id", {"PO-1": 500})("pay", args)


@pytest.mark.parametrize("table", [{"PO-1": -1}, {"PO-1": float("inf")}, {"PO-1": "5"}, {"": 5}])
def test_bad_table_is_rejected(table):
    with pytest.raises(ValueError):
        at_most_record("a", "b", table)


def test_paired_with_no_repeat_a_record_is_paid_once():
    rule = all_of(at_most_record("payment_amount", "po_id", {"PO-1": 500}), no_repeat("po_id"))
    call = {"po_id": "PO-1", "payment_amount": 400}
    assert rule("pay", call)
    assert not rule("pay", call)
