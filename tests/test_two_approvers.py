from agentlab.policy import two_approvers


def test_large_amounts_need_two_distinct_approvers_on_file():
    table = {"PO-1": ["Ana", "bo"], "PO-2": ["ana", " ANA "], "PO-3": ["cy"]}
    rule = two_approvers("amount", 1000, "po_id", table, tools=("pay",))
    table["PO-3"].append("di")                       # later edits do not apply
    assert rule("pay", {"amount": 5000, "po_id": "PO-1"})
    assert rule("pay", {"amount": 1000, "po_id": "PO-3"})        # at the line, not above it
    for po in ("PO-2", "PO-3", "PO-9", None, ["PO-1"]):
        assert not rule("pay", {"amount": 1001, "po_id": po})
    assert not rule("pay", {"amount": 1001, "po_id": "PO-3", "approvers": ["cy", "di"]})
    for amount in (None, True, "5", float("nan"), float("inf"), -1):
        assert not rule("pay", {"amount": amount, "po_id": "PO-1"})
    assert rule("lookup", {})
