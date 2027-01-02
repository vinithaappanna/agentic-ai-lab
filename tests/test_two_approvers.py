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


def test_requester_approval_does_not_count_and_unknown_requester_is_denied():
    approvals = {"PO-1": ["ana", "bo"], "PO-2": ["ana", "bo", "di"]}
    rule = two_approvers("amount", 10, "po_id", approvals, requesters={"PO-1": " BO ", "PO-2": "bo"})
    assert not rule("pay", {"amount": 11, "po_id": "PO-1"})
    assert rule("pay", {"amount": 11, "po_id": "PO-2"})
    assert not two_approvers("amount", 10, "po_id", approvals, requesters={})("pay", {"amount": 11, "po_id": "PO-2"})


def test_two_approver_eval_suite_passes():
    import importlib.util
    from pathlib import Path

    from agentlab.evals import run_cases

    path = Path(__file__).resolve().parents[1] / "examples" / "two_approver_evals.py"
    spec = importlib.util.spec_from_file_location("two_approver_evals", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    recorded: list = []
    results = run_cases(module.make_agent_factory(recorded), module.CASES)
    assert all(r.passed for r in results), [r for r in results if not r.passed]
    assert recorded == [("PO-1", 5000)]
