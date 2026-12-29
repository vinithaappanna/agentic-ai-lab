from agentlab.policy import all_of, allow_tools, denying_rules, max_amount, max_calls, require_fields


def test_names_every_rule_that_denies_and_none_when_allowed():
    rules = {"tool": allow_tools("refund"), "cap": max_amount("amount", 100), "reason": require_fields("reason")}
    assert denying_rules(rules, "refund", {"amount": 50, "reason": "x"}) == []
    assert denying_rules(rules, "refund", {"amount": 500}) == ["cap", "reason"]
    assert denying_rules(rules, "delete", {"amount": 50, "reason": "x"}) == ["tool"]


def test_explaining_spends_no_budget_and_counts_a_raising_rule_as_denying():
    budget = max_calls(1)
    for _ in range(3):
        assert denying_rules({"budget": budget}, "refund", {}) == []
    assert all_of(budget)("refund", {})
    assert denying_rules({"budget": budget}, "refund", {}) == ["budget"]

    def broken(name, args):
        raise KeyError("boom")

    assert denying_rules({"broken": broken}, "refund", {}) == ["broken"]
