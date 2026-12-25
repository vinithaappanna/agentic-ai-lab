import json

from agentlab import Agent, MockLLM, ToolRegistry
from agentlab.policy import all_of, allow_tools, any_of, audited, max_amount, require_text


def test_max_amount_boundaries_and_scope():
    r = max_amount("amount", 500, tools=("refund",))
    assert r("refund", {"amount": 500}) is True
    assert r("refund", {"amount": 500.01}) is False
    assert r("refund", {}) is False                    # missing: deny
    assert r("refund", {"amount": "10"}) is False      # non-numeric: deny
    assert r("refund", {"amount": True}) is False      # bool is not a number here
    assert r("other_tool", {"amount": 10**9}) is True  # out of scope


def test_all_of_any_of_and_fail_closed():
    ok = lambda n, a: True
    no = lambda n, a: False
    boom = lambda n, a: 1 / 0
    assert all_of(ok, ok)("t", {}) and not all_of(ok, no)("t", {})
    assert not all_of(ok, boom)("t", {})               # raising rule denies
    assert any_of(no, ok)("t", {}) and not any_of(no, no)("t", {})
    assert any_of(boom, ok)("t", {})                   # broken rule skipped, other allows
    assert not any_of(boom)("t", {})


def test_allow_tools_and_require_text():
    assert allow_tools("flag")("flag", {}) and not allow_tools("flag")("refund", {})
    r = require_text("reason", "exceeds annual max")
    assert r("flag", {"reason": "Claim EXCEEDS ANNUAL MAX of plan"})
    assert not r("flag", {"reason": "seems odd"}) and not r("flag", {})


def test_policy_drives_agent_gate_and_audit_log():
    tools = ToolRegistry()
    done = []

    @tools.register("refund a synthetic customer", {"amount": "number"}, sensitive=True)
    def refund(amount):
        done.append(amount)
        return {"refunded": amount}

    log = []
    policy = audited(all_of(allow_tools("refund"), max_amount("amount", 100)), log)
    steps = [json.dumps({"thought": "small", "action": "refund", "action_input": {"amount": 40}}),
             json.dumps({"thought": "big", "action": "refund", "action_input": {"amount": 4000}}),
             json.dumps({"thought": "done", "final": "ok"})]
    result = Agent(MockLLM(steps), tools, approver=policy).run("refund please")
    assert done == [40]                                # the 4000 call never ran
    assert [d["allowed"] for d in log] == [True, False]
    assert any(s.blocked for s in result.steps)


def test_cumulative_cap_tracks_running_total_and_counts_only_allowed_calls():
    from agentlab.policy import cumulative_cap
    cap = cumulative_cap("amount", 100, tools=("refund",))
    pol = all_of(cap)
    assert pol("refund", {"amount": 60}) is True
    assert pol("refund", {"amount": 50}) is False              # 110 > 100: denied, adds nothing
    assert cap.state["spent"] == 60
    assert pol("refund", {"amount": 40}) is True                # exactly at the cap
    assert pol("refund", {"amount": 0.01}) is False
    assert pol("lookup", {"amount": 999}) is True               # out of scope: passes, not counted
    for bad in ({}, {"amount": "5"}, {"amount": True}, {"amount": -5}):
        assert pol("refund", bad) is False
    assert cap.state["spent"] == 100


def test_cap_spends_nothing_when_any_other_rule_denies_wherever_it_sits():
    from agentlab.policy import cumulative_cap
    for order in ("first", "middle", "last"):
        cap = cumulative_cap("amount", 100)
        others = [allow_tools("refund"), max_amount("amount", 80)]
        rules = {"first": [cap] + others, "middle": [others[0], cap, others[1]],
                 "last": others + [cap]}[order]
        pol = all_of(*rules)
        assert pol("refund", {"amount": 90}) is False           # per-call cap denies
        assert pol("other", {"amount": 10}) is False            # tool not allowed
        assert cap.state["spent"] == 0, order
        assert pol("refund", {"amount": 70}) is True
        assert pol("refund", {"amount": 40}) is False           # would reach 110
        assert cap.state["spent"] == 70, order


def test_cap_ignores_failures_after_it_and_losing_any_of_branches():
    from agentlab.policy import cumulative_cap
    def boom(name, args):
        raise ValueError("rule bug")
    cap = cumulative_cap("amount", 100)
    assert all_of(cap, boom)("refund", {"amount": 10}) is False     # raising rule after the cap denies
    assert cap.state["spent"] == 0
    # any_of: first branch has the cap but a later all_of member denies; second branch wins
    cap2 = cumulative_cap("amount", 100)
    pol = any_of(all_of(cap2, allow_tools("never")), allow_tools("refund"))
    assert pol("refund", {"amount": 30}) is True
    assert cap2.state["spent"] == 0                                 # losing branch spent nothing
    # winning branch spends exactly once
    cap3 = cumulative_cap("amount", 100)
    assert any_of(allow_tools("x"), all_of(cap3, allow_tools("refund")))("refund", {"amount": 30}) is True
    assert cap3.state["spent"] == 30
    # nested + audited: still all-or-nothing, and the audit log records the cap's own decision
    log: list = []
    cap4 = cumulative_cap("amount", 50)
    pol4 = all_of(audited(cap4, log), allow_tools("refund"))
    assert pol4("other", {"amount": 10}) is False and cap4.state["spent"] == 0
    assert pol4("refund", {"amount": 10}) is True and cap4.state["spent"] == 10


def test_cap_called_directly_or_via_foreign_wrapper_fails_clearly():
    import pytest
    from agentlab.policy import UnsupportedComposition, cumulative_cap
    cap = cumulative_cap("amount", 100)
    with pytest.raises(UnsupportedComposition):
        cap("refund", {"amount": 10})
    foreign = lambda name, args: cap(name, args)                    # not plan-aware
    with pytest.raises(UnsupportedComposition):
        all_of(foreign)("refund", {"amount": 10})                   # not swallowed as a plain deny
    with pytest.raises(UnsupportedComposition):
        any_of(foreign, allow_tools("refund"))("refund", {"amount": 10})
    assert cap.state["spent"] == 0


def test_require_fields_missing_empty_and_scoped():
    from agentlab.policy import require_fields
    r = require_fields("claim_id", "reason", tools=("flag_review",))
    assert r("flag_review", {"claim_id": "C1", "reason": "over max"}) is True
    assert r("flag_review", {"claim_id": "C1"}) is False                    # missing reason
    assert r("flag_review", {"claim_id": "C1", "reason": ""}) is False      # empty reason
    assert r("flag_review", {"claim_id": "C1", "reason": "x", "extra": 1}) is True
    assert r("lookup", {}) is True                                          # out of scope passes
    assert require_fields("claim_id")("anything", {}) is False              # unscoped applies to all


def test_max_calls_counts_only_fully_allowed_calls():
    import pytest
    from agentlab.policy import UnsupportedComposition, max_calls
    cap = max_calls(2, tools=("refund",))
    rule = all_of(max_amount("amount", 100), cap)
    assert rule("refund", {"amount": 50}) and cap.state["calls"] == 1
    assert not rule("refund", {"amount": 500}) and cap.state["calls"] == 1   # denied elsewhere: not counted
    assert rule("lookup", {"amount": 1}) and cap.state["calls"] == 1          # out of scope: not counted
    assert rule("refund", {"amount": 10}) and cap.state["calls"] == 2
    assert not rule("refund", {"amount": 10}) and cap.state["calls"] == 2     # limit reached
    # losing any_of branch consumes nothing
    c2 = max_calls(1)
    assert any_of(lambda n, a: True, all_of(c2))("t", {}) and c2.state["calls"] == 0
    with pytest.raises(UnsupportedComposition):
        cap("refund", {})
    with pytest.raises(ValueError):
        max_calls(-1)
    assert not all_of(max_calls(0))("t", {})


def test_forbid_pattern_scope_missing_and_non_string():
    from agentlab.policy import forbid_pattern
    r = forbid_pattern("note", r"\b\d{3}-\d{2}-\d{4}\b", tools=("flag",))
    assert r("flag", {"note": "member called about claim"})
    assert not r("flag", {"note": "SSN 123-45-6789 on file"})
    assert r("flag", {}) and r("other", {"note": "123-45-6789"})   # missing field / out of scope pass
    assert not r("flag", {"note": 123456789})                     # cannot check: deny
    assert not all_of(allow_tools("flag"), r)("flag", {"note": "123-45-6789"})


def test_one_of_exact_match_scope_missing_and_types():
    from agentlab.policy import all_of, one_of
    r = one_of("action", ("review", "escalate"), tools=("triage",))
    assert r("triage", {"action": "review"}) is True
    assert r("triage", {"action": "Review"}) is False        # exact, case-sensitive
    assert r("triage", {}) is False                          # missing: deny
    assert r("triage", {"action": ["review"]}) is False      # unhashable/list cannot match
    assert r("other", {"action": "delete"}) is True          # out of scope
    n = one_of("level", (1, 2))
    assert n("x", {"level": 1}) is True and n("x", {"level": True}) is False   # bool is not 1
    assert all_of(r, max_amount("amount", 5, tools=("triage",)))("triage", {"action": "escalate", "amount": 3}) is True


def test_none_of_denies_listed_values_exactly_and_scopes():
    from agentlab.policy import none_of
    r = none_of("action", ("delete", "close"), tools=("admin",))
    assert r("admin", {"action": "review"}) is True
    assert r("admin", {"action": "delete"}) is False
    assert r("admin", {"action": "Delete"}) is True          # exact, case-sensitive
    assert r("admin", {}) is True                            # missing passes
    assert r("other", {"action": "delete"}) is True          # out of scope
    n = none_of("level", (1,))
    assert n("x", {"level": 1}) is False and n("x", {"level": True}) is True   # bool is not 1


def test_different_fields_enforces_separation_of_duties_and_fails_closed():
    from agentlab.policy import all_of, different_fields, max_amount
    r = different_fields("requested_by", "approved_by", tools=("adjust",))
    ok = {"requested_by": "ana", "approved_by": "ben"}
    assert r("adjust", ok)
    assert not r("adjust", {"requested_by": "Ana", "approved_by": " ana "})   # trim + case fold
    assert not r("adjust", {"requested_by": "ana"})                            # missing
    assert not r("adjust", {"requested_by": "ana", "approved_by": ""})         # empty
    assert not r("adjust", {"requested_by": "ana", "approved_by": 7})          # non-string
    assert r("lookup", {})                                                     # out of scope passes
    both = all_of(r, max_amount("amount", 100))
    assert both("adjust", {**ok, "amount": 50}) and not both("adjust", {**ok, "amount": 500})


def test_second_approver_above_threshold_boundaries():
    from agentlab.policy import second_approver_above
    r = second_approver_above("amount", 1000, tools=("adjust",))
    assert r("adjust", {"amount": 1000}) is True                                  # at the limit: no second approver needed
    assert r("adjust", {"amount": 1000.01, "approved_by": "ana"}) is False        # above, no second approver
    assert r("adjust", {"amount": 5000, "approved_by": "Ana", "second_approver": " ana "}) is False   # same person
    assert r("adjust", {"amount": 5000, "approved_by": "ana", "second_approver": "raj"}) is True
    assert r("adjust", {"amount": 5000, "second_approver": "raj"}) is False       # no first approver
    assert r("other", {"amount": 10**9}) is True                                  # out of scope


def test_second_approver_above_fails_closed_on_bad_amounts_and_composes():
    from agentlab.policy import second_approver_above
    r = second_approver_above("amount", 100)
    for bad in (None, "50", True, float("nan"), [1]):
        assert r("t", {"amount": bad}) is False
    both = all_of(max_amount("amount", 10_000), second_approver_above("amount", 1000))
    assert both("t", {"amount": 2000, "approved_by": "a", "second_approver": "b"}) is True
    assert both("t", {"amount": 20_000, "approved_by": "a", "second_approver": "b"}) is False


def test_amount_between_bounds_both_sides_and_fails_closed():
    import pytest
    from agentlab.policy import all_of, amount_between, max_amount
    r = amount_between("amount", 0, 500, tools=("refund",), low_exclusive=True)
    assert r("refund", {"amount": 500}) and r("refund", {"amount": 0.01})
    assert not r("refund", {"amount": 0}) and not r("refund", {"amount": -5})
    assert not r("refund", {"amount": 500.01})
    assert not r("refund", {}) and not r("refund", {"amount": True}) and not r("refund", {"amount": "9"})
    assert not r("refund", {"amount": float("nan")})
    assert r("lookup", {})                                       # out of scope passes
    assert amount_between("x", 0, 1)("t", {"x": 0})              # inclusive low by default
    assert max_amount("amount", 500)("refund", {"amount": -5})   # the gap amount_between closes
    assert not all_of(max_amount("amount", 500), r)("refund", {"amount": -5})
    with pytest.raises(ValueError):
        amount_between("x", 2, 1)


def test_no_repeat_blocks_reused_ids_only_after_an_approved_call():
    import pytest
    from agentlab.policy import UnsupportedComposition, all_of, max_amount, no_repeat
    nr = no_repeat("invoice_id", tools=("pay",))
    rule = all_of(nr, max_amount("amount", 100, tools=("pay",)))
    assert rule("pay", {"invoice_id": "INV-1", "amount": 500}) is False    # denied by the cap: id not consumed
    assert nr.state["seen"] == set()
    assert rule("pay", {"invoice_id": "INV-1", "amount": 50}) is True
    assert rule("pay", {"invoice_id": "INV-1", "amount": 50}) is False     # duplicate
    assert rule("pay", {"invoice_id": "inv-1", "amount": 50}) is True      # exact match: case differs
    assert rule("pay", {"amount": 5}) is False                             # missing id
    assert rule("pay", {"invoice_id": True, "amount": 5}) is False         # bool is not an id
    assert rule("pay", {"invoice_id": ["INV-2"], "amount": 5}) is False    # unhashable
    assert rule("lookup", {"invoice_id": "INV-1"}) is True                 # out of scope
    with pytest.raises(UnsupportedComposition):
        nr("pay", {"invoice_id": "INV-9"})


def test_max_per_value_caps_each_key_separately_and_spends_only_on_allow():
    import pytest
    from agentlab.policy import UnsupportedComposition, all_of, any_of, max_amount, max_per_value
    mp = max_per_value("claim_id", 2, tools=("adjust",))
    rule = all_of(mp, max_amount("amount", 100, tools=("adjust",)))
    assert rule("adjust", {"claim_id": "C1", "amount": 500}) is False       # denied elsewhere: nothing counted
    assert mp.state["counts"] == {}
    assert [rule("adjust", {"claim_id": "C1", "amount": 10}) for _ in range(3)] == [True, True, False]
    assert rule("adjust", {"claim_id": "C2", "amount": 10}) is True         # separate key, separate count
    assert mp.state["counts"] == {"C1": 2, "C2": 1}
    assert rule("adjust", {"amount": 1}) is False and rule("adjust", {"claim_id": True, "amount": 1}) is False
    assert rule("lookup", {"claim_id": "C1"}) is True                       # out of scope
    # an any_of branch that loses consumes nothing
    mp2 = max_per_value("k", 1)
    assert any_of(all_of(mp2, max_amount("amount", 1)), all_of(max_amount("amount", 50)))("t", {"k": "a", "amount": 20}) is True
    assert mp2.state["counts"] == {}
    with pytest.raises(UnsupportedComposition):
        mp("adjust", {"claim_id": "C9"})
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            max_per_value("k", bad)


def test_max_per_value_with_limit_one_matches_no_repeat():
    from agentlab.policy import all_of, max_per_value, no_repeat
    a, b = all_of(max_per_value("id", 1)), all_of(no_repeat("id"))
    for i in ["x", "y", "x", "x", "z", "y"]:
        assert a("t", {"id": i}) == b("t", {"id": i})


def test_cumulative_cap_denies_nan_and_stays_usable():
    """Regression: a NaN amount used to be approved and turn the running total into NaN,
    after which every later amount (even 1e9) passed the cap."""
    from agentlab.policy import all_of, cumulative_cap
    cap = cumulative_cap("amount", 100)
    rule = all_of(cap)
    assert rule("pay", {"amount": float("nan")}) is False
    assert cap.state["spent"] == 0.0
    assert rule("pay", {"amount": 1e9}) is False
    assert rule("pay", {"amount": 60}) is True and rule("pay", {"amount": 50}) is False


def test_numeric_rules_deny_non_numeric_shapes():
    """Sweep: every numeric rule denies bool, str, None, list, NaN, inf and a missing field.
    Documented limit, pinned on purpose: max_amount allows negative amounts and -inf
    (use amount_between to close that gap)."""
    from agentlab.policy import all_of, amount_between, cumulative_cap, max_amount, second_approver_above
    bad = [float("nan"), float("inf"), True, "5", None, [5], {"a": 1}]   # +inf separately from -inf below
    makers = {"max_amount": lambda: max_amount("amount", 100),
              "amount_between": lambda: amount_between("amount", 0, 100),
              "cumulative_cap": lambda: all_of(cumulative_cap("amount", 100)),
              "second_approver_above": lambda: second_approver_above("amount", 50)}
    for label, make in makers.items():
        rule = make()
        for v in bad:
            assert rule("pay", {"amount": v}) is False, (label, v)
        assert rule("pay", {}) is False, (label, "missing")
    assert max_amount("amount", 100)("pay", {"amount": float("-inf")}) is True
    assert amount_between("amount", 0, 100)("pay", {"amount": float("-inf")}) is False


def test_cumulative_cap_cannot_be_reduced_or_altered_by_invalid_attempts():
    """Negative, -inf, +inf, NaN, bool, str and None amounts are denied and leave the running
    total exactly as it was, so none of them can create headroom or poison state."""
    from agentlab.policy import all_of, cumulative_cap
    cap = cumulative_cap("amount", 100)
    rule = all_of(cap)
    assert rule("pay", {"amount": 70}) is True and cap.state["spent"] == 70
    for v in (-1, -1e9, float("-inf"), float("inf"), float("nan"), True, "5", None):
        assert rule("pay", {"amount": v}) is False, v
        assert cap.state["spent"] == 70, v
    assert rule("pay", {}) is False and cap.state["spent"] == 70
    assert rule("pay", {"amount": 40}) is False          # no headroom was created by the negatives
    assert rule("pay", {"amount": 30}) is True and cap.state["spent"] == 100


def test_denied_by_another_rule_leaves_cap_untouched_even_for_huge_values():
    from agentlab.policy import all_of, amount_between, cumulative_cap
    cap = cumulative_cap("amount", 100)
    rule = all_of(amount_between("amount", 0, 50, low_exclusive=True), cap)
    assert rule("pay", {"amount": 60}) is False and cap.state["spent"] == 0
    assert rule("pay", {"amount": 0}) is False and cap.state["spent"] == 0
    assert rule("pay", {"amount": 50}) is True and cap.state["spent"] == 50


def test_positive_and_negative_infinity_are_checked_separately():
    from agentlab.policy import amount_between, max_amount, second_approver_above
    pos, neg = float("inf"), float("-inf")
    assert max_amount("a", 100)("t", {"a": pos}) is False
    assert max_amount("a", 100)("t", {"a": neg}) is True          # ceiling-only by design
    assert amount_between("a", 0, 100)("t", {"a": pos}) is False and amount_between("a", 0, 100)("t", {"a": neg}) is False
    assert second_approver_above("a", 50)("t", {"a": pos}) is False   # above threshold, no approver
    assert second_approver_above("a", 50)("t", {"a": neg}) is False   # only finite amounts are valid


def test_amount_between_requires_finite_bounds():
    import pytest
    from agentlab.policy import amount_between
    for lo, hi in ((0, float("inf")), (float("-inf"), 10), (float("nan"), 10)):
        with pytest.raises(ValueError):
            amount_between("a", lo, hi)


def test_payment_style_example_compositions_require_finite_positive_amounts():
    """The shipped payment-style examples all pair their tool with amount_between(..., low_exclusive=True)."""
    from agentlab.policy import all_of, allow_tools, amount_between
    rule = all_of(allow_tools("refund"), amount_between("amount", 0, 100, low_exclusive=True))
    for v in (0, -5, float("-inf"), float("inf"), float("nan"), 100.01):
        assert rule("refund", {"amount": v}) is False, v
    assert rule("refund", {"amount": 0.01}) is True and rule("refund", {"amount": 100}) is True


def test_stateful_id_rules_deny_blank_ids_and_record_nothing():
    """A blank or whitespace-only id identifies nothing: approving it once would let an
    invoice with no id through a duplicate guard. Denied, and nothing is remembered."""
    from agentlab.policy import all_of, max_per_value, no_repeat
    nr, mp = no_repeat("id"), max_per_value("id", 2)
    for rule, key, store in ((all_of(nr), "seen", nr.state), (all_of(mp), "counts", mp.state)):
        for v in ("", " ", "\t\n", None, True, 1.5, float("nan"), ["a"]):
            assert rule("pay", {"id": v}) is False, (key, v)
        assert not store[key]
        assert rule("pay", {"id": "INV-1"}) is True and rule("pay", {"id": 7}) is True
    assert all_of(nr)("pay", {"id": "INV-1"}) is False          # a real repeat is still caught


def test_require_when_demands_fields_only_for_the_triggering_values():
    from agentlab.policy import require_when
    r = require_when("procedure_code", ("27447", "29881"), "prior_auth_id", tools=("approve",))
    assert r("approve", {"procedure_code": "99213"})                                    # other code: no requirement
    assert r("approve", {"procedure_code": "27447", "prior_auth_id": "PA-1"})
    assert not r("approve", {"procedure_code": "27447"})
    assert not r("approve", {"procedure_code": "29881", "prior_auth_id": "  "})
    assert r("lookup", {"procedure_code": "27447"})                                     # other tools pass


def test_require_when_fails_closed_and_rejects_junk_values():
    from agentlab.policy import require_when
    r = require_when("code", ("A",), "auth")
    assert not r("t", {})                                                               # condition unknowable
    for junk in (None, "", True, float("nan"), float("inf"), [], {}):
        assert not r("t", {"code": "A", "auth": junk}), junk
    assert r("t", {"code": "A", "auth": 12345})
    assert r("t", {"code": 1, "auth": None})                                            # 1 != "A"
    assert not require_when("n", (1,), "auth")("t", {"n": 1})
    assert require_when("n", (1,), "auth")("t", {"n": True}) is True                    # True is not 1 here (type must match)


def test_at_least_one_of_accepts_any_one_identifier():
    from agentlab.policy import at_least_one_of
    r = at_least_one_of("claim_id", "member_id", tools=("lookup",))
    assert r("lookup", {"claim_id": "C-1"})
    assert r("lookup", {"member_id": "M-9"})
    assert r("lookup", {"claim_id": "C-1", "member_id": "M-9"})
    assert not r("lookup", {})                                          # neither present
    assert not r("lookup", {"claim_id": ""})                            # blank does not count
    assert not r("lookup", {"claim_id": "   ", "member_id": None})      # whitespace and None do not count
    assert r("lookup", {"claim_id": 0})                                 # a non-string value counts as present
    assert r("search", {})                                              # other tools pass


def test_at_least_one_of_requires_a_field_name():
    from agentlab.policy import at_least_one_of
    import pytest
    with pytest.raises(ValueError):
        at_least_one_of()


def test_max_length_boundary_and_fail_closed():
    import pytest
    from agentlab.policy import max_length
    r = max_length("note", 5, tools=("flag",))
    assert r("flag", {"note": "12345"}) and r("flag", {"note": ""})
    assert not r("flag", {"note": "123456"})
    assert not r("flag", {}) and not r("flag", {"note": None}) and not r("flag", {"note": 123}) and not r("flag", {"note": True})
    assert r("other", {"note": "x" * 1000})                                  # other tools pass
    assert max_length("n", 0)("t", {"n": ""}) and not max_length("n", 0)("t", {"n": " "})   # no trimming
    for bad in (-1, True, 2.5, "3"):
        with pytest.raises(ValueError):
            max_length("n", bad)


def test_min_length_strips_whitespace_boundary_and_fail_closed():
    import pytest
    from agentlab.policy import min_length, max_length, all_of
    r = min_length("why", 5, tools=("approve",))
    assert r("approve", {"why": "12345"}) and not r("approve", {"why": "1234"})
    assert not r("approve", {"why": "  ab  " + " " * 10})        # whitespace padding does not count
    assert r("approve", {"why": "  12345  "})
    assert r("other", {}) and not r("approve", {}) and not r("approve", {"why": 12345}) and not r("approve", {"why": True})
    for bad in (0, -1, True, 2.5, "3"):
        with pytest.raises(ValueError):
            min_length("why", bad)
    band = all_of(min_length("why", 3), max_length("why", 6))
    assert band("t", {"why": "abcd"}) and not band("t", {"why": "ab"}) and not band("t", {"why": "abcdefg"})


def test_require_format_full_match_and_fail_closed():
    import re
    import pytest
    from agentlab.policy import require_format, forbid_pattern, all_of
    r = require_format("claim_id", r"CLM-\d{6}", tools=("lookup",))
    assert r("lookup", {"claim_id": "CLM-000123"})
    assert not r("lookup", {"claim_id": "CLM-000123 "}) and not r("lookup", {"claim_id": "xCLM-000123"})   # full match only
    assert not r("lookup", {"claim_id": "CLM-12"}) and not r("lookup", {}) and not r("lookup", {"claim_id": 123456})
    assert r("other", {})
    with pytest.raises(re.error):
        require_format("x", "(")
    both = all_of(require_format("id", r"[A-Z]{3}-\d+"), forbid_pattern("id", r"-0+$"))
    assert both("t", {"id": "ABC-12"}) and not both("t", {"id": "ABC-000"})


def test_amount_multiple_of_granularity_and_fail_closed():
    import pytest
    from agentlab.policy import amount_multiple_of, amount_between, all_of
    cents = amount_multiple_of("amount", 0.01, tools=("refund",))
    assert cents("refund", {"amount": 0.07}) and cents("refund", {"amount": 12.34}) and cents("refund", {"amount": 5})
    assert not cents("refund", {"amount": 12.345}) and not cents("refund", {"amount": 0.001})
    five = amount_multiple_of("amount", 5)
    assert five("t", {"amount": 25}) and five("t", {"amount": 0}) and not five("t", {"amount": 26})
    for bad in (None, True, "5", float("nan"), float("inf")):
        assert not five("t", {"amount": bad})
    assert not five("t", {}) and cents("other", {})
    for bad in (0, -1, True, float("nan"), float("inf"), "1"):
        with pytest.raises(ValueError):
            amount_multiple_of("amount", bad)
    both = all_of(amount_between("amount", 0, 100, low_exclusive=True), amount_multiple_of("amount", 5))
    assert both("t", {"amount": 50}) and not both("t", {"amount": 0}) and not both("t", {"amount": 52})


def test_max_items_boundary_types_and_bad_limit():
    import pytest
    from agentlab.policy import max_items
    r = max_items("ids", 2, tools=("bulk",))
    assert r("bulk", {"ids": []}) and r("bulk", {"ids": [1, 2]}) and r("bulk", {"ids": (1, 2)})
    assert not r("bulk", {"ids": [1, 2, 3]})
    for bad in ("ab", {"a": 1}, None, 5):
        assert not r("bulk", {"ids": bad})                     # a string is not measured by characters
    assert not r("bulk", {}) and r("other", {})
    assert max_items("ids", 0)("t", {"ids": []}) and not max_items("ids", 0)("t", {"ids": [1]})
    for bad in (-1, True, 1.5, "2"):
        with pytest.raises(ValueError):
            max_items("ids", bad)


def test_unique_items_duplicates_types_and_scope():
    from agentlab.policy import unique_items, max_items, all_of
    r = unique_items("ids", tools=("bulk",))
    assert r("bulk", {"ids": []}) and r("bulk", {"ids": ["a"]}) and r("bulk", {"ids": ["a", "b"]})
    assert not r("bulk", {"ids": ["a", "b", "a"]}) and not r("bulk", {"ids": ("x", "x")})
    assert not r("bulk", {"ids": [1, 1.0]})                    # == compares equal
    assert r("bulk", {"ids": [{"k": 1}, {"k": 2}]}) and not r("bulk", {"ids": [{"k": 1}, {"k": 1}]})
    for bad in ("aa", {"a": 1}, None, 5):
        assert not r("bulk", {"ids": bad})
    assert not r("bulk", {}) and r("other", {"ids": ["a", "a"]})
    both = all_of(max_items("ids", 2), unique_items("ids"))
    assert both("t", {"ids": [1, 2]}) and not both("t", {"ids": [1, 1]}) and not both("t", {"ids": [1, 2, 3]})


def test_forbid_fields_presence_not_value_scope_and_bad_names():
    import pytest
    from agentlab.policy import forbid_fields, require_fields, all_of
    r = forbid_fields("override", "skip_review", tools=("pay",))
    assert r("pay", {"amount": 5}) and r("pay", {})
    for bad_value in (True, False, None, "", 0):
        assert not r("pay", {"override": bad_value})           # presence alone denies, even a falsy value
    assert not r("pay", {"amount": 5, "skip_review": 1})
    assert r("other", {"override": True})                      # scoped to the named tools
    both = all_of(require_fields("claim_id"), forbid_fields("override"))
    assert both("t", {"claim_id": "C1"}) and not both("t", {"claim_id": "C1", "override": 0}) and not both("t", {})
    for bad in ((), ("",), (None,), (3,)):
        with pytest.raises(ValueError):
            forbid_fields(*bad)


def test_each_item_has_keys_usable_values_types_and_scope():
    import pytest
    from agentlab.policy import each_item_has
    r = each_item_has("lines", "account", "amount", tools=("bulk_pay",))
    ok = {"account": "A-1", "amount": 5}
    assert r("bulk_pay", {"lines": []}) and r("bulk_pay", {"lines": [ok, {"account": "A-2", "amount": 0}]})   # 0 is usable
    assert r("bulk_pay", {"lines": (ok,)})
    assert not r("bulk_pay", {"lines": [ok, {"account": "A-2"}]})                       # missing key
    assert not r("bulk_pay", {"lines": [ok, {"account": "  ", "amount": 5}]})           # blank string
    assert not r("bulk_pay", {"lines": [{"account": "A", "amount": None}]})
    assert not r("bulk_pay", {"lines": [ok, "A-3"]})                                    # item is not a dict
    for bad in ("ab", {"a": 1}, None, 5):
        assert not r("bulk_pay", {"lines": bad})
    assert not r("bulk_pay", {}) and r("other", {"lines": "junk"})
    for bad in ((), ("",), (None,), (1,)):
        with pytest.raises(ValueError):
            each_item_has("lines", *bad)


def test_items_total_at_most_sum_boundary_bad_items_and_scope():
    import pytest
    from agentlab.policy import items_total_at_most
    r = items_total_at_most("lines", "amount", 100, tools=("bulk_pay",))
    assert r("bulk_pay", {"lines": []})
    assert r("bulk_pay", {"lines": [{"amount": 60}, {"amount": 40}]})                  # equal passes
    assert not r("bulk_pay", {"lines": [{"amount": 60}, {"amount": 40.01}]})
    assert r("bulk_pay", {"lines": ({"amount": 100.0},)})
    for bad in ([{"amount": True}], [{"amount": "5"}], [{"amount": float("nan")}], [{"amount": float("inf")}],
                [{"x": 1}], ["A"], [{"amount": 1}, None]):
        assert not r("bulk_pay", {"lines": bad})
    for bad in ("ab", {"amount": 1}, None, 5):
        assert not r("bulk_pay", {"lines": bad})
    assert not r("bulk_pay", {})
    assert r("other", {"lines": "junk"})                                                # out of scope
    for lim in (-1, float("nan"), float("inf"), True, "5"):
        with pytest.raises(ValueError):
            items_total_at_most("lines", "amount", lim)
    with pytest.raises(ValueError):
        items_total_at_most("lines", "", 5)


def test_each_item_matches_full_match_types_scope_and_build_errors():
    import re
    import pytest
    from agentlab.policy import each_item_matches
    r = each_item_matches("lines", "account", r"ACC-\d{6}", tools=("bulk_pay",))
    good = {"account": "ACC-123456", "amount": 5}
    assert r("bulk_pay", {"lines": []}) and r("bulk_pay", {"lines": [good, {"account": "ACC-000001"}]}) and r("bulk_pay", {"lines": (good,)})
    assert not r("bulk_pay", {"lines": [good, {"account": "ACC-12345"}]})                  # too short
    assert not r("bulk_pay", {"lines": [{"account": "xACC-123456"}]})                       # full match, not search
    assert not r("bulk_pay", {"lines": [{"account": "ACC-123456 "}]})
    assert not r("bulk_pay", {"lines": [good, {"amount": 5}]})                              # missing key
    assert not r("bulk_pay", {"lines": [{"account": 123456}]})                              # not a string
    assert not r("bulk_pay", {"lines": [good, "ACC-123456"]})                               # item not a dict
    for bad in ("ab", {"account": "ACC-123456"}, None, 5):
        assert not r("bulk_pay", {"lines": bad})
    assert r("other", {"lines": "junk"})                                                    # out of scope
    with pytest.raises(re.error):
        each_item_matches("lines", "account", "(")
    with pytest.raises(ValueError):
        each_item_matches("lines", "", "x")


def test_cumulative_cap_rejects_nonfinite_config_and_values_without_spending():
    import pytest
    from agentlab.policy import cumulative_cap

    cap = cumulative_cap("amount", 100)
    cumulative = all_of(cap)
    for value in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError):
            cumulative_cap("amount", value)
        assert not cumulative("refund", {"amount": value})
    assert cap.state["spent"] == 0
    assert cumulative("refund", {"amount": 100})


def test_cumulative_cap_handles_large_integers_without_float_conversion():
    from agentlab.policy import cumulative_cap

    large = 10 ** 400
    cap = cumulative_cap("amount", large)
    rule = all_of(cap)
    assert rule("refund", {"amount": large - 1})
    assert not rule("refund", {"amount": 0.5})
    assert rule("refund", {"amount": 1})
    assert cap.state["spent"] == large


def test_second_approver_rejects_nonfinite_thresholds_and_amounts():
    import pytest
    from agentlab.policy import second_approver_above

    rule = second_approver_above("amount", 50, tools=("adjust",))
    for value in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError):
            second_approver_above("amount", value)
        assert not rule("adjust", {"amount": value, "approved_by": "a", "second_approver": "b"})
    assert rule("adjust", {"amount": 50})
    assert rule("other", {})


def test_items_total_preserves_integer_precision_and_rejects_overflow():
    from agentlab.policy import items_total_at_most

    limit = 10 ** 30
    rule = items_total_at_most("lines", "amount", limit)
    assert rule("pay", {"lines": [{"amount": limit - 1}, {"amount": 1}]})
    assert not rule("pay", {"lines": [{"amount": limit}, {"amount": 1}]})
    huge = 10 ** 400
    rule = items_total_at_most("lines", "amount", huge)
    assert rule("pay", {"lines": [{"amount": huge}]})
    assert not rule("pay", {"lines": [{"amount": huge}, {"amount": 1.5}]})
    assert not rule("pay", {"lines": [{"amount": 1e308}, {"amount": 1e308}]})


def test_amount_between_keeps_large_integer_bounds_and_rejects_boolean_bounds():
    import pytest
    from agentlab.policy import amount_between

    low = 10 ** 400
    rule = amount_between("units", low, low + 1)
    assert rule("test", {"units": low}) and rule("test", {"units": low + 1})
    assert not rule("test", {"units": low + 2})
    assert not rule("test", {"units": float("inf")})
    for bounds in ((False, 2), (0, True)):
        with pytest.raises(ValueError):
            amount_between("units", *bounds)


def test_require_text_checks_actual_string_and_rejects_blank_configuration():
    import pytest

    rule = require_text("reason", "contract rate")
    assert rule("flag", {"reason": "Review CONTRACT RATE"})
    for value in (["contract rate"], {"contract rate": True}, None):
        assert not rule("flag", {"reason": value})
    for needle in ("", "  ", None):
        with pytest.raises(ValueError):
            require_text("reason", needle)


def test_cumulative_cap_allows_cents_that_add_exactly_to_the_limit():
    from agentlab.policy import all_of, cumulative_cap

    cap = cumulative_cap("amount", 0.3)
    rule = all_of(cap)
    assert rule("pay", {"amount": 0.1}) and rule("pay", {"amount": 0.2})
    assert cap.state["spent"] == 0.3
    assert not rule("pay", {"amount": 0.01})


def test_items_total_allows_cents_that_add_exactly_to_the_limit():
    from agentlab.policy import items_total_at_most

    rule = items_total_at_most("lines", "amount", 0.3)
    assert rule("pay", {"lines": [{"amount": 0.1}, {"amount": 0.2}]})
    assert not rule("pay", {"lines": [{"amount": 0.1}, {"amount": 0.2}, {"amount": 0.01}]})


def test_second_approver_cannot_be_the_requester():
    from agentlab.policy import second_approver_above

    rule = second_approver_above("amount", 1000, requester_field="requested_by")
    base = {"amount": 5000, "approved_by": "lee", "second_approver": "Sam "}
    assert not rule("adjust", {**base, "requested_by": "sam"})
    assert not rule("adjust", {**base, "requested_by": "LEE"})
    assert not rule("adjust", base)                                    # requester missing
    assert rule("adjust", {**base, "requested_by": "kim"})
    assert rule("adjust", {"amount": 10})                              # under the threshold


def test_dates_in_order_fails_closed_and_allows_same_day():
    from agentlab.policy import dates_in_order

    rule = dates_in_order("admit_date", "discharge_date", tools=("adjudicate",))
    ok = lambda a, d: rule("adjudicate", {"admit_date": a, "discharge_date": d})
    assert ok("2026-03-01", "2026-03-04") and ok("2026-03-01", "2026-03-01")
    assert not ok("2026-03-05", "2026-03-04")
    for bad in (None, "", "03/01/2026", "20260301", "2026-02-30", "2026-03-01T10:00", 20260301):
        assert not ok(bad, "2026-03-04") and not ok("2026-03-01", bad)
    assert not rule("adjudicate", {})
    assert rule("lookup", {})
