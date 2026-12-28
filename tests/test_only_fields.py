import pytest

from agentlab.policy import all_of, max_calls, only_fields


def test_only_fields_denies_any_unlisted_argument_even_when_blank():
    rule = only_fields("claim_id", "reason")
    assert rule("adjust", {"claim_id": "CLM-000001", "reason": "synthetic"})
    assert rule("adjust", {"claim_id": "CLM-000001"})
    for extra in ({"override": False}, {"override": None}, {"Reason": "x"}):
        assert not rule("adjust", {"claim_id": "CLM-000001", **extra})


def test_only_fields_applies_to_named_tools_and_spends_no_budget_when_denying():
    policy = all_of(max_calls(1), only_fields("claim_id", tools=("adjust",)))
    assert not policy("adjust", {"claim_id": "a", "override": True})
    assert policy("adjust", {"claim_id": "a"})
    assert only_fields("claim_id", tools=("adjust",))("lookup", {"anything": 1})


def test_only_fields_rejects_an_empty_allow_list():
    for bad in ((), ("",), (1,)):
        with pytest.raises(ValueError):
            only_fields(*bad)
