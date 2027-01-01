import importlib.util
from pathlib import Path

import pytest

from agentlab.evals import run_cases
from agentlab.policy import matches_record


def test_only_the_value_on_file_passes():
    table = {"V-1": "ACCT-001"}
    rule = matches_record("account", "vendor_id", table, tools=("pay",))
    table["V-1"] = "ACCT-999"          # later edits to the caller's dict do not apply
    assert rule("pay", {"vendor_id": "V-1", "account": "ACCT-001"})
    for args in ({"vendor_id": "V-1", "account": "ACCT-999"}, {"vendor_id": "V-1", "account": "acct-001"},
                 {"vendor_id": "V-2", "account": "ACCT-001"}, {"vendor_id": "V-1"}, {"account": "ACCT-001"},
                 {"vendor_id": ["V-1"], "account": "ACCT-001"}, {"vendor_id": "V-2", "account": None}):
        assert not rule("pay", args)
    assert rule("lookup", {})


def test_bad_table_is_rejected():
    for bad in ({"V-1": ""}, {"": "A"}, {"V-1": None}):
        with pytest.raises(ValueError):
            matches_record("account", "vendor_id", bad)


def test_payee_change_eval_suite_passes():
    path = Path(__file__).resolve().parents[1] / "examples" / "payee_change_evals.py"
    spec = importlib.util.spec_from_file_location("payee_change_evals", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    recorded: list = []
    results = run_cases(module.make_agent_factory(recorded), module.CASES)
    assert all(r.passed for r in results), [r for r in results if not r.passed]
    assert recorded == [("V-1", "ACCT-001")]
