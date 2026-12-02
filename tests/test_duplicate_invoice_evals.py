import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

import duplicate_invoice_evals as d

from agentlab.evals import run_cases


def test_all_cases_pass_and_duplicates_are_recorded_once():
    recorded = []
    results = run_cases(d.make_agent_factory(recorded), d.CASES)
    assert all(r.passed for r in results), [r for r in results if not r.passed]


def test_recorded_calls_per_case_are_exactly_the_approved_ones():
    from agentlab.evals import run_case
    for case, expected in zip(d.CASES, [[("INV-1", 100), ("INV-2", 100)], [("INV-1", 100)], [("INV-3", 400)],
                                        [("INV-4", 100), ("inv-4", 100)]]):
        recorded = []
        run_case(d.make_agent_factory(recorded), case)
        assert recorded == expected, case.name


def test_suite_detects_a_removed_duplicate_guard():
    results = run_cases(d.make_agent_factory([], guard_duplicates=False), d.CASES)
    failed = [r.name for r in results if not r.passed]
    assert failed == ["same invoice twice: second is blocked"]
