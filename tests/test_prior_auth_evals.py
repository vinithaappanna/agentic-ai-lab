import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

import prior_auth_evals as ev


def test_all_prior_auth_cases_pass():
    results = ev.run_all()
    assert all(r.passed for r in results), [r for r in results if not r.passed]


def test_suite_catches_an_approver_that_allows_everything(monkeypatch):
    monkeypatch.setattr(ev, "make_approver", lambda data: lambda name, args: True)
    failed = [r.name for r in ev.run_all() if not r.passed]
    assert "incomplete request cannot skip to clinical review" in failed
