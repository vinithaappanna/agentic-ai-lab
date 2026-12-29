import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

import filing_window_evals as f

from agentlab.evals import run_cases


def test_only_the_in_window_note_is_recorded():
    recorded = []
    results = run_cases(f.make_agent_factory(recorded), f.CASES)
    assert all(r.passed for r in results), [r for r in results if not r.passed]
    assert recorded == [("CLM-1", "2026-12-01")]


def test_suite_detects_a_widened_window(monkeypatch):
    monkeypatch.setattr(f, "WINDOW_DAYS", 10_000)
    failed = [r.name for r in run_cases(f.make_agent_factory([]), f.CASES) if not r.passed]
    assert failed == ["date older than the window is blocked"]
