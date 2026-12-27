import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

import redaction_evals as red


def test_redaction_cases_behave_as_listed(capsys):
    assert red.run() == {"leaked": [], "over_masked": [], "no_longer_missed": []}
    assert red.main() == 0
    assert "known misses (NOT masked): person name" in capsys.readouterr().out


def test_suite_fails_if_redaction_stops_working(monkeypatch):
    monkeypatch.setattr(red, "redact_text", lambda text, patterns: text)
    assert red.run()["leaked"] == [name for name, _, _ in red.MUST_MASK]
    assert red.main() == 1
