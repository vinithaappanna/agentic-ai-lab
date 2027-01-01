import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("check_trace", Path(__file__).resolve().parents[1] / "scripts" / "check_trace.py")
check_trace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_trace)


def test_head_then_verify_then_tamper(tmp_path, capsys):
    path = tmp_path / "t.jsonl"
    path.write_text('{"type": "step", "blocked": true}\n')
    assert check_trace.main([str(path)]) == 0
    head = capsys.readouterr().out.strip()
    assert check_trace.main([str(path), "--head", head.upper()]) == 0
    path.write_text('{"type": "step", "blocked": false}\n')
    assert check_trace.main([str(path), "--head", head]) == 1


def test_missing_or_empty_file_is_exit_2(tmp_path):
    assert check_trace.main([str(tmp_path / "none")]) == 2
    (tmp_path / "e").write_text("")
    assert check_trace.main([str(tmp_path / "e"), "--head", "ab"]) == 2
