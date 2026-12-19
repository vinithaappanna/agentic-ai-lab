"""Audit-trail export: structure, blocked flags, and file output."""
import json

from agentlab.agent import Agent
from agentlab.llm import MockLLM
from agentlab.tools import ToolRegistry
from agentlab.trace import to_dict, to_jsonl, write_jsonl


def run_with_one_blocked_step():
    reg = ToolRegistry()

    @reg.register("look something up", {"q": "string"})
    def search(q):
        return f"results for {q}"

    @reg.register("do something regulated", {"x": "string"}, sensitive=True)
    def act(x):
        return f"did {x}"

    llm = MockLLM([
        '{"thought": "research", "action": "search", "action_input": {"q": "policy"}}',
        '{"thought": "act", "action": "act", "action_input": {"x": "refund"}}',
        '{"thought": "wrap up", "final": "done, one action needed approval"}',
    ])
    return Agent(llm, reg).run("audit me")  # no approver -> sensitive call denied


def test_to_dict_is_json_safe_and_marks_blocked_steps():
    result = run_with_one_blocked_step()
    payload = json.loads(json.dumps(to_dict(result)))  # must round-trip
    assert payload["answer"] == "done, one action needed approval"
    assert payload["stopped_reason"] == "final"
    assert [s["blocked"] for s in payload["steps"]] == [False, True]
    assert payload["steps"][1]["action"] == "act"
    assert "approval was denied" in payload["steps"][1]["observation"]


def test_to_jsonl_has_a_line_per_step_plus_summary():
    result = run_with_one_blocked_step()
    rows = [json.loads(line) for line in to_jsonl(result).splitlines()]
    assert [r["type"] for r in rows] == ["step", "step", "summary"]
    assert rows[0]["index"] == 0 and rows[1]["index"] == 1
    assert rows[-1]["step_count"] == 2
    assert rows[-1]["blocked_count"] == 1


def test_write_jsonl_creates_parent_dirs(tmp_path):
    result = run_with_one_blocked_step()
    out = write_jsonl(result, tmp_path / "traces" / "run.jsonl")
    rows = out.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 3
    assert json.loads(rows[-1])["answer"] == "done, one action needed approval"


def test_stats_counts_ok_errors_and_blocked_once_each():
    from agentlab.agent import AgentResult, Step
    from agentlab import trace
    steps = [Step("t", "lookup", {}, "{'x': 1}"),
             Step("t", "lookup", {}, "error: missing arguments ['id']"),
             Step("t", "refund", {"amount": 9}, "error: tool 'refund' is sensitive and approval was denied", blocked=True),
             Step("t", "", {}, "error: unknown tool ''")]
    out = trace.stats(AgentResult("done", steps, "final"))
    assert out["per_tool"] == {"(none)": {"ok": 0, "errors": 1, "blocked": 0},
                               "lookup": {"ok": 1, "errors": 1, "blocked": 0},
                               "refund": {"ok": 0, "errors": 0, "blocked": 1}}
    assert (out["ok"], out["errors"], out["blocked"], out["steps"]) == (1, 2, 1, 4)
    assert out["stopped_reason"] == "final"


def test_stats_empty_run():
    from agentlab.agent import AgentResult
    from agentlab import trace
    assert trace.stats(AgentResult(None, [], "max_steps")) == {
        "steps": 0, "stopped_reason": "max_steps", "per_tool": {}, "ok": 0, "errors": 0, "blocked": 0}


def test_audit_summary_round_trips_a_run_and_tolerates_bad_lines():
    from agentlab.trace import audit_summary
    text = to_jsonl(run_with_one_blocked_step())
    out = audit_summary(text)
    assert out["steps"] == 2 and out["blocked"] == 1
    assert out["actions"] == {"act": 1, "search": 1}
    assert out["blocked_actions"] == {"act": 1}
    assert out["stopped_reason"] and out["malformed_lines"] == 0
    noisy = audit_summary("not json\n\n" + text)
    assert noisy["malformed_lines"] == 1 and noisy["steps"] == 2
    assert audit_summary("") == {"steps": 0, "blocked": 0, "actions": {}, "blocked_actions": {},
                                 "errors": 0, "error_actions": {}, "stopped_reason": None, "malformed_lines": 0}


def test_audit_summary_counts_error_observations_but_not_blocked_steps():
    import json as _json
    from agentlab.trace import audit_summary
    rows = [{"type": "step", "action": "lookup", "observation": "error: bad id", "blocked": False},
            {"type": "step", "action": "lookup", "observation": "ok", "blocked": False},
            {"type": "step", "action": "refund", "observation": "error: blocked by approval", "blocked": True},
            {"type": "step", "action": "refund", "observation": None, "blocked": False},
            {"type": "summary", "stopped_reason": "final"}]
    out = audit_summary("\n".join(_json.dumps(r) for r in rows))
    assert out["steps"] == 4 and out["blocked"] == 1
    assert out["errors"] == 1 and out["error_actions"] == {"lookup": 1}      # blocked step is not double counted
    assert out["stopped_reason"] == "final"


def test_merge_audit_summaries_sums_counts_and_leaves_inputs_alone():
    from agentlab.trace import merge_audit_summaries
    a = {"steps": 3, "blocked": 1, "errors": 0, "malformed_lines": 0, "actions": {"pay": 1, "look": 2},
         "blocked_actions": {"pay": 1}, "error_actions": {}, "stopped_reason": "final"}
    b = {"steps": 2, "blocked": 0, "errors": 1, "malformed_lines": 2, "actions": {"look": 2},
         "blocked_actions": {}, "error_actions": {"look": 1}, "stopped_reason": None}
    snapshot = {k: (dict(v) if isinstance(v, dict) else v) for k, v in a.items()}
    m = merge_audit_summaries([a, b])
    assert (m["runs"], m["steps"], m["blocked"], m["errors"], m["malformed_lines"]) == (2, 5, 1, 1, 2)
    assert m["actions"] == {"look": 4, "pay": 1} and m["error_actions"] == {"look": 1}
    assert m["stopped_reasons"] == {"final": 1, "unknown": 1}
    assert a == snapshot
    assert merge_audit_summaries([])["runs"] == 0


def test_review_flags_rates_malformed_and_stop_reasons():
    from agentlab.trace import review_flags
    s = {"steps": 10, "blocked": 3, "errors": 2, "malformed_lines": 1, "stopped_reason": "max_steps"}
    flags = review_flags(s)
    assert flags == ["blocked rate 3/10 exceeds 20%", "error rate 2/10 exceeds 10%",
                     "1 malformed trace line(s)", "1 run(s) stopped for 'max_steps'"]


def test_review_flags_clean_run_and_thresholds_and_merged():
    from agentlab.trace import review_flags
    assert review_flags({"steps": 10, "blocked": 2, "errors": 1, "stopped_reason": "final"}) == []   # at, not above, limits
    assert review_flags({"steps": 0}) == []
    merged = {"steps": 20, "blocked": 0, "errors": 0, "stopped_reasons": {"final": 3, "loop_detected": 2, "unknown": 1}}
    assert review_flags(merged) == ["1 run(s) have no known stop reason", "2 run(s) stopped for 'loop_detected'"]
    assert review_flags({"steps": 10, "blocked": 3}, max_blocked_rate=0.5) == []


def test_audit_summary_survives_non_object_json_and_non_string_fields():
    """Regression: lines like 5, [1], null crashed with AttributeError and a dict/list action crashed
    with TypeError, although the docstring promises malformed lines are counted, not fatal."""
    from agentlab.trace import audit_summary, merge_audit_summaries
    text = "\n".join(['5', '[1, 2]', 'null', '"x"', 'not json',
                      '{"type": "step", "action": {"a": 1}}',
                      '{"type": "step", "action": ["x"], "blocked": true}',
                      '{"type": "step", "action": 7, "observation": "error: boom"}',
                      '{"type": "step", "action": "ok", "observation": "fine"}',
                      '{"type": "summary", "stopped_reason": {"x": 1}}'])
    s = audit_summary(text)
    assert s["malformed_lines"] == 5 and s["steps"] == 4
    assert s["actions"] == {"(invalid)": 3, "ok": 1} and s["blocked_actions"] == {"(invalid)": 1}
    assert s["errors"] == 1 and s["stopped_reason"] is None
    assert merge_audit_summaries([s])["stopped_reasons"] == {"unknown": 1}


def test_diff_audit_summaries_deltas_and_missing_keys():
    from agentlab.trace import diff_audit_summaries
    old = {"steps": 4, "blocked": 0, "errors": 1, "actions": {"lookup": 3, "refund": 1}, "blocked_actions": {},
           "stopped_reason": "final_answer"}
    new = {"steps": 5, "blocked": 1, "errors": 0, "actions": {"lookup": 3, "refund": 1, "flag": 1},
           "blocked_actions": {"refund": 1}, "stopped_reason": "max_steps"}
    out = diff_audit_summaries(old, new)
    assert (out["steps"], out["blocked"], out["errors"]) == (1, 1, -1)
    assert out["actions_changed"] == {"flag": 1}
    assert out["blocked_actions_changed"] == {"refund": 1}
    assert out["stopped_reason"] == {"old": "final_answer", "new": "max_steps"}
    assert old["actions"] == {"lookup": 3, "refund": 1}              # inputs untouched


def test_diff_audit_summaries_identical_and_empty():
    from agentlab.trace import diff_audit_summaries
    out = diff_audit_summaries({}, {})
    assert out == {"steps": 0, "blocked": 0, "errors": 0, "malformed_lines": 0,
                   "actions_changed": {}, "blocked_actions_changed": {}, "error_actions_changed": {},
                   "blocked_rate_change_pp": None, "error_rate_change_pp": None,
                   "stopped_reason": {"old": None, "new": None}}
    s = {"steps": 2, "actions": {"a": 2}}
    assert diff_audit_summaries(s, s)["actions_changed"] == {}


def test_audit_summary_does_not_infer_blocked_from_non_boolean_values():
    from agentlab.trace import audit_summary

    rows = ['{"type":"step","action":"lookup","blocked":"false"}',
            '{"type":"step","action":"lookup","blocked":0}',
            '{"type":"step","action":"lookup","blocked":false}']
    result = audit_summary("\n".join(rows))
    assert result["malformed_lines"] == 2 and result["blocked"] == 0
    assert result["steps"] == 1 and result["actions"] == {"lookup": 1}


def test_review_flags_reject_invalid_rate_thresholds():
    import pytest
    from agentlab.trace import review_flags

    for name in ("max_blocked_rate", "max_error_rate"):
        for value in (float("nan"), float("inf"), -0.1, 1.1, True, "0.5"):
            with pytest.raises(ValueError, match=name):
                review_flags({}, **{name: value})
    assert review_flags({"steps": 2, "errors": 1}, max_error_rate=0) == ["error rate 1/2 exceeds 0%"]


def test_audit_summary_flags_missing_and_unknown_record_types():
    from agentlab.trace import audit_summary, review_flags
    result = audit_summary('{}\n{"type":"stepp"}\n{"type":"step","action":"lookup","blocked":false}\n'
                           '{"type":"summary","stopped_reason":"final"}')
    assert result["malformed_lines"] == 2 and result["steps"] == 1
    assert result["stopped_reason"] == "final"
    assert review_flags(result) == ["2 malformed trace line(s)"]


def test_audit_summary_does_not_count_structured_observations_as_success():
    from agentlab.trace import audit_summary
    result = audit_summary('{"type":"step","action":"lookup","observation":{"status":"error"}}\n'
                           '{"type":"step","action":"lookup","observation":"error: unavailable"}\n'
                           '{"type":"step","action":"lookup","observation":null}')
    assert result["malformed_lines"] == 1 and result["steps"] == 2 and result["errors"] == 1


def test_audit_flags_declared_counts_that_do_not_match_records():
    from agentlab.trace import audit_summary
    result = audit_summary('{"type":"step","blocked":true}\n'
                           '{"type":"summary","step_count":2,"blocked_count":false}')
    assert (result["steps"], result["blocked"], result["malformed_lines"]) == (1, 1, 1)


def test_audit_excludes_steps_after_final_summary():
    from agentlab.trace import audit_summary
    result = audit_summary('{"type":"step","action":"lookup","blocked":false}\n'
                           '{"type":"summary","step_count":1,"blocked_count":0,"stopped_reason":"final"}\n'
                           '{"type":"step","action":"review","blocked":true}')
    assert result["actions"] == {"lookup": 1}
    assert result["blocked"] == 0 and result["malformed_lines"] == 1


def test_audit_diff_reports_errors_moving_between_actions_and_trace_quality():
    from agentlab.trace import diff_audit_summaries
    old = {"errors": 2, "error_actions": {"lookup": 2}, "malformed_lines": 1}
    new = {"errors": 2, "error_actions": {"review": 2}, "malformed_lines": 3}
    delta = diff_audit_summaries(old, new)
    assert delta["errors"] == 0
    assert delta["error_actions_changed"] == {"lookup": -2, "review": 2}
    assert delta["malformed_lines"] == 2


def test_audit_diff_compares_rates_when_trace_sizes_differ():
    from agentlab.trace import diff_audit_summaries
    result = diff_audit_summaries({"steps": 10, "errors": 2, "blocked": 1},
                                  {"steps": 20, "errors": 2, "blocked": 1})
    assert result["errors"] == 0 and result["blocked"] == 0
    assert result["error_rate_change_pp"] == -10.0 and result["blocked_rate_change_pp"] == -5.0


def test_review_flags_treat_unknown_stop_as_distinct_from_clean_stop():
    from agentlab.trace import audit_summary, review_flags
    step = '{"type":"step","action":"lookup"}'
    assert review_flags(audit_summary(step)) == ["1 run(s) have no known stop reason"]
    assert review_flags(audit_summary(step + '\n{"type":"summary","stopped_reason":"final"}')) == []


def test_audit_flags_incorrect_step_indexes_without_hiding_later_valid_steps():
    import json
    from agentlab.trace import audit_summary

    rows = [{'type': 'step', 'index': 0, 'action': 'first'},
            {'type': 'step', 'index': 0, 'action': 'duplicate'},
            {'type': 'step', 'index': '2', 'action': 'text_index'},
            {'type': 'step', 'index': False, 'action': 'bool_index'},
            {'type': 'step', 'index': 4, 'action': 'later'},
            {'type': 'summary', 'stopped_reason': 'final', 'step_count': 5}]
    out = audit_summary('\n'.join(json.dumps(row) for row in rows))
    assert out['steps'] == 2 and out['actions'] == {'first': 1, 'later': 1}
    assert out['malformed_lines'] == 4  # three step indexes and the unreconciled summary


def test_trace_keeps_previous_export_when_replacement_fails(tmp_path, monkeypatch):
    from pathlib import Path
    import pytest
    from agentlab.trace import audit_summary

    path = tmp_path / 'trace.jsonl'
    path.write_text('prior trace\n')

    def fail(self, target):
        assert target == path
        assert audit_summary(self.read_text())['malformed_lines'] == 0
        raise OSError('replacement failed')

    monkeypatch.setattr(Path, 'replace', fail)
    with pytest.raises(OSError, match='replacement failed'):
        write_jsonl(run_with_one_blocked_step(), path, redact=True)
    assert path.read_text() == 'prior trace\n' and list(tmp_path.iterdir()) == [path]


def test_health_trace_redaction_covers_batch_claim_ids_in_steps_and_summary(tmp_path):
    from agentlab.agent import AgentResult, Step
    from agentlab.redact import HEALTH_PATTERNS

    claim = 'CLM-61216-B02-000001'
    result = AgentResult(f'Synthetic claim {claim}', [Step('review', 'lookup', {'id': claim}, claim)], 'final')
    assert claim in to_jsonl(result, redact=True)  # health patterns stay opt-in
    text = write_jsonl(result, tmp_path / 'trace.jsonl', extra=HEALTH_PATTERNS).read_text()
    assert claim not in text and text.count('[CLAIM_ID]') == 3
    assert json.loads(text.splitlines()[-1])['stopped_reason'] == 'final'


def test_custom_redaction_does_not_rename_trace_schema_keys():
    from agentlab.trace import audit_summary

    # A caller's pattern can match words that happen to be schema keys, too.
    text = to_jsonl(run_with_one_blocked_step(), extra={'MATCH': r'\b(steps|answer|blocked|action)\b'})
    out = audit_summary(text)
    assert (out['steps'], out['blocked'], out['malformed_lines']) == (2, 1, 0)
    assert '[MATCH]' in json.loads(text.splitlines()[-1])['answer']


def test_whitespace_in_summary_stop_reason_is_not_treated_as_a_valid_reason():
    from agentlab.trace import audit_summary, review_flags

    for reason in ('  ', ' final '):
        text = '\n'.join((json.dumps({'type': 'step', 'action': 'lookup'}),
                          json.dumps({'type': 'summary', 'stopped_reason': reason})))
        summary = audit_summary(text)
        assert summary['stopped_reason'] is None
        assert review_flags(summary) == ['1 run(s) have no known stop reason']


def test_audit_action_labels_distinguish_invalid_from_missing():
    import json
    from agentlab.trace import audit_summary

    rows = [{"type": "step", "action": action, "blocked": True}
            for action in (False, 0, {}, [], " ", " review ", None, "", "review")]
    rows.append({"type": "step"})
    out = audit_summary("\n".join(map(json.dumps, rows)))
    assert out["steps"] == 10 and out["malformed_lines"] == 0
    assert out["actions"] == {"(invalid)": 6, "(none)": 3, "review": 1}
    assert out["blocked_actions"] == {"(invalid)": 6, "(none)": 2, "review": 1}


def test_live_stats_and_saved_trace_agree_on_action_buckets():
    from agentlab.agent import AgentResult, Step
    from agentlab.trace import audit_summary, stats

    result = AgentResult(None, [Step("", " review ", {}, "error: invalid action"),
                                Step("", "review", {}, "ok"),
                                Step("", "", {}, "error: no action")])
    live = stats(result)
    saved = audit_summary(to_jsonl(result))
    assert live["errors"] == saved["errors"] == 2
    assert {k: sum(v.values()) for k, v in live["per_tool"].items()} == saved["actions"]
    assert saved["actions"] == {"(invalid)": 1, "(none)": 1, "review": 1}


def test_review_flags_display_the_actual_fractional_policy_thresholds():
    from agentlab.trace import review_flags

    row = {"steps": 1000, "blocked": 206, "errors": 105, "stopped_reason": "final"}
    assert review_flags(row, max_blocked_rate=.2055, max_error_rate=.1045) == [
        "blocked rate 206/1000 exceeds 20.55%", "error rate 105/1000 exceeds 10.45%"]
    assert review_flags(row, max_blocked_rate=.206, max_error_rate=.105) == []


def test_review_flags_call_out_invalid_action_labels_without_calling_them_missing():
    from agentlab.trace import audit_summary, merge_audit_summaries, review_flags

    trace = '\n'.join([json.dumps({"type": "step", "action": False}),
                       json.dumps({"type": "step", "action": ""}),
                       json.dumps({"type": "summary", "stopped_reason": "final"})])
    single = audit_summary(trace)
    assert single["malformed_lines"] == 0
    assert review_flags(single) == ["1 step(s) have an invalid action label"]
    assert review_flags(merge_audit_summaries([single, single])) == ["2 step(s) have an invalid action label"]


def test_review_runs_exposes_high_rates_hidden_by_a_long_clean_run():
    from agentlab.trace import audit_summary, review_runs

    clean = audit_summary('\n'.join(['{"type":"step","action":"look_up_claim","observation":"ok"}'] * 40 +
                                    ['{"type":"summary","stopped_reason":"final"}']))
    short = audit_summary('{"type":"step","action":"look_up_claim","observation":"error: unavailable"}\n'
                          '{"type":"summary","stopped_reason":"final"}')
    assert review_runs([clean, short, clean]) == {
        "aggregate_flags": [], "flagged_runs": [{"run": 2, "flags": ["error rate 1/1 exceeds 10%"]}]}
    assert review_runs([clean, short], max_error_rate=1) == {"aggregate_flags": [], "flagged_runs": []}


def test_review_runs_identifies_empty_or_unreadable_trace_without_flagging_clean_zero_step_run():
    from agentlab.trace import audit_summary, review_runs

    clean = audit_summary('{"type":"summary","stopped_reason":"final"}')
    flags = review_runs([clean, audit_summary(''), audit_summary('partial record')])
    assert flags == {
        "aggregate_flags": ["1 malformed trace line(s)", "2 run(s) have no known stop reason"],
        "flagged_runs": [{"run": 2, "flags": ["1 run(s) have no known stop reason"]},
                         {"run": 3, "flags": ["1 malformed trace line(s)", "1 run(s) have no known stop reason"]}],
    }


def test_diff_merged_summaries_surfaces_stop_changes_even_with_identical_step_counts():
    from agentlab.trace import audit_summary, diff_audit_summaries, merge_audit_summaries

    def saved(reason):
        return audit_summary(json.dumps({'type': 'summary', 'stopped_reason': reason}))
    old = merge_audit_summaries([saved('final'), saved('max_steps')])
    new = merge_audit_summaries([saved('final'), saved('final'), saved(None)])
    diff = diff_audit_summaries(old, new)
    assert diff['steps'] == 0 and diff['runs'] == 1
    assert diff['stop_reasons_changed'] == {'final': 1, 'max_steps': -1, 'unknown': 1}
    assert diff_audit_summaries(old, old)['stop_reasons_changed'] == {}


def test_literal_tool_names_cannot_impersonate_missing_or_invalid_action_buckets():
    from agentlab.agent import AgentResult, Step
    from agentlab.trace import audit_summary, review_flags, stats

    names = ['', ' padded', '(none)', '(invalid)', 'tool:(none)', 'look_up_claim']
    result = AgentResult('done', [Step('', name, {}, 'ok') for name in names], 'final')
    saved = audit_summary(to_jsonl(result))
    assert set(saved['actions']) == {'(none)', '(invalid)', 'tool:(none)', 'tool:(invalid)', 'tool:tool:(none)', 'look_up_claim'}
    assert all(n == 1 for n in saved['actions'].values())
    assert set(stats(result)['per_tool']) == set(saved['actions'])
    assert review_flags(saved) == ['1 step(s) have an invalid action label']
