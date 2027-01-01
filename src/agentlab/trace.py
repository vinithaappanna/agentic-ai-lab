"""Audit-trail export for agent runs.

Every run produces a JSONL trace: one line per step (thought, action,
arguments, observation, whether the approval gate blocked it) plus a final
summary line. Regulated domains (healthcare, finance) need this record of
exactly what the agent did and what a human approved or denied.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile

from .agent import AgentResult
from .redact import redact_value


def to_dict(result: AgentResult, redact: bool = False, *, extra: dict[str, str] | None = None) -> dict:
    """A run as a plain dict: JSON-safe, ready to serialize or assert on.

    redact=True masks common identifiers in every text field. Supplying extra
    patterns turns on redaction and adds those patterns to the defaults.
    """
    payload = {
        "answer": result.answer,
        "stopped_reason": result.stopped_reason,
        "steps": [
            {
                "thought": step.thought,
                "action": step.action,
                "action_input": step.action_input,
                "observation": step.observation,
                "blocked": step.blocked,
            }
            for step in result.steps
        ],
    }
    if redact or extra is not None:
        # Schema keys are not user content. Nested action input keys still are.
        payload["answer"] = redact_value(payload["answer"], extra)
        payload["steps"] = [{key: redact_value(value, extra) for key, value in step.items()}
                            for step in payload["steps"]]
    return payload


def to_jsonl(result: AgentResult, redact: bool = False, *, extra: dict[str, str] | None = None) -> str:
    """One JSON object per step, then a summary line."""
    payload = to_dict(result, redact, extra=extra)
    lines = [json.dumps({"type": "step", "index": i, **step})
             for i, step in enumerate(payload["steps"])]
    lines.append(json.dumps({
        "type": "summary",
        "answer": payload["answer"],
        "stopped_reason": payload["stopped_reason"],
        "step_count": len(result.steps),
        "blocked_count": sum(1 for s in result.steps if s.blocked),
    }))
    return "\n".join(lines) + "\n"


def write_jsonl(result: AgentResult, path, redact: bool = False, *, extra: dict[str, str] | None = None) -> Path:
    """Replace `path` only after writing and closing a complete JSONL trace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = to_jsonl(result, redact, extra=extra)
    temp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", delete=False,
                                dir=path.parent, prefix=f".{path.name}-") as fh:
            temp = Path(fh.name)
            fh.write(payload)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return path


def _action_bucket(action: object) -> str:
    if action is None or action == "":
        return "(none)"
    if not isinstance(action, str) or not action.strip() or action != action.strip():
        return "(invalid)"
    # Escape literal action names that would otherwise collide with audit buckets.
    if action in ("(none)", "(invalid)") or action.startswith("tool:"):
        return "tool:" + action
    return action


def stats(result: AgentResult) -> dict:
    """Per-run usage summary for dashboards and alerts.

    Each step is counted once, as 'blocked' (a sensitive call stopped before running), 'errors'
    (the tool or validation returned an error observation) or 'ok'. Counts
    are per tool, plus totals. Only the observation prefix 'error' is used, so
    tools that return their own error-shaped data count as ok.
    """
    per_tool: dict[str, dict[str, int]] = {}
    for step in result.steps:
        row = per_tool.setdefault(_action_bucket(step.action), {"ok": 0, "errors": 0, "blocked": 0})
        if step.blocked:
            row["blocked"] += 1
        elif step.observation.startswith("error"):
            row["errors"] += 1
        else:
            row["ok"] += 1
    totals = {k: sum(r[k] for r in per_tool.values()) for k in ("ok", "errors", "blocked")}
    return {"steps": len(result.steps), "stopped_reason": result.stopped_reason,
            "per_tool": dict(sorted(per_tool.items())), **totals}


def blocked_breakdown(result: AgentResult) -> dict:
    """Split a run's blocked sensitive calls into those the approver refused and
    those stopped before the approver was asked (wrong arguments or a spent
    call budget), counted per tool. A reviewer reads these differently: the
    first is the policy at work, the second is the model sending calls that
    could not run."""
    out: dict[str, dict[str, int]] = {"approval_denied": {}, "stopped_before_approval": {}}
    for step in result.steps:
        if not step.blocked:
            continue
        name = _action_bucket(step.action)
        denied = step.observation.startswith(f"error: tool {step.action!r} is sensitive and approval was denied")
        group = out["approval_denied" if denied else "stopped_before_approval"]
        group[name] = group.get(name, 0) + 1
    return out


def _link(previous: str, line: str) -> str:
    return hashlib.sha256(f"{previous}\n{line}".encode("utf-8")).hexdigest()


def chain_head(jsonl_text: str) -> str:
    """A hash over every non-blank line of a trace, in order. Store it somewhere
    the trace's editor cannot write (a ticket, a separate log); a later
    mismatch means a line was changed, added, removed or moved. It says nothing
    about whether the trace was true when the hash was taken, and it is not a
    signature: anyone who can rewrite both can forge the pair."""
    head = ""
    for line in jsonl_text.splitlines():
        if line.strip():
            head = _link(head, line)
    return head


def trace_unchanged(jsonl_text: str, head: str) -> bool:
    """True when the trace still produces the stored chain head. An empty trace
    or an empty head is never accepted."""
    actual = chain_head(jsonl_text)
    return bool(actual) and isinstance(head, str) and hmac.compare_digest(actual.encode(), head.encode())


def audit_summary(jsonl_text: str) -> dict:
    """Read a trace written by to_jsonl back and summarize it for a reviewer:
    steps, how many the approval gate blocked, how many returned an error
    observation (same rule as stats: not blocked, observation starts with
    'error'), which actions ran, were blocked or errored, and how the run stopped. Malformed lines (bad JSON, or JSON that is not an
    object, a step with a non-boolean blocked flag or non-text observation other than null,
    a present step index that is not its zero-based position, an unknown record
    type, or a step following the final summary)
    are counted, not fatal; an invalid action label is filed under "(invalid)"
    without discarding the otherwise readable step. A missing, null, or empty
    action remains "(none)". Literal names that collide with these bucket
    names or begin with "tool:" get a reversible "tool:" prefix."""
    steps = blocked = errors = bad = 0
    error_actions: dict[str, int] = {}
    actions: dict[str, int] = {}
    blocked_actions: dict[str, int] = {}
    stopped = None
    declared = None
    step_position = 0
    for line in jsonl_text.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        if not isinstance(row, dict):       # valid JSON that is not an object (5, [], null, "x")
            bad += 1
            continue
        if row.get("type") == "step":
            if declared is not None:
                bad += 1
                continue
            expected_index = step_position
            step_position += 1
            # Older saved traces can omit the index. For an indexed trace,
            # compare with the position of the step record, not accepted steps.
            if "index" in row and (type(row["index"]) is not int or row["index"] != expected_index):
                bad += 1
                continue
            is_blocked = row.get("blocked", False)
            observation = row.get("observation")
            if not isinstance(is_blocked, bool) or (observation is not None and not isinstance(observation, str)):
                bad += 1
                continue
            steps += 1
            name = _action_bucket(row.get("action"))
            actions[name] = actions.get(name, 0) + 1
            if is_blocked:
                blocked += 1
                blocked_actions[name] = blocked_actions.get(name, 0) + 1
            elif (observation or "").startswith("error"):
                errors += 1
                error_actions[name] = error_actions.get(name, 0) + 1
        elif row.get("type") == "summary":
            if declared is not None:
                bad += 1
                continue
            declared = row
            reason = row.get("stopped_reason")
            stopped = reason if isinstance(reason, str) and reason.strip() and reason == reason.strip() else None
        else:
            bad += 1
    if declared is not None:
        for key, actual in (("step_count", steps), ("blocked_count", blocked)):
            if key in declared and (type(declared[key]) is not int or declared[key] != actual):
                bad += 1  # count the mismatched summary line once
                break
    return {"steps": steps, "blocked": blocked, "actions": dict(sorted(actions.items())),
            "blocked_actions": dict(sorted(blocked_actions.items())),
            "errors": errors, "error_actions": dict(sorted(error_actions.items())),
            "stopped_reason": stopped, "malformed_lines": bad}


def merge_audit_summaries(summaries: list[dict]) -> dict:
    """Combine several audit_summary results (one per run) into one overview:
    runs, summed steps, blocked, errors and malformed lines, summed per-action
    counts, and how many runs stopped for each reason (a missing reason counts
    as "unknown"). An empty list gives zeroes. Inputs are not modified."""
    out = {"runs": len(summaries), "steps": 0, "blocked": 0, "errors": 0, "malformed_lines": 0,
           "actions": {}, "blocked_actions": {}, "error_actions": {}, "stopped_reasons": {}}
    for s in summaries:
        for k in ("steps", "blocked", "errors", "malformed_lines"):
            out[k] += s.get(k, 0)
        for k in ("actions", "blocked_actions", "error_actions"):
            for name, n in (s.get(k) or {}).items():
                out[k][name] = out[k].get(name, 0) + n
        reason = s.get("stopped_reason") or "unknown"
        out["stopped_reasons"][reason] = out["stopped_reasons"].get(reason, 0) + 1
    for k in ("actions", "blocked_actions", "error_actions", "stopped_reasons"):
        out[k] = dict(sorted(out[k].items()))
    return out


def review_flags(summary: dict, max_blocked_rate: float = 0.2, max_error_rate: float = 0.1) -> list[str]:
    """Plain-language flags for a reviewer, from an audit_summary or
    merge_audit_summaries result. Flags a blocked-step rate above
    `max_blocked_rate`, an error rate above `max_error_rate`, malformed trace
    lines, invalid action labels, and stop reasons other than "final". A merged run with no known
    stop reason is flagged separately, as is a nonempty trace with no valid
    stop reason. Thresholds are
    illustrative starting points, not policy. No steps gives no rate flags."""
    for name, value in (("max_blocked_rate", max_blocked_rate), ("max_error_rate", max_error_rate)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be a number from 0 to 1")
    def percent(value):
        return format((Decimal(str(value)) * 100).normalize(), "f") + "%"

    flags: list[str] = []
    steps = summary.get("steps", 0)
    if steps:
        blocked, errors = summary.get("blocked", 0), summary.get("errors", 0)
        if blocked / steps > max_blocked_rate:
            flags.append(f"blocked rate {blocked}/{steps} exceeds {percent(max_blocked_rate)}")
        if errors / steps > max_error_rate:
            flags.append(f"error rate {errors}/{steps} exceeds {percent(max_error_rate)}")
    if summary.get("malformed_lines", 0):
        flags.append(f"{summary['malformed_lines']} malformed trace line(s)")
    invalid = (summary.get("actions") or {}).get("(invalid)", 0)
    if invalid:
        flags.append(f"{invalid} step(s) have an invalid action label")
    reasons = dict(summary.get("stopped_reasons") or {})
    if summary.get("stopped_reason"):
        reasons[summary["stopped_reason"]] = reasons.get(summary["stopped_reason"], 0) + 1
    unknown = reasons.get("unknown", 0)
    if steps and "stopped_reason" in summary and not summary["stopped_reason"]:
        unknown += 1
    if unknown:
        flags.append(f"{unknown} run(s) have no known stop reason")
    for reason, n in sorted(reasons.items()):
        if n and reason not in ("final", "unknown"):
            flags.append(f"{n} run(s) stopped for '{reason}'")
    return flags


def review_runs(summaries: list[dict], *, max_blocked_rate: float = 0.2,
                max_error_rate: float = 0.1) -> dict:
    """Return aggregate flags and one-based positions of separately flagged runs.

    A high error rate in a short run can be hidden by a long clean run when
    pooled. A listed run without a known stop is flagged even if no steps
    were readable. Neither view changes the underlying trace or policy.
    """
    thresholds = {"max_blocked_rate": max_blocked_rate, "max_error_rate": max_error_rate}
    aggregate = review_flags(merge_audit_summaries(summaries), **thresholds)
    flagged_runs = []
    for i, summary in enumerate(summaries, start=1):
        flags = review_flags(summary, **thresholds)
        if not summary.get("steps") and not summary.get("stopped_reason"):
            flags.append("1 run(s) have no known stop reason")
        if flags:
            flagged_runs.append({"run": i, "flags": flags})
    return {"aggregate_flags": aggregate, "flagged_runs": flagged_runs}


def diff_audit_summaries(old: dict, new: dict) -> dict:
    """Compare two audits or two merged audit summaries (before and
    after a policy change): the change in steps, blocked and errors, plus
    per-action call counts that changed (new minus old, zero changes omitted)
    and actions whose blocked or error counts changed. The malformed-line delta
    helps reviewers spot changes in trace quality. Missing counts are zero.
    Comparing merged summaries also reports the run count delta and how
    many more or fewer runs stopped for each reason.
    Shows what a policy or prompt change did to behavior; it does not say
    whether the change was right. Inputs are not modified."""
    def delta(k: str) -> dict:
        a, b = old.get(k) or {}, new.get(k) or {}
        d = {n: b.get(n, 0) - a.get(n, 0) for n in sorted(set(a) | set(b))}
        return {n: v for n, v in d.items() if v}
    def rate_change(key):
        if not old.get("steps") or not new.get("steps"):
            return None
        return round(100 * (new.get(key, 0) / new["steps"] - old.get(key, 0) / old["steps"]), 4)

    out = {"steps": new.get("steps", 0) - old.get("steps", 0),
            "blocked": new.get("blocked", 0) - old.get("blocked", 0),
            "errors": new.get("errors", 0) - old.get("errors", 0),
            "malformed_lines": new.get("malformed_lines", 0) - old.get("malformed_lines", 0),
            "actions_changed": delta("actions"), "blocked_actions_changed": delta("blocked_actions"),
            "error_actions_changed": delta("error_actions"),
            "blocked_rate_change_pp": rate_change("blocked"),
            "error_rate_change_pp": rate_change("errors"),
            "stopped_reason": {"old": old.get("stopped_reason"), "new": new.get("stopped_reason")}}
    if "stopped_reasons" in old and "stopped_reasons" in new:
        out["runs"] = new.get("runs", 0) - old.get("runs", 0)
        out["stop_reasons_changed"] = delta("stopped_reasons")
    return out
