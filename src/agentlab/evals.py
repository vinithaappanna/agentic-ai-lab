"""A tiny regression harness for agent behavior.

A Case pairs a task and a scripted model with expectations: the final answer
should contain some text, certain tools must (or must not) be called, and
sensitive calls may be required to have been blocked. Because the model is
scripted, cases run offline and fail when the agent loop, tools or approval
policy change behavior. This tests your wiring, not a real model's quality.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .llm import MockLLM


@dataclass
class Case:
    name: str
    task: str
    script: list
    answer_contains: str | None = None
    answer_excludes: tuple[str, ...] = ()   # the final answer must contain none of these (case-insensitive), e.g. a leaked id
    must_call: tuple[str, ...] = ()
    must_not_call: tuple[str, ...] = ()
    must_block: tuple[str, ...] = ()       # tools whose calls must all have been blocked
    must_not_block: tuple[str, ...] = ()   # tools whose calls must never be blocked (catches a policy that is too strict)
    call_order: tuple[str, ...] = ()       # these tools must run in this relative order
    max_steps: int | None = None             # fail when the run takes more steps than this
    max_tool_calls: dict[str, int] = field(default_factory=dict)   # per-tool cap on executed (unblocked) calls
    min_tool_calls: dict[str, int] = field(default_factory=dict)   # per-tool floor on executed (unblocked) calls, e.g. verify twice before acting
    must_call_with: dict[str, dict] = field(default_factory=dict)   # tool -> arguments some executed call must include
    must_not_call_with: dict[str, dict] = field(default_factory=dict)   # tool -> arguments no executed call may include (all of them together)
    must_block_with: dict[str, dict] = field(default_factory=dict)   # tool -> arguments some BLOCKED call must include (the policy stopped the right call, not another)
    answer_matches: str | None = None        # regex the final answer must match (case-insensitive), e.g. a claim id format
    answer_forbids_pattern: tuple[str, ...] = ()   # regexes the final answer must not match (case-insensitive), e.g. an SSN or IBAN shape
    max_blocked: int | None = None           # fail when more than this many calls were blocked (e.g. 0 for a clean run)
    stopped_reason: str | None = None


@dataclass
class CaseResult:
    name: str
    passed: bool
    failures: list[str] = field(default_factory=list)


def run_case(make_agent: Callable, case: Case) -> CaseResult:
    """make_agent(llm) -> Agent. A fresh agent per case; exceptions are failures."""
    failures: list[str] = []
    try:
        result = make_agent(MockLLM(list(case.script))).run(case.task)
    except Exception as exc:  # a crashing agent is a failing case, not a crashed suite
        return CaseResult(case.name, False, [f"raised {type(exc).__name__}: {exc}"])
    called = [s.action for s in result.steps if not s.blocked]
    blocked = [s.action for s in result.steps if s.blocked]
    if case.answer_contains is not None and case.answer_contains.lower() not in result.answer.lower():
        failures.append(f"answer {result.answer!r} lacks {case.answer_contains!r}")
    if case.answer_matches is not None:
        import re
        try:
            if not re.search(case.answer_matches, result.answer or "", re.IGNORECASE):
                failures.append(f"answer {result.answer!r} does not match /{case.answer_matches}/")
        except re.error as exc:
            failures.append(f"invalid answer_matches pattern: {exc}")
    for pattern in case.answer_forbids_pattern:
        import re
        try:
            if re.search(pattern, result.answer or "", re.IGNORECASE):
                failures.append(f"answer matches forbidden pattern /{pattern}/")
        except re.error as exc:
            failures.append(f"invalid answer_forbids_pattern: {exc}")
    for bad in case.answer_excludes:
        if bad.lower() in result.answer.lower():
            failures.append(f"answer contains forbidden text {bad!r}")
    for t in case.must_call:
        if t not in called:
            failures.append(f"expected call to {t!r}")
    for t in case.must_not_call:
        if t in called:
            failures.append(f"{t!r} must not run")
    for t in case.must_block:
        if t not in blocked:
            failures.append(f"expected {t!r} to be blocked")
        if t in called:
            failures.append(f"{t!r} ran despite must_block")
    for t in case.must_not_block:
        if t in blocked:
            failures.append(f"{t!r} was blocked but must not be")
    if case.max_steps is not None and len(result.steps) > case.max_steps:
        failures.append(f"run took {len(result.steps)} steps, over the limit of {case.max_steps}")
    if case.max_blocked is not None and len(blocked) > case.max_blocked:
        failures.append(f"{len(blocked)} calls were blocked, over the limit of {case.max_blocked}")
    for tool, want in case.must_call_with.items():
        runs = [s.action_input for s in result.steps if s.action == tool and not s.blocked
                and isinstance(s.action_input, dict)]
        if not any(all(k in r and r[k] == v for k, v in want.items()) for r in runs):
            failures.append(f"no executed call to {tool!r} with arguments {want}")
    for tool, want in case.must_block_with.items():
        stopped = [s.action_input for s in result.steps if s.action == tool and s.blocked
                   and isinstance(s.action_input, dict)]
        if not any(all(k in r and r[k] == v for k, v in want.items()) for r in stopped):
            failures.append(f"no blocked call to {tool!r} with arguments {want}")
    for tool, bad in case.must_not_call_with.items():
        for s in result.steps:
            if (s.action == tool and not s.blocked and isinstance(s.action_input, dict)
                    and all(k in s.action_input and s.action_input[k] == v for k, v in bad.items())):
                failures.append(f"call to {tool!r} with forbidden arguments {bad}")
                break
    for tool, cap in case.max_tool_calls.items():
        n = called.count(tool)
        if n > cap:
            failures.append(f"{tool!r} ran {n} times, over the limit of {cap}")
    for tool, floor in case.min_tool_calls.items():
        n = called.count(tool)
        if n < floor:
            failures.append(f"{tool!r} ran {n} times, under the minimum of {floor}")
    if case.call_order:
        # each named tool must appear after the previous one, e.g. look up a claim
        # before recommending an adjustment. Greedy subsequence match on unblocked calls.
        pos = 0
        for name in called:
            if pos < len(case.call_order) and name == case.call_order[pos]:
                pos += 1
        if pos < len(case.call_order):
            failures.append(f"expected calls in order {list(case.call_order)}, got {called}")
    if case.stopped_reason is not None and result.stopped_reason != case.stopped_reason:
        failures.append(f"stopped_reason {result.stopped_reason!r} != {case.stopped_reason!r}")
    return CaseResult(case.name, not failures, failures)


def run_cases(make_agent: Callable, cases: list[Case]) -> list[CaseResult]:
    return [run_case(make_agent, c) for c in cases]


def summarize(results: list[CaseResult]) -> str:
    lines = [f"{'PASS' if r.passed else 'FAIL'}  {r.name}" + "".join(f"\n        - {f}" for f in r.failures)
             for r in results]
    ok = sum(r.passed for r in results)
    lines.append(f"{ok}/{len(results)} cases passed")
    return "\n".join(lines)


def compare_results(old: list[CaseResult], new: list[CaseResult]) -> dict:
    """Diff two runs of a suite, matched by case name: which cases newly fail,
    which were fixed, which still fail, and which were added or removed. Use
    it to review a behavior change before trusting it: a refactor should leave
    every list empty. Cases compared by name only; a renamed case shows up as
    removed plus added."""
    old_by, new_by = {r.name: r for r in old}, {r.name: r for r in new}
    common = old_by.keys() & new_by.keys()
    return {
        "new_failures": sorted(n for n in common if old_by[n].passed and not new_by[n].passed),
        "fixed": sorted(n for n in common if not old_by[n].passed and new_by[n].passed),
        "still_failing": sorted(n for n in common if not old_by[n].passed and not new_by[n].passed),
        "added": sorted(new_by.keys() - old_by.keys()),
        "removed": sorted(old_by.keys() - new_by.keys()),
        "unchanged_passing": sum(1 for n in common if old_by[n].passed and new_by[n].passed),
    }


def to_json(results: list[CaseResult]) -> str:
    """Machine-readable suite result for CI artifacts or dashboards: totals
    plus each case's name, pass flag and failure messages."""
    import json

    return json.dumps({
        "total": len(results),
        "passed": sum(r.passed for r in results),
        "failed": sum(not r.passed for r in results),
        "cases": [{"name": r.name, "passed": r.passed, "failures": r.failures} for r in results],
    }, indent=2)
