"""Composable, declarative approvers for sensitive tool calls.

Each rule is a callable (tool_name, arguments) -> bool. `all_of` allows a call
only if every rule allows it; `any_of` if at least one does. Everything fails
closed: a rule that raises, or a missing/non-numeric argument, means deny.
Rules are illustrative building blocks, not compliance logic. Use synthetic
data only.
"""
from __future__ import annotations

import datetime as dt
import math
from decimal import Decimal, localcontext
from typing import Callable

Rule = Callable[[str, dict], bool]


class UnsupportedComposition(RuntimeError):
    """A stateful rule (one that spends a budget) was called outside
    all_of / any_of / audited. Raised instead of guessing, because a wrapper
    that cannot tell "this rule allowed" from "the whole decision allowed"
    could spend budget on a call that is then denied. It is never swallowed
    by all_of / any_of (which otherwise treat a raising rule as deny)."""


def _plan(rule: Rule, name: str, args: dict):
    """Evaluate a rule without side effects. Returns a list of commit
    callables when the rule allows (empty for stateless rules) or None when it
    denies. Stateful rules and the composites expose `_plan`; plain rules are
    called directly. A plain rule that raises denies."""
    planner = getattr(rule, "_plan", None)
    if planner is not None:
        return planner(name, args)
    try:
        return [] if rule(name, args) else None
    except UnsupportedComposition:
        raise
    except Exception:
        return None


def _with_plan(planner: Callable) -> Callable[[Rule], Rule]:
    def attach(fn: Rule) -> Rule:
        fn._plan = planner          # type: ignore[attr-defined]
        return fn
    return attach


def _run_plan(planner: Callable, name: str, args: dict) -> bool:
    commits = planner(name, args)
    if commits is None:
        return False
    for c in commits:               # budgets are spent only now, after the whole decision allowed
        c()
    return True


def denying_rules(rules: dict[str, Rule], name: str, args: dict) -> list[str]:
    """Labels of the rules that would deny this call, each checked on its own,
    to explain a denial: denying_rules({"tool": allow_tools("refund"), "cap":
    max_amount("amount", 100)}, "refund", {"amount": 500}) returns ["cap"].
    Nothing is spent from any budget rule. A rule that raises counts as
    denying. For the rules of an all_of; it does not describe any_of branches."""
    return [label for label, rule in rules.items() if _plan(rule, name, dict(args)) is None]


def allow_tools(*names: str) -> Rule:
    """Allow only the named tools."""
    allowed = set(names)
    return lambda name, args: name in allowed


def _finite_number(value) -> bool:
    return ((isinstance(value, int) and not isinstance(value, bool))
            or (isinstance(value, float) and math.isfinite(value)))


def max_amount(field: str, limit: float, tools: tuple[str, ...] | None = None) -> Rule:
    """Allow calls whose numeric `field` is at most `limit`. Applies to the
    named tools only (others pass); a missing or non-numeric value is denied."""
    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        value = args.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        return value <= limit
    return rule


def require_text(field: str, needle: str) -> Rule:
    """Require literal text in a string argument, ignoring case.

    This checks wording, not whether the reason is accurate or sufficient.
    """
    if not isinstance(needle, str) or not needle.strip():
        raise ValueError("needle must be non-blank text")
    target = needle.casefold()

    def rule(name: str, args: dict) -> bool:
        value = args.get(field)
        return isinstance(value, str) and target in value.casefold()
    return rule


def all_of(*rules: Rule) -> Rule:
    def planner(name: str, args: dict):
        commits: list = []
        for r in rules:
            sub = _plan(r, name, args)
            if sub is None:
                return None          # one denial denies the call and spends nothing
            commits.extend(sub)
        return commits

    return _with_plan(planner)(lambda name, args: _run_plan(planner, name, args))


def any_of(*rules: Rule) -> Rule:
    def planner(name: str, args: dict):
        for r in rules:
            sub = _plan(r, name, args)
            if sub is not None:
                return sub           # only the winning branch spends budget
        return None

    return _with_plan(planner)(lambda name, args: _run_plan(planner, name, args))


def audited(rule: Rule, log: list) -> Rule:
    """Wrap a rule so each decision is appended to `log` as a dict. Inside a
    composite, the logged decision is this rule's own, made before the whole
    composite has decided."""
    def planner(name: str, args: dict):
        sub = _plan(rule, name, args)
        log.append({"tool": name, "arguments": dict(args), "allowed": sub is not None})
        return sub

    return _with_plan(planner)(lambda name, args: _run_plan(planner, name, args))


def _money_add(a, b):
    """Add as decimals of the printed values: binary floats make 0.1 + 0.2
    exceed a 0.3 cap. Integer-only totals stay integers."""
    if isinstance(a, int) and isinstance(b, int):
        return a + b
    with localcontext() as ctx:
        ctx.prec = 700
        return float(Decimal(str(a)) + Decimal(str(b)))


def cumulative_cap(field: str, limit: float, tools: tuple[str, ...] | None = None) -> Rule:
    """Stateful rule: allow a call only while the running total of numeric
    `field` across approved calls stays within `limit` (a per-run budget on
    top of a per-call `max_amount`). Create one per run. Budget is spent only
    when the WHOLE decision allows, so placement inside all_of / any_of /
    audited does not matter: a call denied by another rule, an any_of branch
    that loses, or a failure after the cap consumes nothing. Missing,
    non-numeric, non-finite or negative values are denied. The limit must be
    finite and nonnegative. Calling the rule directly (or
    through a wrapper that is not all_of / any_of / audited) raises
    UnsupportedComposition rather than risking a wrong spend. Running total:
    `rule.state["spent"]`. Illustrative; nothing here moves money."""
    if not _finite_number(limit) or limit < 0:
        raise ValueError("cumulative_cap limit must be a finite nonnegative number")
    state = {"spent": 0}

    def planner(name: str, args: dict):
        if tools is not None and name not in tools:
            return []
        value = args.get(field)
        if not _finite_number(value) or value < 0 or value > limit:
            return None
        try:
            after = _money_add(state["spent"], value)
        except OverflowError:
            return None
        if not _finite_number(after) or after > limit:
            return None

        def commit(v=value):
            state["spent"] = _money_add(state["spent"], v)
        return [commit]

    def rule(name: str, args: dict) -> bool:
        raise UnsupportedComposition(
            "cumulative_cap must be used inside all_of / any_of / audited; "
            "wrap it as all_of(cumulative_cap(...)) to use it on its own")

    rule.state = state              # type: ignore[attr-defined]
    return _with_plan(planner)(rule)


def cumulative_per_record(field: str, key_field: str, ceilings: dict, tools: tuple[str, ...] | None = None) -> Rule:
    """Stateful rule for part payments: allow a call only while the running
    total of numeric `field` for its `key_field` record stays within that
    record's ceiling, taken from a table your code supplies (copied when the
    rule is built). Totals are per rule instance, so they cover one run unless
    you keep the rule; they are not read from a ledger. An amount is spent only
    when the whole decision allows. An unknown, missing or non-string key and a
    missing, bool, non-numeric, non-finite or negative amount are denied. Use
    inside all_of / any_of / audited. Running totals: `rule.state`.
    Illustrative; nothing here moves money."""
    table = dict(ceilings)
    if not all(isinstance(k, str) and k and _finite_number(v) and v >= 0 for k, v in table.items()):
        raise ValueError("ceilings must map non-empty strings to finite non-negative numbers")
    state: dict = {}

    def planner(name: str, args: dict):
        if tools is not None and name not in tools:
            return []
        value, key = args.get(field), args.get(key_field)
        if not (_finite_number(value) and isinstance(key, str) and key in table) or value < 0 or value > table[key]:
            return None
        if _money_add(state.get(key, 0), value) > table[key]:
            return None

        def commit(k=key, v=value):
            state[k] = _money_add(state.get(k, 0), v)
        return [commit]

    def rule(name: str, args: dict) -> bool:
        raise UnsupportedComposition(
            "cumulative_per_record must be used inside all_of / any_of / audited; "
            "wrap it as all_of(cumulative_per_record(...)) to use it on its own")

    rule.state = state              # type: ignore[attr-defined]
    return _with_plan(planner)(rule)


def no_repeat(field: str, tools: tuple[str, ...] | None = None) -> Rule:
    """Stateful duplicate guard: deny a call whose `field` value (an invoice or
    claim id, say) was already used by an approved call in this run. Create one
    per run. Like cumulative_cap, a value is remembered only when the WHOLE
    decision allows, so a call denied by another rule can be retried with the
    same id. Applies to the named tools only. A missing field, a bool, a blank or
    whitespace-only string, or a value that is not a string or integer is denied. Strings compare exactly
    (case-sensitive), so "INV-1" and "inv-1" count as different ids: normalise
    ids before the call if that matters. Calling the rule directly raises
    UnsupportedComposition. Seen values: `rule.state["seen"]`. Illustrative
    duplicate-payment style check; nothing here moves money."""
    state = {"seen": set()}

    def planner(name: str, args: dict):
        if tools is not None and name not in tools:
            return []
        value = args.get(field)
        if isinstance(value, bool) or not isinstance(value, (str, int)) or (isinstance(value, str) and not value.strip()):
            return None                 # blank or whitespace-only ids are denied: they identify nothing
        if value in state["seen"]:
            return None

        def commit(v=value):
            state["seen"].add(v)
        return [commit]

    def rule(name: str, args: dict) -> bool:
        raise UnsupportedComposition(
            "no_repeat must be used inside all_of / any_of / audited; "
            "wrap it as all_of(no_repeat(...)) to use it on its own")

    rule.state = state              # type: ignore[attr-defined]
    return _with_plan(planner)(rule)


def max_per_value(field: str, limit: int, tools: tuple[str, ...] | None = None) -> Rule:
    """Stateful per-key call cap: allow at most `limit` approved calls for each
    distinct value of `field` (for example two adjustments per claim id in one
    run). `no_repeat` is the limit=1 case. Create one per run. A count is spent
    only when the WHOLE decision allows, so placement inside all_of / any_of /
    audited does not matter. Applies to the named tools only. A missing field, a
    bool, a blank or whitespace-only string, or a value that is not a string or integer is denied; strings compare
    exactly. `limit` must be a positive integer (ValueError otherwise). Calling
    the rule directly raises UnsupportedComposition. Counts per value:
    `rule.state["counts"]`. Illustrative; nothing here moves money."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    state = {"counts": {}}

    def planner(name: str, args: dict):
        if tools is not None and name not in tools:
            return []
        value = args.get(field)
        if isinstance(value, bool) or not isinstance(value, (str, int)) or (isinstance(value, str) and not value.strip()):
            return None                 # blank or whitespace-only ids are denied: they identify nothing
        if state["counts"].get(value, 0) >= limit:
            return None

        def commit(v=value):
            state["counts"][v] = state["counts"].get(v, 0) + 1
        return [commit]

    def rule(name: str, args: dict) -> bool:
        raise UnsupportedComposition(
            "max_per_value must be used inside all_of / any_of / audited; "
            "wrap it as all_of(max_per_value(...)) to use it on its own")

    rule.state = state              # type: ignore[attr-defined]
    return _with_plan(planner)(rule)


def require_fields(*fields: str, tools: tuple[str, ...] | None = None) -> Rule:
    """Deny calls missing any of the named arguments, or with an empty string
    value. Useful for regulated tools that must always carry an id or a reason,
    e.g. require_fields("claim_id", "reason"). Applies to the named tools only
    (others pass)."""
    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        return all(args.get(f) not in (None, "") for f in fields)
    return rule


def max_calls(limit: int, tools: tuple[str, ...] | None = None) -> Rule:
    """Stateful rule: allow at most `limit` approved calls per run (a call
    count, complementing the amount-based `cumulative_cap`). Create one per
    run. Like cumulative_cap it is composition-safe: a call is counted only
    when the WHOLE decision allows, and calling it outside all_of / any_of /
    audited raises UnsupportedComposition. Applies to the named tools only
    (others pass and are not counted). Count: `rule.state["calls"]`."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer")
    state = {"calls": 0}

    def planner(name: str, args: dict):
        if tools is not None and name not in tools:
            return []
        if state["calls"] + 1 > limit:
            return None

        def commit():
            state["calls"] += 1
        return [commit]

    def rule(name: str, args: dict) -> bool:
        raise UnsupportedComposition(
            "max_calls must be used inside all_of / any_of / audited; "
            "wrap it as all_of(max_calls(...)) to use it on its own")

    rule.state = state              # type: ignore[attr-defined]
    return _with_plan(planner)(rule)


def forbid_pattern(field: str, pattern: str, tools: tuple[str, ...] | None = None) -> Rule:
    """Deny calls whose string `field` matches the regex `pattern` anywhere,
    e.g. keep an SSN-shaped value out of a free-text note:
    forbid_pattern("note", r"\\b\\d{3}-\\d{2}-\\d{4}\\b"). Applies to the named tools only
    (others pass). A missing field passes (use require_fields to demand it);
    a non-string value is denied, since it cannot be checked. Illustrative
    guardrail, not DLP."""
    import re
    rx = re.compile(pattern)

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        if field not in args:
            return True
        value = args[field]
        return isinstance(value, str) and rx.search(value) is None
    return rule


def one_of(field: str, allowed: tuple, tools: tuple[str, ...] | None = None) -> Rule:
    """Allow calls whose `field` equals one of the `allowed` values, e.g. only
    approved claim actions: one_of("action", ("review", "escalate")). Applies to
    the named tools only (others pass). A missing field is denied. Strings
    compare exactly (case-sensitive) and an unhashable value is denied, so a
    list or dict cannot slip through. Illustrative guardrail."""
    options = tuple(allowed)

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        if field not in args:
            return False
        value = args[field]
        return any(type(value) is type(o) and value == o for o in options)
    return rule


def two_approvers(field: str, above: float, key_field: str, approvals: dict,
                  tools: tuple[str, ...] | None = None, requesters: dict | None = None) -> Rule:
    """Allow a call whose numeric `field` is above `above` only when the record
    named by `key_field` has at least two different approvers on file, from a
    table your code supplies (copied when the rule is built). Approvers named in
    the call's own arguments are ignored, since the model writes those. Names
    are compared ignoring case and outer spaces. A missing, bool, non-numeric,
    non-finite or negative amount is denied. With `requesters` (record ->
    who asked, also from your code), the requester's own approval does not
    count, and a record with no known requester is denied above the line. It
    does not check who the approvers are or their authority. Illustrative
    guardrail."""
    table = {k: {n.strip().casefold() for n in names if isinstance(n, str) and n.strip()}
             for k, names in approvals.items()}
    if requesters is not None:
        asked = {k: v.strip().casefold() for k, v in requesters.items() if isinstance(v, str) and v.strip()}
        table = {k: names - {asked[k]} for k, names in table.items() if k in asked}

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        value = args.get(field)
        if not _finite_number(value) or value < 0:
            return False
        if value <= above:
            return True
        key = args.get(key_field)
        return isinstance(key, str) and len(table.get(key, ())) >= 2
    return rule


def matches_record(field: str, key_field: str, on_file: dict, tools: tuple[str, ...] | None = None) -> Rule:
    """Allow a call only when `field` equals the value already on file for its
    `key_field` record, e.g. a payee account must be the one held for that
    vendor: matches_record("account", "vendor_id", {"V-1": "ACCT-001"}). The
    table is copied when the rule is built. Both must be non-empty strings and
    compare exactly; an unknown or missing key or value is denied. It cannot
    tell whether the on-file value is itself right, so protect that table.
    Illustrative guardrail."""
    table = dict(on_file)
    if not all(isinstance(x, str) and x for pair in table.items() for x in pair):
        raise ValueError("on_file must map non-empty strings to non-empty strings")

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        value, key = args.get(field), args.get(key_field)
        return isinstance(key, str) and isinstance(value, str) and table.get(key) == value
    return rule


def none_of(field: str, denied: tuple, tools: tuple[str, ...] | None = None) -> Rule:
    """Deny calls whose `field` equals any of the `denied` values (exact,
    type-aware match), e.g. none_of("action", ("delete", "close_account")).
    Applies to the named tools only (others pass). A missing field passes (use
    require_fields to demand it). An unhashable value such as a list cannot
    equal a listed scalar and passes, so pair with one_of for an allowlist.
    Illustrative guardrail."""
    blocked = tuple(denied)

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        if field not in args:
            return True
        value = args[field]
        return not any(type(value) is type(b) and value == b for b in blocked)
    return rule


def amount_between(field: str, low: float, high: float, tools: tuple[str, ...] | None = None,
                   low_exclusive: bool = False) -> Rule:
    """Allow calls whose numeric `field` lies in [low, high] (set
    low_exclusive=True to require value > low, e.g. a refund must be above 0).
    Note max_amount alone lets negative and zero amounts through; use this to
    close that gap. NaN, bool and non-numeric values are denied, as is a
    missing field. Applies to the named tools only (others pass). Both bounds must be finite (a ValueError
    otherwise), so +inf and -inf are always denied. Illustrative
    guardrail."""
    if not (_finite_number(low) and _finite_number(high)):
        raise ValueError("low and high must be finite numbers")     # an infinite bound would make the range one-sided
    if low > high:
        raise ValueError("low must not exceed high")

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        v = args.get(field)
        if not _finite_number(v):
            return False
        return (v > low if low_exclusive else v >= low) and v <= high
    return rule


def at_most_field(field: str, ceiling_field: str, tools: tuple[str, ...] | None = None) -> Rule:
    """Allow only when numeric `field` is not above numeric `ceiling_field` in the
    same call, e.g. at_most_field("payment_amount", "po_amount") or
    at_most_field("units_requested", "units_authorized"). Missing, bool,
    non-numeric, non-finite or negative values are denied. Applies to the named
    tools only (others pass). It only compares the two values it is given: fill
    the ceiling from a trusted record in your own code, because a model that
    writes both can satisfy the rule with any amount. Illustrative guardrail."""
    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        value, ceiling = args.get(field), args.get(ceiling_field)
        if not (_finite_number(value) and _finite_number(ceiling)):
            return False
        return 0 <= value <= ceiling
    return rule


def at_most_record(field: str, key_field: str, ceilings: dict, tools: tuple[str, ...] | None = None) -> Rule:
    """Like at_most_field, but the ceiling comes from a table your code supplies,
    looked up by the call's `key_field` (a purchase order or authorization id),
    so a ceiling written by the model is never read. An unknown, missing or
    non-string key is denied, as is a missing, bool, non-numeric, non-finite or
    negative value. The table is copied when the rule is built and every ceiling
    must be a finite non-negative number. It checks one call at a time: pair it
    with cumulative_cap or no_repeat so the same record cannot be paid twice.
    Illustrative guardrail."""
    table = dict(ceilings)
    if not all(isinstance(k, str) and k and _finite_number(v) and v >= 0 for k, v in table.items()):
        raise ValueError("ceilings must map non-empty strings to finite non-negative numbers")

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        value, key = args.get(field), args.get(key_field)
        if not (_finite_number(value) and isinstance(key, str) and key in table):
            return False
        return 0 <= value <= table[key]
    return rule


def different_fields(a: str, b: str, tools: tuple[str, ...] | None = None) -> Rule:
    """Separation of duties: allow only when fields `a` and `b` are both
    present, non-empty strings and differ after trimming and case folding, e.g.
    different_fields("requested_by", "approved_by") so nobody approves their own
    claim adjustment. Applies to the named tools only (others pass). Missing,
    empty or non-string values are denied. Illustrative control, not compliance
    logic."""
    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        x, y = args.get(a), args.get(b)
        if not isinstance(x, str) or not isinstance(y, str):
            return False
        x, y = x.strip().casefold(), y.strip().casefold()
        return bool(x) and bool(y) and x != y
    return rule


def second_approver_above(field: str, threshold: float, approver_field: str = "second_approver",
                          by_field: str = "approved_by", tools: tuple[str, ...] | None = None,
                          requester_field: str | None = None) -> Rule:
    """Dual control for large amounts: a call with `field` at or below
    `threshold` passes; above it, `approver_field` must be a non-empty string
    that differs (trimmed, case-folded) from `by_field`, e.g. a claim
    adjustment over 1000 needs a second person besides the first approver.
    The threshold must be finite. A missing or non-finite amount is denied, and a missing
    first approver above the threshold is denied. With `requester_field`, a
    call above the threshold is also denied when the requester is missing or is
    either approver. Applies to the named tools only (others pass). Names are
    compared as text, not verified identities. Illustrative control, not
    compliance logic."""
    if not _finite_number(threshold):
        raise ValueError("second_approver_above threshold must be a finite number")

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        amount = args.get(field)
        if not _finite_number(amount):
            return False
        if amount <= threshold:
            return True
        first, second = args.get(by_field), args.get(approver_field)
        if not isinstance(first, str) or not isinstance(second, str):
            return False
        first, second = first.strip().casefold(), second.strip().casefold()
        if not (first and second and first != second):
            return False
        if requester_field is None:
            return True
        requester = args.get(requester_field)
        if not isinstance(requester, str):
            return False
        requester = requester.strip().casefold()
        return bool(requester) and requester not in (first, second)
    return rule


def dates_in_order(start_field: str, end_field: str, tools: tuple[str, ...] | None = None) -> Rule:
    """Allow only when both fields are YYYY-MM-DD calendar dates and the start
    is not after the end, e.g. dates_in_order("admit_date", "discharge_date")
    or dates_in_order("service_date", "submit_date"). Same-day is allowed.
    Applies to the named tools only (others pass). Missing values, other date
    formats, datetimes and impossible dates are denied. It checks order only,
    not whether either date is true. Illustrative control, not compliance logic."""
    def parse(value):
        if not isinstance(value, str):
            return None
        try:
            day = dt.date.fromisoformat(value)
        except ValueError:
            return None
        return day if day.isoformat() == value else None

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        start, end = parse(args.get(start_field)), parse(args.get(end_field))
        return start is not None and end is not None and start <= end
    return rule


def date_within(field: str, as_of: dt.date, max_days: int, tools: tuple[str, ...] | None = None) -> Rule:
    """Allow only when `field` is a YYYY-MM-DD date that is not after `as_of`
    and not more than `max_days` days before it, e.g. a claim tool that should
    refuse a future service date or one older than a filing window:
    date_within("service_date", dt.date(2026, 12, 28), 365). `as_of` is passed
    in rather than read from the clock, so a decision can be replayed. Both
    ends are inclusive. Anything that is not such a date is denied. The window
    is a parameter, not any payer's filing rule."""
    if not isinstance(as_of, dt.date) or isinstance(as_of, dt.datetime):
        raise ValueError("as_of must be a date")
    if not isinstance(max_days, int) or isinstance(max_days, bool) or max_days < 0:
        raise ValueError("max_days must be a non-negative integer")

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        value = args.get(field)
        if not isinstance(value, str):
            return False
        try:
            day = dt.date.fromisoformat(value)
        except ValueError:
            return False
        return day.isoformat() == value and 0 <= (as_of - day).days <= max_days
    return rule


def require_when(field: str, values: tuple, *required: str,
                 tools: tuple[str, ...] | None = None) -> Rule:
    """Conditional requirement: when `field` equals one of `values`, every
    argument in `required` must be present and non-blank, e.g.
    require_when("procedure_code", ("27447", "29881"), "prior_auth_id") makes a
    call for those codes carry a prior authorization id. A call whose `field`
    holds some other value passes. A missing `field` is denied, because the
    rule cannot tell whether the condition applies. A required value counts
    only if it is a non-blank string or a finite number (bool, None, NaN, empty
    and whitespace-only strings do not). Applies to the named tools only
    (others pass). Illustrative control, not compliance logic."""
    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        if field not in args:
            return False
        if not any(args[field] == v and type(args[field]) is type(v) for v in values):
            return True
        def present(v) -> bool:
            if isinstance(v, bool):
                return False
            if isinstance(v, str):
                return bool(v.strip())
            return isinstance(v, (int, float)) and v == v and v not in (float("inf"), float("-inf"))
        return all(present(args.get(r)) for r in required)
    return rule


def at_least_one_of(*fields: str, tools: tuple[str, ...] | None = None) -> Rule:
    """Deny calls that carry no usable value for ANY of the named fields: at
    least one must be present, and a blank or whitespace-only string does not
    count. Complements require_fields, which needs ALL of them; use it when
    any one identifier is enough, e.g. at_least_one_of("claim_id",
    "member_id") on a lookup tool. Applies to the named tools only (others
    pass). Raises ValueError when called without a field name, because the
    rule could then never allow anything and that is a configuration error,
    not a decision."""
    if not fields:
        raise ValueError("at_least_one_of needs at least one field name")

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        for f in fields:
            v = args.get(f)
            if v is None or (isinstance(v, str) and not v.strip()):
                continue
            return True
        return False
    return rule


def max_length(field: str, limit: int, tools: tuple[str, ...] | None = None) -> Rule:
    """Deny calls whose text field is longer than `limit` characters, for
    example a free-text claim note that could carry pasted records. The value
    must be a string (a missing field, a non-string value or a bool is denied,
    because the rule cannot measure it); the length counts characters of the
    string as given, with no trimming. `limit` must be a non-negative integer
    (ValueError otherwise). Applies to the named tools only (others pass). A
    length cap bounds how much text goes through a tool; it does not inspect
    what the text says, so pair it with forbid_pattern for content."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer")

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        v = args.get(field)
        return isinstance(v, str) and len(v) <= limit
    return rule



def min_length(field: str, limit: int, tools: tuple[str, ...] | None = None) -> Rule:
    """Deny calls whose text field is shorter than `limit` characters once
    leading and trailing whitespace is removed, for example a justification
    that must say something before an approval tool runs. The value must be a
    string (a missing field, a non-string value or a bool is denied). Padding
    with spaces does not help, but padding with filler characters does: a
    length floor only checks that something was written, not that it makes
    sense. `limit` must be a positive integer (ValueError otherwise). Applies
    to the named tools only (others pass). Pair with max_length for a band."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        v = args.get(field)
        return isinstance(v, str) and len(v.strip()) >= limit
    return rule


def require_format(field: str, pattern: str, tools: tuple[str, ...] | None = None) -> Rule:
    """Deny calls whose string `field` does not match the regex `pattern` in
    full (re.fullmatch), e.g. a claim id shaped like CLM-000123:
    require_format("claim_id", r"CLM-\\d{6}"). The opposite of forbid_pattern:
    that one blocks a bad shape, this one demands a good one. A missing or
    non-string value is denied, because it cannot be checked. An invalid
    pattern raises re.error when the rule is built, not when it runs. Applies
    to the named tools only (others pass). A format check shows the value is
    well formed, not that the record exists or belongs to the caller."""
    import re
    rx = re.compile(pattern)

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        v = args.get(field)
        return isinstance(v, str) and rx.fullmatch(v) is not None
    return rule


def amount_multiple_of(field: str, step: float, tools: tuple[str, ...] | None = None) -> Rule:
    """Allow calls whose numeric `field` is a whole multiple of `step`, for
    example amount_multiple_of("amount", 0.01) to refuse fractions of a cent
    or amount_multiple_of("amount", 5) for five-unit increments. The check
    works on a rounded ratio, so a float such as 0.07 passes for a 0.01 step
    even though it is not exact in binary. NaN, infinity, bool, non-numeric
    and missing values are denied. `step` must be a finite number above 0
    (ValueError otherwise). Applies to the named tools only (others pass). It
    checks granularity, not size: pair it with amount_between."""
    import math
    if isinstance(step, bool) or not isinstance(step, (int, float)) or not math.isfinite(step) or step <= 0:
        raise ValueError("step must be a finite number above 0")

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        v = args.get(field)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return False
        ratio = v / step
        return abs(ratio - round(ratio)) < 1e-9
    return rule


def max_items(field: str, limit: int, tools: tuple[str, ...] | None = None) -> Rule:
    """Deny calls whose list or tuple `field` holds more than `limit` items,
    for example a bulk tool that takes a list of claim ids and should never
    touch more than 20 at once. An empty list passes. The value must be a list
    or tuple (a missing field, a string, a dict or any other type is denied,
    because a string would otherwise be measured by characters). `limit` must
    be a non-negative integer (ValueError otherwise). Applies to the named
    tools only (others pass). It bounds the size of one call, not the total
    across calls: pair it with max_calls or cumulative_cap."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer")

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        v = args.get(field)
        return isinstance(v, (list, tuple)) and len(v) <= limit
    return rule


def unique_items(field: str, tools: tuple[str, ...] | None = None) -> Rule:
    """Deny calls whose list or tuple `field` contains the same item twice, for
    example a bulk tool that takes claim ids, where a repeated id would be
    processed twice. An empty or one-item list passes. Items are compared with
    ==, so 1 and 1.0 count as duplicates and unhashable items such as dicts
    work. The value must be a list or tuple (a missing field, a string or any
    other type is denied). Applies to the named tools only (others pass). It
    checks one call, not repeats across calls: use no_repeat for that."""
    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        v = args.get(field)
        if not isinstance(v, (list, tuple)):
            return False
        seen: list = []
        for item in v:
            if any(item == s for s in seen):
                return False
            seen.append(item)
        return True
    return rule


def only_fields(*allowed: str, tools: tuple[str, ...] | None = None) -> Rule:
    """Deny calls that carry any argument name outside `allowed`, whatever the
    value. The fail-closed counterpart of forbid_fields: an optional argument a
    tool gains later (say "override") stays blocked until someone lists it,
    e.g. only_fields("claim_id", "reason"). Names are matched exactly. It does
    not require the listed names (see require_fields) or check their values.
    Applies to the named tools only (others pass)."""
    if not allowed or not all(isinstance(a, str) and a for a in allowed):
        raise ValueError("only_fields needs at least one non-empty argument name")
    names = frozenset(allowed)

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        return set(args) <= names
    return rule


def forbid_fields(*fields: str, tools: tuple[str, ...] | None = None) -> Rule:
    """Deny calls that carry any of the named arguments at all, whatever the
    value (None, an empty string, False and 0 included), for example
    forbid_fields("override", "skip_review") so an agent cannot pass a bypass
    flag to a payment-review tool. It looks at presence, not value: use
    none_of to deny particular values and require_fields for the opposite
    check. At least one field name is required, and each must be a non-empty
    string (ValueError otherwise). Applies to the named tools only (others
    pass)."""
    if not fields or any(not isinstance(f, str) or not f for f in fields):
        raise ValueError("give at least one non-empty field name")

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        return not any(f in args for f in fields)
    return rule


def each_item_has(field: str, *keys: str, tools: tuple[str, ...] | None = None) -> Rule:
    """Deny calls whose list or tuple `field` holds an item that is not a dict
    carrying every named key with a usable value (not None, and not an empty
    or whitespace-only string). For example each_item_has("lines", "account",
    "amount") for a bulk-payment tool where every line must name an account
    and an amount. An empty list passes (pair it with a minimum-size check if
    that matters), and 0 or False count as usable values. The value must be a
    list or tuple (missing, string, dict or other types are denied). At least
    one key is required and each must be a non-empty string (ValueError
    otherwise). Applies to the named tools only (others pass). It checks
    presence, not type or range: pair it with amount_between or max_amount
    on a flat field."""
    if not keys or any(not isinstance(k, str) or not k for k in keys):
        raise ValueError("give at least one non-empty key")

    def usable(v) -> bool:
        return v is not None and not (isinstance(v, str) and not v.strip())

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        v = args.get(field)
        if not isinstance(v, (list, tuple)):
            return False
        return all(isinstance(i, dict) and all(k in i and usable(i[k]) for k in keys) for i in v)
    return rule


def items_total_at_most(field: str, key: str, limit: float, tools: tuple[str, ...] | None = None) -> Rule:
    """Cap the sum of a numeric `key` across the items of list or tuple
    `field`, for a bulk-payment tool where each line is under the per-line
    limit but the batch total is not. Denies when the total exceeds `limit`
    (equal passes), when `field` is not a list or tuple, or when any item is
    not a dict holding a real number under `key` (bool, strings, NaN and
    infinity are denied). An empty list totals 0 and passes. `limit` must be
    a finite number of at least 0 (ValueError otherwise). Applies to the named
    tools only. It checks one call: it does not add up across calls, use
    cumulative_cap for that."""
    if not _finite_number(limit) or limit < 0:
        raise ValueError("limit must be a finite number >= 0")
    if not isinstance(key, str) or not key:
        raise ValueError("key must be a non-empty string")

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        v = args.get(field)
        if not isinstance(v, (list, tuple)):
            return False
        total = 0
        for i in v:
            x = i.get(key) if isinstance(i, dict) else None
            if not _finite_number(x):
                return False
            try:
                total = _money_add(total, x)      # 0.1 + 0.2 must not exceed a 0.3 limit
            except OverflowError:
                return False
            if not _finite_number(total):
                return False
        return total <= limit
    return rule


def each_item_matches(field: str, key: str, pattern: str, tools: tuple[str, ...] | None = None) -> Rule:
    """Deny calls whose list or tuple `field` holds an item that is not a dict
    with a string under `key` matching the regex `pattern` in full
    (re.fullmatch), e.g. each_item_matches("lines", "account", r"ACC-\\d{6}")
    for a bulk tool where every line must name a well-formed account. An empty
    list passes. A non-list value, a non-dict item, or a missing or non-string
    value is denied, because it cannot be checked. An invalid pattern raises
    re.error when the rule is built, and an empty key raises ValueError.
    Applies to the named tools only (others pass). It shows each value is well
    formed, not that the account exists or belongs to the caller; the batch
    version of require_format."""
    import re
    if not isinstance(key, str) or not key:
        raise ValueError("key must be a non-empty string")
    rx = re.compile(pattern)

    def rule(name: str, args: dict) -> bool:
        if tools is not None and name not in tools:
            return True
        v = args.get(field)
        if not isinstance(v, (list, tuple)):
            return False
        return all(isinstance(i, dict) and isinstance(i.get(key), str) and rx.fullmatch(i[key]) is not None for i in v)
    return rule
