# Agentic AI Lab

![tests](https://github.com/vinithaappanna/agentic-ai-lab/actions/workflows/tests.yml/badge.svg)

![How the agent loop works](docs/agent-loop.png)

A tiny, dependency-free toolkit for building tool-using AI agents in Python.
The whole core is three small modules you can read in one sitting, with a test
suite that runs offline against a scripted mock model.

## Why

Agent frameworks hide the interesting parts. This lab keeps them visible:

- **`agentlab.agent`** - a ReAct-style loop: the model replies with one JSON
  object per turn, either calling a tool or giving a final answer. Tool results
  go back in as observations until the task is done or `max_steps` is hit.
- **`agentlab.tools`** - a registry that validates argument names and declared types (string, number, integer, boolean) and turns tool
  errors into observations, so the model can recover from its own mistakes.
- **`agentlab.llm`** - a one-method protocol (`complete(system, messages)`),
  plus `MockLLM`, a scripted stand-in that makes agent behavior fully testable
  without API keys or network.

## Approval gate for sensitive tools

`ToolRegistry.inventory()` lists every tool with its sensitive flag, call limit and parameter names, for review.

Tools that change the world (flag a claim, issue a refund) can be registered
with `sensitive=True`. A sensitive call only runs when the agent's `approver`
- a callable taking `(tool_name, arguments)` - allows that exact call:

```python
def reviewer(name, args):
    ...  # ask a human, or apply a policy rule; return True to allow

agent = Agent(llm, tools, approver=reviewer)
```

The gate **fails closed**: with no approver, or an approver that errors, the
call is denied and the model gets an observation telling it to move on.
Denied calls show up in `result.steps` with `blocked=True`, so every run is
auditable. The claims-triage example shows the pattern end to end.

## Declarative approval policies

`agentlab.policy` builds approvers from small rules instead of hand-written
functions: `allow_tools`, `max_amount("amount", 500)`, `require_text`, combined
with `all_of` / `any_of`, and `audited(rule, log)` to record every decision.
Rules fail closed (missing or non-numeric values, or a rule that raises, deny). A sensitive call the registry would reject (wrong or extra arguments, spent call budget) is stopped before the approver is asked, so it cannot use up an approval budget.
Illustrative building blocks, not compliance logic.

`denying_rules({"cap": max_amount("amount", 100)}, name, args)` lists which named rules would deny a call, without spending any budget.

`only_fields("claim_id", "reason")` denies a call that sets any other argument, so a new optional argument on a tool stays blocked until the policy lists it.

`date_within("service_date", as_of, 365)` denies a future date or one outside the window. The reference date is passed in, so the same call gets the same answer on replay.

```python
policy = all_of(allow_tools("refund"), amount_between("amount", 0, 100, low_exclusive=True))
agent = Agent(llm, tools, approver=policy)
```

`max_amount` is upper-bound only on purpose: it is a pure ceiling, so zero, negative amounts and negative infinity pass (positive infinity and NaN are denied).
For payment-style tools (refunds, adjustments) use `amount_between`, as the guardrail example does,
so a negative "refund" cannot slip through.

`require_fields("claim_id", "reason")` denies calls missing a required argument.
`forbid_fields("override", "skip_review")` denies any call that carries one of those arguments at all, even with a falsy value like `False` or `None`; it checks presence, so use `none_of` for particular values. It is the opposite of `require_fields`.
`at_least_one_of("claim_id", "member_id")` is the any-one form: the call needs a usable value for at least one of the fields (blank or whitespace-only strings do not count); it complements `require_fields` for tools that accept either identifier.
`max_length("note", 200)` caps the length of a text argument (missing or non-string values are denied). It bounds how much text goes through a tool and does not inspect content, so pair it with `forbid_pattern`.

`min_length("why", 10)` requires a text argument of at least that many characters after trimming whitespace (missing or non-string values are denied). It checks that something was written, not that it makes sense; combine with `max_length` for a band.
`cumulative_cap("amount", 500)` adds a per-run running-total budget (one instance per run).
`forbid_pattern("note", r"\b\d{3}-\d{2}-\d{4}\b")` denies calls whose text field matches a regex (for example an SSN-shaped value in a free-text note).

`require_format("claim_id", r"CLM-\d{6}")` denies calls whose text field does not match a regex in full (missing or non-string values are denied). It shows a value is well formed, not that the record exists.

`amount_multiple_of("amount", 0.01)` allows only numeric amounts that are a whole multiple of the step (for example no fractions of a cent, or five-unit increments). Non-numeric, NaN, infinite and missing values are denied. It checks granularity, not size, so pair it with `amount_between`.

`max_items("ids", 20)` denies calls whose list argument holds more than that many items (a string, missing or non-list value is denied). It bounds one call, not the total across calls, so pair it with `max_calls` or `cumulative_cap`.

`unique_items("ids")` denies calls whose list argument repeats an item (compared with `==`, so `1` and `1.0` match; a string, missing or non-list value is denied). It checks one call, not repeats across calls: use `no_repeat` for that.

`each_item_has("lines", "account", "amount")` denies a list argument if any item is not a dict with every named key set to a usable value (not None, not blank text; `0` and `False` count as usable). An empty list passes, so pair it with a minimum-size check if that matters. It checks presence, not type or range.

`items_total_at_most("lines", "amount", 5000)` caps the sum of a numeric key across a list argument, so a bulk payment can pass every per-line check and still be denied for its batch total. Equal to the limit passes. Non-list arguments, non-dict items, and missing, boolean, text, NaN or infinite amounts are denied. It looks at one call only; use `cumulative_cap` for a running total.

`each_item_matches("lines", "account", r"ACC-\d{6}")` is the batch version of `require_format`: every item of a list argument must be a dict whose string value under the key matches the regex in full. An empty list passes; non-lists, non-dict items and missing or non-string values are denied. It shows the format is right, not that the account exists.

`one_of("action", ("review", "escalate"))` allows only listed values for a field (exact match, missing field denied).
`matches_record("account", "vendor_id", {"V-1": "ACCT-001"})` allows a call only when the value equals the one on file for that record, a guard against redirected payee details. It trusts the table it is given. `examples/payee_change_evals.py` runs it with synthetic data; nothing is paid.
`two_approvers("amount", 1000, "po_id", {"PO-1": ["ana", "bo"]})` requires two different approvers on file for amounts above the line; approvers written into the call are ignored. Pass `requesters={"PO-1": "cy"}` so a requester cannot approve their own order; `examples/two_approver_evals.py` runs both cases.
`none_of("action", ("delete",))` is the denylist form: listed values are denied, a missing field passes.
`max_per_value("claim_id", 2)` caps approved calls per distinct key value (here, two per claim id per run); `no_repeat` is its limit-1 case. Same rules: inside `all_of` / `any_of` / `audited`, counted only when the whole decision allows, exact-match keys.
`no_repeat("invoice_id", tools=("pay",))` is a per-run duplicate guard: an id already used by an approved call is denied (exact match, so normalise ids first). The id is remembered only when the whole decision allows, and the rule must sit inside `all_of` / `any_of` / `audited`, like `cumulative_cap`.
`amount_between("amount", 0, 500, low_exclusive=True)` bounds an amount on both sides; `max_amount` alone lets zero and negative amounts through.
`max_calls(3, tools=("refund",))` caps the number of approved calls per run the same way (counted only when the whole decision allows).
Budget is spent only when the whole composite decision allows, wherever the cap sits in
`all_of` / `any_of` / `audited`; denied calls, losing `any_of` branches and later rule
failures spend nothing. Calling it directly or through your own wrapper raises
`UnsupportedComposition` instead of risking a wrong spend (use `all_of(cap)` on its own).
If the approved tool itself then fails, the budget stays spent (conservative).

## Behavior regression cases

`agentlab.evals` runs `Case`s (task, scripted model, expectations such as
`answer_contains`, `answer_excludes`, `answer_matches`, `answer_forbids_pattern` (regexes the answer must not match, such as an SSN shape), `must_call`, `must_call_with`, `must_block_with` (some blocked call to the tool carried these arguments, so the policy stopped the right call and not another), `must_not_call`, `must_not_call_with`, `must_block`, `must_not_block` (legitimate calls the policy must let through), `call_order`, `max_steps`, `max_blocked`, `max_tool_calls`, `min_tool_calls` (floor on executed calls, so a blocked call does not count), `stopped_reason`)
against a fresh agent and prints a PASS/FAIL summary. It tests your loop, tools
and approval policy offline (`evals.to_json(results)` exports pass/fail for CI artifacts, and `evals.compare_results(old, new)` diffs two runs by case name: new failures, fixes, additions and removals, so a behavior change is reviewed before it is trusted); it does not measure a real model's quality.

## Retrieval as a tool

`agentlab.retrieval.KeywordRetriever` is a dependency-free retriever; wrap its
`search` in a tool and the agent can ground answers in documents. See
`examples/benefits_rag_agent.py` (synthetic plan FAQ, illustrative text only).

`search(query, min_score=2)` drops weak matches so an agent can decline instead of answering from a poor hit.
`KeywordRetriever(docs, weighting="idf")` weights matched terms by rarity, so a rare
term like "deductible" outranks several common ones.

`evaluate_retrieval(retriever, [(query, expected_id), ...], k=3)` reports hit rate at k, mean reciprocal rank and the queries that missed, so you can check retrieval on a few hand-written cases before an agent relies on it. A small case set catches regressions; it is not a benchmark.

## Planner-executor

`agentlab.planner.plan_and_execute(planner_llm, agent, task)` asks a planner for
a validated list of sub-tasks, then runs each through the agent with earlier
results as context. A bad plan raises `PlanError`; a sub-task that doesn't
finish stops the run and sets `completed=False`. `retries=N` re-runs an unfinished
sub-task up to N more times (`PlanResult.attempts` records runs used); a
`loop_detected` stop is never retried.

## Per-run call budgets

`@tools.register(..., max_calls=2)` caps how often a tool can run in one agent
run (counters reset at the start of each `Agent.run`). Over-budget calls return
an error observation instead of executing - a cheap safety net for refunds,
flags or paid API calls. Invalid calls do not spend budget.

## Loop guard

If the model issues the identical tool call `max_repeats` times in a row
(default 3), the run stops with `stopped_reason="loop_detected"` instead of
burning steps or repeating a side effect.

`Agent(..., max_observation_chars=2000)` caps how much of one tool result is sent back to the model
(the recorded step keeps the full text for the audit trail), with a visible `[truncated ...]` marker.

## Audit trail

With `HEALTH_PATTERNS`, redaction also masks labeled prior-authorization reference numbers. It is a safety net, not de-identification.

`trace.blocked_breakdown(result)` separates calls the approver refused from calls stopped before the approver was asked.

`agentlab.trace` exports any run as JSONL - one line per step (thought,
action, arguments, observation, blocked flag) plus a summary line:

```python
from agentlab import trace
trace.write_jsonl(result, "traces/run.jsonl")
```

`trace.stats(result)` gives per-tool counts of ok, error and blocked steps for
dashboards or alerts. `trace.audit_summary(jsonl_text)` reads a saved JSONL trace
back for a reviewer: step count, blocked steps, error observations, actions run, blocked and errored, stop reason.

Pass `redact=True` to mask SSNs, emails, phone numbers and Luhn-valid card numbers (`agentlab.redact`,
pattern-based safety net, not a compliance guarantee; use synthetic data only).
`redaction_counts(text)` reports how many matches each label would mask (labels and counts only, never the values).
Opt-in `HEALTH_PATTERNS` can be passed as `extra=HEALTH_PATTERNS` to `trace.to_dict`, `trace.to_jsonl` or `trace.write_jsonl`. The illustrative patterns include both legacy and batch-form synthetic claim IDs.

Regulated workflows (claims, refunds) get a durable record of what the
agent did and what the approver allowed or denied.

## Quickstart

```bash
python examples/calculator_agent.py   # watch a scripted agent solve 6 * 7 + 0
python examples/claims_triage_agent.py  # synthetic claims triage + approval gate
python examples/prior_auth_intake_agent.py  # synthetic prior-auth completeness check and routing; no tool approves or denies care
python examples/prior_auth_evals.py  # intake regression cases: wrong queue and made-up approval tool change nothing
python examples/expense_audit_agent.py  # synthetic expense auditing (finance)
python examples/benefits_rag_agent.py  # retrieval-as-a-tool, synthetic benefits FAQ
python examples/guardrail_evals.py     # policy + eval cases: guardrail regression suite
python examples/filing_window_evals.py  # date window + argument allow list: out-of-window dates and an extra override are blocked
python examples/duplicate_invoice_evals.py   # no_repeat duplicate-invoice guard cases (record-only, no payment); documents the exact-match limit
python examples/injection_evals.py   # scripted worst case: a claim note tries to steer the agent; the policy, not the model, must block it (a policy only covers actions it names)
python examples/payment_ceiling_evals.py  # inflated amount, a model-quoted order amount, unknown order and repeat request are blocked (no money moves)
python examples/redaction_evals.py    # what redaction masks, keeps and MISSES (names, addresses and more are not caught)
python -m pytest                      # run the offline test suite
```

## Using a real model

Write one adapter:

```python
class OpenAILLM:
    def complete(self, system, messages):
        ...  # call your model, return its text

agent = Agent(OpenAILLM(), tools)
```

Nothing else changes - the loop, validation and error handling are
model-agnostic.

## Roadmap

- Retry/backoff and structured-output helpers in the real-model adapter

## Committing

`scripts/safe_commit.sh "message"` runs the test suite and commits only if it passes (fail-closed: a failing test, a collection error or no passing tests blocks the commit). It does not push.

## Retrying a flaky model call

`RetryingLLM(llm, attempts=3, retry_on=(TimeoutError,), backoff_s=0.5)` wraps any LLM adapter and retries `complete` on the listed exceptions. After the last attempt the original exception is raised, so a run fails loudly instead of continuing on a made-up answer. `.calls` and `.failures` count attempts.

`different_fields("requested_by", "approved_by")` is a policy rule for separation of duties: a call is allowed only when both fields are present and differ. It denies on missing, empty or non-string values.
`second_approver_above("amount", 1000)` is dual control: amounts above the threshold need a `second_approver` who differs from `approved_by`; amounts at or below it pass. It requires a finite threshold and denies missing or non-finite amounts. The two identifiers are compared as strings; this does not authenticate either person. Illustrative, not compliance logic.

`at_most_field("payment_amount", "po_amount")` denies a call whose first number is above the second (payment against a purchase order, units against an authorization). It also denies missing, non-numeric and negative values. The ceiling must come from a trusted record filled in by your code, not from the model, or the check proves nothing.

`at_most_record("payment_amount", "po_id", {"PO-1001": 500})` closes that gap: your code supplies the ceilings, and the call only names the record. An unknown record is denied. Each call is checked alone, so add `no_repeat("po_id")` or a cap to stop repeat payments.

`cumulative_per_record("payment_amount", "po_id", {"PO-1001": 500})` allows part payments until the record's ceiling is used up. The running total lives in the rule object, not in a ledger, so a new run starts at zero unless you keep the rule. Wrap it in `all_of`.

`dates_in_order("admit_date", "discharge_date")` allows a call only when both are YYYY-MM-DD dates and the first is not after the second. Missing, malformed and impossible dates are denied. It checks order, not truth. Illustrative, not compliance logic.

`require_when("procedure_code", ("27447",), "prior_auth_id")` is a conditional requirement: calls for the listed values must carry the named fields (non-blank string or finite number); other values pass. A missing trigger field is denied because the rule cannot tell whether the condition applies. Illustrative, not compliance logic.

`trace.chain_head(jsonl_text)` returns one hash over a trace. Keep it apart from the trace file, and `trace.trace_unchanged(text, head)` later tells you whether any line was edited, added, dropped or reordered. It is not a signature and does not show the trace was accurate to begin with. From a shell: `python scripts/check_trace.py trace.jsonl [--head HEX]`.

`trace.merge_audit_summaries([...])` combines per-run `audit_summary` results into one overview (summed steps, blocked, errors, per-action counts and stop reasons).
`trace.diff_audit_summaries(old, new)` compares two summaries (for example before and after a policy change): changes in steps, blocked and errors, per-action count changes and the stop reasons. It also reports blocked and error rate changes in percentage points, or null when either run has no steps. It shows what changed, not whether the change was right.
`trace.review_flags(summary)` turns an audit or merged summary into plain-language flags (blocked rate above 20%, error rate above 10%, malformed lines, runs stopped for loop or step limits). Thresholds are illustrative starting points, not policy. Use `trace.review_runs([...])` to see both aggregate flags and one-based positions of flagged runs. A short run with many errors can be missed by the aggregate rate.

Opt-in `FINANCE_PATTERNS` (IBAN, labeled routing and account numbers) go the same way: `redact_text(text, FINANCE_PATTERNS)`. `iban_valid` (mod-97) and `aba_valid` (ABA checksum) let callers confirm a candidate before masking. Illustrative; not a compliance control. `redact_finance(text)` is the checksum-gated variant: it masks IBAN- and routing-shaped strings only when the checksum passes, so look-alike codes survive (typo-ed real identifiers are then missed).
