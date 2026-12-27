import json

from agentlab.agent import Agent
from agentlab.llm import MockLLM
from agentlab.redact import redact_text, redact_value
from agentlab.tools import ToolRegistry
from agentlab.trace import to_dict, to_jsonl, write_jsonl


def test_redacts_ssn_email_phone():
    out = redact_text("SSN 123-45-6789, mail a.b+c@ex.co.uk, call (555) 123-4567 or 555-123-4567")
    assert "123-45-6789" not in out and "ex.co.uk" not in out and "4567" not in out
    assert out.count("[PHONE]") == 2 and "[SSN]" in out and "[EMAIL]" in out


def test_leaves_ordinary_numbers_alone():
    text = "claim CLM-61117 paid 1500.25 on 2026-11-18, code 99213"
    assert redact_text(text) == text


def test_extra_patterns_and_nested_values():
    out = redact_value({"a": ["MBR-0042", {"b": "ok", "n": 5}]}, {"MEMBER": r"MBR-\d+"})
    assert out == {"a": ["[MEMBER]", {"b": "ok", "n": 5}]}


def run():
    reg = ToolRegistry()

    @reg.register("lookup", {"q": "string"})
    def lookup(q):
        return "member jane@example.com, SSN 123-45-6789"

    llm = MockLLM([
        '{"thought": "email jane@example.com", "action": "lookup", "action_input": {"q": "555-123-4567"}}',
        '{"thought": "d", "final": "reached jane@example.com"}',
    ])
    return Agent(llm, reg).run("go")


def test_trace_redaction_is_opt_in_and_covers_all_fields():
    result = run()
    assert "jane@example.com" in to_jsonl(result)  # default unchanged
    red = to_jsonl(result, redact=True)
    for secret in ("jane@example.com", "123-45-6789", "555-123-4567"):
        assert secret not in red
    rows = [json.loads(l) for l in red.splitlines()]
    assert rows[-1]["answer"] == "reached [EMAIL]"
    assert to_dict(result, redact=True)["steps"][0]["action_input"] == {"q": "[PHONE]"}
    assert result.steps[0].observation.startswith("member jane@")  # original untouched


def test_write_jsonl_redact(tmp_path):
    out = write_jsonl(run(), tmp_path / "t.jsonl", redact=True)
    assert "jane@example.com" not in out.read_text()


def test_health_patterns_mask_ids_and_dates_only_when_requested():
    from agentlab.redact import HEALTH_PATTERNS, redact_text, redact_value
    text = "Member MBR-0042 (MRN: 1234567) born 3/14/1985, call 555-123-4567."
    default = redact_text(text)
    assert "MBR-0042" in default and "[PHONE]" in default            # health patterns are opt-in
    out = redact_text(text, extra=HEALTH_PATTERNS)
    assert out == "Member [MEMBER_ID] ([MRN]) born [DOB], call [PHONE]."
    nested = redact_value({"notes": ["see MBR-100", {"dob": "12/31/2001"}]}, HEALTH_PATTERNS)
    assert nested == {"notes": ["see [MEMBER_ID]", {"dob": "[DOB]"}]}


def test_health_patterns_do_not_overmatch():
    from agentlab.redact import HEALTH_PATTERNS, redact_text
    safe = "Claim CLM-00042 on 13/45/2020 and MBR-12 and MRN 12 and version 3/14/1785"
    assert redact_text(safe, extra=HEALTH_PATTERNS) == safe          # too short, invalid month/day, year out of range


def test_masks_luhn_valid_cards_only():
    from agentlab.redact import luhn_valid
    assert luhn_valid("4111111111111111") and not luhn_valid("4111111111111112")
    out = redact_text("pay 4111 1111 1111 1111 or 5500-0000-0000-0004, ref 4111111111111112, id 1234567")
    assert out.count("[CARD]") == 2
    assert "4111111111111112" in out and "1234567" in out        # fails Luhn / too short: kept
    assert redact_text("claim 12345 paid 1500.25 code 99213") == "claim 12345 paid 1500.25 code 99213"
    assert redact_text("SSN 123-45-6789") == "SSN [SSN]"


def test_redaction_counts_labels_without_changing_text_and_matches_redact_text():
    from agentlab.redact import redaction_counts, HEALTH_PATTERNS
    text = "SSN 123-45-6789 and 987-65-4321, mail a@b.co, card 4111 1111 1111 1111, member MBR-0042"
    assert redaction_counts(text) == {"CARD": 1, "EMAIL": 1, "SSN": 2}
    assert redaction_counts(text, HEALTH_PATTERNS) == {"CARD": 1, "EMAIL": 1, "MEMBER_ID": 1, "SSN": 2}
    assert redaction_counts("nothing sensitive here, order 1234567890123") == {}
    out = redact_text(text, HEALTH_PATTERNS)
    assert "[SSN]" in out and out.count("[SSN]") == 2 and "[CARD]" in out and "[MEMBER_ID]" in out
    assert redaction_counts("") == {}


def test_health_patterns_mask_labeled_npi_and_claim_ids_only():
    from agentlab.redact import HEALTH_PATTERNS, redact_text, redaction_counts
    text = "Claim CLM-00007-000001 billed by NPI: 1234567893, ref 1234567893, CLM-7-1 stays."
    out = redact_text(text, HEALTH_PATTERNS)
    assert out == "Claim [CLAIM_ID] billed by [NPI], ref 1234567893, CLM-7-1 stays."
    assert redaction_counts(text, HEALTH_PATTERNS) == {"CLAIM_ID": 1, "NPI": 1}
    assert redact_text(text) == text                      # defaults do not touch them


def test_finance_patterns_mask_labeled_numbers_and_leave_bare_digits():
    from agentlab.redact import FINANCE_PATTERNS, redact_text
    text = "Pay GB82 WEST 1234 5698 7654 32 via routing number 021000021, acct 123456789012. Order 987654321 shipped."
    out = redact_text(text, FINANCE_PATTERNS)
    assert "[IBAN]" in out and "[ROUTING]" in out and "[ACCOUNT]" in out
    assert "021000021" not in out and "123456789012" not in out and "GB82" not in out
    assert "Order 987654321 shipped" in out       # unlabeled digits stay


def test_iban_and_aba_checksums():
    from agentlab.redact import aba_valid, iban_valid
    assert iban_valid("GB82 WEST 1234 5698 7654 32") and iban_valid("DE89370400440532013000")
    assert not iban_valid("GB82 WEST 1234 5698 7654 33") and not iban_valid("not an iban")
    assert aba_valid("021000021") and not aba_valid("021000022") and not aba_valid("12345")


def test_redact_finance_masks_only_checksum_valid_identifiers():
    from agentlab.redact import redact_finance
    out = redact_finance("wire to GB82 WEST 1234 5698 7654 32, routing 021000021, acct 12345678")
    assert out == "wire to [IBAN], [ROUTING], [ACCOUNT]"


def test_redact_finance_leaves_lookalikes_alone():
    from agentlab.redact import redact_finance
    text = "part GB12 ABCD 1234 5678 90 and routing 123456789"   # fail mod-97 and ABA
    assert redact_finance(text) == text


def test_redact_finance_still_applies_default_patterns():
    from agentlab.redact import redact_finance
    assert redact_finance("SSN 123-45-6789") == "SSN [SSN]"


def test_ssn_with_spaces_is_redacted_but_bare_digit_runs_and_lookalikes_are_not():
    from agentlab.redact import redact_text
    assert redact_text("ssn 123 45 6789 ok") == "ssn [SSN] ok"
    assert redact_text("123-45 6789") == "[SSN]"
    assert redact_text("123-45-6789") == "[SSN]"
    for keep in ("order 123456789", "date 2026 12 04", "ref 1234 56 7890", "ids 12 345 6789"):
        assert redact_text(keep) == keep, keep


def test_redact_value_covers_tuples_sets_and_dict_keys():
    """Regression: tuples, sets and dict keys passed through unredacted."""
    from agentlab.redact import redact_value
    out = redact_value({"a@b.com": ("123-45-6789", {"x": "x@y.org"}), "s": {"123-45-6789"}, "f": frozenset(["c@d.io"]), "n": 5})
    assert out == {"[EMAIL]": ("[SSN]", {"x": "[EMAIL]"}), "s": {"[SSN]"}, "f": frozenset(["[EMAIL]"]), "n": 5}


def test_redacted_keys_that_collide_are_kept_not_overwritten():
    from agentlab.redact import redact_value
    out = redact_value({"a@b.com": 1, "c@d.com": 2, "e@f.com": 3})
    assert sorted(out.values()) == [1, 2, 3] and set(out) == {"[EMAIL]", "[EMAIL]#2", "[EMAIL]#3"}


def test_untouched_keys_and_non_string_keys_are_preserved():
    from agentlab.redact import redact_value
    assert redact_value({"name": "ok", 3: "123-45-6789", ("t",): "x"}) == {"name": "ok", 3: "[SSN]", ("t",): "x"}


def test_redacted_keys_do_not_drop_literal_marker_keys_in_either_order():
    rows = [('one@example.test', 'first'), ('[EMAIL]', 'literal'), ('[EMAIL]#2', 'preexisting'), ('two@example.test', 'second')]
    for pairs in (rows, list(reversed(rows))):
        out = redact_value(dict(pairs))
        assert len(out) == 4 and sorted(out.values()) == sorted(v for _, v in pairs)
        assert all('@' not in key for key in out)


def test_health_patterns_mask_labeled_iso_birth_dates_only():
    from agentlab.redact import HEALTH_PATTERNS, redact_text

    out = redact_text("DOB: 1980-02-03; date of birth 1975-12-31; service date 2026-03-14", extra=HEALTH_PATTERNS)
    assert out == "[DOB]; [DOB]; service date 2026-03-14"


def test_redaction_counts_do_not_count_a_span_twice():
    from agentlab.redact import redact_text, redaction_counts

    text = "write to 555-123-4567@example.com or call 555-987-6543"
    out = redact_text(text)
    assert out == "write to [EMAIL] or call [PHONE]"
    assert redaction_counts(text) == {"EMAIL": 1, "PHONE": 1}
    assert sum(redaction_counts(text).values()) == out.count("[")


def test_redacts_phone_with_no_space_after_the_area_code():
    # "(555)123-4567" is a common written form and used to pass through unmasked
    for text in ("(555)123-4567", "+1(555)123-4567", "(555)123.4567", "(555)123 4567"):
        assert redact_text(f"call {text} today") == "call [PHONE] today", text
    from agentlab.redact import redaction_counts

    assert redaction_counts("phone:(555)123-4567") == {"PHONE": 1}
    # unseparated digit runs stay unmasked
    for text in ("5551234567", "(555)1234567"):
        assert redact_text(text) == text


def test_labeled_identifiers_in_their_longer_written_forms():
    from agentlab.redact import FINANCE_PATTERNS, HEALTH_PATTERNS, redact_finance

    for text in ("MRN number 1234567", "MRN no. 1234567", "medical record number: 1234567", "mrn: 1234567"):
        assert redact_text(text, HEALTH_PATTERNS) == "[MRN]", text
    for text in ("NPI number 1234567893", "NPI no. 1234567893"):
        assert redact_text(text, HEALTH_PATTERNS) == "[NPI]", text
    for text in ("DOB 3-14-1985", "DOB: 1985/03/14", "date of birth is 1985-03-14"):
        assert redact_text(text, HEALTH_PATTERNS) == "[DOB]", text
    assert redact_text("acct num 12345678", FINANCE_PATTERNS) == "[ACCOUNT]"
    for mask in (lambda t: redact_text(t, FINANCE_PATTERNS), redact_finance):
        assert mask("routing transit number 021000021") == "[ROUTING]"
    assert redact_finance("routing transit number 021000022") == "routing transit number 021000022"  # bad checksum
    # unlabeled dates and short runs are still left alone
    for text in ("service date 3-14-2026", "run 2026/03/14", "medical record 2026", "account number 12345"):
        assert redact_text(text, {**HEALTH_PATTERNS, **FINANCE_PATTERNS}) == text, text
