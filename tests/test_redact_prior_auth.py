from agentlab.redact import HEALTH_PATTERNS, redact_text


def test_labeled_prior_auth_references_are_masked():
    for text in ("prior auth number PA-204518", "Prior Authorization Ref: AB12345678", "PA no. 99812345"):
        out = redact_text(text, HEALTH_PATTERNS)
        assert "[PRIOR_AUTH]" in out and not any(ch.isdigit() for ch in out), out


def test_unlabeled_or_wordy_text_is_left_alone():
    for text in ("prior authorization required", "PA number pending", "order 99812345", "PA 19103 mailing code"):
        assert redact_text(text, HEALTH_PATTERNS) == text
