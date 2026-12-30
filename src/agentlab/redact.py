"""Redact common identifiers from text before it is logged or exported.

Pattern-based and deliberately conservative: it catches obvious US SSNs (dashed or space-separated, not bare 9-digit runs),
emails and phone numbers, plus caller-supplied patterns. It is a safety net
for audit traces, not a compliance guarantee - do not feed it real PHI/PII.
"""
from __future__ import annotations

import re

DEFAULT_PATTERNS = {
    "SSN": r"\b\d{3}[- ]\d{2}[- ]\d{4}\b",      # dashed or space-separated; unseparated 9-digit runs are left alone
    "EMAIL": r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b",
    "PHONE": r"(?<!\d)(?:\+?1[ .-]?)?(?:\(\d{3}\)[ .-]?|\(?\d{3}\)?[ .-])\d{3}[ .-]\d{4}(?!\d)",
}


# Optional extras for healthcare-style text. Pass as `extra=HEALTH_PATTERNS`.
# Formats are illustrative (synthetic IDs such as MBR-0042); real identifiers
# vary by organization, so adapt them and never treat this as de-identification.
HEALTH_PATTERNS = {
    "MEMBER_ID": r"\bMBR-\d{3,}\b",
    "MRN": r"(?i:\b(?:mrn|medical record)(?: (?:number|num|no))?[ :#.-]*)\d{5,}\b",
    # US slash dates, plus ISO dates only when labeled as a birth date, so
    # ordinary service or run dates (2026-03-14) are left alone.
    "DOB": (r"\b(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/(?:19|20)\d{2}\b"
            r"|(?i:\b(?:dob|date of birth|birth ?date)(?: is)?[ :=#-]*)"
            r"(?:(?:19|20)\d{2}[-/](?:0[1-9]|1[0-2])[-/](?:0[1-9]|[12]\d|3[01])"
            r"|(?:0?[1-9]|1[0-2])-(?:0?[1-9]|[12]\d|3[01])-(?:19|20)\d{2})\b"),
    # Provider NPI: 10 digits, only when labeled, so bare 10-digit numbers are left alone.
    "NPI": r"(?i:\bnpi(?: (?:number|num|no))?[ :#.-]*)\d{10}\b",
    # Prior-authorization reference, only when labeled and containing a digit.
    "PRIOR_AUTH": (r"(?i:\b(?:prior[ -]?auth(?:orization)?|pa) (?:number|num|no|ref(?:erence)?|id)[ :#.-]*)"
                   r"(?=[A-Za-z-]*\d)[A-Za-z0-9-]{6,20}\b"),
    # Synthetic claim id shape used by the healthcare-data project (CLM-00007-000001).
    "CLAIM_ID": r"\bCLM-\d{5}-(?:B\d{2,}-)?\d{6}\b",
}


# Optional extras for financial-services text. Pass as `extra=FINANCE_PATTERNS`.
# Account and routing numbers are matched only when labeled, so bare digit runs
# (order numbers, timestamps) are left alone. Illustrative, not a compliance control.
FINANCE_PATTERNS = {
    "IBAN": r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b",
    "ROUTING": r"(?i:\b(?:aba|routing)(?: transit)?(?: (?:number|num|no))?[ :#.-]*)\d{9}\b",
    "ACCOUNT": r"(?i:\b(?:acct|account)(?: (?:number|num|no))?[ :#.-]*)\d{6,17}\b",
}


def iban_valid(iban: str) -> bool:
    """ISO 13616 mod-97 check. Spaces are ignored; length must be 15-34."""
    s = re.sub(r"\s", "", iban).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", s):
        return False
    moved = s[4:] + s[:4]
    return int("".join(str(int(c, 36)) for c in moved)) % 97 == 1


def aba_valid(routing: str) -> bool:
    """US ABA routing-number checksum (weights 3, 7, 1 over nine digits)."""
    if not re.fullmatch(r"\d{9}", routing):
        return False
    d = [int(c) for c in routing]
    return (3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5] + d[8])) % 10 == 0


CARD_CANDIDATE = re.compile(r"(?<![\w-])(?:\d[ -]?){12,18}\d(?![\w-])")


def luhn_valid(digits: str) -> bool:
    """Luhn checksum, the check digit payment card numbers carry."""
    nums = [int(c) for c in digits][::-1]
    total = sum(nums[0::2]) + sum(sum(divmod(2 * n, 10)) for n in nums[1::2])
    return total % 10 == 0


def _mask_cards(text: str) -> str:
    """Mask 13-19 digit runs (spaces or dashes allowed) that pass the Luhn
    check. The checksum keeps order numbers and timestamps from being masked
    by accident, though about one in ten random digit runs still passes."""
    def repl(m: re.Match) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        return "[CARD]" if 13 <= len(digits) <= 19 and luhn_valid(digits) else m.group(0)
    return CARD_CANDIDATE.sub(repl, text)


def redact_text(text: str, extra: dict[str, str] | None = None) -> str:
    """Replace matches with [LABEL]. `extra` maps label -> regex. Also masks
    Luhn-valid card numbers as [CARD]."""
    text = _mask_cards(text)
    for label, pattern in {**DEFAULT_PATTERNS, **(extra or {})}.items():
        text = re.sub(pattern, f"[{label}]", text)
    return text


def redact_value(value, extra: dict[str, str] | None = None):
    """Redact strings recursively inside dicts (keys too), lists, tuples, sets
    and frozensets; other types pass through. Tuples and sets used to pass
    through untouched, and so did dict keys, which leaked identifiers into
    traces. If two keys redact to the same label (two different emails), the
    later ones get a "#2", "#3" suffix so no entry is silently overwritten."""
    if isinstance(value, str):
        return redact_text(value, extra)
    if isinstance(value, dict):
        out: dict = {}
        for k, v in value.items():
            key = redact_value(k, extra)
            if isinstance(key, str) and key in out:
                n = 2
                while f"{key}#{n}" in out:
                    n += 1
                key = f"{key}#{n}"
            out[key] = redact_value(v, extra)
        return out
    if isinstance(value, list):
        return [redact_value(v, extra) for v in value]
    if isinstance(value, tuple) and not hasattr(value, "_fields"):
        return tuple(redact_value(v, extra) for v in value)
    if isinstance(value, (set, frozenset)):
        return type(value)(redact_value(v, extra) for v in value)
    return value


def redaction_counts(text: str, extra: dict[str, str] | None = None) -> dict[str, int]:
    """How many matches each label would redact in `text` (cards as CARD),
    without changing it. For audit summaries that report what was masked, not
    the masked values. Labels with no matches are omitted; order is by label.
    Matches are counted in the order redact_text applies them, each pattern on
    the text left by the ones before it, so a phone-like run inside an email
    address counts once, as the email."""
    counts: dict[str, int] = {}
    scanned = _mask_cards(text)
    cards = len(re.findall(r"\[CARD\]", scanned)) - len(re.findall(r"\[CARD\]", text))
    if cards:
        counts["CARD"] = cards
    for label, pattern in {**DEFAULT_PATTERNS, **(extra or {})}.items():
        scanned, n = re.subn(pattern, f"[{label}]", scanned)
        if n:
            counts[label] = counts.get(label, 0) + n
    return dict(sorted(counts.items()))


def redact_finance(text: str) -> str:
    """Finance redaction with checksums: an IBAN-shaped string is masked only
    when it passes the mod-97 check, a labeled routing number only when it
    passes the ABA checksum, and labeled account numbers always. Cards are
    masked by Luhn. This keeps look-alike codes (part numbers, test strings)
    from being masked, at the cost of missing identifiers with a typo. Use
    redact_text(..., extra=FINANCE_PATTERNS) for the stricter, pattern-only mode."""
    text = _mask_cards(text)
    text = re.sub(FINANCE_PATTERNS["IBAN"], lambda m: "[IBAN]" if iban_valid(m.group(0)) else m.group(0), text)
    def routing(m: re.Match) -> str:
        return "[ROUTING]" if aba_valid(m.group(0)[-9:]) else m.group(0)
    text = re.sub(r"(?i:\b(?:aba|routing)(?: transit)?(?: (?:number|num|no))?[ :#.-]*)\d{9}\b", routing, text)
    text = re.sub(FINANCE_PATTERNS["ACCOUNT"], "[ACCOUNT]", text)
    return redact_text(text)
