#!/usr/bin/env python3
"""Redaction coverage cases: what the patterns mask, leave alone and miss.

All values are invented. Three groups: identifiers that must be masked, look-alikes
that must be left alone, and known misses, which are identifiers the patterns do NOT
catch. The misses are listed so nobody reads a clean trace as de-identified. This is a
hand-written set, so it says nothing about recall on real text.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentlab.redact import FINANCE_PATTERNS, HEALTH_PATTERNS, redact_text

PATTERNS = {**HEALTH_PATTERNS, **FINANCE_PATTERNS}

# (name, text, the sensitive substring)
MUST_MASK = [
    ("SSN", "SSN 123-45-6789 on file", "123-45-6789"),
    ("email", "write to pat@example.com", "pat@example.com"),
    ("phone", "call (555)123-4567", "123-4567"),
    ("member id", "member MBR-0042", "MBR-0042"),
    ("medical record number", "medical record number: 1234567", "1234567"),
    ("birth date", "DOB 3-14-1985", "3-14-1985"),
    ("account number", "acct num 12345678", "12345678"),
    ("card number", "card 4111 1111 1111 1111", "1111 1111"),
]
MUST_KEEP = [
    ("service date", "service date 2026-03-14"),
    ("unlabeled digit run", "batch 1234567 complete"),
    ("dollar amount", "billed $1,250.00"),
]
KNOWN_MISSES = [
    ("person name", "patient Jordan Example", "Jordan Example"),
    ("street address", "lives at 12 Sample Street", "12 Sample Street"),
    ("unseparated SSN", "ssn 123456789", "123456789"),
    ("birth date in words", "born March 14, 1985", "March 14, 1985"),
    ("unlabeled account number", "move funds from 12345678", "12345678"),
]


def run() -> dict[str, list[str]]:
    """Names of the cases that did not behave as listed, per group."""
    return {
        "leaked": [n for n, text, secret in MUST_MASK if secret in redact_text(text, PATTERNS)],
        "over_masked": [n for n, text in MUST_KEEP if redact_text(text, PATTERNS) != text],
        "no_longer_missed": [n for n, text, secret in KNOWN_MISSES if secret not in redact_text(text, PATTERNS)],
    }


def main() -> int:
    result = run()
    print(f"must mask: {len(MUST_MASK) - len(result['leaked'])}/{len(MUST_MASK)} masked")
    print(f"must keep: {len(MUST_KEEP) - len(result['over_masked'])}/{len(MUST_KEEP)} unchanged")
    print("known misses (NOT masked): " + ", ".join(n for n, _, _ in KNOWN_MISSES))
    for group, names in result.items():
        if names:
            print(f"changed, {group}: {', '.join(names)}")
    return 1 if any(result.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
