#!/usr/bin/env python3
"""Print a trace file's chain head, or check the file against a stored head.

  python scripts/check_trace.py trace.jsonl              # prints the head to store elsewhere
  python scripts/check_trace.py trace.jsonl --head HEX   # exit 0 unchanged, 1 changed, 2 unreadable or empty
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentlab.trace import chain_head, trace_unchanged


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path", type=Path)
    ap.add_argument("--head")
    args = ap.parse_args(argv)
    try:
        text = args.path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        print(f"cannot read {args.path}: {type(exc).__name__}", file=sys.stderr)
        return 2
    head = chain_head(text)
    if not head:
        print("the trace is empty", file=sys.stderr)
        return 2
    if args.head is None:
        print(head)
        return 0
    same = trace_unchanged(text, args.head.strip().lower())
    print("unchanged since that head was taken" if same else "CHANGED: the file does not produce that head")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
