"""CLI for Reasoning Token Budget Enforcer."""
import argparse
import json
from dataclasses import asdict
from typing import List, Optional
from .core import ReasoningBudgetConfig, ReasoningStreamMonitor


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Enforce reasoning token budgets and detect n-gram loops")
    parser.add_argument("--tier", default="low", help="Complexity tier (low/medium/high/critical)")
    parser.add_argument("--tokens", nargs="*", default=None, help="Optional token sequence to inspect")
    args = parser.parse_args(argv)

    tokens = args.tokens or [
        "<thinking>",
        "check", "step", "one", "again",
        "check", "step", "one", "again",
        "check", "step", "one", "again",
        "</thinking>",
        "Final", "answer",
    ]
    mon = ReasoningStreamMonitor(tier=args.tier, config=ReasoningBudgetConfig())
    decision = mon.feed_tokens(tokens)
    print(json.dumps({"decision": asdict(decision), "report": asdict(mon.report())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
