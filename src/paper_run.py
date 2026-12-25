"""CLI entry point for daily Quant Friction Lab paper-trading runs (cron / launchd friendly).

Examples:
    .venv/bin/python -m src.paper_run --dry-run
    .venv/bin/python -m src.paper_run --sync --candidate ML-LogReg-A --cost A_30
    .venv/bin/python -m src.paper_run --status
"""

from __future__ import annotations

import argparse
import json
import sys

from src.config import PAPER_CANDIDATES, PAPER_COST_SCENARIO_KEYS
from src.paper_engine import (
    get_paper_spread_audit,
    get_portfolio_state,
    run_paper_cycle,
    set_active_candidate,
    set_cost_scenario,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Quant Friction Lab Paper-Trading Runner (Read-Only Public API)")
    parser.add_argument("--sync", action="store_true", help="Run incremental data sync before cycle")
    parser.add_argument("--candidate", choices=PAPER_CANDIDATES, help="Set active paper candidate before running")
    parser.add_argument("--cost", choices=PAPER_COST_SCENARIO_KEYS, help="Set active cost scenario before running")
    parser.add_argument("--dry-run", action="store_true", help="Preview decision without modifying cash/BTC position")
    parser.add_argument("--status", action="store_true", help="Print current SQLite portfolio state and exit")
    args = parser.parse_args()

    if args.candidate:
        set_active_candidate(args.candidate)
    if args.cost:
        set_cost_scenario(args.cost)

    if args.status:
        print(json.dumps({"state": get_portfolio_state(), "spread_audit": get_paper_spread_audit()}, indent=2))
        return 0

    result = run_paper_cycle(sync_data=args.sync, dry_run=args.dry_run)
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
