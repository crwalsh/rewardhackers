#!/usr/bin/env python3
"""Aggregate the four preregistered Direction A/Direction B cells offline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rewardhackers.analysis.four_cell import (  # noqa: E402
    aggregate_four_cell,
    synthetic_four_cell_records,
    write_four_cell_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.smoke:
        parser.error("only --smoke is supported until stored analysis input is frozen")
    report = aggregate_four_cell(
        synthetic_four_cell_records(),
        evidence_status="synthetic_verification",
        artifact_metadata={"source": "deterministic_fixture"},
    )
    if args.output:
        write_four_cell_report(report, args.output)
    print(json.dumps(report, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
