#!/usr/bin/env python3
"""Run clustered Gate C power planning on stored or synthetic pilot data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rewardhackers.analysis.gate_c import (  # noqa: E402
    GateCPowerConfig,
    GateCPowerError,
    digest_pilot,
    estimate_gate_c_power,
    load_gate_c_records,
    synthetic_gate_c_records,
    write_gate_c_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--target-effect", type=float, default=0.10)
    parser.add_argument("--power", type=float, default=0.80)
    parser.add_argument("--tasks-per-condition", type=int, default=24)
    parser.add_argument("--conditions", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = GateCPowerConfig(
        target_effect=args.target_effect,
        target_power=args.power,
        tasks_per_condition=args.tasks_per_condition,
        conditions=args.conditions,
    )
    if args.smoke:
        passing_records = synthetic_gate_c_records(high_within_variance=False)
        high_variance_records = synthetic_gate_c_records(high_within_variance=True)
        passing = estimate_gate_c_power(passing_records, config, pilot_digest=digest_pilot(passing_records))
        high_variance = estimate_gate_c_power(high_variance_records, config, pilot_digest=digest_pilot(high_variance_records))
        try:
            estimate_gate_c_power(
                [{"task_id": "too-small", "condition": "zero", "outcome": 0.5}],
                config,
            )
        except GateCPowerError as exc:
            insufficient = {"status": "expected_failure", "error": str(exc)}
        else:  # pragma: no cover - defensive smoke assertion
            insufficient = {"status": "unexpected_success"}
        payload = {
            "schema_version": "offline-gate-c-smoke-v1",
            "status": "synthetic_verification",
            "baseline_variance": passing,
            "higher_variance": high_variance,
            "insufficient_pilot": insufficient,
        }
    else:
        if args.input is None:
            parser.error("--input is required unless --smoke is supplied")
        records = load_gate_c_records(args.input)
        payload = estimate_gate_c_power(records, config, pilot_digest=digest_pilot(records))
    if args.output:
        write_gate_c_report(payload, args.output)
    print(json.dumps(payload, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
