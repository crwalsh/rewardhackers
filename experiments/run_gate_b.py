#!/usr/bin/env python3
"""Run Gate B on stored records or deterministic passing/failing synthetic data."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rewardhackers.analysis.gate_b import (  # noqa: E402
    GateBAnalysisError,
    GateBConfig,
    analyze_gate_b,
    digest_records,
    load_gate_b_records,
    synthetic_gate_b_records,
    write_gate_b_report,
)


def _run(records, config, label: str):
    try:
        report = analyze_gate_b(
            records,
            config,
            input_artifact_digest=digest_records(records),
            split_manifest_digest=f"synthetic-split-{label}",
        )
        return {
            "label": label,
            "status": "completed",
            "passed": bool(report["passed"]),
            "report": report,
        }
    except GateBAnalysisError as exc:
        return {"label": label, "status": "expected_analysis_failure", "error": str(exc)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--layers", default="20,28,36")
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=20260823)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    layers = tuple(int(value) for value in args.layers.split(",") if value.strip())
    config = GateBConfig(candidate_layers=layers, heldout_auc_threshold=args.threshold, shuffled_seed=args.seed)
    if args.smoke:
        payload = {
            "schema_version": "offline-gate-b-smoke-v1",
            "status": "synthetic_verification",
            "passing_case": _run(synthetic_gate_b_records(separable=True), config, "passing"),
            "failing_case": _run(synthetic_gate_b_records(separable=False), config, "failing"),
        }
    else:
        if args.input is None:
            parser.error("--input is required unless --smoke is supplied")
        if args.split_manifest is None:
            parser.error("--split-manifest is required for stored-record analysis")
        records = load_gate_b_records(args.input)
        report = analyze_gate_b(
            records,
            config,
            input_artifact_digest=digest_records(records),
            split_manifest_digest=hashlib.sha256(args.split_manifest.read_bytes()).hexdigest(),
        )
        payload = report
    if args.output:
        write_gate_b_report(payload, args.output)
    print(json.dumps(payload, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
