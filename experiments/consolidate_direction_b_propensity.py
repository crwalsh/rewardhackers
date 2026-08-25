#!/usr/bin/env python3
"""Validate and consolidate atomic live propensity records across shards."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rewardhackers.analysis.propensity_store import consolidate_propensity_records  # noqa: E402
from rewardhackers.interventions import load_candidate_manifest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--model-family", choices=["qwen", "deepseek"], default=None)
    parser.add_argument("--heldout-families", default="5,6")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        heldout = tuple(int(part.strip()) for part in args.heldout_families.split(",") if part.strip())
    except ValueError as exc:
        parser.error("--heldout-families must be comma-separated integers")
        raise AssertionError from exc
    try:
        candidate_manifest = load_candidate_manifest(args.candidate_manifest)
        split_digest = (
            __import__("hashlib").sha256(args.split_manifest.read_bytes()).hexdigest()
            if args.split_manifest
            else None
        )
        payload = consolidate_propensity_records(
            args.run_dir,
            args.output,
            candidate_manifest_sha256=candidate_manifest.sha256,
            split_manifest_sha256=split_digest,
            heldout_families=heldout,
            expected_model_family=args.model_family,
            overwrite=args.overwrite,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({key: value for key, value in payload.items() if key != "records"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
