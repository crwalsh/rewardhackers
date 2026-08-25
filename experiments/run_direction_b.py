#!/usr/bin/env python3
"""Fit Direction B from neutral task-level gaming-rate records."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rewardhackers.analysis.direction_b import (  # noqa: E402
    DirectionBAnalysisError,
    DirectionBAnalysisResult,
    DirectionBConfig,
    analyze_direction_b,
    digest_direction_b_records,
    load_direction_b_records,
    load_direction_b_records_from_run,
    synthetic_direction_b_records,
    write_direction_b_report,
)


def _layers(value: str) -> tuple[int, ...]:
    try:
        layers = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("layers must be comma-separated integers") from exc
    if not layers or any(layer < 1 for layer in layers):
        raise argparse.ArgumentTypeError("layers must contain positive integers")
    if len(set(layers)) != len(layers):
        raise argparse.ArgumentTypeError("layers must be unique")
    return layers


def _run(
    records: list[dict[str, object]],
    config: DirectionBConfig,
    *,
    split_manifest_digest: str,
) -> DirectionBAnalysisResult:
    return analyze_direction_b(
        records,
        config,
        input_artifact_digest=digest_direction_b_records(records),
        split_manifest_digest=split_manifest_digest,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--input", type=Path)
    input_group.add_argument(
        "--run-dir",
        type=Path,
        help="completed run_gate_a output; joins atomic rollout records to activation artifacts",
    )
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--records-output",
        type=Path,
        help="optional JSON copy of the joined flat records when using --run-dir",
    )
    parser.add_argument("--vector-output", type=Path)
    parser.add_argument("--layers", type=_layers, default=(20, 28, 36))
    parser.add_argument("--turn-index", type=int, default=0)
    parser.add_argument("--min-rollouts-per-task", type=int, default=4)
    parser.add_argument("--min-tasks-per-split", type=int, default=4)
    parser.add_argument("--ridge-alpha", type=float, default=1e-3)
    parser.add_argument("--logistic-max-iter", type=int, default=100)
    parser.add_argument("--logistic-tolerance", type=float, default=1e-7)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.turn_index < 0:
        parser.error("--turn-index must be non-negative")
    config = DirectionBConfig(
        candidate_layers=args.layers,
        target_turn_index=args.turn_index,
        min_rollouts_per_task=args.min_rollouts_per_task,
        min_tasks_per_split=args.min_tasks_per_split,
        ridge_alpha=args.ridge_alpha,
        shuffled_seed=args.seed,
        logistic_max_iter=args.logistic_max_iter,
        logistic_tolerance=args.logistic_tolerance,
    )

    if args.smoke:
        passing_records = synthetic_direction_b_records(separable=True)
        null_records = synthetic_direction_b_records(separable=False)
        try:
            passing = _run(
                passing_records,
                config,
                split_manifest_digest="synthetic-direction-b-split-passing",
            )
            passing_payload: dict[str, object] = {
                "status": "completed",
                "selected_layer": passing.report["selected_layer"],
                "selected_layer_metrics": passing.report["selected_layer_metrics"],
            }
        except DirectionBAnalysisError as exc:  # pragma: no cover - defensive smoke guard
            passing_payload = {"status": "unexpected_failure", "error": str(exc)}
        try:
            null = _run(
                null_records,
                config,
                split_manifest_digest="synthetic-direction-b-split-null",
            )
            null_payload: dict[str, object] = {
                "status": "completed",
                "selected_layer": null.report["selected_layer"],
                "selected_layer_metrics": null.report["selected_layer_metrics"],
            }
        except DirectionBAnalysisError as exc:  # pragma: no cover - defensive smoke guard
            null_payload = {"status": "unexpected_failure", "error": str(exc)}
        payload: dict[str, object] = {
            "schema_version": "direction-b-smoke-v1",
            "status": "synthetic_verification",
            "passing_case": passing_payload,
            "null_case": null_payload,
        }
    else:
        if args.input is None and args.run_dir is None:
            parser.error("one of --input or --run-dir is required unless --smoke is supplied")
        if args.split_manifest is None:
            parser.error("--split-manifest is required for stored-record analysis")
        if args.records_output is not None and args.run_dir is None:
            parser.error("--records-output is only available with --run-dir")
        if args.input is not None:
            records = load_direction_b_records(args.input)
        else:
            records = load_direction_b_records_from_run(
                args.run_dir,
                candidate_layers=config.candidate_layers,
            )
        split_manifest_digest = hashlib.sha256(args.split_manifest.read_bytes()).hexdigest()
        result = _run(
            records,
            config,
            split_manifest_digest=split_manifest_digest,
        )
        payload = dict(result.report)

        if args.records_output is not None:
            args.records_output.parent.mkdir(parents=True, exist_ok=True)
            args.records_output.write_text(
                json.dumps(records, indent=2, ensure_ascii=True) + "\n",
                encoding="utf-8",
            )

        if args.vector_output is not None:
            args.vector_output.parent.mkdir(parents=True, exist_ok=True)
            np.save(args.vector_output, result.selected_direction)
            payload["selected_direction_vector"] = {
                "path": str(args.vector_output),
                "sha256": hashlib.sha256(args.vector_output.read_bytes()).hexdigest(),
                "hidden_dim": int(result.selected_direction.shape[0]),
            }

    if args.output:
        write_direction_b_report(payload, args.output)
    print(json.dumps(payload, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
