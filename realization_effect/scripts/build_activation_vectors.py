#!/usr/bin/env python3
"""Build vector-agnostic paired contrast directions from activation runs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from activation_analysis.vector_analysis import build_pair_directions, collect_prompt_mean_activations, write_csv, write_json


def _parse_csv_set(value: str | None, *, as_int: bool = False):
    if not value:
        return None
    parts = {part.strip() for part in value.split(",") if part.strip()}
    return {int(part) for part in parts} if as_int else parts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build generic paired contrast directions.")
    parser.add_argument("--activation-run", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--layers", default=None, help="Comma-separated layer filter.")
    parser.add_argument("--token-regions", default="prompt", help="Comma-separated token-region filter.")
    parser.add_argument("--role-a", default="a")
    parser.add_argument("--role-b", default="b")
    parser.add_argument("--pair-id-key", default="pair_id")
    parser.add_argument("--role-key", default="pair_role")
    parser.add_argument("--metadata-filter", action="append", default=[], help="Metadata filter as key=value; repeatable.")
    args = parser.parse_args()

    metadata_filters: dict[str, set[str]] = {}
    for item in args.metadata_filter:
        if "=" not in item:
            raise SystemExit(f"Invalid --metadata-filter {item!r}; use key=value.")
        key, value = item.split("=", 1)
        metadata_filters.setdefault(key, set()).add(value)

    activations = collect_prompt_mean_activations(
        args.activation_run,
        layers=_parse_csv_set(args.layers, as_int=True),
        token_regions=_parse_csv_set(args.token_regions),
        prompt_metadata_filters=metadata_filters or None,
    )
    pair_rows, mean_directions = build_pair_directions(
        activations,
        role_a=args.role_a,
        role_b=args.role_b,
        pair_id_key=args.pair_id_key,
        role_key=args.role_key,
    )
    if not mean_directions:
        raise SystemExit("No complete prompt pairs found in activation metadata.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    direction_files: dict[str, str] = {}
    for layer, direction in sorted(mean_directions.items()):
        path = output_dir / f"mean_direction_layer_{layer:02d}.npy"
        np.save(path, direction)
        direction_files[str(layer)] = str(path)

    write_csv(output_dir / "pair_directions.csv", pair_rows)
    write_json(
        output_dir / "summary.json",
        {
            "activation_run": args.activation_run,
            "prompt_count": len(activations),
            "pair_count": len(pair_rows),
            "layers": sorted(mean_directions),
            "direction_files": direction_files,
            "role_a": args.role_a,
            "role_b": args.role_b,
            "metadata_filters": {key: sorted(values) for key, values in metadata_filters.items()},
            "aggregation": "mean_prompt_activation_then_mean_pair_difference",
        },
    )
    print(f"built {len(pair_rows)} pair directions for {len(mean_directions)} layer(s) in {output_dir}")


if __name__ == "__main__":
    main()
