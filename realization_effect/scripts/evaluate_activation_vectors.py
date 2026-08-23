#!/usr/bin/env python3
"""Project prompt activations onto a saved vector."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from activation_analysis.vector_analysis import collect_prompt_mean_activations, project_vectors, write_csv, write_json


def _parse_csv_set(value: str | None, *, as_int: bool = False):
    if not value:
        return None
    parts = {part.strip() for part in value.split(",") if part.strip()}
    return {int(part) for part in parts} if as_int else parts


def main() -> None:
    parser = argparse.ArgumentParser(description="Project activation vectors onto a saved direction.")
    parser.add_argument("--activation-run", required=True)
    parser.add_argument("--direction", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--layers", default=None)
    parser.add_argument("--token-regions", default="prompt")
    parser.add_argument("--metadata-filter", action="append", default=[], help="Metadata filter as key=value; repeatable.")
    args = parser.parse_args()

    metadata_filters: dict[str, set[str]] = {}
    for item in args.metadata_filter:
        if "=" not in item:
            raise SystemExit(f"Invalid --metadata-filter {item!r}; use key=value.")
        key, value = item.split("=", 1)
        metadata_filters.setdefault(key, set()).add(value)

    direction = np.load(args.direction).astype(np.float32, copy=False)
    activations = collect_prompt_mean_activations(
        args.activation_run,
        layers=_parse_csv_set(args.layers, as_int=True),
        token_regions=_parse_csv_set(args.token_regions),
        prompt_metadata_filters=metadata_filters or None,
    )
    rows = project_vectors(activations, direction)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "prompt_projections.csv", rows)
    projections = [float(row["projection"]) for row in rows]
    write_json(
        output_dir / "summary.json",
        {
            "activation_run": args.activation_run,
            "direction": args.direction,
            "prompt_count": len(rows),
            "direction_norm": float(np.linalg.norm(direction)),
            "mean_projection": float(np.mean(projections)) if projections else None,
            "std_projection": float(np.std(projections)) if projections else None,
            "metadata_filters": {key: sorted(values) for key, values in metadata_filters.items()},
        },
    )
    print(f"projected {len(rows)} prompt activations in {output_dir}")


if __name__ == "__main__":
    main()
