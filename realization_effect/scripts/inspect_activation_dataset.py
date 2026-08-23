#!/usr/bin/env python3
"""Inspect vectors available in residual-stream activation runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from activation_analysis.activation_store import iter_activation_vectors, load_activation_run


def _parse_csv_set(value: str | None, *, as_int: bool = False):
    if not value:
        return None
    parts = {part.strip() for part in value.split(",") if part.strip()}
    return {int(part) for part in parts} if as_int else parts


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize vectors in activation runs.")
    parser.add_argument("run_dirs", nargs="+", help="Activation run directories.")
    parser.add_argument("--layers", default=None)
    parser.add_argument("--token-regions", default=None)
    parser.add_argument("--max-vectors", type=int, default=None)
    args = parser.parse_args()

    runs = [load_activation_run(path) for path in args.run_dirs]
    records = list(
        iter_activation_vectors(
            args.run_dirs,
            layers=_parse_csv_set(args.layers, as_int=True),
            token_regions=_parse_csv_set(args.token_regions),
            max_vectors=args.max_vectors,
        )
    )
    print(
        json.dumps(
            {
                "runs": [str(run.path) for run in runs],
                "prompt_counts": {str(run.path): len(run.prompts) for run in runs},
                "layers": sorted({record.layer for record in records}),
                "prompt_ids": len({record.prompt_id for record in records}),
                "token_vectors": len(records),
                "hidden_sizes": sorted({int(record.vector.shape[0]) for record in records}),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
