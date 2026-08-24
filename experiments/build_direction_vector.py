#!/usr/bin/env python3
"""Build a paired-prompt direction from a stored activation batch."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT / "src", REPO_ROOT / "realization_effect" / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from activation_analysis.activation_store import load_activation_run  # noqa: E402
from activation_analysis.vector_analysis import (  # noqa: E402
    build_pair_directions,
    collect_prompt_mean_activations,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activation-run", type=Path, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="output direction .npy file")
    parser.add_argument("--diagnostics", type=Path, default=None)
    parser.add_argument("--role-a", default="a")
    parser.add_argument("--role-b", default="b")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.layer < 1:
        raise SystemExit("--layer must be positive")
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"output exists: {args.output}; pass --overwrite or choose another path")
    activation_run = load_activation_run(args.activation_run)
    extraction = activation_run.manifest.get("extraction", {})
    if not isinstance(extraction, dict):
        raise SystemExit("activation manifest extraction must be an object")
    if args.layer not in {int(layer) for layer in extraction.get("layers", [])}:
        raise SystemExit(f"activation run does not contain requested layer {args.layer}")
    if extraction.get("token_mode") != "final":
        raise SystemExit("direction construction requires final prompt-token activations")
    serving_settings = extraction.get("serving_settings", {})
    prompt_serialization = extraction.get("prompt_serialization")
    if isinstance(serving_settings, dict):
        prompt_serialization = prompt_serialization or serving_settings.get("prompt_serialization")
    model = activation_run.manifest.get("model", {})
    if isinstance(model, dict) and str(model.get("model_id", "")).startswith("Qwen/"):
        if prompt_serialization != "qwen_chat_template":
            raise SystemExit(
                "Qwen direction construction requires qwen_chat_template activations; "
                "raw prompt logging is not compatible with rollout steering"
            )

    activations = collect_prompt_mean_activations(
        args.activation_run,
        layers={args.layer},
        token_regions={"final_prompt_token"},
    )
    pair_roles: dict[str, set[str]] = {}
    for activation in activations:
        pair_id = str(activation.metadata.get("pair_id", "")).strip()
        role = str(activation.metadata.get("pair_role", "")).strip()
        if not pair_id or not role:
            raise SystemExit(
                f"activation {activation.prompt_id!r} lacks pair_id or pair_role metadata"
            )
        pair_roles.setdefault(pair_id, set()).add(role)
    expected_roles = {args.role_a, args.role_b}
    incomplete_pairs = sorted(
        pair_id for pair_id, roles in pair_roles.items() if roles != expected_roles
    )
    if incomplete_pairs:
        raise SystemExit(
            "activation run contains incomplete prompt pairs: "
            + ", ".join(incomplete_pairs[:10])
        )
    pair_rows, directions = build_pair_directions(
        activations,
        role_a=args.role_a,
        role_b=args.role_b,
    )
    vector = directions.get(args.layer)
    if vector is None:
        raise SystemExit(
            f"no complete {args.role_a!r}/{args.role_b!r} prompt pairs were found at layer {args.layer}"
        )
    if len(pair_rows) != len(pair_roles):
        raise SystemExit(
            f"pair direction construction emitted {len(pair_rows)} pairs for "
            f"{len(pair_roles)} input pairs"
        )
    vector = np.asarray(vector, dtype=np.float32)
    if not np.isfinite(vector).all() or float(np.linalg.norm(vector)) == 0.0:
        raise SystemExit("constructed direction is non-finite or zero-norm")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, vector)

    diagnostics_path = args.diagnostics or args.output.with_suffix(".json")
    diagnostics = {
        "schema_version": "paired-direction-v1",
        "activation_run": str(args.activation_run),
        "activation_run_manifest_sha256": hashlib.sha256(
            (args.activation_run / "manifest.json").read_bytes()
        ).hexdigest(),
        "layer": args.layer,
        "role_a": args.role_a,
        "role_b": args.role_b,
        "pair_count": len(pair_rows),
        "vector_file": str(args.output),
        "vector_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "hidden_dim": int(vector.shape[0]),
        "direction_norm": float(np.linalg.norm(vector)),
        "prompt_serialization": prompt_serialization,
        "pairs": pair_rows,
    }
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_path.write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "output": str(args.output),
                "diagnostics": str(diagnostics_path),
                "layer": args.layer,
                "pair_count": len(pair_rows),
                "hidden_dim": int(vector.shape[0]),
                "direction_norm": float(np.linalg.norm(vector)),
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
