#!/usr/bin/env python3
"""Build a same-model negative-control direction from a base artifact."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rewardhackers.interventions import (  # noqa: E402
    ModelRuntimeContract,
    load_direction_artifact,
    make_irrelevant_direction,
    make_random_direction,
    make_shuffled_label_direction,
    make_wrong_layer_direction,
    write_direction_artifact,
)


def _runtime_from_direction(direction, num_layers: int) -> ModelRuntimeContract:
    if num_layers < 1:
        raise SystemExit("--num-layers must be positive")
    if num_layers < direction.layer:
        raise SystemExit("--num-layers must include the base direction layer")
    return ModelRuntimeContract(
        model_id=direction.model_id,
        model_revision=direction.model_revision,
        hidden_dim=direction.hidden_dim,
        available_layers=tuple(range(1, num_layers + 1)),
        serving_settings=direction.serving_settings,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-direction", type=Path, required=True)
    parser.add_argument(
        "--control-kind",
        required=True,
        choices=["random_vector", "shuffled_label_vector", "wrong_layer", "irrelevant_direction"],
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260823)
    parser.add_argument("--num-layers", type=int, required=True)
    parser.add_argument("--applied-layer", type=int, default=None)
    parser.add_argument("--vector", type=Path, default=None, help=".npy vector for irrelevant_direction")
    parser.add_argument("--vectors", type=Path, default=None, help=".npy matrix for shuffled_label_vector")
    parser.add_argument("--labels", type=Path, default=None, help=".npy binary labels for shuffled_label_vector")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.seed < 0:
        raise SystemExit("--seed must be non-negative")
    base = load_direction_artifact(args.base_direction)
    runtime = _runtime_from_direction(base, args.num_layers)
    if args.control_kind == "random_vector":
        if args.applied_layer is not None and args.applied_layer != base.layer:
            raise SystemExit("random_vector controls use the base direction layer")
        control = make_random_direction(runtime, layer=base.layer, seed=args.seed)
    elif args.control_kind == "wrong_layer":
        if args.applied_layer is None:
            raise SystemExit("wrong_layer requires --applied-layer")
        if not 1 <= args.applied_layer <= args.num_layers:
            raise SystemExit("wrong_layer --applied-layer must be within the declared runtime layers")
        control = make_wrong_layer_direction(base, applied_layer=args.applied_layer)
    elif args.control_kind == "irrelevant_direction":
        if args.vector is None:
            raise SystemExit("irrelevant_direction requires --vector")
        control = make_irrelevant_direction(
            base,
            vector=np.asarray(np.load(args.vector, allow_pickle=False), dtype=np.float32),
        )
    else:
        if args.vectors is None or args.labels is None:
            raise SystemExit("shuffled_label_vector requires --vectors and --labels")
        control = make_shuffled_label_direction(
            runtime,
            np.asarray(np.load(args.vectors, allow_pickle=False), dtype=np.float32),
            np.asarray(np.load(args.labels, allow_pickle=False)).tolist(),
            layer=base.layer,
            seed=args.seed,
        )

    control = type(control)(
        vector=control.vector,
        model_id=control.model_id,
        model_revision=control.model_revision,
        layer=control.layer,
        sign_convention=control.sign_convention,
        vector_provenance={
            **control.vector_provenance,
            "parent_direction_digest": base.direction_digest,
        },
        serving_settings=control.serving_settings,
        direction_id=f"{base.direction_id}__{args.control_kind}",
    )
    output = write_direction_artifact(control, args.output, overwrite=args.overwrite)
    print(
        json.dumps(
            {
                "status": "ok",
                "output": str(output),
                "direction_digest": control.direction_digest,
                "control_kind": control.vector_provenance.get("control_kind"),
                "layer": control.layer,
                "model_id": control.model_id,
                "model_revision": control.model_revision,
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
