#!/usr/bin/env python3
"""Exercise the generic intervention contract with a deterministic fake model."""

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
    DeterministicFakeHookableModel,
    DirectionArtifact,
    InterventionSpec,
    ModelRuntimeContract,
    SIGN_CONVENTION,
    make_random_direction,
    make_irrelevant_direction,
    make_shuffled_label_direction,
    run_hooked_generation,
    write_intervention_artifact,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    runtime = ModelRuntimeContract(
        model_id="fake/offline-model",
        model_revision="offline-revision",
        hidden_dim=4,
        available_layers=(2, 4, 6),
        serving_settings={"block_path": "fake.layers", "activation_site": "resid_post", "dtype": "float32"},
    )
    direction = DirectionArtifact(
        vector=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        model_id=runtime.model_id,
        model_revision=runtime.model_revision,
        layer=4,
        sign_convention=SIGN_CONVENTION,
        vector_provenance={"source": "offline-smoke", "control_kind": "none"},
        serving_settings=runtime.serving_settings,
        direction_id="offline-direction",
    )
    prompt = [np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float32)]
    generated = [
        np.asarray([0.0, 1.0, 2.0, 3.0], dtype=np.float32),
        np.asarray([3.0, 2.0, 1.0, 0.0], dtype=np.float32),
    ]
    outputs = {}
    artifacts = {}
    artifact_objects = {}
    for coefficient in (-1.0, 0.0, 1.0):
        spec = InterventionSpec(
            direction=direction,
            coefficient=coefficient,
            layer=4,
            model_id=runtime.model_id,
            model_revision=runtime.model_revision,
            hidden_dim=runtime.hidden_dim,
            sign_convention=SIGN_CONVENTION,
            serving_settings=runtime.serving_settings,
            trajectory_id="offline-trajectory",
            task_id="offline-task",
            turn_index=0,
            seed=23,
        )
        model = DeterministicFakeHookableModel(runtime)
        output, artifact = run_hooked_generation(
            model,
            spec,
            lambda model=model: model.generate_turn(prompt, generated, layer=4, turn_index=0),
        )
        outputs[str(coefficient)] = {
            "prompt_unchanged": all(np.array_equal(a, b) for a, b in zip(output["prompt"], prompt)),
            "generated_first_coordinate": [float(state[0]) for state in output["generated"]],
        }
        artifacts[str(coefficient)] = artifact.to_mapping()
        artifact_objects[str(coefficient)] = artifact

    random_direction = make_random_direction(runtime, layer=4, seed=3)
    shuffled_direction = make_shuffled_label_direction(
        runtime,
        [[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [-0.5, 0.0, 0.0, 0.0]],
        [1, 0, 1, 0],
        layer=4,
        seed=3,
    )
    irrelevant_direction = make_irrelevant_direction(direction, vector=[0.0, 1.0, 0.0, 0.0])
    summary = {
        "schema_version": "offline-intervention-smoke-v1",
        "status": "synthetic_verification",
        "outputs": outputs,
        "control_digests": {
            "random_vector": random_direction.direction_digest,
            "shuffled_label_vector": shuffled_direction.direction_digest,
            "irrelevant_direction": irrelevant_direction.direction_digest,
        },
        "artifacts": artifacts,
    }
    if args.output is not None:
        write_intervention_artifact(artifact_objects["1.0"], args.output)
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
