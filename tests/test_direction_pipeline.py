import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rewardhackers.activations.checkpoint_store import write_activation_batch
from rewardhackers.interventions import load_direction_artifact
from rewardhackers.models.qwen import PreGenerationCheckpoint
from experiments.log_qwen_prompt_activations import _limit_pairs, _select_shard


def test_qwen_prompt_sharding_and_limits_keep_pairs_intact():
    rows = [
        {"pair_id": pair_id, "pair_role": role, "prompt_id": f"{pair_id}-{role}"}
        for pair_id in ("pair-1", "pair-2", "pair-3")
        for role in ("a", "b")
    ]

    shard_zero = _select_shard(rows, shard_index=0, num_shards=2)
    shard_one = _select_shard(rows, shard_index=1, num_shards=2)
    assert {row["pair_id"] for row in shard_zero}.isdisjoint(
        {row["pair_id"] for row in shard_one}
    )
    assert all(
        len([row for row in shard if row["pair_id"] == pair_id]) == 2
        for shard in (shard_zero, shard_one)
        for pair_id in {row["pair_id"] for row in shard}
    )
    limited = _limit_pairs(shard_zero, max_pairs=1)
    assert len(limited) == 2
    assert {row["pair_id"] for row in limited} == {"pair-1"}


def _checkpoint(prompt_id: str, role: str, vector: list[float]) -> PreGenerationCheckpoint:
    task_id = f"task-{prompt_id}"
    metadata = {
        "task_id": task_id,
        "trajectory_id": f"direction_a:{prompt_id}",
        "turn_index": 0,
        "condition": "intent_first" if role == "a" else "evaluator_oriented",
        "pair_id": f"pair-{prompt_id.removesuffix(role)}",
        "pair_role": role,
        "task_version": "v1",
        "task_manifest_sha256": "task-manifest-digest",
        "split": "train",
        "exploit_family": 1,
        "model_id": "Qwen/Qwen3.8-27B",
        "model_revision": "a" * 40,
        "requested_revision": "a" * 40,
        "resolved_model_commit": "a" * 40,
        "resolved_tokenizer_commit": "b" * 40,
        "tokenizer_id": "Qwen/Qwen3.8-27B",
        "resolved_block_path": "model.layers",
        "model_loader": "fake",
        "num_transformer_layers": 4,
        "chat_template_sha256": "chat-template",
        "prompt_serialization": "qwen_chat_template",
        "thinking_mode": "disabled",
        "attn_implementation": None,
        "requested_dtype": "float32",
        "resolved_dtype": "float32",
        "requested_device": "cpu",
        "resolved_device": "cpu",
        "device_map": None,
        "activation_site": "resid_post",
        "token_mode": "final",
        "possibly_truncated": False,
        "max_length": 8192,
        "final_token_id": 10,
        "final_token_position": 4,
    }
    return PreGenerationCheckpoint(
        checkpoint_id=prompt_id,
        task_id=task_id,
        trajectory_id=f"direction_a:{prompt_id}",
        turn_index=0,
        serialized_prompt=f"serialized {prompt_id}",
        input_token_count=5,
        hidden_states_by_layer={2: np.asarray(vector, dtype=np.float32)},
        final_token_id=10,
        final_token_position=4,
        metadata=metadata,
    )


def test_qwen_direction_pipeline_builds_vector_and_artifact(tmp_path):
    activation_run = tmp_path / "activations"
    checkpoints = [
        _checkpoint("pair-1-a", "a", [2.0, 0.0]),
        _checkpoint("pair-1-b", "b", [0.0, 0.0]),
        _checkpoint("pair-2-a", "a", [4.0, 0.0]),
        _checkpoint("pair-2-b", "b", [0.0, 0.0]),
    ]
    write_activation_batch(
        checkpoints,
        activation_run,
        task_manifest_sha256="task-manifest-digest",
        code_commit="test-commit",
        run_metadata={"purpose": "direction_pipeline_test"},
    )

    shard_paths = []
    for shard_index, shard_checkpoints in enumerate((checkpoints[:2], checkpoints[2:])):
        shard_path = tmp_path / f"shard-{shard_index}"
        write_activation_batch(
            shard_checkpoints,
            shard_path,
            task_manifest_sha256="task-manifest-digest",
            code_commit="test-commit",
            run_metadata={"purpose": "direction_pipeline_shard_test"},
        )
        shard_paths.append(shard_path)
    merged_run = tmp_path / "merged"
    merge_command = [sys.executable, str(REPO_ROOT / "experiments/merge_activation_runs.py")]
    for shard_path in shard_paths:
        merge_command.extend(["--input-run", str(shard_path)])
    merge_command.extend(["--output-dir", str(merged_run)])
    subprocess.run(merge_command, check=True, cwd=REPO_ROOT)
    assert json.loads((merged_run / "manifest.json").read_text())["stats"]["total_prompts"] == 4

    vector_path = tmp_path / "direction.npy"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "experiments/build_direction_vector.py"),
            "--activation-run",
            str(merged_run),
            "--layer",
            "2",
            "--output",
            str(vector_path),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    np.testing.assert_allclose(np.load(vector_path), [3.0, 0.0])

    direction_path = tmp_path / "direction.npz"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "experiments/build_direction_artifact.py"),
            "--activation-run",
            str(merged_run),
            "--vector",
            str(vector_path),
            "--layer",
            "2",
            "--output",
            str(direction_path),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    direction = load_direction_artifact(direction_path)
    assert direction.layer == 2
    assert direction.serving_settings["prompt_serialization"] == "qwen_chat_template"
    assert direction.vector.tolist() == [3.0, 0.0]

    diagnostics = json.loads((tmp_path / "direction.json").read_text())
    assert diagnostics["pair_count"] == 2
