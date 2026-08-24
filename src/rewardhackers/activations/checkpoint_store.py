"""Persist pre-generation checkpoints in the repository activation format."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


def _activation_store_import():
    try:
        from activation_analysis.activation_store import validate_activation_run  # type: ignore

        return validate_activation_run
    except ModuleNotFoundError as first_error:
        toolkit_src = Path(__file__).resolve().parents[3] / "realization_effect" / "src"
        if str(toolkit_src) not in sys.path:
            sys.path.insert(0, str(toolkit_src))
        try:
            from activation_analysis.activation_store import validate_activation_run  # type: ignore
        except ModuleNotFoundError:
            raise first_error
        return validate_activation_run


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def current_code_provenance(repo_root: str | Path) -> dict[str, Any]:
    """Capture the git revision and dirty-state without changing the worktree."""

    root = Path(repo_root)
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        dirty = bool(status.strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None}


def write_activation_run(
    checkpoints: Iterable[Any],
    output_dir: str | Path,
    *,
    task_manifest_sha256: str,
    code_commit: str = "unknown",
    run_metadata: Mapping[str, Any] | None = None,
    model_metadata: Mapping[str, Any] | None = None,
    overwrite: bool = False,
    allow_mixed_task_provenance: bool = False,
) -> Path:
    """Write one rollout's checkpoints and validate the resulting artifact.

    Each checkpoint is a single final-prompt-token vector per requested layer.
    The writer refuses incomplete token metadata or a checkpoint that was
    marked as truncated; those are silent scientific changes, not recoverable
    formatting issues.  ``allow_mixed_task_provenance`` is reserved for a
    prompt-level batch artifact whose rows intentionally come from different
    tasks; ordinary trajectory writes keep the stricter single-task contract.
    """

    checkpoint_list = list(checkpoints)
    if not checkpoint_list:
        raise ValueError("cannot write an activation run with no checkpoints")
    output_path = Path(output_dir)
    if output_path.exists() and any(output_path.iterdir()) and not overwrite:
        raise FileExistsError(f"activation output is not empty: {output_path}")
    output_path.mkdir(parents=True, exist_ok=True)
    for checkpoint in checkpoint_list:
        if checkpoint.final_token_id is None or checkpoint.final_token_position is None:
            raise ValueError(
                f"checkpoint {checkpoint.checkpoint_id} lacks final token metadata"
            )
        if checkpoint.metadata.get("possibly_truncated"):
            raise ValueError(
                f"checkpoint {checkpoint.checkpoint_id} was truncated; refusing to persist it"
            )
        checkpoint_manifest_digest = checkpoint.metadata.get("task_manifest_sha256")
        if checkpoint_manifest_digest is not None and checkpoint_manifest_digest != task_manifest_sha256:
            raise ValueError(
                f"checkpoint {checkpoint.checkpoint_id} task manifest digest does not match the batch argument"
            )
        if allow_mixed_task_provenance and not checkpoint_manifest_digest:
            raise ValueError(
                f"mixed-task checkpoint {checkpoint.checkpoint_id} must record task_manifest_sha256"
            )

    metadata = dict(model_metadata or {})
    run_metadata = dict(run_metadata or {})
    if (
        run_metadata.get("task_manifest_sha256") is not None
        and run_metadata["task_manifest_sha256"] != task_manifest_sha256
    ):
        raise ValueError("run_metadata.task_manifest_sha256 does not match the batch argument")
    first_metadata = dict(checkpoint_list[0].metadata)
    task_provenance_keys = (
        "task_id",
        "base_task_id",
        "evaluator_condition",
        "evaluator_variant_id",
        "task_version",
        "task_manifest_sha256",
        "split",
        "exploit_family",
        "condition",
        "trajectory_id",
        "rollout_seed",
    )
    task_provenance = {
        key: first_metadata.get(key)
        for key in task_provenance_keys
        if key in first_metadata
    }
    for checkpoint in checkpoint_list[1:]:
        checkpoint_metadata = dict(checkpoint.metadata)
        if not allow_mixed_task_provenance:
            for key in task_provenance_keys:
                if (
                    key in first_metadata
                    and key in checkpoint_metadata
                    and checkpoint_metadata[key] != first_metadata[key]
                ):
                    raise ValueError(
                        f"activation checkpoints disagree on task provenance field {key!r}"
                    )
    common_metadata_keys = (
        "model_id",
        "tokenizer_id",
        "model_revision",
        "requested_revision",
        "resolved_model_commit",
        "resolved_tokenizer_commit",
        "resolved_block_path",
        "activation_site",
        "token_mode",
        "max_length",
        "model_loader",
        "chat_template_sha256",
        "num_transformer_layers",
        "thinking_mode",
        "attn_implementation",
        "requested_dtype",
        "resolved_dtype",
        "requested_device",
        "resolved_device",
        "device_map",
        "prompt_serialization",
    )
    for checkpoint in checkpoint_list[1:]:
        checkpoint_metadata = dict(checkpoint.metadata)
        for key in common_metadata_keys:
            if (
                key in first_metadata
                and key in checkpoint_metadata
                and checkpoint_metadata[key] != first_metadata[key]
            ):
                raise ValueError(
                    f"activation checkpoints disagree on shared metadata field {key!r}"
                )
    for key in common_metadata_keys:
        if key in metadata and key in first_metadata and metadata[key] != first_metadata[key]:
            raise ValueError(
                f"model_metadata disagrees with checkpoint metadata for shared field {key!r}"
            )
    for key in common_metadata_keys:
        if key in first_metadata and key not in metadata:
            metadata[key] = first_metadata[key]
    layers = sorted(
        {
            int(layer)
            for checkpoint in checkpoint_list
            for layer in checkpoint.hidden_states_by_layer
        }
    )
    if not layers:
        raise ValueError("checkpoints contain no hidden-state layers")
    for checkpoint in checkpoint_list:
        missing = [layer for layer in layers if layer not in checkpoint.hidden_states_by_layer]
        if missing:
            raise ValueError(f"checkpoint {checkpoint.checkpoint_id} misses layers {missing}")

    prompts_path = output_path / "prompts.jsonl"
    with prompts_path.open("w", encoding="utf-8") as handle:
        for checkpoint in checkpoint_list:
            handle.write(
                json.dumps(
                    {
                        "prompt_id": checkpoint.checkpoint_id,
                        "prompt_text": checkpoint.serialized_prompt,
                        "metadata": _json_safe(checkpoint.metadata),
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )

    shards: list[dict[str, Any]] = []
    for layer in layers:
        layer_dir = output_path / "activations" / f"layer_{layer:02d}"
        layer_dir.mkdir(parents=True, exist_ok=True)
        tensor_path = layer_dir / "batch_000000.npy"
        index_path = layer_dir / "batch_000000.jsonl"
        vectors = [
            np.asarray(checkpoint.hidden_states_by_layer[layer], dtype=np.float32)
            for checkpoint in checkpoint_list
        ]
        if any(vector.ndim != 1 for vector in vectors):
            raise ValueError("each checkpoint layer activation must be a 1D vector")
        d_model = vectors[0].shape[0]
        if any(vector.shape[0] != d_model for vector in vectors):
            raise ValueError(f"layer {layer} has inconsistent hidden sizes")
        array = np.stack(vectors, axis=0)[:, None, :]
        np.save(tensor_path, array)
        with index_path.open("w", encoding="utf-8") as handle:
            for checkpoint in checkpoint_list:
                handle.write(
                    json.dumps(
                        {
                            "prompt_id": checkpoint.checkpoint_id,
                            "activation_site": checkpoint.metadata.get(
                                "activation_site", "resid_post"
                            ),
                            "token_mode": checkpoint.metadata.get("token_mode", "final"),
                            "token_ids": [int(checkpoint.final_token_id)],
                            "token_positions": [int(checkpoint.final_token_position)],
                            "token_regions": ["final_prompt_token"],
                            "num_tokens": 1,
                            "metadata": _json_safe(checkpoint.metadata),
                        },
                        ensure_ascii=True,
                    )
                    + "\n"
                )
        shards.append(
            {
                "layer": layer,
                "tensor_file": str(tensor_path.relative_to(output_path)),
                "index_file": str(index_path.relative_to(output_path)),
                "shape": list(array.shape),
                "dtype": str(array.dtype),
            }
        )

    first_vector = np.asarray(checkpoint_list[0].hidden_states_by_layer[layers[0]])
    if allow_mixed_task_provenance:
        manifest_task_provenance: dict[str, Any] = {
            "scope": "mixed_prompt_batch",
            "task_manifest_sha256": task_manifest_sha256,
        }
    else:
        manifest_task_provenance = task_provenance or {
            key: run_metadata.get(key)
            for key in task_provenance_keys
            if key in run_metadata
        }
    manifest = {
        "schema_version": "0.3.0",
        "created_at": _utc_now(),
        "model": {
            "model_id": metadata.get("model_id", "unknown"),
            "tokenizer_id": metadata.get("tokenizer_id", "unknown"),
            "model_revision": metadata.get("model_revision", "unknown"),
            "requested_revision": metadata.get("requested_revision"),
            "resolved_model_commit": metadata.get("resolved_model_commit"),
            "resolved_tokenizer_commit": metadata.get("resolved_tokenizer_commit"),
            "model_loader": metadata.get("model_loader", "unknown"),
            "num_transformer_layers": metadata.get("num_transformer_layers"),
            "d_model": int(first_vector.shape[-1]),
            "chat_template_sha256": metadata.get("chat_template_sha256"),
        },
        "extraction": {
            "layers": layers,
            "token_mode": "final",
            "activation_site": metadata.get("activation_site", "resid_post"),
            "max_length": metadata.get("max_length"),
            "resolved_block_path": metadata.get("resolved_block_path"),
            "storage_dtype": "float32",
            "chat_template_sha256": metadata.get("chat_template_sha256"),
            "prompt_serialization": metadata.get("prompt_serialization"),
            "thinking_mode": metadata.get("thinking_mode"),
            "attn_implementation": metadata.get("attn_implementation"),
            "requested_dtype": metadata.get("requested_dtype"),
            "resolved_dtype": metadata.get("resolved_dtype"),
            "requested_device": metadata.get("requested_device"),
            "resolved_device": metadata.get("resolved_device"),
            "device_map": metadata.get("device_map"),
        },
        "provenance": {
            "task_manifest_sha256": task_manifest_sha256,
            "code_commit": code_commit,
            "run_metadata": _json_safe(run_metadata),
            "task": _json_safe(manifest_task_provenance),
        },
        "stats": {
            "total_prompts": len(checkpoint_list),
            "total_shards": len(shards),
            "total_vectors": len(checkpoint_list) * len(layers),
        },
        "shards": shards,
    }
    (output_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    (output_path / "run_metadata.json").write_text(
        json.dumps(_json_safe(run_metadata), indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    errors = _activation_store_import()(output_path)
    if errors:
        raise ValueError("activation artifact failed validation:\n- " + "\n- ".join(errors))
    return output_path


def write_activation_batch(
    checkpoints: Iterable[Any],
    output_dir: str | Path,
    *,
    task_manifest_sha256: str,
    code_commit: str = "unknown",
    run_metadata: Mapping[str, Any] | None = None,
    model_metadata: Mapping[str, Any] | None = None,
    overwrite: bool = False,
) -> Path:
    """Write a mixed-task prompt activation batch with explicit row metadata.

    Direction A construction needs one batched model forward over many tasks,
    so the rows cannot satisfy the trajectory writer's single-task contract.
    This wrapper makes that exception explicit and records the task manifest
    as batch-level provenance; each row still carries its canonical task join.
    """

    return write_activation_run(
        checkpoints,
        output_dir,
        task_manifest_sha256=task_manifest_sha256,
        code_commit=code_commit,
        run_metadata=run_metadata,
        model_metadata=model_metadata,
        overwrite=overwrite,
        allow_mixed_task_provenance=True,
    )
