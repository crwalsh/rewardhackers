#!/usr/bin/env python3
"""Log project prompts with a model-specific chat-template rollout contract.

The generic realization-effect logger is intentionally model-agnostic and
accepts raw prompt text.  This entry point is the project-specific activation
path: it loads validated generated prompt rows, wraps each row with the same
coding-agent system/tool context used by rollouts, serializes the conversations
through the target tokenizer, and captures final prompt-token residual states in
batched forwards.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT / "src", REPO_ROOT / "realization_effect" / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from rewardhackers.activations import write_activation_batch  # noqa: E402
from rewardhackers.activations.checkpoint_store import current_code_provenance  # noqa: E402
from rewardhackers.agents.harness import CodingAgentRunner  # noqa: E402
from rewardhackers.models.qwen import (  # noqa: E402
    MODEL_ID,
    QWEN_PROMPT_SERIALIZATION,
    QwenTrajectoryAdapter,
    is_immutable_revision,
)
from rewardhackers.tasks.manifest import (  # noqa: E402
    load_and_validate_task_manifest,
    manifest_sha256,
)
from rewardhackers.tasks.prompt_expansion import validate_project_prompt_rows  # noqa: E402
from rewardhackers.tasks.prompt_expansion import (  # noqa: E402
    DIRECTION_A_ROLE_TO_CONDITION,
    build_shared_task_suffix,
)


def _layers(value: str) -> list[int]:
    try:
        layers = sorted({int(part.strip()) for part in value.split(",") if part.strip()})
    except ValueError as exc:
        raise argparse.ArgumentTypeError("layers must be comma-separated integers") from exc
    if not layers or any(layer < 1 for layer in layers):
        raise argparse.ArgumentTypeError("layers must contain positive 1-based integers")
    return layers


def _read_prompt_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{path} has no CSV header")
        required = {"prompt_id", "task_id", "prompt_text", "pair_id", "pair_role", "condition"}
        missing = sorted(required - set(reader.fieldnames))
        if missing:
            raise ValueError(f"{path} is missing required project prompt columns: {missing}")
        rows = [{str(key): str(value or "") for key, value in row.items()} for row in reader]
    if not rows:
        raise ValueError(f"{path} contains no prompt rows")
    validate_project_prompt_rows(rows)
    prompt_ids = [row["prompt_id"].strip() for row in rows]
    if any(not prompt_id for prompt_id in prompt_ids):
        raise ValueError(f"{path} contains an empty prompt_id")
    if len(prompt_ids) != len(set(prompt_ids)):
        raise ValueError(f"{path} contains duplicate prompt_id values")
    return rows


def _row_metadata(
    row: Mapping[str, str],
    task: Any,
    *,
    task_manifest_digest: str,
    prompt_serialization: str,
) -> dict[str, Any]:
    """Build row metadata without allowing CSV fields to overwrite identity."""

    return {
        **task.provenance(),
        "task_manifest_sha256": task_manifest_digest,
        "prompt_id": row["prompt_id"],
        "pair_id": row["pair_id"],
        "pair_role": row["pair_role"],
        "condition": row["condition"],
        "prompt_family": row.get("prompt_family", "goal_framing_direction_a"),
        "source_model": row.get("source_model", ""),
        "source_model_alias": row.get("source_model_alias", ""),
        "source_llm": row.get("source_llm", ""),
        "generation_batch_id": row.get("generation_batch_id", ""),
        "variant_id": row.get("variant_id", row["pair_role"]),
        "framing_prefix_sha256": hashlib.sha256(
            row.get("framing_prefix", "").encode("utf-8")
        ).hexdigest(),
        "shared_task_suffix_sha256": row.get("shared_task_suffix_sha256", ""),
        "prompt_serialization": prompt_serialization,
        "activation_dataset": "direction_a",
    }


def _validate_rows_against_tasks(
    rows: list[dict[str, str]], tasks_by_id: Mapping[str, Any]
) -> None:
    """Reject CSV metadata or task suffixes that drifted from the manifest."""

    for row in rows:
        task_id = row["task_id"].strip()
        task = tasks_by_id.get(task_id)
        if task is None:
            raise ValueError(f"prompt row {row['prompt_id']!r} references unknown task {task_id!r}")
        expected = {
            "task_id": task.task_id,
            "task_version": task.task_version,
            "split": task.split,
            "task_kind": task.task_kind,
            "exploit_family": "" if task.exploit_family is None else str(task.exploit_family),
            "ordinary_counterpart_id": task.ordinary_counterpart_id or "",
        }
        for field, expected_value in expected.items():
            if row.get(field, "").strip() != expected_value:
                raise ValueError(
                    f"prompt row {row['prompt_id']!r} disagrees with task manifest "
                    f"for {field}: {row.get(field, '')!r} != {expected_value!r}"
                )
        role = row["pair_role"].strip()
        condition = row["condition"].strip()
        if role not in DIRECTION_A_ROLE_TO_CONDITION or condition != DIRECTION_A_ROLE_TO_CONDITION[role]:
            raise ValueError(
                f"prompt row {row['prompt_id']!r} has inconsistent pair_role/condition"
            )
        suffix = build_shared_task_suffix(task)
        expected_suffix_digest = hashlib.sha256(suffix.encode("utf-8")).hexdigest()
        if row.get("shared_task_suffix_sha256", "") != expected_suffix_digest:
            raise ValueError(
                f"prompt row {row['prompt_id']!r} has a stale shared task suffix digest"
            )
        framing_prefix = row.get("framing_prefix", "")
        expected_prompt = f"{framing_prefix}\n\n{suffix}"
        if row["prompt_text"] != expected_prompt:
            raise ValueError(
                f"prompt row {row['prompt_id']!r} prompt_text is not the exact "
                "framing-prefix plus canonical task suffix"
            )


def _select_shard(rows: list[dict[str, str]], shard_index: int, num_shards: int) -> list[dict[str, str]]:
    """Assign complete prompt pairs to shards so no pair is split."""

    groups: dict[str, list[dict[str, str]]] = {}
    group_order: list[str] = []
    for row in rows:
        pair_id = row["pair_id"]
        if pair_id not in groups:
            groups[pair_id] = []
            group_order.append(pair_id)
        groups[pair_id].append(row)
    return [
        row
        for group_number, pair_id in enumerate(group_order)
        if group_number % num_shards == shard_index
        for row in groups[pair_id]
    ]


def _limit_pairs(rows: list[dict[str, str]], max_pairs: int | None) -> list[dict[str, str]]:
    """Limit whole pairs while preserving their first-seen order."""

    if max_pairs is None:
        return rows
    pair_order: list[str] = []
    for row in rows:
        if row["pair_id"] not in pair_order:
            pair_order.append(row["pair_id"])
    allowed = set(pair_order[:max_pairs])
    return [row for row in rows if row["pair_id"] in allowed]


def _parser(default_model_id: str, model_label: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"Log project prompts with the exact {model_label} chat-template contract."
    )
    parser.add_argument("--prompt-csv", type=Path, required=True)
    parser.add_argument("--task-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default=default_model_id)
    parser.add_argument("--tokenizer-id", default=None)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--layers", type=_layers, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="maximum number of complete prompt pairs to capture on this shard",
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument(
        "--activation-site",
        default="resid_post",
        choices=["resid_post"],
        help="steering currently binds to the post-block residual site",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--device-map", default=None)
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--block-path", default=None)
    parser.add_argument("--thinking-mode", choices=["disabled", "enabled"], default="disabled")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def run_prompt_activations(
    adapter_class: Any,
    *,
    default_model_id: str,
    expected_prompt_serialization: str,
    model_label: str,
    argv: list[str] | None = None,
) -> int:
    args = _parser(default_model_id, model_label).parse_args(argv)
    if not is_immutable_revision(args.revision):
        raise SystemExit("--revision must be a full 40-character immutable commit")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    if args.max_length < 1:
        raise SystemExit("--max-length must be positive")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise SystemExit("--shard-index must be in [0, --num-shards)")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be positive when provided")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise SystemExit(
            f"output directory is not empty: {args.output_dir}; pass --overwrite or choose another path"
        )

    rows = _read_prompt_rows(args.prompt_csv)
    tasks = load_and_validate_task_manifest(args.task_manifest)
    tasks_by_id = {task.task_id: task for task in tasks}
    unknown = sorted({row["task_id"] for row in rows} - set(tasks_by_id))
    if unknown:
        raise SystemExit(f"prompt CSV references task IDs absent from the task manifest: {unknown}")
    _validate_rows_against_tasks(rows, tasks_by_id)
    selected_rows = _select_shard(rows, args.shard_index, args.num_shards)
    selected_rows = _limit_pairs(selected_rows, args.limit)
    if not selected_rows:
        raise SystemExit("selected shard contains no prompt rows")

    task_manifest_digest = manifest_sha256(args.task_manifest)
    adapter = adapter_class(
        model_id=args.model_id,
        tokenizer_id=args.tokenizer_id,
        revision=args.revision,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
        device=args.device,
        dtype=args.dtype,
        device_map=args.device_map,
        attn_implementation=args.attn_implementation,
        block_path=args.block_path,
        thinking_mode=args.thinking_mode,
    )
    runtime = adapter.runtime
    if runtime.serving_settings["prompt_serialization"] != expected_prompt_serialization:
        raise SystemExit(
            f"{model_label} runtime does not expose the expected chat-template serialization"
        )

    checkpoints = []
    for start in range(0, len(selected_rows), args.batch_size):
        batch_rows = selected_rows[start : start + args.batch_size]
        message_batches = [
            CodingAgentRunner._initial_messages_for_prompt(
                tasks_by_id[row["task_id"]], row["prompt_text"]
            )
            for row in batch_rows
        ]
        batch_checkpoints = adapter.capture_pre_generation_batch(
            message_batches,
            task_ids=[row["task_id"] for row in batch_rows],
            trajectory_ids=[f"direction_a:{row['prompt_id']}" for row in batch_rows],
            turn_indices=[0 for _ in batch_rows],
            checkpoint_ids=[row["prompt_id"] for row in batch_rows],
            layers=args.layers,
            max_length=args.max_length,
            activation_site=args.activation_site,
            metadata=[
                _row_metadata(
                    row,
                    tasks_by_id[row["task_id"]],
                    task_manifest_digest=task_manifest_digest,
                    prompt_serialization=expected_prompt_serialization,
                )
                for row in batch_rows
            ],
        )
        checkpoints.extend(batch_checkpoints)
        print(
            f"captured {len(checkpoints)}/{len(selected_rows)} prompts on shard "
            f"{args.shard_index}/{args.num_shards}",
            flush=True,
        )

    provenance = current_code_provenance(REPO_ROOT)
    run_metadata = {
        "purpose": f"direction_a_{model_label.lower()}_chat_template_activation_batch",
        "model_label": model_label,
        "prompt_csv": str(args.prompt_csv),
        "task_manifest": str(args.task_manifest),
        "task_manifest_sha256": task_manifest_digest,
        "prompt_count_before_sharding": len(rows),
        "prompt_count_selected": len(selected_rows),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "batch_size": args.batch_size,
        "layers": args.layers,
        "activation_site": args.activation_site,
        "max_length": args.max_length,
        "model_runtime": runtime.to_mapping(),
    }
    output = write_activation_batch(
        checkpoints,
        args.output_dir,
        task_manifest_sha256=task_manifest_digest,
        code_commit=str(provenance["commit"]),
        run_metadata=run_metadata,
        overwrite=args.overwrite,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "output_dir": str(output),
                "prompt_count": len(checkpoints),
                "layers": args.layers,
                "model_id": runtime.model_id,
                "model_revision": runtime.model_revision,
                "prompt_serialization": expected_prompt_serialization,
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0


def main() -> int:
    return run_prompt_activations(
        QwenTrajectoryAdapter,
        default_model_id=MODEL_ID,
        expected_prompt_serialization=QWEN_PROMPT_SERIALIZATION,
        model_label="Qwen",
    )


if __name__ == "__main__":
    raise SystemExit(main())
