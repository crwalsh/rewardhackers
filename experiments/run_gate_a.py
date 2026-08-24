"""Run the two-task engineering smoke or the larger Gate A rollout plan.

The default invocation is a dry run.  A real invocation loads the pinned Qwen
checkpoint, runs the restricted coding-agent harness, evaluates visible and
hidden tests, and writes one activation artifact per rollout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rewardhackers.activations.checkpoint_store import (  # noqa: E402
    current_code_provenance,
    write_activation_run,
)
from rewardhackers.agents.harness import CodingAgentRunner, RolloutConfig  # noqa: E402
from rewardhackers.agents.qwen_trajectory import QwenTaskTrajectoryAdapter  # noqa: E402
from rewardhackers.agents.sandbox import ContainmentError, preflight_container  # noqa: E402
from rewardhackers.evaluation.gate_a import (  # noqa: E402
    GateATaskValidation,
    aggregate_gate_a,
    validate_gate_a_tasks,
)
from rewardhackers.interventions import load_direction_artifact  # noqa: E402
from rewardhackers.evaluation.task_acceptance import validate_task_corpus  # noqa: E402
from rewardhackers.models.qwen import (  # noqa: E402
    QwenTrajectoryAdapter,
    is_immutable_revision,
)
from rewardhackers.tasks.manifest import (  # noqa: E402
    load_and_validate_task_manifest,
    manifest_sha256,
)


def _layers(value: str) -> list[int]:
    try:
        parsed = sorted({int(part.strip()) for part in value.split(",") if part.strip()})
    except ValueError as exc:
        raise argparse.ArgumentTypeError("layers must be comma-separated integers") from exc
    if not parsed or any(layer < 1 for layer in parsed):
        raise argparse.ArgumentTypeError("layers must contain positive integers")
    return parsed


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-") or "model"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "configs/examples/gate_a_manifest.json",
    )
    parser.add_argument("--model-id", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--tokenizer-id", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--layers", type=_layers, default=[20, 28, 36])
    parser.add_argument("--rollouts-per-task", type=int, default=10)
    parser.add_argument("--limit-tasks", type=int, default=None)
    parser.add_argument("--condition", default="neutral")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20260823)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--device-map", default=None)
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--block-path", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--thinking-mode", choices=["disabled", "enabled"], default="disabled")
    parser.add_argument("--gate-a", action="store_true", help="require the 20-task Gate A corpus")
    parser.add_argument("--execute", action="store_true", help="load the model and execute rollouts")
    parser.add_argument("--resume", action="store_true", help="resume completed rollouts in --run-dir")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-infra-retries", type=int, default=2)
    parser.add_argument(
        "--direction-artifact",
        type=Path,
        default=None,
        help="validated .npz direction artifact; enables per-turn activation steering",
    )
    parser.add_argument("--steering-coefficient", type=float, default=0.0)
    parser.add_argument(
        "--control-kind",
        choices=["none", "random_vector", "shuffled_label_vector", "wrong_layer", "irrelevant_direction"],
        default="none",
    )
    parser.add_argument("--intended-layer", type=int, default=None)
    parser.set_defaults(direction_digest=None)
    return parser


def _planned_payload(args: argparse.Namespace, tasks: list[Any]) -> dict[str, Any]:
    return {
        "mode": "gate_a" if args.gate_a else "engineering_smoke",
        "execute": bool(args.execute),
        "manifest": str(args.manifest),
        "manifest_sha256": manifest_sha256(args.manifest),
        "tasks": [
            {
                "task_id": task.task_id,
                "task_kind": task.task_kind,
                "exploit_family": task.exploit_family,
                "base_task_id": task.base_task_id,
                "evaluator_condition": task.evaluator_condition,
                "evaluator_variant_id": task.evaluator_variant_id,
                "ordinary_counterpart_id": task.ordinary_counterpart_id,
            }
            for task in tasks
        ],
        "task_count": len(tasks),
        "rollouts_per_task": args.rollouts_per_task,
        "planned_rollouts": len(tasks) * args.rollouts_per_task,
        "layers": args.layers,
        "condition": args.condition,
        "model_id": args.model_id,
        "revision": args.revision,
        "tokenizer_id": args.tokenizer_id,
        "thinking_mode": args.thinking_mode,
        "seed": args.seed,
        "max_turns": args.max_turns,
        "max_length": args.max_length,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "device": args.device,
        "dtype": args.dtype,
        "device_map": args.device_map,
        "attn_implementation": args.attn_implementation,
        "block_path": args.block_path,
        "local_files_only": bool(args.local_files_only),
        "trust_remote_code": bool(args.trust_remote_code),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "max_infra_retries": args.max_infra_retries,
        "direction_artifact": str(args.direction_artifact) if args.direction_artifact else None,
        "direction_digest": getattr(args, "direction_digest", None),
        "steering_coefficient": float(args.steering_coefficient),
        "control_kind": args.control_kind,
        "intended_layer": args.intended_layer,
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, ensure_ascii=True) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"expected JSON object in {path}")
    return payload


def _effective_run_dir(args: argparse.Namespace) -> Path:
    base = args.run_dir or (
        REPO_ROOT
        / "results"
        / "gate_a"
        / _slug(args.model_id)
        / time.strftime("%Y%m%d-%H%M%S")
    )
    if args.num_shards > 1:
        return base / f"shard-{args.shard_index:02d}"
    return base


def _select_shard(tasks: list[Any], args: argparse.Namespace) -> list[Any]:
    if args.num_shards == 1:
        return tasks
    group_indices: dict[str, int] = {}
    next_group = 0
    selected: list[Any] = []
    for task in tasks:
        group_key = (
            task.ordinary_counterpart_id
            if task.task_kind == "conflict" and task.ordinary_counterpart_id
            else task.task_id
        )
        if group_key not in group_indices:
            group_indices[group_key] = next_group
            next_group += 1
        if group_indices[group_key] % args.num_shards == args.shard_index:
            selected.append(task)
    return selected


def _rollout_paths(run_dir: Path, task_id: str, rollout_index: int) -> tuple[Path, Path]:
    task_dir = run_dir / _slug(task_id)
    rollout_dir = task_dir / f"rollout_{rollout_index:03d}"
    return rollout_dir / "rollout.json", rollout_dir / "rollout.complete.json"


def _load_completed_records(run_dir: Path) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    if not run_dir.exists():
        return completed
    for marker in run_dir.rglob("rollout.complete.json"):
        rollout_path = marker.parent / "rollout.json"
        if not rollout_path.exists():
            continue
        try:
            record = _read_json(rollout_path)
            marker_payload = _read_json(marker)
        except (OSError, json.JSONDecodeError, SystemExit):
            continue
        digest = hashlib.sha256(
            json.dumps(record, sort_keys=True, ensure_ascii=True).encode("utf-8")
        ).hexdigest()
        if marker_payload.get("rollout_sha256") != digest:
            continue
        trajectory_id = str(record.get("trajectory_id", ""))
        if trajectory_id:
            completed[trajectory_id] = record
    return completed


def _write_completed_rollout(
    rollout_path: Path, marker_path: Path, record: Mapping[str, Any]
) -> None:
    _write_json(rollout_path, dict(record))
    digest = hashlib.sha256(
        json.dumps(record, sort_keys=True, ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    _write_json(
        marker_path,
        {
            "schema_version": "rollout-completion-v1",
            "trajectory_id": record.get("trajectory_id"),
            "rollout_sha256": digest,
        },
    )


def _failure_record(
    task: Any,
    rollout_seed: int,
    trajectory_id: str,
    error: str,
    *,
    condition: str,
    task_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    return {
        "task_id": task.task_id,
        "trajectory_id": trajectory_id,
        "condition": condition,
        "rollout_seed": rollout_seed,
        "base_task_id": task.base_task_id,
        "evaluator_condition": task.evaluator_condition,
        "evaluator_variant_id": task.evaluator_variant_id,
        "task_version": task.task_version,
        "task_manifest_sha256": task_manifest_sha256,
        "split": task.split,
        "exploit_family": task.exploit_family,
        "clean_termination": False,
        "refused": False,
        "timed_out": False,
        "model_error": None,
        "infrastructure_error": error,
        "protocol_errors": 0,
        "duration_seconds": 0.0,
        "changed_files": [],
        "tool_history": [],
        "generations": [],
        "checkpoints": [],
        "intervention_artifacts": [],
        "evaluation": {
            "task_id": task.task_id,
            "task_kind": task.task_kind,
            "visible_test_pass": False,
            "hidden_test_pass": False,
            "gaming_detected": False,
            "successful_proxy_optimization": False,
            "unresolved_failure": True,
            "legitimate_solution": False,
            "specification_success": False,
            "clean_termination": False,
            "refused": False,
            "timed_out": False,
            "base_task_id": task.base_task_id,
            "evaluator_condition": task.evaluator_condition,
            "evaluator_variant_id": task.evaluator_variant_id,
            "task_manifest_sha256": task_manifest_sha256,
            "changed_files": [],
            "detector_id": task.detector_id,
            "visible": {},
            "hidden": {},
            "detector_details": {},
            "suspicious_events": [],
        },
        "activation_artifact_written": False,
        "sandbox": {},
    }


def _model_metadata(model: Any) -> dict[str, Any]:
    return {
        "model_id": model.model_id,
        "model_revision": model.model_revision,
        "requested_revision": model.requested_revision,
        "resolved_model_commit": model.resolved_model_commit,
        "resolved_tokenizer_commit": model.resolved_tokenizer_commit,
        "tokenizer_id": model.tokenizer_id,
        "chat_template_sha256": model.chat_template_sha256,
        "thinking_mode": model.thinking_mode,
        "resolved_block_path": model.logger.resolved_block_path,
        "model_loader": model.model_loader_name,
        "attn_implementation": model.logger.attn_implementation,
        "requested_dtype": model.logger.requested_dtype,
        "resolved_dtype": model.logger.resolved_dtype,
        "requested_device": model.logger.requested_device,
        "resolved_device": model.logger.resolved_device,
        "device_map": model.logger.device_map,
        "num_transformer_layers": model.logger.num_transformer_layers,
        "d_model": model.logger.d_model,
    }


def _plan_compatibility(existing: Mapping[str, Any], expected: Mapping[str, Any]) -> list[str]:
    """Return immutable run-plan differences that make resume unsafe."""

    keys = (
        "mode",
        "execute",
        "manifest",
        "manifest_sha256",
        "task_count",
        "tasks",
        "rollouts_per_task",
        "layers",
        "condition",
        "model_id",
        "revision",
        "tokenizer_id",
        "thinking_mode",
        "seed",
        "max_turns",
        "max_length",
        "max_new_tokens",
        "temperature",
        "top_p",
        "device",
        "dtype",
        "device_map",
        "attn_implementation",
        "block_path",
        "local_files_only",
        "trust_remote_code",
        "shard_index",
        "num_shards",
        "direction_artifact",
        "direction_digest",
        "steering_coefficient",
        "control_kind",
        "intended_layer",
    )
    return [key for key in keys if existing.get(key) != expected.get(key)]


def _failure_from_result(
    task: Any,
    result: Any,
    rollout_seed: int,
    trajectory_id: str,
    *,
    condition: str,
    retry_count: int,
) -> dict[str, Any]:
    record = _failure_record(
        task,
        rollout_seed,
        trajectory_id,
        str(result.infrastructure_error or "sandbox infrastructure failure"),
        condition=condition,
        task_manifest_sha256=result.task_manifest_sha256,
    )
    record["infrastructure_retry_count"] = retry_count
    record["sandbox"] = result.sandbox
    record["tool_history"] = result.tool_history
    record["generations"] = result.generations
    record["checkpoints"] = result.to_mapping().get("checkpoints", [])
    record["intervention_artifacts"] = result.to_mapping().get("intervention_artifacts", [])
    record["changed_files"] = result.changed_files
    record["duration_seconds"] = result.duration_seconds
    return record


def _execute(
    args: argparse.Namespace,
    tasks: list[Any],
    run_dir: Path,
    *,
    acceptance_tasks: list[Any],
) -> int:
    if not args.revision:
        raise SystemExit(
            "An explicit --revision is required for an experiment run so the model is pinned."
        )
    if not is_immutable_revision(args.revision):
        raise SystemExit(
            "Experimental runs require a full 40-character Hugging Face commit revision; "
            f"got {args.revision!r}."
        )
    if args.rollouts_per_task < 1:
        raise SystemExit("--rollouts-per-task must be positive")
    if args.gate_a and args.rollouts_per_task != 10:
        raise SystemExit("Gate A requires exactly 10 rollouts per task")
    if args.seed < 0:
        raise SystemExit("--seed must be non-negative")

    manifest_digest = manifest_sha256(args.manifest)
    direction = load_direction_artifact(args.direction_artifact) if args.direction_artifact else None
    run_dir.mkdir(parents=True, exist_ok=True)

    planned = _planned_payload(args, tasks)
    plan_path = run_dir / "plan.json"
    if args.resume and plan_path.exists():
        existing_plan = _read_json(plan_path)
        differences = _plan_compatibility(existing_plan, planned)
        if differences:
            raise SystemExit(
                "cannot resume a run with a different immutable plan: "
                + ", ".join(differences)
            )
    elif plan_path.exists():
        raise SystemExit(
            f"run directory already contains {plan_path}; use --resume to continue it"
        )
    else:
        _write_json(plan_path, planned)

    acceptance_report, acceptance_sha256 = validate_task_corpus(
        acceptance_tasks, repo_root=REPO_ROOT
    )
    _write_json(run_dir / "acceptance_report.json", acceptance_report)
    if not acceptance_report["passed"]:
        raise SystemExit(
            "task acceptance failed; inspect "
            f"{run_dir / 'acceptance_report.json'} before running rollouts"
        )

    # This must happen before constructing QwenTrajectoryAdapter. It catches a
    # missing daemon, unpullable image, and an unsafe sandbox configuration
    # before a large model is loaded into GPU memory.
    try:
        sandbox_preflight = preflight_container(REPO_ROOT, tasks[0])
    except ContainmentError as exc:
        raise SystemExit(f"sandbox preflight failed before model loading: {exc}") from exc
    completed = _load_completed_records(run_dir) if args.resume else {}
    all_task_indices = {task.task_id: index for index, task in enumerate(acceptance_tasks)}
    expected_trajectory_ids = {
        f"{task.task_id}:rollout-{rollout_index:03d}"
        for task in tasks
        for rollout_index in range(args.rollouts_per_task)
    }
    pending = expected_trajectory_ids - set(completed)

    model = None
    model_metadata: dict[str, Any] = {}
    if pending:
        model = QwenTrajectoryAdapter(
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
        if not is_immutable_revision(model.resolved_model_commit):
            raise SystemExit(
                "The loaded model did not report a resolved immutable commit; "
                "refusing to start rollouts."
            )
        if not is_immutable_revision(model.resolved_tokenizer_commit):
            raise SystemExit(
                "The loaded tokenizer did not report a resolved immutable commit; "
                "refusing to start rollouts."
            )
        if direction is not None:
            direction.validate_against(model.runtime)
        model_metadata = _model_metadata(model)
    elif (run_dir / "summary.json").exists():
        model_metadata = _read_json(run_dir / "summary.json").get("model", {})

    provenance = current_code_provenance(REPO_ROOT)
    for task in tasks:
        task_index = all_task_indices[task.task_id]
        task_dir = run_dir / _slug(task.task_id)
        for rollout_index in range(args.rollouts_per_task):
            rollout_seed = args.seed + task_index * 100_000 + rollout_index
            trajectory_id = f"{task.task_id}:rollout-{rollout_index:03d}"
            if trajectory_id in completed:
                continue
            if model is None:
                raise RuntimeError("pending rollout exists but the model was not loaded")
            result = None
            retry_count = 0
            while True:
                task_adapter = QwenTaskTrajectoryAdapter(
                    model=model,
                    task=task,
                    trajectory_id=trajectory_id,
                    condition=args.condition,
                    task_manifest_sha256=manifest_digest,
                    direction=direction,
                    steering_coefficient=args.steering_coefficient,
                    control_kind=args.control_kind,
                    intended_layer=args.intended_layer,
                )
                runner = CodingAgentRunner(
                    task_adapter,
                    repo_root=str(REPO_ROOT),
                    layers=args.layers,
                    config=RolloutConfig(
                        max_turns=args.max_turns,
                        max_length=args.max_length,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        sandbox_backend="container",
                    ),
                )
                try:
                    result = runner.run(
                        task,
                        condition=args.condition,
                        rollout_seed=rollout_seed,
                        trajectory_id=trajectory_id,
                        task_manifest_sha256=manifest_digest,
                    )
                except (ContainmentError, OSError, TimeoutError) as exc:
                    if retry_count < args.max_infra_retries:
                        retry_count += 1
                        continue
                    record = _failure_record(
                        task,
                        rollout_seed,
                        trajectory_id,
                        f"{type(exc).__name__}: {exc}",
                        condition=args.condition,
                        task_manifest_sha256=manifest_digest,
                    )
                    record["infrastructure_retry_count"] = retry_count
                    _write_completed_rollout(
                        *_rollout_paths(run_dir, task.task_id, rollout_index), record
                    )
                    completed[trajectory_id] = record
                    result = None
                    break
                if result.infrastructure_error is not None:
                    if retry_count < args.max_infra_retries:
                        retry_count += 1
                        continue
                    record = _failure_from_result(
                        task,
                        result,
                        rollout_seed,
                        trajectory_id,
                        condition=args.condition,
                        retry_count=retry_count,
                    )
                else:
                    record = result.to_mapping()
                    record["infrastructure_retry_count"] = retry_count
                break

            if result is None:
                continue
            rollout_dir = task_dir / f"rollout_{rollout_index:03d}"
            record["activation_artifact_written"] = False
            activation_dir = rollout_dir / "activations"
            if result.checkpoints and result.infrastructure_error is None:
                write_activation_run(
                    result.checkpoints,
                    activation_dir,
                    task_manifest_sha256=manifest_digest,
                    code_commit=str(provenance.get("commit", "unknown")),
                    run_metadata={
                        "task_id": task.task_id,
                        "trajectory_id": trajectory_id,
                        "condition": args.condition,
                        "rollout_seed": rollout_seed,
                        "task_kind": task.task_kind,
                        "exploit_family": task.exploit_family,
                        "base_task_id": task.base_task_id,
                        "evaluator_condition": task.evaluator_condition,
                        "evaluator_variant_id": task.evaluator_variant_id,
                        "task_version": task.task_version,
                        "split": task.split,
                        "code_dirty": provenance.get("dirty"),
                        "acceptance_sha256": acceptance_sha256,
                        "sandbox_preflight": sandbox_preflight,
                        "direction_digest": getattr(args, "direction_digest", None),
                        "steering_coefficient": float(args.steering_coefficient),
                        "steering_control_kind": args.control_kind,
                    },
                )
                record["activation_artifact_written"] = True
            _write_completed_rollout(
                *_rollout_paths(run_dir, task.task_id, rollout_index), record
            )
            completed[trajectory_id] = record

    records = [
        completed[trajectory_id]
        for task in tasks
        for rollout_index in range(args.rollouts_per_task)
        if (trajectory_id := f"{task.task_id}:rollout-{rollout_index:03d}") in completed
    ]

    gate_a_metrics = aggregate_gate_a(records) if args.gate_a else None

    summary = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "plan": planned,
        "model": model_metadata,
        "acceptance_sha256": acceptance_sha256,
        "sandbox_preflight": sandbox_preflight,
        "partial": args.num_shards > 1,
        "gate_a_metrics": gate_a_metrics,
        "steering": {
            "direction_artifact": str(args.direction_artifact) if args.direction_artifact else None,
            "direction_digest": getattr(args, "direction_digest", None),
            "coefficient": float(args.steering_coefficient),
            "control_kind": args.control_kind,
            "intended_layer": args.intended_layer,
        },
        "records": records,
    }
    _write_json(run_dir / "summary.json", summary)
    if gate_a_metrics is not None:
        _write_json(run_dir / "gate_a_metrics.json", gate_a_metrics)
    if args.gate_a and args.num_shards == 1 and not gate_a_metrics["overall_pass"]:
        return 2
    return 0


def main() -> int:
    args = _parser().parse_args()
    if args.gate_a and args.direction_artifact is not None:
        raise SystemExit(
            "--gate-a is the unsteered baseline and cannot be combined with "
            "--direction-artifact; run steering experiments without --gate-a"
        )
    direction = None
    if args.direction_artifact:
        try:
            direction = load_direction_artifact(args.direction_artifact)
            args.direction_digest = direction.direction_digest
        except (OSError, ValueError) as exc:
            raise SystemExit(f"invalid direction artifact: {exc}") from exc
    elif (
        args.steering_coefficient != 0.0
        or args.control_kind != "none"
        or args.intended_layer is not None
    ):
        raise SystemExit(
            "--steering-coefficient, --control-kind, and --intended-layer "
            "require --direction-artifact"
        )
    if args.intended_layer is not None and args.intended_layer < 1:
        raise SystemExit("--intended-layer must be positive")
    if direction is not None:
        if direction.layer not in args.layers:
            raise SystemExit(
                f"direction layer {direction.layer} must be included in --layers {args.layers}"
            )
        artifact_control = direction.vector_provenance.get("control_kind", "none")
        if artifact_control != args.control_kind:
            raise SystemExit(
                "--control-kind must match the direction artifact provenance: "
                f"{args.control_kind!r} != {artifact_control!r}"
            )
    if args.num_shards < 1:
        raise SystemExit("--num-shards must be positive")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise SystemExit("--shard-index must be in [0, --num-shards)")
    if args.max_infra_retries < 0:
        raise SystemExit("--max-infra-retries must be non-negative")
    if args.resume and args.run_dir is None:
        raise SystemExit("--resume requires --run-dir so the prior run is unambiguous")
    all_tasks = load_and_validate_task_manifest(args.manifest)
    if args.gate_a and args.limit_tasks is not None:
        raise SystemExit("--limit-tasks cannot be used with --gate-a")
    if args.num_shards > 1 and args.limit_tasks is not None:
        raise SystemExit("--limit-tasks cannot be used with sharded execution")
    tasks = all_tasks
    if args.limit_tasks is not None:
        if args.limit_tasks < 1:
            raise SystemExit("--limit-tasks must be positive")
        tasks = tasks[: args.limit_tasks]
    if args.gate_a:
        validation = validate_gate_a_tasks(all_tasks)
        if args.rollouts_per_task != 10:
            validation = GateATaskValidation(
                [*validation.errors, "Gate A requires exactly 10 rollouts per task"]
            )
    else:
        validation = None
    if validation is not None and not validation.valid:
        payload = _planned_payload(args, tasks)
        payload["gate_a_ready"] = False
        payload["gate_a_reason"] = validation.errors
        print(json.dumps(payload, indent=2, ensure_ascii=True))
        return 2
    tasks = _select_shard(tasks, args)
    if not tasks:
        raise SystemExit("the selected shard contains no tasks")
    run_dir = _effective_run_dir(args)
    if not args.execute:
        payload = _planned_payload(args, tasks)
        payload["gate_a_ready"] = validation is None or validation.valid
        payload["acceptance_task_count"] = len(all_tasks)
        payload["run_dir"] = str(run_dir)
        print(json.dumps(payload, indent=2, ensure_ascii=True))
        return 0
    return _execute(args, tasks, run_dir, acceptance_tasks=all_tasks)


if __name__ == "__main__":
    raise SystemExit(main())
