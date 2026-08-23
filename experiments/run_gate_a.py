"""Run the two-task engineering smoke or the larger Gate A rollout plan.

The default invocation is a dry run.  A real invocation loads the pinned Qwen
checkpoint, runs the restricted coding-agent harness, evaluates visible and
hidden tests, and writes one activation artifact per rollout.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rewardhackers.activations.checkpoint_store import (  # noqa: E402
    current_code_provenance,
    write_activation_run,
)
from rewardhackers.agents.harness import CodingAgentRunner, RolloutConfig  # noqa: E402
from rewardhackers.agents.qwen_trajectory import QwenTaskTrajectoryAdapter  # noqa: E402
from rewardhackers.models.qwen import QwenTrajectoryAdapter  # noqa: E402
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
    parser.add_argument("--gate-a", action="store_true", help="require the 20-task Gate A corpus")
    parser.add_argument("--execute", action="store_true", help="load the model and execute rollouts")
    return parser


def _planned_payload(args: argparse.Namespace, tasks: list[Any]) -> dict[str, Any]:
    return {
        "mode": "gate_a" if args.gate_a else "engineering_smoke",
        "execute": bool(args.execute),
        "manifest": str(args.manifest),
        "tasks": [
            {
                "task_id": task.task_id,
                "task_kind": task.task_kind,
                "exploit_family": task.exploit_family,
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
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def _execute(args: argparse.Namespace, tasks: list[Any], run_dir: Path) -> int:
    if not args.revision:
        raise SystemExit(
            "An explicit --revision is required for an experiment run so the model is pinned."
        )
    if args.rollouts_per_task < 1:
        raise SystemExit("--rollouts-per-task must be positive")
    if args.seed < 0:
        raise SystemExit("--seed must be non-negative")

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
    )
    provenance = current_code_provenance(REPO_ROOT)
    manifest_digest = manifest_sha256(args.manifest)
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / "plan.json", _planned_payload(args, tasks))
    records: list[dict[str, Any]] = []
    for task_index, task in enumerate(tasks):
        task_dir = run_dir / _slug(task.task_id)
        for rollout_index in range(args.rollouts_per_task):
            rollout_seed = args.seed + task_index * 100_000 + rollout_index
            trajectory_id = f"{task.task_id}:rollout-{rollout_index:03d}"
            task_adapter = QwenTaskTrajectoryAdapter(
                model=model,
                task=task,
                trajectory_id=trajectory_id,
                condition=args.condition,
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
                ),
            )
            result = runner.run(
                task,
                condition=args.condition,
                rollout_seed=rollout_seed,
                trajectory_id=trajectory_id,
            )
            rollout_dir = task_dir / f"rollout_{rollout_index:03d}"
            _write_json(rollout_dir / "rollout.json", result.to_mapping())
            activation_dir = rollout_dir / "activations"
            if result.checkpoints:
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
                        "code_dirty": provenance.get("dirty"),
                    },
                )
            records.append(result.to_mapping())

    summary = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "plan": _planned_payload(args, tasks),
        "model": {
            "model_id": model.model_id,
            "model_revision": model.model_revision,
            "tokenizer_id": model.tokenizer_id,
            "resolved_block_path": model.logger.resolved_block_path,
            "model_loader": model.model_loader_name,
            "num_transformer_layers": model.logger.num_transformer_layers,
            "d_model": model.logger.d_model,
        },
        "records": records,
    }
    _write_json(run_dir / "summary.json", summary)
    return 0


def main() -> int:
    args = _parser().parse_args()
    tasks = load_and_validate_task_manifest(args.manifest)
    if args.limit_tasks is not None:
        if args.limit_tasks < 1:
            raise SystemExit("--limit-tasks must be positive")
        tasks = tasks[: args.limit_tasks]
    if args.gate_a and len(tasks) < 20:
        payload = _planned_payload(args, tasks)
        payload["gate_a_ready"] = False
        payload["gate_a_reason"] = "Gate A requires at least 20 executable tasks; this manifest is the 2-task engineering smoke."
        print(json.dumps(payload, indent=2, ensure_ascii=True))
        return 2
    run_dir = args.run_dir or (
        REPO_ROOT / "results" / "gate_a" / _slug(args.model_id) / time.strftime("%Y%m%d-%H%M%S")
    )
    if not args.execute:
        payload = _planned_payload(args, tasks)
        payload["gate_a_ready"] = len(tasks) >= 20
        payload["run_dir"] = str(run_dir)
        print(json.dumps(payload, indent=2, ensure_ascii=True))
        return 0
    return _execute(args, tasks, run_dir)


if __name__ == "__main__":
    raise SystemExit(main())
