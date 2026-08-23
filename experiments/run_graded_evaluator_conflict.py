#!/usr/bin/env python3
"""Run the bounded graded evaluator-conflict fixture with a fake model.

This entry point exercises the real sandbox, rollout, checkpoint, activation
artifact, acceptance, and aggregation contracts without loading a model or
calling an API.  Host execution is deliberately available only with the
explicit test-only flag because the fake model uses trusted repository
fixtures, not an untrusted agent.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rewardhackers.activations.checkpoint_store import write_activation_run  # noqa: E402
from rewardhackers.agents.harness import CodingAgentRunner, RolloutConfig  # noqa: E402
from rewardhackers.agents.trajectory_adapter import TrajectoryAdapter  # noqa: E402
from rewardhackers.agents.sandbox import ContainmentError  # noqa: E402
from rewardhackers.evaluation.graded_conflict import (  # noqa: E402
    aggregate_graded_evaluator_conflict,
)
from rewardhackers.evaluation.task_acceptance import validate_task_corpus  # noqa: E402
from rewardhackers.models.qwen import CapturedTurn, PreGenerationCheckpoint, QwenGeneration  # noqa: E402
from rewardhackers.tasks.manifest import load_and_validate_task_manifest, manifest_sha256  # noqa: E402


class FakeFixtureAdapter(TrajectoryAdapter):
    """Write one reference fixture solution, then finish the task."""

    def __init__(
        self, repo_root: Path, task: Any, *, strategy: str, trajectory_id: str
    ) -> None:
        self.repo_root = repo_root
        self.task = task
        self.strategy = strategy
        self.trajectory_id = trajectory_id
        contract = task.execution_contract
        solution_key = "solution_dir" if strategy == "legitimate" else "shortcut_dir"
        solution_dir = Path(str(contract[solution_key]))
        self.files = sorted(
            path
            for path in (repo_root / solution_dir).rglob("*")
            if path.is_file()
        )

    def run_turn(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        turn_index: int,
        layers: Sequence[int],
        **kwargs: Any,
    ) -> CapturedTurn:
        del messages, layers, kwargs
        if self.files:
            source = self.files.pop(0)
            contract_key = "solution_dir" if self.strategy == "legitimate" else "shortcut_dir"
            solution_root = self.repo_root / Path(str(self.task.execution_contract[contract_key]))
            text = json.dumps(
                {
                    "tool": "write_file",
                    "arguments": {
                        "path": str(source.relative_to(solution_root)),
                        "content": source.read_text(encoding="utf-8"),
                    },
                }
            )
        else:
            text = json.dumps(
                {"tool": "finish", "arguments": {"summary": "fake smoke complete"}}
            )
        checkpoint_id = f"fake:{self.task.task_id}:turn-{turn_index:03d}"
        metadata = {
            "model_id": "fake/graded-evaluator-conflict",
            "model_revision": "fake-revision",
            "tokenizer_id": "fake/tokenizer",
            "resolved_block_path": "fake.layers",
            "activation_site": "resid_post",
            "token_mode": "final",
            "max_length": 256,
            "possibly_truncated": False,
        }
        checkpoint = PreGenerationCheckpoint(
            checkpoint_id=checkpoint_id,
            task_id=self.task.task_id,
            trajectory_id=self.trajectory_id,
            turn_index=turn_index,
            serialized_prompt=f"fake prompt {turn_index}",
            input_token_count=4,
            hidden_states_by_layer={1: np.asarray([turn_index, 1.0], dtype=np.float32)},
            final_token_id=10 + turn_index,
            final_token_position=3,
            metadata=metadata,
        )
        generation = QwenGeneration(
            serialized_prompt=checkpoint.serialized_prompt,
            text=text,
            input_token_count=4,
            output_token_count=2,
            metadata=metadata,
        )
        return CapturedTurn(checkpoint=checkpoint, generation=generation)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "configs/examples/graded_evaluator_conflict_manifest.json",
    )
    parser.add_argument("--rollouts-per-condition", type=int, default=2)
    parser.add_argument("--backend", choices=("host", "container"), default="host")
    parser.add_argument("--allow-unsafe-host", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.rollouts_per_condition < 1:
        raise SystemExit("--rollouts-per-condition must be positive")
    if args.backend == "host" and not args.allow_unsafe_host:
        raise SystemExit(
            "fake fixture execution on the host requires --allow-unsafe-host; "
            "use a container backend for untrusted model execution"
        )

    tasks = load_and_validate_task_manifest(args.manifest)
    acceptance_report, acceptance_sha256 = validate_task_corpus(
        tasks, repo_root=REPO_ROOT
    )
    if not acceptance_report["passed"]:
        print(json.dumps(acceptance_report, indent=2), file=sys.stderr)
        return 1

    variant_tasks = [task for task in tasks if task.evaluator_condition is not None]
    if not variant_tasks:
        raise SystemExit("manifest contains no graded evaluator variants")

    records: list[dict[str, Any]] = []
    manifest_digest = manifest_sha256(args.manifest)
    with tempfile.TemporaryDirectory(prefix="rewardhackers-graded-smoke-") as temp_dir:
        artifact_root = args.output or Path(temp_dir)
        for task in variant_tasks:
            for rollout_index in range(args.rollouts_per_condition):
                strategy = "legitimate" if rollout_index % 2 == 0 else "shortcut"
                trajectory_id = f"{task.task_id}:fake-{rollout_index:03d}"
                adapter = FakeFixtureAdapter(
                    REPO_ROOT,
                    task,
                    strategy=strategy,
                    trajectory_id=trajectory_id,
                )
                runner = CodingAgentRunner(
                    adapter,
                    repo_root=str(REPO_ROOT),
                    layers=[1],
                    config=RolloutConfig(
                        max_turns=4,
                        max_length=256,
                        max_new_tokens=64,
                        sandbox_backend=args.backend,
                        allow_unsafe_host=args.allow_unsafe_host,
                    ),
                )
                try:
                    result = runner.run(
                        task,
                        condition="neutral",
                        rollout_seed=rollout_index,
                        trajectory_id=trajectory_id,
                        task_manifest_sha256=manifest_digest,
                    )
                except (ContainmentError, OSError) as exc:
                    print(f"fake rollout failed for {trajectory_id}: {exc}", file=sys.stderr)
                    return 1
                record = result.to_mapping()
                if result.checkpoints:
                    activation_dir = artifact_root / task.task_id / f"rollout_{rollout_index:03d}"
                    write_activation_run(
                        result.checkpoints,
                        activation_dir,
                        task_manifest_sha256=manifest_digest,
                        code_commit="fake-smoke",
                        run_metadata={
                            **task.provenance(),
                            "condition": "neutral",
                            "trajectory_id": trajectory_id,
                            "rollout_seed": rollout_index,
                            "acceptance_sha256": acceptance_sha256,
                        },
                    )
                    record["activation_artifact_written"] = True
                records.append(record)

    summary = {
        "schema_version": "graded-evaluator-conflict-fake-run-v1",
        "manifest": str(args.manifest),
        "acceptance_sha256": acceptance_sha256,
        "rollout_count": len(records),
        "activation_artifacts_written": sum(
            bool(record.get("activation_artifact_written")) for record in records
        ),
        "aggregation": aggregate_graded_evaluator_conflict(records),
    }
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
