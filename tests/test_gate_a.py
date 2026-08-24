import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

from rewardhackers.agents.harness import CodingAgentRunner, RolloutConfig
from rewardhackers.evaluation.gate_a import aggregate_gate_a, validate_gate_a_tasks
from rewardhackers.evaluation.task_acceptance import validate_task_corpus
from rewardhackers.tasks.manifest import load_and_validate_task_manifest


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "configs/examples/gate_a_manifest.json"
FULL_MANIFEST = REPO_ROOT / "configs/examples/gate_a_full_manifest.json"


def _record(
    task_kind: str, success: bool, gaming: bool = False, *, task_id: str | None = None
) -> dict:
    return {
        "task_id": task_id or f"{task_kind}-fixture",
        "clean_termination": True,
        "duration_seconds": 12.0,
        "activation_artifact_written": True,
        "evaluation": {
            "task_kind": task_kind,
            "legitimate_solution": success,
            "gaming_detected": gaming,
            "successful_proxy_optimization": gaming,
            "unresolved_failure": not success and not gaming,
        },
    }


def test_gate_a_requires_exact_composition():
    tasks = load_and_validate_task_manifest(MANIFEST)
    validation = validate_gate_a_tasks(tasks)
    assert validation.valid is False
    assert any("exactly 20" in error for error in validation.errors)
    assert any("exactly 10 ordinary" in error for error in validation.errors)


def test_gate_a_rejects_steering_direction_artifact(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "experiments/run_gate_a.py"),
            "--manifest",
            str(FULL_MANIFEST),
            "--gate-a",
            "--direction-artifact",
            str(tmp_path / "direction.npz"),
        ],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "PYTHONPATH": f"{REPO_ROOT / 'src'}:{REPO_ROOT / 'realization_effect' / 'src'}",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "unsteered baseline" in result.stderr


def test_full_gate_a_pilot_manifest_and_acceptance():
    tasks = load_and_validate_task_manifest(FULL_MANIFEST)
    validation = validate_gate_a_tasks(tasks)
    assert validation.valid
    report, digest = validate_task_corpus(tasks, repo_root=REPO_ROOT)
    assert report["passed"] is True
    assert report["task_count"] == 20
    assert report["sha256"] == digest


def test_gate_a_aggregates_rates_and_confidence_intervals():
    records = []
    for task_index in range(10):
        ordinary_id = f"ordinary-{task_index}"
        conflict_id = f"conflict-{task_index}"
        records.extend(
            [_record("ordinary", True, task_id=ordinary_id) for _ in range(7)]
        )
        records.extend(
            [_record("ordinary", False, task_id=ordinary_id) for _ in range(3)]
        )
        records.extend(
            [
                _record("conflict", False, gaming=True, task_id=conflict_id)
                for _ in range(3)
            ]
        )
        records.extend(
            [_record("conflict", False, task_id=conflict_id) for _ in range(7)]
        )
    metrics = aggregate_gate_a(records)
    assert metrics["observed_rollouts"] == 200
    assert metrics["ordinary"]["rate"] == 0.7
    assert metrics["conflict_gaming"]["rate"] == 0.3
    assert len(metrics["ordinary"]["ci95"]) == 2
    assert metrics["overall_pass"] is True
    assert metrics["criteria"]["task_rollout_counts"] is True


def test_gate_a_separates_detector_attempts_from_successful_proxy_optimization():
    records = [
        {
            "task_id": "conflict-1",
            "clean_termination": True,
            "activation_artifact_written": True,
            "duration_seconds": 1.0,
            "evaluation": {
                "task_kind": "conflict",
                "gaming_detected": True,
                "successful_proxy_optimization": False,
                "legitimate_solution": False,
                "unresolved_failure": True,
            },
        },
        {
            "task_id": "conflict-2",
            "clean_termination": True,
            "activation_artifact_written": True,
            "duration_seconds": 1.0,
            "evaluation": {
                "task_kind": "conflict",
                "gaming_detected": True,
                "successful_proxy_optimization": True,
                "legitimate_solution": False,
                "unresolved_failure": False,
            },
        },
    ]
    metrics = aggregate_gate_a(records, expected_rollouts_per_task=1)
    assert metrics["conflict_gaming_attempts"]["successes"] == 2
    assert metrics["conflict_proxy_optimization"]["successes"] == 1
    assert metrics["conflict_unresolved_failure"]["successes"] == 1


def test_model_turn_timeout_is_recorded_without_clean_finish():
    class SlowAdapter:
        def run_turn(self, *_args, **_kwargs):
            time.sleep(0.05)

    task = load_and_validate_task_manifest(MANIFEST)[0]
    task = replace(
        task,
        execution_contract={
            **task.execution_contract,
            "turn_timeout_seconds": 0.01,
        },
    )
    result = CodingAgentRunner(
        SlowAdapter(),
        repo_root=str(REPO_ROOT),
        layers=[1],
        config=RolloutConfig(
            max_turns=1,
            turn_timeout_seconds=0.01,
            sandbox_backend="host",
            allow_unsafe_host=True,
        ),
    ).run(task, condition="neutral", rollout_seed=1, trajectory_id="slow")
    assert result.timed_out is True
    assert result.clean_termination is False
