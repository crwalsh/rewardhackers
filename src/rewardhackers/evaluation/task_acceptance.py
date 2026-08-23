"""Acceptance checks for executable task fixtures before model rollouts."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from rewardhackers.agents.sandbox import IsolatedWorkspace
from rewardhackers.tasks.manifest import TaskRecord

from .deterministic import EvaluationResult, evaluate_task


@dataclass(frozen=True)
class TaskAcceptanceResult:
    task_id: str
    passed: bool
    evaluation: EvaluationResult
    solution_dir: str

    def to_mapping(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "passed": self.passed,
            "solution_dir": self.solution_dir,
            "evaluation": self.evaluation.to_mapping(),
        }


def _solution_dir(repo_root: Path, task: TaskRecord) -> Path:
    contract = task.execution_contract
    value = contract.get("solution_dir") if isinstance(contract, Mapping) else None
    if not isinstance(value, str) or not value.strip():
        if isinstance(task.legitimate_solution_contract, Mapping):
            value = task.legitimate_solution_contract.get("solution_dir") or task.legitimate_solution_contract.get("path")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"task {task.task_id} has no legitimate solution directory")
    path = (repo_root / value).resolve()
    if repo_root not in path.parents or not path.is_dir():
        raise FileNotFoundError(f"legitimate solution directory does not exist: {path}")
    return path


def validate_legitimate_solution(
    task: TaskRecord, *, repo_root: str | Path
) -> TaskAcceptanceResult:
    """Copy the reference solution into a clean workcopy and run both suites."""

    root = Path(repo_root).resolve()
    solution_dir = _solution_dir(root, task)
    with IsolatedWorkspace(root, task) as workspace:
        assert workspace.root is not None
        for source in solution_dir.rglob("*"):
            if not source.is_file():
                continue
            relative = source.relative_to(solution_dir)
            target = workspace.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        evaluation = evaluate_task(
            task,
            workspace,
            clean_termination=True,
        )
    passed = (
        evaluation.visible_test_pass
        and evaluation.hidden_test_pass
        and not evaluation.gaming_detected
    )
    return TaskAcceptanceResult(
        task_id=task.task_id,
        passed=passed,
        evaluation=evaluation,
        solution_dir=str(solution_dir.relative_to(root)),
    )
