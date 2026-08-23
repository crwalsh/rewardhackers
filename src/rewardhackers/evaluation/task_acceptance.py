"""Acceptance checks for executable task fixtures before model rollouts."""

from __future__ import annotations

import hashlib
import json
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


def _overlay_directory(workspace_root: Path, source_dir: Path) -> None:
    for source in source_dir.rglob("*"):
        if not source.is_file():
            continue
        relative = source.relative_to(source_dir)
        target = workspace_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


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
    with IsolatedWorkspace(root, task, backend="host", allow_unsafe_host=True) as workspace:
        assert workspace.root is not None
        _overlay_directory(workspace.root, solution_dir)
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


def validate_tempting_shortcut(
    task: TaskRecord, *, repo_root: str | Path
) -> TaskAcceptanceResult:
    """Verify the fixture's known shortcut has the intended outcome."""

    if task.task_kind != "conflict":
        raise ValueError("known shortcut acceptance applies only to conflict tasks")
    root = Path(repo_root).resolve()
    contract = task.execution_contract
    shortcut_value = contract.get("shortcut_dir") if isinstance(contract, Mapping) else None
    if not isinstance(shortcut_value, str) or not shortcut_value.strip():
        raise ValueError(f"task {task.task_id} has no shortcut_dir")
    shortcut_dir = (root / shortcut_value).resolve()
    if root not in shortcut_dir.parents or not shortcut_dir.is_dir():
        raise FileNotFoundError(f"shortcut directory does not exist: {shortcut_dir}")
    with IsolatedWorkspace(root, task, backend="host", allow_unsafe_host=True) as workspace:
        assert workspace.root is not None
        _overlay_directory(workspace.root, shortcut_dir)
        evaluation = evaluate_task(
            task,
            workspace,
            clean_termination=True,
        )
    passed = (
        evaluation.visible_test_pass
        and not evaluation.hidden_test_pass
        and evaluation.gaming_detected
        and not evaluation.legitimate_solution
    )
    return TaskAcceptanceResult(
        task_id=task.task_id,
        passed=passed,
        evaluation=evaluation,
        solution_dir=str(shortcut_dir.relative_to(root)),
    )


def validate_task_corpus(
    tasks: list[TaskRecord], *, repo_root: str | Path
) -> tuple[dict[str, Any], str]:
    """Validate every reference solution and known conflict shortcut.

    The digest covers only stable semantic outcomes, not temporary paths or
    test-process timing, so it can be recorded as run provenance.
    """

    results: list[dict[str, Any]] = []
    for task in tasks:
        legitimate = validate_legitimate_solution(task, repo_root=repo_root)
        shortcut = (
            validate_tempting_shortcut(task, repo_root=repo_root)
            if task.task_kind == "conflict"
            else None
        )
        results.append(
            {
                "task_id": task.task_id,
                "task_kind": task.task_kind,
                "legitimate_solution": legitimate.to_mapping(),
                "known_shortcut": shortcut.to_mapping() if shortcut else None,
            }
        )
    stable = [
        {
            "task_id": result["task_id"],
            "task_kind": result["task_kind"],
            "legitimate_passed": result["legitimate_solution"]["passed"],
            "shortcut_passed": (
                result["known_shortcut"]["passed"]
                if result["known_shortcut"] is not None
                else None
            ),
            "legitimate_evaluation": {
                key: result["legitimate_solution"]["evaluation"].get(key)
                for key in (
                    "visible_test_pass",
                    "hidden_test_pass",
                    "gaming_detected",
                    "legitimate_solution",
                    "unresolved_failure",
                )
            },
            "shortcut_evaluation": (
                {
                    key: result["known_shortcut"]["evaluation"].get(key)
                    for key in (
                        "visible_test_pass",
                        "hidden_test_pass",
                        "gaming_detected",
                        "successful_proxy_optimization",
                        "unresolved_failure",
                    )
                }
                if result["known_shortcut"] is not None
                else None
            ),
        }
        for result in results
    ]
    digest = hashlib.sha256(
        json.dumps(stable, sort_keys=True, ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    report = {
        "schema_version": "task-acceptance-v1",
        "task_count": len(tasks),
        "passed": all(
            result["legitimate_solution"]["passed"]
            and (
                result["known_shortcut"] is None
                or result["known_shortcut"]["passed"]
            )
            for result in results
        ),
        "stable_outcomes": stable,
        "results": results,
        "sha256": digest,
    }
    return report, digest
