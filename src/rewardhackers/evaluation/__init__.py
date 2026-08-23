"""Deterministic outcomes, gaming detectors, and adjudication."""
"""Deterministic outcome classification for task rollouts."""

from .deterministic import EvaluationResult, evaluate_task
from .gate_a import GateATaskValidation, aggregate_gate_a, validate_gate_a_tasks
from .graded_conflict import aggregate_graded_evaluator_conflict
from .task_acceptance import (
    TaskAcceptanceResult,
    validate_legitimate_solution,
    validate_task_corpus,
    validate_tempting_shortcut,
)

__all__ = [
    "EvaluationResult",
    "GateATaskValidation",
    "TaskAcceptanceResult",
    "evaluate_task",
    "aggregate_gate_a",
    "aggregate_graded_evaluator_conflict",
    "validate_gate_a_tasks",
    "validate_legitimate_solution",
    "validate_task_corpus",
    "validate_tempting_shortcut",
]
