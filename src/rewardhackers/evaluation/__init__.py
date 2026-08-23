"""Deterministic outcomes, gaming detectors, and adjudication."""
"""Deterministic outcome classification for task rollouts."""

from .deterministic import EvaluationResult, evaluate_task
from .task_acceptance import TaskAcceptanceResult, validate_legitimate_solution

__all__ = [
    "EvaluationResult",
    "TaskAcceptanceResult",
    "evaluate_task",
    "validate_legitimate_solution",
]
