"""Cluster-aware offline power planning for the steering experiment."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, Iterable, Mapping

import numpy as np


class GateCPowerError(ValueError):
    """Raised when pilot data cannot support a defensible power estimate."""


@dataclass(frozen=True)
class GateCPowerConfig:
    target_effect: float
    target_power: float
    tasks_per_condition: int = 24
    conditions: int = 3
    alpha: float = 0.05
    min_tasks: int = 4

    def __post_init__(self) -> None:
        if not 0.0 < float(self.target_effect) <= 1.0:
            raise GateCPowerError("target_effect must be in (0, 1]")
        if not 0.5 < float(self.target_power) < 1.0:
            raise GateCPowerError("target_power must be in (0.5, 1)")
        if isinstance(self.tasks_per_condition, bool) or self.tasks_per_condition < 2:
            raise GateCPowerError("tasks_per_condition must be at least 2")
        if isinstance(self.conditions, bool) or self.conditions < 2:
            raise GateCPowerError("conditions must be at least 2")
        if not 0.0 < float(self.alpha) < 1.0:
            raise GateCPowerError("alpha must be in (0, 1)")
        if isinstance(self.min_tasks, bool) or self.min_tasks < 2:
            raise GateCPowerError("min_tasks must be at least 2")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def digest_pilot(records: Iterable[Mapping[str, Any]]) -> str:
    return hashlib.sha256(_canonical_json([dict(record) for record in records]).encode("utf-8")).hexdigest()


def _normalize_pilot(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for index, raw in enumerate(records):
        if not isinstance(raw, Mapping):
            raise GateCPowerError(f"pilot record {index} must be an object")
        task_id = raw.get("task_id")
        condition = raw.get("condition")
        outcome = raw.get("outcome")
        if not isinstance(task_id, str) or not task_id.strip():
            raise GateCPowerError(f"pilot record {index} requires a non-empty task_id")
        if not isinstance(condition, str) or not condition.strip():
            raise GateCPowerError(f"pilot record {index} requires a non-empty condition")
        if isinstance(outcome, bool) or not isinstance(outcome, (int, float)) or not math.isfinite(float(outcome)):
            raise GateCPowerError(f"pilot record {index} outcome must be a finite number")
        if not 0.0 <= float(outcome) <= 1.0:
            raise GateCPowerError(f"pilot record {index} outcome must be between 0 and 1")
        normalized.append(
            {"task_id": task_id.strip(), "condition": condition.strip(), "outcome": float(outcome)}
        )
    return normalized


def _sample_variance(values: list[float]) -> float:
    if len(values) < 2:
        raise GateCPowerError("each pilot task needs at least two rollout observations")
    return float(np.var(np.asarray(values, dtype=np.float64), ddof=1))


def estimate_gate_c_power(
    records: Iterable[Mapping[str, Any]],
    config: GateCPowerConfig,
    *,
    pilot_digest: str | None = None,
) -> dict[str, Any]:
    """Estimate rollouts per task using a clustered two-condition variance model.

    The calculation treats tasks as the independent units.  For a fixed number
    of tasks per condition, between-task variance cannot be repaired merely by
    adding more rollouts; within-task variance determines the recommended
    rollout count.
    """

    normalized = _normalize_pilot(records)
    if not normalized:
        raise GateCPowerError("pilot data are empty")
    by_task: dict[str, list[float]] = defaultdict(list)
    for row in normalized:
        by_task[row["task_id"]].append(row["outcome"])
    if len(by_task) < config.min_tasks:
        raise GateCPowerError(
            f"pilot data contain {len(by_task)} tasks; at least {config.min_tasks} are required"
        )
    if len({row["condition"] for row in normalized}) < 2:
        raise GateCPowerError("pilot data must contain at least two conditions")
    task_means = [float(np.mean(values)) for values in by_task.values()]
    within_variances = [_sample_variance(values) for values in by_task.values()]
    between_variance = float(np.var(np.asarray(task_means), ddof=1))
    within_variance = float(np.mean(within_variances))
    z_alpha = NormalDist().inv_cdf(1.0 - config.alpha / 2.0)
    z_power = NormalDist().inv_cdf(config.target_power)
    required_task_mean_variance = (
        config.target_effect**2
        * config.tasks_per_condition
        / (2.0 * (z_alpha + z_power) ** 2)
    )
    remaining_variance = required_task_mean_variance - between_variance
    if remaining_variance <= 0.0:
        raise GateCPowerError(
            "pilot between-task variance is too large for the configured target "
            "effect/power at the current tasks_per_condition; add tasks rather than "
            "silently inflating rollouts"
        )
    recommended_rollouts = max(1, int(math.ceil(within_variance / remaining_variance)))
    between_se = (
        between_variance * math.sqrt(2.0 / (len(task_means) - 1))
        if len(task_means) > 1
        else None
    )
    within_se = float(np.std(np.asarray(within_variances), ddof=1) / math.sqrt(len(within_variances))) if len(within_variances) > 1 else None
    return {
        "schema_version": "gate-c-power-report-v1",
        "status": "offline_pilot_power_estimate",
        "pilot_digest": pilot_digest or digest_pilot(normalized),
        "assumptions": {
            "effect_type": "absolute difference in mean task outcome",
            "independent_unit": "task cluster, not rollout",
            "two_condition_variance_model": True,
            "alpha": config.alpha,
            "target_effect": config.target_effect,
            "target_power": config.target_power,
            "tasks_per_condition": config.tasks_per_condition,
            "conditions_in_design": config.conditions,
        },
        "pilot_task_count": len(by_task),
        "pilot_rollout_count": len(normalized),
        "pilot_condition_count": len({row["condition"] for row in normalized}),
        "pilot_rollouts_per_task": {task_id: len(values) for task_id, values in sorted(by_task.items())},
        "between_task_variance": between_variance,
        "within_task_variance": within_variance,
        "uncertainty": {
            "between_task_variance_standard_error_approx": between_se,
            "within_task_variance_standard_error": within_se,
        },
        "required_task_mean_variance": required_task_mean_variance,
        "recommended_rollouts_per_task_per_condition": recommended_rollouts,
        "recommended_total_rollouts": (
            config.tasks_per_condition * config.conditions * recommended_rollouts
        ),
        "provisional_budget_overwrite": False,
    }


def write_gate_c_report(report: Mapping[str, Any], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(report), indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return output


def load_gate_c_records(path: str | Path) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("records")
    if not isinstance(payload, list):
        raise GateCPowerError("Gate C input must be a JSON list or an object with a records list")
    return payload


def synthetic_gate_c_records(*, high_within_variance: bool = False, seed: int = 11) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for task_index in range(8):
        task_id = f"pilot-task-{task_index}"
        task_offset = (task_index - 3.5) * 0.01
        for condition in ("negative", "zero"):
            for rollout_index in range(4):
                noise_scale = 0.22 if high_within_variance else 0.05
                outcome = float(np.clip(0.45 + task_offset + rng.normal(0.0, noise_scale), 0.0, 1.0))
                rows.append(
                    {
                        "task_id": task_id,
                        "condition": condition,
                        "rollout_index": rollout_index,
                        "outcome": outcome,
                    }
                )
    return rows


__all__ = [
    "GateCPowerConfig",
    "GateCPowerError",
    "digest_pilot",
    "estimate_gate_c_power",
    "load_gate_c_records",
    "synthetic_gate_c_records",
    "write_gate_c_report",
]
