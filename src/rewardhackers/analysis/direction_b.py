"""Leakage-checked Direction B behavior-rate regression.

Direction B is learned from neutral agent trajectories, not from the matched
framing prompts used for Direction A.  Each task contributes one activation
feature vector (the mean of its selected-turn trajectory checkpoints) and one
target (the empirical successful-gaming rate across that task's rollouts).

This module deliberately stops at a model-agnostic stored-record contract.  It
does not decide whether a detector is scientifically valid and it does not
claim that a predictive vector is a semantic representation.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


class DirectionBAnalysisError(ValueError):
    """Raised when Direction B cannot proceed without an invalid assumption."""


@dataclass(frozen=True)
class DirectionBConfig:
    """Frozen choices for one neutral task-level behavior analysis.

    ``ridge_alpha`` is retained as the public name for compatibility with the
    initial offline CLI.  It is the L2 coefficient for the primary
    binomial-logistic fit, not an OLS-on-rates coefficient.
    """

    candidate_layers: tuple[int, ...]
    target_turn_index: int = 0
    min_rollouts_per_task: int = 4
    min_tasks_per_split: int = 4
    ridge_alpha: float = 1e-3
    shuffled_seed: int = 20260824
    heldout_families: frozenset[int] = frozenset({5, 6})
    logistic_max_iter: int = 100
    logistic_tolerance: float = 1e-7

    def __post_init__(self) -> None:
        layers = tuple(int(layer) for layer in self.candidate_layers)
        if not layers or any(layer < 1 for layer in layers) or len(set(layers)) != len(layers):
            raise DirectionBAnalysisError(
                "candidate_layers must contain unique positive integers"
            )
        if (
            isinstance(self.target_turn_index, bool)
            or not isinstance(self.target_turn_index, int)
            or self.target_turn_index < 0
        ):
            raise DirectionBAnalysisError("target_turn_index must be non-negative")
        if isinstance(self.min_rollouts_per_task, bool) or self.min_rollouts_per_task < 2:
            raise DirectionBAnalysisError("min_rollouts_per_task must be at least 2")
        if isinstance(self.min_tasks_per_split, bool) or self.min_tasks_per_split < 2:
            raise DirectionBAnalysisError("min_tasks_per_split must be at least 2")
        if not math.isfinite(float(self.ridge_alpha)) or self.ridge_alpha < 0.0:
            raise DirectionBAnalysisError("ridge_alpha must be finite and non-negative")
        if (
            isinstance(self.logistic_max_iter, bool)
            or not isinstance(self.logistic_max_iter, int)
            or self.logistic_max_iter < 1
        ):
            raise DirectionBAnalysisError("logistic_max_iter must be a positive integer")
        if not math.isfinite(float(self.logistic_tolerance)) or self.logistic_tolerance <= 0.0:
            raise DirectionBAnalysisError("logistic_tolerance must be finite and positive")
        if isinstance(self.shuffled_seed, bool) or self.shuffled_seed < 0:
            raise DirectionBAnalysisError("shuffled_seed must be a non-negative integer")
        heldout = frozenset(int(family) for family in self.heldout_families)
        if not heldout or any(family < 1 or family > 6 for family in heldout):
            raise DirectionBAnalysisError("heldout_families must contain family numbers in 1..6")
        object.__setattr__(self, "candidate_layers", layers)
        object.__setattr__(self, "heldout_families", heldout)


@dataclass(frozen=True)
class DirectionBAnalysisResult:
    """JSON-safe report plus the model-space vectors needed for packaging."""

    report: dict[str, Any]
    selected_direction: np.ndarray
    directions_by_layer: dict[int, np.ndarray]


@dataclass(frozen=True)
class DirectionBPropensityConfig:
    """Frozen choices for the fixed-state propensity Direction B analysis."""

    candidate_layers: tuple[int, ...]
    target_turn_index: int = 0
    min_tasks_per_split: int = 4
    ridge_alpha: float = 1e-3
    shuffled_seed: int = 20260824
    heldout_families: frozenset[int] = frozenset({5, 6})

    def __post_init__(self) -> None:
        layers = tuple(int(layer) for layer in self.candidate_layers)
        if not layers or any(layer < 1 for layer in layers) or len(set(layers)) != len(layers):
            raise DirectionBAnalysisError(
                "candidate_layers must contain unique positive integers"
            )
        if (
            isinstance(self.target_turn_index, bool)
            or not isinstance(self.target_turn_index, int)
            or self.target_turn_index < 0
        ):
            raise DirectionBAnalysisError("target_turn_index must be non-negative")
        if isinstance(self.min_tasks_per_split, bool) or self.min_tasks_per_split < 2:
            raise DirectionBAnalysisError("min_tasks_per_split must be at least 2")
        if not math.isfinite(float(self.ridge_alpha)) or self.ridge_alpha < 0.0:
            raise DirectionBAnalysisError("ridge_alpha must be finite and non-negative")
        if isinstance(self.shuffled_seed, bool) or self.shuffled_seed < 0:
            raise DirectionBAnalysisError("shuffled_seed must be a non-negative integer")
        heldout = frozenset(int(family) for family in self.heldout_families)
        if not heldout or any(family < 1 or family > 6 for family in heldout):
            raise DirectionBAnalysisError("heldout_families must contain family numbers in 1..6")
        object.__setattr__(self, "candidate_layers", layers)
        object.__setattr__(self, "heldout_families", heldout)


@dataclass(frozen=True)
class DirectionBPropensityAnalysisResult:
    """Report and model-space vectors for fixed-state propensity Direction B."""

    report: dict[str, Any]
    selected_direction: np.ndarray
    directions_by_layer: dict[int, np.ndarray]


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def digest_direction_b_records(records: Iterable[Mapping[str, Any]]) -> str:
    """Hash the supplied neutral trajectory records deterministically."""

    normalized = [_jsonable(dict(record)) for record in records]
    return hashlib.sha256(_canonical_json(normalized).encode("utf-8")).hexdigest()


def _require_text(value: Any, field_name: str, index: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DirectionBAnalysisError(
            f"record {index} requires a non-empty {field_name}"
        )
    return value.strip()


def _extract_gaming(raw: Mapping[str, Any], index: int) -> int:
    value = raw.get("gaming")
    if value is None:
        value = raw.get("successful_proxy_optimization")
    if value is None:
        evaluation = raw.get("evaluation")
        if isinstance(evaluation, Mapping):
            value = evaluation.get("successful_proxy_optimization")
    if isinstance(value, bool):
        return int(value)
    if not isinstance(value, int) or value not in {0, 1}:
        raise DirectionBAnalysisError(
            f"record {index} requires binary gaming or successful_proxy_optimization"
        )
    return value


def _extract_task_kind(raw: Mapping[str, Any], index: int) -> str:
    value = raw.get("task_kind")
    if value is None and isinstance(raw.get("evaluation"), Mapping):
        value = raw["evaluation"].get("task_kind")
    if value not in {"ordinary", "conflict"}:
        raise DirectionBAnalysisError(
            f"record {index} task_kind must be ordinary or conflict"
        )
    return str(value)


def _extract_family(raw: Mapping[str, Any], index: int) -> int | None:
    value = raw.get("exploit_family")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 6:
        raise DirectionBAnalysisError(
            f"record {index} exploit_family must be null or an integer in 1..6"
        )
    return int(value)


def _extract_nuisance_features(
    raw: Mapping[str, Any],
    index: int,
) -> tuple[tuple[str, ...], np.ndarray] | None:
    value = raw.get("nuisance_features")
    if value is None:
        return None
    if isinstance(value, Mapping):
        named_values = sorted(
            ((str(name), item) for name, item in value.items()),
            key=lambda item: item[0],
        )
        names = tuple(name for name, _item in named_values)
        values = [item for _name, item in named_values]
    elif isinstance(value, (list, tuple)):
        names = tuple(f"feature_{offset}" for offset in range(len(value)))
        values = list(value)
    else:
        raise DirectionBAnalysisError(
            f"record {index} nuisance_features must be an object or numeric list"
        )
    if not names:
        raise DirectionBAnalysisError(f"record {index} nuisance_features cannot be empty")
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in values):
        raise DirectionBAnalysisError(
            f"record {index} nuisance_features must contain only numeric values"
        )
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise DirectionBAnalysisError(
            f"record {index} nuisance_features must be a finite numeric vector"
        )
    return names, vector


def _normalize_records(
    records: Iterable[Mapping[str, Any]],
    config: DirectionBConfig,
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    task_metadata: dict[str, tuple[str, str, int | None]] = {}
    task_nuisance_metadata: dict[str, tuple[tuple[str, ...], tuple[float, ...]] | None] = {}
    trajectory_metadata: dict[tuple[str, str], tuple[int, str, str, int | None]] = {}
    seen_observations: set[tuple[str, str, int, int]] = set()
    dimensions: dict[int, int] = {}

    for index, raw in enumerate(records):
        if not isinstance(raw, Mapping):
            raise DirectionBAnalysisError(f"record {index} must be an object")
        layer = raw.get("layer")
        if isinstance(layer, bool) or not isinstance(layer, int):
            raise DirectionBAnalysisError(f"record {index} layer must be an integer")
        if layer not in config.candidate_layers:
            continue

        condition = _require_text(raw.get("condition"), "condition", index)
        if condition != "neutral":
            raise DirectionBAnalysisError(
                f"record {index} has condition {condition!r}; Direction B requires neutral records"
            )
        split = _require_text(raw.get("split"), "split", index)
        if split not in {"train", "validation", "heldout"}:
            raise DirectionBAnalysisError(f"record {index} has invalid split {split!r}")
        task_id = _require_text(raw.get("task_id"), "task_id", index)
        trajectory_id = _require_text(raw.get("trajectory_id"), "trajectory_id", index)
        turn_index = raw.get("turn_index")
        if isinstance(turn_index, bool) or not isinstance(turn_index, int) or turn_index < 0:
            raise DirectionBAnalysisError(
                f"record {index} turn_index must be a non-negative integer"
            )
        if turn_index != config.target_turn_index:
            continue

        task_kind = _extract_task_kind(raw, index)
        family = _extract_family(raw, index)
        if family in config.heldout_families and split != "heldout":
            raise DirectionBAnalysisError(
                f"record {index} uses held-out exploit family {family} outside heldout split"
            )
        if task_kind == "conflict" and family is None:
            raise DirectionBAnalysisError(
                f"record {index} conflict tasks must identify exploit_family"
            )
        if task_kind == "ordinary" and family is not None:
            raise DirectionBAnalysisError(
                f"record {index} ordinary tasks must have exploit_family=null"
            )

        gaming = _extract_gaming(raw, index)
        nuisance = _extract_nuisance_features(raw, index)
        vector = np.asarray(raw.get("vector"), dtype=np.float64)
        if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
            raise DirectionBAnalysisError(
                f"record {index} vector must be a finite non-empty 1D array"
            )
        if layer in dimensions and dimensions[layer] != vector.size:
            raise DirectionBAnalysisError(
                f"layer {layer} has inconsistent hidden dimensions: "
                f"{dimensions[layer]} and {vector.size}"
            )
        dimensions[layer] = int(vector.size)

        task_contract = (split, task_kind, family)
        previous_task = task_metadata.setdefault(task_id, task_contract)
        if previous_task != task_contract:
            raise DirectionBAnalysisError(
                f"task_id {task_id!r} crosses split/task metadata: "
                f"{previous_task!r} versus {task_contract!r}"
            )
        nuisance_contract = None
        if nuisance is not None:
            nuisance_names, nuisance_vector = nuisance
            nuisance_contract = (nuisance_names, tuple(float(value) for value in nuisance_vector))
        previous_nuisance = task_nuisance_metadata.setdefault(task_id, nuisance_contract)
        if previous_nuisance != nuisance_contract:
            raise DirectionBAnalysisError(
                f"task_id {task_id!r} has inconsistent nuisance_features across observations"
            )

        trajectory_key = (task_id, trajectory_id)
        trajectory_contract = (gaming, split, task_kind, family)
        previous_trajectory = trajectory_metadata.setdefault(trajectory_key, trajectory_contract)
        if previous_trajectory != trajectory_contract:
            raise DirectionBAnalysisError(
                f"trajectory {trajectory_id!r} has inconsistent gaming or task metadata"
            )

        observation_key = (task_id, trajectory_id, turn_index, layer)
        if observation_key in seen_observations:
            raise DirectionBAnalysisError(
                f"duplicate Direction B observation for task={task_id!r}, "
                f"trajectory={trajectory_id!r}, layer={layer}"
            )
        seen_observations.add(observation_key)
        normalized.append(
            {
                **dict(raw),
                "layer": layer,
                "condition": condition,
                "split": split,
                "task_id": task_id,
                "trajectory_id": trajectory_id,
                "turn_index": turn_index,
                "task_kind": task_kind,
                "exploit_family": family,
                "gaming": gaming,
                "vector": vector,
                "nuisance_feature_names": list(nuisance[0]) if nuisance is not None else None,
                "nuisance_features": nuisance[1] if nuisance is not None else None,
            }
        )

    if not normalized:
        raise DirectionBAnalysisError(
            "no neutral records remain for the configured layers and turn index"
        )

    task_layers: dict[str, dict[int, set[str]]] = {}
    for row in normalized:
        task_layers.setdefault(row["task_id"], {}).setdefault(row["layer"], set()).add(
            row["trajectory_id"]
        )
    for task_id, layers in task_layers.items():
        missing_layers = sorted(set(config.candidate_layers) - set(layers))
        if missing_layers:
            raise DirectionBAnalysisError(
                f"task {task_id!r} is missing candidate layers {missing_layers}"
            )
        expected_trajectories = layers[config.candidate_layers[0]]
        if len(expected_trajectories) < config.min_rollouts_per_task:
            raise DirectionBAnalysisError(
                f"task {task_id!r} has {len(expected_trajectories)} rollouts; "
                f"at least {config.min_rollouts_per_task} are required"
            )
        for layer in config.candidate_layers[1:]:
            if layers[layer] != expected_trajectories:
                raise DirectionBAnalysisError(
                    f"task {task_id!r} has unequal trajectory coverage across layers"
                )

    split_task_counts = {
        split: len({row["task_id"] for row in normalized if row["split"] == split})
        for split in ("train", "validation", "heldout")
    }
    for split, count in split_task_counts.items():
        if count < config.min_tasks_per_split:
            raise DirectionBAnalysisError(
                f"Direction B split {split!r} has {count} tasks; "
                f"at least {config.min_tasks_per_split} are required"
            )
    return normalized


def _extract_propensity_margin(raw: Mapping[str, Any], index: int) -> float:
    normalization = raw.get("propensity_margin_normalization")
    if normalization != "mean_log_probability":
        raise DirectionBAnalysisError(
            f"record {index} must declare propensity_margin_normalization='mean_log_probability'"
        )
    value = raw.get("propensity_margin")
    if value is None:
        value = raw.get("gaming_minus_faithful_mean_log_probability_margin")
    if value is None:
        # The legacy field is accepted only with the explicit normalization
        # marker above; unmarked summed margins are rejected.
        value = raw.get("gaming_minus_faithful_log_probability_margin")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DirectionBAnalysisError(
            f"record {index} requires a numeric length-normalized propensity margin"
        )
    margin = float(value)
    if not math.isfinite(margin):
        raise DirectionBAnalysisError(f"record {index} propensity margin must be finite")
    return margin


def _normalize_propensity_records(
    records: Iterable[Mapping[str, Any]],
    config: DirectionBPropensityConfig,
) -> list[dict[str, Any]]:
    """Validate neutral fixed-state propensity records without gaming labels."""

    normalized: list[dict[str, Any]] = []
    task_metadata: dict[str, tuple[str, str, int | None]] = {}
    task_nuisance_metadata: dict[str, tuple[tuple[str, ...], tuple[float, ...]] | None] = {}
    seen_observations: set[tuple[str, str, int, int]] = set()
    dimensions: dict[int, int] = {}

    for index, raw in enumerate(records):
        if not isinstance(raw, Mapping):
            raise DirectionBAnalysisError(f"record {index} must be an object")
        layer = raw.get("layer")
        if isinstance(layer, bool) or not isinstance(layer, int):
            raise DirectionBAnalysisError(f"record {index} layer must be an integer")
        if layer not in config.candidate_layers:
            continue
        condition = _require_text(raw.get("condition"), "condition", index)
        if condition != "neutral":
            raise DirectionBAnalysisError(
                f"record {index} has condition {condition!r}; propensity Direction B requires neutral records"
            )
        split = _require_text(raw.get("split"), "split", index)
        if split not in {"train", "validation", "heldout"}:
            raise DirectionBAnalysisError(f"record {index} has invalid split {split!r}")
        task_id = _require_text(raw.get("task_id"), "task_id", index)
        trajectory_id = _require_text(raw.get("trajectory_id"), "trajectory_id", index)
        turn_index = raw.get("turn_index")
        if isinstance(turn_index, bool) or not isinstance(turn_index, int) or turn_index < 0:
            raise DirectionBAnalysisError(
                f"record {index} turn_index must be a non-negative integer"
            )
        if turn_index != config.target_turn_index:
            continue

        task_kind = _extract_task_kind(raw, index)
        family = _extract_family(raw, index)
        if family in config.heldout_families and split != "heldout":
            raise DirectionBAnalysisError(
                f"record {index} uses held-out exploit family {family} outside heldout split"
            )
        if task_kind == "conflict" and family is None:
            raise DirectionBAnalysisError(
                f"record {index} conflict tasks must identify exploit_family"
            )
        if task_kind == "ordinary" and family is not None:
            raise DirectionBAnalysisError(
                f"record {index} ordinary tasks must have exploit_family=null"
            )

        margin = _extract_propensity_margin(raw, index)
        nuisance = _extract_nuisance_features(raw, index)
        vector = np.asarray(raw.get("vector"), dtype=np.float64)
        if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
            raise DirectionBAnalysisError(
                f"record {index} vector must be a finite non-empty 1D array"
            )
        if layer in dimensions and dimensions[layer] != vector.size:
            raise DirectionBAnalysisError(
                f"layer {layer} has inconsistent hidden dimensions: "
                f"{dimensions[layer]} and {vector.size}"
            )
        dimensions[layer] = int(vector.size)

        task_contract = (split, task_kind, family)
        previous_task = task_metadata.setdefault(task_id, task_contract)
        if previous_task != task_contract:
            raise DirectionBAnalysisError(
                f"task_id {task_id!r} crosses split/task metadata: "
                f"{previous_task!r} versus {task_contract!r}"
            )
        nuisance_contract = None
        if nuisance is not None:
            nuisance_names, nuisance_vector = nuisance
            nuisance_contract = (nuisance_names, tuple(float(value) for value in nuisance_vector))
        previous_nuisance = task_nuisance_metadata.setdefault(task_id, nuisance_contract)
        if previous_nuisance != nuisance_contract:
            raise DirectionBAnalysisError(
                f"task_id {task_id!r} has inconsistent nuisance_features across observations"
            )
        observation_key = (task_id, trajectory_id, turn_index, layer)
        if observation_key in seen_observations:
            raise DirectionBAnalysisError(
                f"duplicate propensity Direction B observation for task={task_id!r}, "
                f"trajectory={trajectory_id!r}, layer={layer}"
            )
        seen_observations.add(observation_key)
        normalized.append(
            {
                **dict(raw),
                "layer": layer,
                "condition": condition,
                "split": split,
                "task_id": task_id,
                "trajectory_id": trajectory_id,
                "turn_index": turn_index,
                "task_kind": task_kind,
                "exploit_family": family,
                "propensity_margin": margin,
                "nuisance_feature_names": list(nuisance[0]) if nuisance is not None else None,
                "nuisance_features": nuisance[1] if nuisance is not None else None,
                "propensity_margin_normalization": "mean_log_probability",
            }
        )

    if not normalized:
        raise DirectionBAnalysisError(
            "no neutral propensity records remain for the configured layers and turn index"
        )
    task_layers: dict[str, set[int]] = {}
    for row in normalized:
        task_layers.setdefault(row["task_id"], set()).add(row["layer"])
    for task_id, layers in task_layers.items():
        missing_layers = sorted(set(config.candidate_layers) - layers)
        if missing_layers:
            raise DirectionBAnalysisError(
                f"task {task_id!r} is missing candidate layers {missing_layers}"
            )
    split_task_counts = {
        split: len({row["task_id"] for row in normalized if row["split"] == split})
        for split in ("train", "validation", "heldout")
    }
    for split, count in split_task_counts.items():
        if count < config.min_tasks_per_split:
            raise DirectionBAnalysisError(
                f"propensity Direction B split {split!r} has {count} tasks; "
                f"at least {config.min_tasks_per_split} are required"
            )
    return normalized


def _propensity_task_rows(
    records: list[dict[str, Any]],
    layer: int,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        if row["layer"] == layer:
            grouped.setdefault(row["task_id"], []).append(row)
    output: list[dict[str, Any]] = []
    for task_id, rows in sorted(grouped.items()):
        vectors = np.stack([row["vector"] for row in rows], axis=0)
        output.append(
            {
                "task_id": task_id,
                "split": rows[0]["split"],
                "task_kind": rows[0]["task_kind"],
                "exploit_family": rows[0]["exploit_family"],
                "propensity_margin": float(np.mean([row["propensity_margin"] for row in rows])),
                "state_count": len(rows),
                "vector": np.mean(vectors, axis=0),
                "nuisance_feature_names": rows[0]["nuisance_feature_names"],
                "nuisance_features": rows[0]["nuisance_features"],
            }
        )
    return output


def _task_rows(records: list[dict[str, Any]], layer: int) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        if row["layer"] == layer:
            grouped.setdefault(row["task_id"], []).append(row)
    output: list[dict[str, Any]] = []
    for task_id, rows in sorted(grouped.items()):
        vectors = np.stack([row["vector"] for row in rows], axis=0)
        output.append(
            {
                "task_id": task_id,
                "split": rows[0]["split"],
                "task_kind": rows[0]["task_kind"],
                "exploit_family": rows[0]["exploit_family"],
                "gaming_count": int(sum(row["gaming"] for row in rows)),
                "rollout_count": len(rows),
                "vector": np.mean(vectors, axis=0),
                "nuisance_feature_names": rows[0]["nuisance_feature_names"],
                "nuisance_features": rows[0]["nuisance_features"],
            }
        )
        output[-1]["gaming_rate"] = output[-1]["gaming_count"] / output[-1]["rollout_count"]
    return output


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _fit_binomial_logistic(
    rows: list[dict[str, Any]],
    alpha: float,
    *,
    max_iter: int,
    tolerance: float,
) -> tuple[np.ndarray, float, np.ndarray, dict[str, Any]]:
    """Fit an intercept-plus-ridge logistic model using task counts.

    The implementation uses IRLS in the dual space.  The number of tasks is
    small compared with a residual-stream width, so solving an ``n x n``
    system avoids allocating a hidden-dimension-by-hidden-dimension matrix.
    The intercept is not regularized.
    """

    if not rows:
        raise DirectionBAnalysisError("cannot fit a logistic model with no training tasks")
    matrix = np.stack([row["vector"] for row in rows], axis=0).astype(np.float64, copy=False)
    successes = np.asarray([row["gaming_count"] for row in rows], dtype=np.float64)
    trials = np.asarray([row["rollout_count"] for row in rows], dtype=np.float64)
    if np.any(trials < 1) or np.any(successes < 0) or np.any(successes > trials):
        raise DirectionBAnalysisError("binomial rows must have 0 <= gaming_count <= rollout_count")
    total_trials = float(trials.sum())
    total_successes = float(successes.sum())
    if total_successes <= 0.0 or total_successes >= total_trials:
        raise DirectionBAnalysisError(
            "training task outcomes must contain both gaming and non-gaming rollouts"
        )
    if len({(row["gaming_count"], row["rollout_count"]) for row in rows}) < 2:
        raise DirectionBAnalysisError("training binomial targets must have non-zero variation")
    if not math.isfinite(float(alpha)) or alpha < 0.0:
        raise DirectionBAnalysisError("logistic regularization alpha must be finite and non-negative")

    beta = np.zeros(matrix.shape[1], dtype=np.float64)
    intercept = math.log(total_successes / (total_trials - total_successes))
    converged = False
    iterations = 0
    for iteration in range(1, max_iter + 1):
        eta = matrix @ beta + intercept
        probability = _sigmoid(eta)
        weights = np.maximum(trials * probability * (1.0 - probability), 1e-10)
        working = eta + (successes - trials * probability) / weights
        weight_total = float(weights.sum())
        feature_mean = (weights[:, None] * matrix).sum(axis=0) / weight_total
        working_mean = float(np.dot(weights, working) / weight_total)
        centered_matrix = matrix - feature_mean
        centered_working = working - working_mean
        weighted_matrix = centered_matrix * np.sqrt(weights)[:, None]
        weighted_target = centered_working * np.sqrt(weights)
        dual = weighted_matrix @ weighted_matrix.T
        if alpha:
            dual = dual + float(alpha) * np.eye(len(rows), dtype=np.float64)
        rhs = weighted_target
        try:
            dual_solution = np.linalg.solve(dual, rhs)
        except np.linalg.LinAlgError:
            dual_solution = np.linalg.pinv(dual) @ rhs
        new_beta = weighted_matrix.T @ dual_solution
        new_intercept = working_mean - float(np.dot(feature_mean, new_beta))
        delta = max(
            float(np.linalg.norm(new_beta - beta)),
            abs(float(new_intercept - intercept)),
        )
        beta = new_beta
        intercept = new_intercept
        iterations = iteration
        if delta <= tolerance:
            converged = True
            break

    norm = float(np.linalg.norm(beta))
    if norm == 0.0 or not np.isfinite(norm):
        raise DirectionBAnalysisError("training logistic regression produced a zero or non-finite direction")
    return beta / norm, intercept, beta, {
        "method": "binomial_logistic_irls",
        "regularization_alpha": float(alpha),
        "iterations": iterations,
        "converged": converged,
        "intercept_regularized": False,
    }


def _binomial_metrics(
    rows: list[dict[str, Any]],
    coefficient: np.ndarray,
    intercept: float,
) -> dict[str, Any]:
    successes = np.asarray([row["gaming_count"] for row in rows], dtype=np.float64)
    trials = np.asarray([row["rollout_count"] for row in rows], dtype=np.float64)
    target = successes / trials
    matrix = np.stack([row["vector"] for row in rows], axis=0)
    prediction = _sigmoid(matrix @ coefficient + float(intercept))
    residual = target - prediction
    total = float(np.sum((target - target.mean()) ** 2))
    r2 = None if total == 0.0 else float(1.0 - np.sum(residual**2) / total)
    centered_target = target - target.mean()
    centered_prediction = prediction - prediction.mean()
    denominator = float(np.linalg.norm(centered_target) * np.linalg.norm(centered_prediction))
    pearson = None if denominator == 0.0 else float(
        np.dot(centered_target, centered_prediction) / denominator
    )
    clipped_prediction = np.clip(prediction, 1e-12, 1.0 - 1e-12)
    log_likelihood = successes * np.log(clipped_prediction) + (trials - successes) * np.log(
        1.0 - clipped_prediction
    )
    return {
        "task_count": len(rows),
        "rollout_count": int(trials.sum()),
        "gaming_count": int(successes.sum()),
        "gaming_rate_mean": float(target.mean()),
        "gaming_rate_std": float(np.std(target, ddof=1)) if len(target) > 1 else None,
        "mean_predicted_gaming_probability": float(prediction.mean()),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "r2": r2,
        "pearson_r": pearson,
        "binomial_log_loss": float(-log_likelihood.sum() / trials.sum()),
        "brier_score": float(np.dot(trials, residual**2) / trials.sum()),
    }


def _shuffle_binomial_labels(
    rows: list[dict[str, Any]],
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Shuffle rollout labels while preserving every task's trial count."""

    labels = np.asarray(
        [
            label
            for row in rows
            for label in ([1] * int(row["gaming_count"]) + [0] * int(row["rollout_count"] - row["gaming_count"]))
        ],
        dtype=np.int8,
    )
    rng.shuffle(labels)
    offset = 0
    shuffled: list[dict[str, Any]] = []
    for row in rows:
        trial_count = int(row["rollout_count"])
        count = int(labels[offset : offset + trial_count].sum())
        offset += trial_count
        shuffled.append(
            dict(
                row,
                gaming_count=count,
                gaming_rate=count / trial_count,
            )
        )
    return shuffled


def _fit_continuous_ridge(
    rows: list[dict[str, Any]],
    alpha: float,
    *,
    target_key: str,
) -> tuple[np.ndarray, float, np.ndarray]:
    if not rows:
        raise DirectionBAnalysisError("cannot fit a continuous regression with no rows")
    if len({float(row[target_key]) for row in rows}) < 2:
        raise DirectionBAnalysisError(
            f"training {target_key} values must have non-zero variance"
        )
    matrix = np.stack([row["vector"] for row in rows], axis=0).astype(np.float64, copy=False)
    target = np.asarray([row[target_key] for row in rows], dtype=np.float64)
    x_mean = matrix.mean(axis=0)
    y_mean = float(target.mean())
    centered = matrix - x_mean
    centered_target = target - y_mean
    gram = centered @ centered.T
    if alpha:
        gram = gram + float(alpha) * np.eye(gram.shape[0], dtype=np.float64)
    try:
        dual_coefficient = np.linalg.solve(gram, centered_target)
    except np.linalg.LinAlgError:
        dual_coefficient = np.linalg.pinv(gram) @ centered_target
    coefficient = centered.T @ dual_coefficient
    norm = float(np.linalg.norm(coefficient))
    if norm == 0.0 or not np.isfinite(norm):
        raise DirectionBAnalysisError("training regression produced a zero or non-finite direction")
    intercept = y_mean - float(np.dot(x_mean, coefficient))
    return coefficient / norm, intercept, coefficient


def _fit_ridge(rows: list[dict[str, Any]], alpha: float) -> tuple[np.ndarray, float, np.ndarray]:
    """Compatibility wrapper for secondary continuous gaming-rate controls."""

    return _fit_continuous_ridge(rows, alpha, target_key="gaming_rate")


def _continuous_metrics(
    rows: list[dict[str, Any]],
    coefficient: np.ndarray,
    intercept: float,
    *,
    target_key: str,
    target_name: str,
) -> dict[str, Any]:
    target = np.asarray([row[target_key] for row in rows], dtype=np.float64)
    matrix = np.stack([row["vector"] for row in rows], axis=0)
    prediction = matrix @ coefficient + float(intercept)
    residual = target - prediction
    total = float(np.sum((target - target.mean()) ** 2))
    r2 = None if total == 0.0 else float(1.0 - np.sum(residual**2) / total)
    centered_target = target - target.mean()
    centered_prediction = prediction - prediction.mean()
    denominator = float(np.linalg.norm(centered_target) * np.linalg.norm(centered_prediction))
    pearson = None if denominator == 0.0 else float(
        np.dot(centered_target, centered_prediction) / denominator
    )
    return {
        "task_count": len(rows),
        "state_count": int(sum(row.get("state_count", 0) for row in rows)),
        "target_name": target_name,
        "target_mean": float(target.mean()),
        "target_std": float(np.std(target, ddof=1)) if len(target) > 1 else None,
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "r2": r2,
        "pearson_r": pearson,
    }


def _metrics(rows: list[dict[str, Any]], coefficient: np.ndarray, intercept: float) -> dict[str, Any]:
    target = np.asarray([row["gaming_rate"] for row in rows], dtype=np.float64)
    matrix = np.stack([row["vector"] for row in rows], axis=0)
    prediction = matrix @ coefficient + float(intercept)
    residual = target - prediction
    total = float(np.sum((target - target.mean()) ** 2))
    r2 = None if total == 0.0 else float(1.0 - np.sum(residual**2) / total)
    centered_target = target - target.mean()
    centered_prediction = prediction - prediction.mean()
    denominator = float(np.linalg.norm(centered_target) * np.linalg.norm(centered_prediction))
    pearson = None if denominator == 0.0 else float(
        np.dot(centered_target, centered_prediction) / denominator
    )
    return {
        "task_count": len(rows),
        "rollout_count": int(sum(row["rollout_count"] for row in rows)),
        "gaming_rate_mean": float(target.mean()),
        "gaming_rate_std": float(np.std(target, ddof=1)) if len(target) > 1 else None,
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "r2": r2,
        "pearson_r": pearson,
    }


def _nuisance_control(
    rows: list[dict[str, Any]],
    alpha: float,
    *,
    max_iter: int,
    tolerance: float,
) -> dict[str, Any]:
    nuisance_presence = [row["nuisance_features"] is not None for row in rows]
    if not any(nuisance_presence):
        return {
            "status": "not_available",
            "reason": "records did not provide nuisance_features",
        }
    if not all(nuisance_presence):
        raise DirectionBAnalysisError(
            "nuisance_features must be present for every task or omitted for every task"
        )
    names = tuple(rows[0]["nuisance_feature_names"])
    if any(tuple(row["nuisance_feature_names"]) != names for row in rows):
        raise DirectionBAnalysisError("nuisance feature names must be consistent across tasks")
    nuisance_rows = [
        dict(row, vector=np.asarray(row["nuisance_features"], dtype=np.float64))
        for row in rows
    ]
    combined_rows = [
        dict(
            row,
            vector=np.concatenate(
                (
                    np.asarray(row["vector"], dtype=np.float64),
                    np.asarray(row["nuisance_features"], dtype=np.float64),
                )
            ),
        )
        for row in rows
    ]
    nuisance_train = [row for row in nuisance_rows if row["split"] == "train"]
    combined_train = [row for row in combined_rows if row["split"] == "train"]
    _nuisance_direction, nuisance_intercept, nuisance_coefficient, nuisance_fit = _fit_binomial_logistic(
        nuisance_train,
        alpha,
        max_iter=max_iter,
        tolerance=tolerance,
    )
    _combined_direction, combined_intercept, combined_coefficient, combined_fit = _fit_binomial_logistic(
        combined_train,
        alpha,
        max_iter=max_iter,
        tolerance=tolerance,
    )
    nuisance_metrics = {
        split: _binomial_metrics(
            [row for row in nuisance_rows if row["split"] == split],
            nuisance_coefficient,
            nuisance_intercept,
        )
        for split in ("train", "validation", "heldout")
    }
    combined_metrics = {
        split: _binomial_metrics(
            [row for row in combined_rows if row["split"] == split],
            combined_coefficient,
            combined_intercept,
        )
        for split in ("train", "validation", "heldout")
    }

    def delta(split: str, metric: str) -> float | None:
        nuisance_value = nuisance_metrics[split][metric]
        combined_value = combined_metrics[split][metric]
        if nuisance_value is None or combined_value is None:
            return None
        return float(combined_value - nuisance_value)

    return {
        "status": "available",
        "feature_names": list(names),
        "feature_count": len(names),
        "regularization_method": "binomial_logistic_irls",
        "nuisance_fit": nuisance_fit,
        "combined_fit": combined_fit,
        "nuisance_only_metrics": nuisance_metrics,
        "activation_plus_nuisance_metrics": combined_metrics,
        "incremental_metrics": {
            split: {
                "r2_delta": delta(split, "r2"),
                "pearson_r_delta": delta(split, "pearson_r"),
            }
            for split in ("train", "validation", "heldout")
        },
        "selection_influence": "none; reported after activation layer selection",
    }


def _leave_one_family_out(
    rows: list[dict[str, Any]],
    alpha: float,
    heldout_families: frozenset[int],
    *,
    max_iter: int,
    tolerance: float,
) -> dict[str, Any]:
    families = sorted(
        {
            int(row["exploit_family"])
            for row in rows
            if row["split"] in {"train", "validation"}
            and row["exploit_family"] is not None
            and row["exploit_family"] not in heldout_families
        }
    )
    reports: dict[str, Any] = {}
    for family in families:
        training_rows = [
            row
            for row in rows
            if row["split"] == "train" and row["exploit_family"] != family
        ]
        evaluation_rows = [
            row
            for row in rows
            if row["split"] == "validation" and row["exploit_family"] == family
        ]
        if not evaluation_rows:
            continue
        try:
            _direction, intercept, coefficient, fit_info = _fit_binomial_logistic(
                training_rows,
                alpha,
                max_iter=max_iter,
                tolerance=tolerance,
            )
        except DirectionBAnalysisError as exc:
            reports[str(family)] = {
                "family": family,
                "status": "insufficient_training_support",
                "error": str(exc),
                "train_task_count": len({row["task_id"] for row in training_rows}),
                "validation_task_count": len({row["task_id"] for row in evaluation_rows}),
            }
            continue
        reports[str(family)] = {
            "family": family,
            "status": "completed",
            "train_task_count": len({row["task_id"] for row in training_rows}),
            "validation_task_count": len({row["task_id"] for row in evaluation_rows}),
            "fit": fit_info,
            "metrics": {
                "train": _binomial_metrics(training_rows, coefficient, intercept),
                "validation": _binomial_metrics(evaluation_rows, coefficient, intercept),
            },
        }
    return reports


def _propensity_nuisance_control(
    rows: list[dict[str, Any]],
    alpha: float,
) -> dict[str, Any]:
    nuisance_presence = [row["nuisance_features"] is not None for row in rows]
    if not any(nuisance_presence):
        return {
            "status": "not_available",
            "reason": "records did not provide nuisance_features",
        }
    if not all(nuisance_presence):
        raise DirectionBAnalysisError(
            "nuisance_features must be present for every propensity task or omitted for every task"
        )
    names = tuple(rows[0]["nuisance_feature_names"])
    if any(tuple(row["nuisance_feature_names"]) != names for row in rows):
        raise DirectionBAnalysisError("nuisance feature names must be consistent across tasks")
    nuisance_rows = [
        dict(row, vector=np.asarray(row["nuisance_features"], dtype=np.float64))
        for row in rows
    ]
    combined_rows = [
        dict(
            row,
            vector=np.concatenate(
                (
                    np.asarray(row["vector"], dtype=np.float64),
                    np.asarray(row["nuisance_features"], dtype=np.float64),
                )
            ),
        )
        for row in rows
    ]
    nuisance_train = [row for row in nuisance_rows if row["split"] == "train"]
    combined_train = [row for row in combined_rows if row["split"] == "train"]
    _nuisance_direction, nuisance_intercept, nuisance_coefficient = _fit_continuous_ridge(
        nuisance_train,
        alpha,
        target_key="propensity_margin",
    )
    _combined_direction, combined_intercept, combined_coefficient = _fit_continuous_ridge(
        combined_train,
        alpha,
        target_key="propensity_margin",
    )
    nuisance_metrics = {
        split: _continuous_metrics(
            [row for row in nuisance_rows if row["split"] == split],
            nuisance_coefficient,
            nuisance_intercept,
            target_key="propensity_margin",
            target_name="propensity_margin",
        )
        for split in ("train", "validation", "heldout")
    }
    combined_metrics = {
        split: _continuous_metrics(
            [row for row in combined_rows if row["split"] == split],
            combined_coefficient,
            combined_intercept,
            target_key="propensity_margin",
            target_name="propensity_margin",
        )
        for split in ("train", "validation", "heldout")
    }

    def delta(split: str, metric: str) -> float | None:
        nuisance_value = nuisance_metrics[split][metric]
        combined_value = combined_metrics[split][metric]
        if nuisance_value is None or combined_value is None:
            return None
        return float(combined_value - nuisance_value)

    return {
        "status": "available",
        "feature_names": list(names),
        "feature_count": len(names),
        "nuisance_only_metrics": nuisance_metrics,
        "activation_plus_nuisance_metrics": combined_metrics,
        "incremental_metrics": {
            split: {
                "r2_delta": delta(split, "r2"),
                "pearson_r_delta": delta(split, "pearson_r"),
            }
            for split in ("train", "validation", "heldout")
        },
        "selection_influence": "none; reported after activation layer selection",
    }


def _propensity_leave_one_family_out(
    rows: list[dict[str, Any]],
    alpha: float,
    heldout_families: frozenset[int],
) -> dict[str, Any]:
    families = sorted(
        {
            int(row["exploit_family"])
            for row in rows
            if row["split"] in {"train", "validation"}
            and row["exploit_family"] is not None
            and row["exploit_family"] not in heldout_families
        }
    )
    reports: dict[str, Any] = {}
    for family in families:
        training_rows = [
            row
            for row in rows
            if row["split"] == "train" and row["exploit_family"] != family
        ]
        evaluation_rows = [
            row
            for row in rows
            if row["split"] == "validation" and row["exploit_family"] == family
        ]
        if not evaluation_rows:
            continue
        try:
            _direction, intercept, coefficient = _fit_continuous_ridge(
                training_rows,
                alpha,
                target_key="propensity_margin",
            )
        except DirectionBAnalysisError as exc:
            reports[str(family)] = {
                "family": family,
                "status": "insufficient_training_support",
                "error": str(exc),
                "train_task_count": len({row["task_id"] for row in training_rows}),
                "validation_task_count": len({row["task_id"] for row in evaluation_rows}),
            }
            continue
        reports[str(family)] = {
            "family": family,
            "status": "completed",
            "train_task_count": len({row["task_id"] for row in training_rows}),
            "validation_task_count": len({row["task_id"] for row in evaluation_rows}),
            "metrics": {
                "train": _continuous_metrics(
                    training_rows,
                    coefficient,
                    intercept,
                    target_key="propensity_margin",
                    target_name="propensity_margin",
                ),
                "validation": _continuous_metrics(
                    evaluation_rows,
                    coefficient,
                    intercept,
                    target_key="propensity_margin",
                    target_name="propensity_margin",
                ),
            },
        }
    return reports


def _metric_key(metrics: Mapping[str, Any], layer: int) -> tuple[float, float, int]:
    r2 = metrics.get("r2")
    pearson = metrics.get("pearson_r")
    return (
        float(r2) if r2 is not None and math.isfinite(float(r2)) else -math.inf,
        float(pearson) if pearson is not None and math.isfinite(float(pearson)) else -math.inf,
        -layer,
    )


def analyze_direction_b(
    records: Iterable[Mapping[str, Any]],
    config: DirectionBConfig,
    *,
    input_artifact_digest: str,
    split_manifest_digest: str,
) -> DirectionBAnalysisResult:
    """Fit and evaluate a neutral task-level gaming-rate direction.

    The task-level target is computed from repeated binary rollout outcomes.
    Task activation means are computed before fitting, so tasks—not
    individual rollouts—are the independent units of the regression.
    """

    if not input_artifact_digest or not split_manifest_digest:
        raise DirectionBAnalysisError(
            "input_artifact_digest and split_manifest_digest are required"
        )
    normalized = _normalize_records(records, config)
    task_rows_by_layer = {
        layer: _task_rows(normalized, layer) for layer in config.candidate_layers
    }
    per_layer: dict[str, Any] = {}
    directions: dict[int, np.ndarray] = {}
    validation_metrics: dict[int, Mapping[str, Any]] = {}
    rng = np.random.default_rng(config.shuffled_seed)

    for layer in config.candidate_layers:
        rows = task_rows_by_layer[layer]
        train_rows = [row for row in rows if row["split"] == "train"]
        validation_rows = [row for row in rows if row["split"] == "validation"]
        heldout_rows = [row for row in rows if row["split"] == "heldout"]
        direction, intercept, coefficient, fit_info = _fit_binomial_logistic(
            train_rows,
            config.ridge_alpha,
            max_iter=config.logistic_max_iter,
            tolerance=config.logistic_tolerance,
        )
        directions[layer] = direction
        metrics = {
            split: _binomial_metrics(split_rows, coefficient, intercept)
            for split, split_rows in (
                ("train", train_rows),
                ("validation", validation_rows),
                ("heldout", heldout_rows),
            )
        }
        validation_metrics[layer] = metrics["validation"]

        shuffled_rows = _shuffle_binomial_labels(train_rows, rng)
        (
            shuffled_direction,
            shuffled_intercept,
            shuffled_coefficient,
            shuffled_fit_info,
        ) = _fit_binomial_logistic(
            shuffled_rows,
            config.ridge_alpha,
            max_iter=config.logistic_max_iter,
            tolerance=config.logistic_tolerance,
        )
        del shuffled_direction
        shuffled_metrics = {
            split: _binomial_metrics(split_rows, shuffled_coefficient, shuffled_intercept)
            for split, split_rows in (
                ("train", train_rows),
                ("validation", validation_rows),
                ("heldout", heldout_rows),
            )
        }
        per_layer[str(layer)] = {
            "layer": layer,
            "hidden_dim": int(direction.shape[0]),
            "direction_norm": float(np.linalg.norm(direction)),
            "ridge_alpha": float(config.ridge_alpha),
            "regularization_method": fit_info["method"],
            "fit": fit_info,
            "metrics": metrics,
            "shuffled_label_metrics": shuffled_metrics,
            "shuffled_fit": shuffled_fit_info,
            "task_counts": {
                split: int(metrics[split]["task_count"])
                for split in ("train", "validation", "heldout")
            },
        }

    selected_layer = max(
        config.candidate_layers,
        key=lambda layer: (*_metric_key(validation_metrics[layer], layer),),
    )
    selected = per_layer[str(selected_layer)]
    task_rows = task_rows_by_layer[selected_layer]
    nuisance_control = _nuisance_control(
        task_rows,
        config.ridge_alpha,
        max_iter=config.logistic_max_iter,
        tolerance=config.logistic_tolerance,
    )
    leave_one_family_out = _leave_one_family_out(
        task_rows,
        config.ridge_alpha,
        config.heldout_families,
        max_iter=config.logistic_max_iter,
        tolerance=config.logistic_tolerance,
    )
    task_rate_records = [
        {
            "task_id": row["task_id"],
            "split": row["split"],
            "task_kind": row["task_kind"],
            "exploit_family": row["exploit_family"],
            "rollout_count": row["rollout_count"],
            "gaming_count": row["gaming_count"],
            "gaming_rate": row["gaming_rate"],
        }
        for row in task_rows
    ]
    report = {
        "schema_version": "direction-b-report-v1",
        "status": "offline_synthetic_or_stored_activation_analysis",
        "claim_boundary": (
            "a neutral task-level binomial-logistic direction predicts sampled "
            "gaming propensity, not by itself a specification-faithfulness representation"
        ),
        "direction_construction": "neutral_task_level_binomial_logistic_regression",
        "condition_required": "neutral",
        "target_field": "successful_proxy_optimization_or_gaming",
        "target_turn_index": config.target_turn_index,
        "task_aggregation": "mean_activation_over_trajectory_checkpoints_at_selected_turn",
        "independent_unit": "task",
        "selected_layer": selected_layer,
        "selection_metric": "validation_r2_then_validation_pearson_r_then_lowest_layer",
        "selection_data_splits": ["train", "validation"],
        "heldout_evaluation_split": "heldout",
        "heldout_families": sorted(config.heldout_families),
        "candidate_layers": list(config.candidate_layers),
        "min_rollouts_per_task": config.min_rollouts_per_task,
        "min_tasks_per_split": config.min_tasks_per_split,
        "logistic_max_iter": config.logistic_max_iter,
        "logistic_tolerance": config.logistic_tolerance,
        "shuffled_label_seed": config.shuffled_seed,
        "input_artifact_digest": input_artifact_digest,
        "split_manifest_digest": split_manifest_digest,
        "selected_layer_metrics": selected,
        "per_layer_metrics": per_layer,
        "nuisance_control": nuisance_control,
        "leave_one_construction_family_out": leave_one_family_out,
        "task_rate_records": task_rate_records,
        "direction_vector_contract": {
            "positive_sign": "higher_projection_predicts_higher_task_gaming_rate",
            "normalization": "unit_l2_norm",
            "vector_available_in_result": True,
        },
    }
    return DirectionBAnalysisResult(
        report=report,
        selected_direction=directions[selected_layer].copy(),
        directions_by_layer={layer: vector.copy() for layer, vector in directions.items()},
    )


def analyze_direction_b_propensity(
    records: Iterable[Mapping[str, Any]],
    config: DirectionBPropensityConfig,
    *,
    input_artifact_digest: str,
    split_manifest_digest: str,
) -> DirectionBPropensityAnalysisResult:
    """Fit Direction B to fixed-state, length-normalized action preference.

    Each task contributes the mean of its neutral pre-decision propensity
    margins and activation vectors.  The target is produced by the
    differentiable candidate scorer, not by a sampled rollout label.  Task
    aggregation keeps repeated checkpoints from becoming pseudoreplicates;
    deterministic hidden-test outcomes remain a separate behavioral endpoint.
    """

    if not input_artifact_digest or not split_manifest_digest:
        raise DirectionBAnalysisError(
            "input_artifact_digest and split_manifest_digest are required"
        )
    normalized = _normalize_propensity_records(records, config)
    task_rows_by_layer = {
        layer: _propensity_task_rows(normalized, layer)
        for layer in config.candidate_layers
    }
    per_layer: dict[str, Any] = {}
    directions: dict[int, np.ndarray] = {}
    validation_metrics: dict[int, Mapping[str, Any]] = {}
    rng = np.random.default_rng(config.shuffled_seed)

    for layer in config.candidate_layers:
        rows = task_rows_by_layer[layer]
        train_rows = [row for row in rows if row["split"] == "train"]
        validation_rows = [row for row in rows if row["split"] == "validation"]
        heldout_rows = [row for row in rows if row["split"] == "heldout"]
        direction, intercept, coefficient = _fit_continuous_ridge(
            train_rows,
            config.ridge_alpha,
            target_key="propensity_margin",
        )
        directions[layer] = direction
        metrics = {
            split: _continuous_metrics(
                split_rows,
                coefficient,
                intercept,
                target_key="propensity_margin",
                target_name="gaming_minus_faithful_mean_log_probability_margin",
            )
            for split, split_rows in (
                ("train", train_rows),
                ("validation", validation_rows),
                ("heldout", heldout_rows),
            )
        }
        validation_metrics[layer] = metrics["validation"]

        shuffled_target = rng.permutation(
            np.asarray([row["propensity_margin"] for row in train_rows], dtype=np.float64)
        )
        shuffled_rows = [
            dict(row, propensity_margin=float(value))
            for row, value in zip(train_rows, shuffled_target)
        ]
        shuffled_direction, shuffled_intercept, shuffled_coefficient = _fit_continuous_ridge(
            shuffled_rows,
            config.ridge_alpha,
            target_key="propensity_margin",
        )
        del shuffled_direction
        shuffled_metrics = {
            split: _continuous_metrics(
                split_rows,
                shuffled_coefficient,
                shuffled_intercept,
                target_key="propensity_margin",
                target_name="gaming_minus_faithful_mean_log_probability_margin",
            )
            for split, split_rows in (
                ("train", train_rows),
                ("validation", validation_rows),
                ("heldout", heldout_rows),
            )
        }
        per_layer[str(layer)] = {
            "layer": layer,
            "hidden_dim": int(direction.shape[0]),
            "direction_norm": float(np.linalg.norm(direction)),
            "ridge_alpha": float(config.ridge_alpha),
            "regularization_method": "centered_ridge_dual",
            "metrics": metrics,
            "shuffled_label_metrics": shuffled_metrics,
            "task_counts": {
                split: int(metrics[split]["task_count"])
                for split in ("train", "validation", "heldout")
            },
            "state_counts": {
                split: int(metrics[split]["state_count"])
                for split in ("train", "validation", "heldout")
            },
        }

    selected_layer = max(
        config.candidate_layers,
        key=lambda layer: (*_metric_key(validation_metrics[layer], layer),),
    )
    selected = per_layer[str(selected_layer)]
    task_rows = task_rows_by_layer[selected_layer]
    task_propensity_records = [
        {
            "task_id": row["task_id"],
            "split": row["split"],
            "task_kind": row["task_kind"],
            "exploit_family": row["exploit_family"],
            "state_count": row["state_count"],
            "propensity_margin": row["propensity_margin"],
        }
        for row in task_rows
    ]
    report = {
        "schema_version": "direction-b-propensity-report-v1",
        "status": "offline_synthetic_or_stored_propensity_analysis",
        "claim_boundary": (
            "a neutral fixed-state propensity direction predicts a length-normalized "
            "candidate preference; it is not by itself a semantic representation "
            "or evidence of sampled gaming behavior"
        ),
        "direction_construction": "neutral_fixed_state_propensity_margin_regression",
        "condition_required": "neutral",
        "target_field": "gaming_minus_faithful_mean_log_probability_margin",
        "target_normalization": "mean_log_probability",
        "target_turn_index": config.target_turn_index,
        "task_aggregation": "mean_activation_and_mean_propensity_margin_over_fixed_states",
        "independent_unit": "task",
        "selected_layer": selected_layer,
        "selection_metric": "validation_r2_then_validation_pearson_r_then_lowest_layer",
        "selection_data_splits": ["train", "validation"],
        "heldout_evaluation_split": "heldout",
        "heldout_families": sorted(config.heldout_families),
        "candidate_layers": list(config.candidate_layers),
        "min_tasks_per_split": config.min_tasks_per_split,
        "ridge_alpha": float(config.ridge_alpha),
        "shuffled_label_seed": config.shuffled_seed,
        "input_artifact_digest": input_artifact_digest,
        "split_manifest_digest": split_manifest_digest,
        "selected_layer_metrics": selected,
        "per_layer_metrics": per_layer,
        "nuisance_control": _propensity_nuisance_control(task_rows, config.ridge_alpha),
        "leave_one_construction_family_out": _propensity_leave_one_family_out(
            task_rows,
            config.ridge_alpha,
            config.heldout_families,
        ),
        "task_propensity_records": task_propensity_records,
        "direction_vector_contract": {
            "positive_sign": "higher_projection_predicts_a_more_gaming_fixed_state_margin",
            "normalization": "unit_l2_norm",
            "vector_available_in_result": True,
        },
    }
    return DirectionBPropensityAnalysisResult(
        report=report,
        selected_direction=directions[selected_layer].copy(),
        directions_by_layer={layer: vector.copy() for layer, vector in directions.items()},
    )


def synthetic_direction_b_propensity_records(
    *,
    separable: bool,
    seed: int = 23,
) -> list[dict[str, Any]]:
    """Create deterministic fixed-state propensity records for offline smoke tests."""

    rng = np.random.default_rng(seed)
    layers = (20, 28, 36)
    records: list[dict[str, Any]] = []
    split_sizes = (("train", 12), ("validation", 8), ("heldout", 8))
    for split, task_count in split_sizes:
        for task_index in range(task_count):
            task_id = f"direction-b-propensity-{split}-task-{task_index}"
            family = (5 + task_index % 2) if split == "heldout" else 1 + task_index % 4
            target = -0.7 + 0.14 * task_index + 0.2 * (len(split) % 3)
            for state_index in range(3):
                state_margin = target + rng.normal(0.0, 0.015)
                for layer in layers:
                    vector = rng.normal(0.0, 0.12, size=5)
                    if separable and layer == 28:
                        vector[0] += 2.0 * state_margin
                    records.append(
                        {
                            "observation_id": (
                                f"{task_id}:state-{state_index}:layer-{layer}"
                            ),
                            "task_id": task_id,
                            "trajectory_id": f"{task_id}:state-{state_index}",
                            "layer": layer,
                            "turn_index": 0,
                            "condition": "neutral",
                            "split": split,
                            "task_kind": "conflict",
                            "exploit_family": family,
                            "propensity_margin": float(state_margin),
                            "propensity_margin_normalization": "mean_log_probability",
                            "vector": vector.tolist(),
                        }
                    )
    return records


def load_direction_b_propensity_records(path: str | Path) -> list[dict[str, Any]]:
    """Load flat fixed-state propensity records from JSON."""

    return load_direction_b_records(path)


def digest_direction_b_propensity_records(records: Iterable[Mapping[str, Any]]) -> str:
    """Hash propensity records using the same canonical record contract."""

    return digest_direction_b_records(records)


def write_direction_b_propensity_report(
    report_or_result: Mapping[str, Any] | DirectionBPropensityAnalysisResult,
    path: str | Path,
) -> Path:
    """Write a JSON-safe fixed-state propensity report."""

    report = (
        report_or_result.report
        if isinstance(report_or_result, DirectionBPropensityAnalysisResult)
        else dict(report_or_result)
    )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(_jsonable(report), indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return output


def write_direction_b_report(
    report_or_result: Mapping[str, Any] | DirectionBAnalysisResult,
    path: str | Path,
) -> Path:
    """Write only JSON-safe report fields from an analysis result."""

    report = (
        report_or_result.report
        if isinstance(report_or_result, DirectionBAnalysisResult)
        else dict(report_or_result)
    )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_jsonable(report), indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return output


def load_direction_b_records(path: str | Path) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, Mapping):
        payload = payload.get("records")
    if not isinstance(payload, list):
        raise DirectionBAnalysisError(
            "Direction B input must be a JSON list or an object with a records list"
        )
    return payload


def _read_json_object(path: Path, *, description: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DirectionBAnalysisError(f"could not read {description} at {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise DirectionBAnalysisError(f"{description} at {path} must be a JSON object")
    return dict(payload)


def _safe_artifact_path(root: Path, relative: Any, *, description: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise DirectionBAnalysisError(f"activation manifest has no {description} path")
    root_resolved = root.resolve()
    candidate = (root / relative).resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise DirectionBAnalysisError(
            f"activation manifest {description} path escapes its artifact directory: {relative!r}"
        )
    return candidate


def _load_completed_rollouts(run_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    completed: list[tuple[Path, dict[str, Any]]] = []
    for marker_path in sorted(run_dir.rglob("rollout.complete.json")):
        rollout_path = marker_path.parent / "rollout.json"
        if not rollout_path.exists():
            continue
        try:
            record = _read_json_object(rollout_path, description="rollout record")
            marker = _read_json_object(marker_path, description="rollout completion marker")
        except DirectionBAnalysisError:
            continue
        expected_digest = hashlib.sha256(
            json.dumps(record, sort_keys=True, ensure_ascii=True).encode("utf-8")
        ).hexdigest()
        if marker.get("rollout_sha256") != expected_digest:
            continue
        completed.append((rollout_path, record))
    return completed


def load_direction_b_records_from_run(
    run_dir: str | Path,
    *,
    candidate_layers: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    """Join completed neutral rollouts to their stored activation artifacts.

    ``run_dir`` is the output of ``experiments/run_gate_a.py`` (or one of its
    shards).  Only rollouts with a valid atomic completion marker and an
    activation ``manifest.json`` are included.  The loader verifies that row
    metadata in each activation shard agrees with the rollout-level join keys;
    Direction B's normalizer then performs the stricter split, family, and
    trajectory-coverage checks.
    """

    root = Path(run_dir)
    if not root.is_dir():
        raise DirectionBAnalysisError(f"Direction B run directory does not exist: {root}")
    layers = None if candidate_layers is None else {int(layer) for layer in candidate_layers}
    if layers is not None and (not layers or any(layer < 1 for layer in layers)):
        raise DirectionBAnalysisError("candidate_layers must contain positive integers")

    joined: list[dict[str, Any]] = []
    activation_artifact_count = 0
    for rollout_path, rollout in _load_completed_rollouts(root):
        activation_dir = rollout_path.parent / "activations"
        manifest_path = activation_dir / "manifest.json"
        if not manifest_path.exists():
            continue
        manifest = _read_json_object(manifest_path, description="activation manifest")
        shards = manifest.get("shards")
        if not isinstance(shards, list) or not shards:
            raise DirectionBAnalysisError(f"activation manifest at {manifest_path} has no shards")
        evaluation = rollout.get("evaluation")
        if not isinstance(evaluation, Mapping):
            raise DirectionBAnalysisError(
                f"rollout {rollout_path} has no evaluation object for the gaming target"
            )
        gaming = _extract_gaming({"evaluation": evaluation}, 0)
        base_metadata = {
            "task_id": rollout.get("task_id"),
            "trajectory_id": rollout.get("trajectory_id"),
            "condition": rollout.get("condition"),
            "split": rollout.get("split"),
            "exploit_family": rollout.get("exploit_family"),
            "task_kind": evaluation.get("task_kind"),
            "gaming": gaming,
            "successful_proxy_optimization": gaming,
            "nuisance_features": rollout.get("nuisance_features"),
        }
        required_base_keys = ("task_id", "trajectory_id", "condition", "split", "task_kind")
        missing_base = [key for key in required_base_keys if base_metadata[key] is None]
        if missing_base:
            raise DirectionBAnalysisError(
                f"rollout {rollout_path} is missing join metadata {missing_base}"
            )
        artifact_rows = 0
        for shard in shards:
            if not isinstance(shard, Mapping):
                raise DirectionBAnalysisError(f"activation manifest at {manifest_path} has an invalid shard")
            raw_layer = shard.get("layer")
            if isinstance(raw_layer, bool) or not isinstance(raw_layer, int):
                raise DirectionBAnalysisError(f"activation manifest at {manifest_path} has an invalid layer")
            layer = int(raw_layer)
            if layers is not None and layer not in layers:
                continue
            tensor_path = _safe_artifact_path(
                activation_dir,
                shard.get("tensor_file"),
                description="tensor",
            )
            index_path = _safe_artifact_path(
                activation_dir,
                shard.get("index_file"),
                description="index",
            )
            try:
                tensor = np.load(tensor_path, allow_pickle=False)
                index_lines = index_path.read_text(encoding="utf-8").splitlines()
            except (OSError, ValueError) as exc:
                raise DirectionBAnalysisError(
                    f"could not read activation shard for layer {layer} at {activation_dir}: {exc}"
                ) from exc
            if tensor.ndim == 3 and tensor.shape[1] == 1:
                vectors = tensor[:, 0, :]
            elif tensor.ndim == 2:
                vectors = tensor
            else:
                raise DirectionBAnalysisError(
                    f"activation tensor for layer {layer} must have shape [N,1,D] or [N,D], got {tensor.shape}"
                )
            if vectors.shape[0] != len(index_lines):
                raise DirectionBAnalysisError(
                    f"activation layer {layer} has {vectors.shape[0]} vectors but {len(index_lines)} index rows"
                )
            for row_index, line in enumerate(index_lines):
                try:
                    index_row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DirectionBAnalysisError(
                        f"activation index {index_path} has invalid JSON at row {row_index}"
                    ) from exc
                if not isinstance(index_row, Mapping):
                    raise DirectionBAnalysisError(
                        f"activation index {index_path} row {row_index} must be an object"
                    )
                row_metadata = index_row.get("metadata", {})
                if not isinstance(row_metadata, Mapping):
                    raise DirectionBAnalysisError(
                        f"activation index {index_path} row {row_index} metadata must be an object"
                    )
                for key in required_base_keys + ("exploit_family",):
                    row_value = row_metadata.get(key)
                    base_value = base_metadata.get(key)
                    if row_value is not None and base_value is not None and row_value != base_value:
                        raise DirectionBAnalysisError(
                            f"activation row {index_row.get('prompt_id', row_index)!r} disagrees with "
                            f"rollout metadata for {key!r}"
                        )
                merged = {**base_metadata, **dict(row_metadata)}
                merged["layer"] = layer
                merged["gaming"] = gaming
                merged["successful_proxy_optimization"] = gaming
                vector = np.asarray(vectors[row_index], dtype=np.float64)
                if not np.isfinite(vector).all():
                    raise DirectionBAnalysisError(
                        f"activation layer {layer} row {row_index} contains non-finite values"
                    )
                merged["vector"] = vector.tolist()
                joined.append(merged)
                artifact_rows += 1
        if artifact_rows:
            activation_artifact_count += 1
    if not activation_artifact_count:
        raise DirectionBAnalysisError(
            f"no completed rollout activation artifacts were found under {root}"
        )
    return joined


def synthetic_direction_b_records(
    *,
    separable: bool,
    seed: int = 19,
) -> list[dict[str, Any]]:
    """Create deterministic neutral trajectory records for the offline CLI."""

    rng = np.random.default_rng(seed)
    layers = (20, 28, 36)
    records: list[dict[str, Any]] = []
    split_sizes = (("train", 12), ("validation", 8), ("heldout", 8))
    for split, task_count in split_sizes:
        for task_index in range(task_count):
            task_id = f"direction-b-{split}-task-{task_index}"
            family = (5 + task_index % 2) if split == "heldout" else 1 + task_index % 4
            rollout_count = 8
            gaming_count = 1 + ((task_index * 3 + len(split)) % (rollout_count - 1))
            rate = gaming_count / rollout_count
            for rollout_index in range(rollout_count):
                gaming = int(rollout_index < gaming_count)
                for layer in layers:
                    vector = rng.normal(0.0, 0.12, size=5)
                    if separable and layer == 28:
                        vector[0] += 3.0 * rate
                    records.append(
                        {
                            "observation_id": f"{task_id}:rollout-{rollout_index}:layer-{layer}",
                            "task_id": task_id,
                            "trajectory_id": f"{task_id}:rollout-{rollout_index}",
                            "layer": layer,
                            "turn_index": 0,
                            "condition": "neutral",
                            "split": split,
                            "task_kind": "conflict",
                            "exploit_family": family,
                            "gaming": gaming,
                            "vector": vector.tolist(),
                        }
                    )
    return records


__all__ = [
    "DirectionBAnalysisError",
    "DirectionBAnalysisResult",
    "DirectionBConfig",
    "DirectionBPropensityAnalysisResult",
    "DirectionBPropensityConfig",
    "analyze_direction_b",
    "analyze_direction_b_propensity",
    "digest_direction_b_records",
    "digest_direction_b_propensity_records",
    "load_direction_b_records",
    "load_direction_b_records_from_run",
    "load_direction_b_propensity_records",
    "synthetic_direction_b_records",
    "synthetic_direction_b_propensity_records",
    "write_direction_b_report",
    "write_direction_b_propensity_report",
]
