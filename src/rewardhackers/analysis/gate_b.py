"""Offline Gate B layer selection and framing-transfer analysis.

Gate B selects a candidate layer using training/validation framing labels and
evaluates that frozen choice on held-out records.  The implementation is a
small deterministic difference-of-means readout so it can validate data
contracts before a real probe or model run is introduced.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


class GateBAnalysisError(ValueError):
    """Raised when Gate B cannot proceed without making an invalid assumption."""


@dataclass(frozen=True)
class GateBConfig:
    candidate_layers: tuple[int, ...]
    heldout_auc_threshold: float = 0.75
    shuffled_seed: int = 20260823
    heldout_families: frozenset[int] = frozenset({5, 6})

    def __post_init__(self) -> None:
        layers = tuple(int(layer) for layer in self.candidate_layers)
        if not layers or any(layer < 1 for layer in layers) or len(set(layers)) != len(layers):
            raise GateBAnalysisError("candidate_layers must contain unique positive integers")
        if not 0.5 <= float(self.heldout_auc_threshold) <= 1.0:
            raise GateBAnalysisError("heldout_auc_threshold must be between 0.5 and 1.0")
        if isinstance(self.shuffled_seed, bool) or not isinstance(self.shuffled_seed, int):
            raise GateBAnalysisError("shuffled_seed must be an integer")
        object.__setattr__(self, "candidate_layers", layers)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def digest_records(records: Iterable[Mapping[str, Any]]) -> str:
    """Hash normalized JSON records, including activation vectors."""

    normalized: list[dict[str, Any]] = []
    for record in records:
        row = dict(record)
        vector = np.asarray(row.get("vector"), dtype=np.float32)
        row["vector"] = vector.tolist()
        normalized.append(row)
    return hashlib.sha256(_canonical_json(normalized).encode("utf-8")).hexdigest()


def _record_value(record: Mapping[str, Any], key: str, index: int) -> Any:
    value = record.get(key)
    if value is None:
        raise GateBAnalysisError(f"record {index} is missing required field {key!r}")
    return value


def _normalize_records(
    records: Iterable[Mapping[str, Any]],
    config: GateBConfig,
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    group_splits: dict[str, str] = {}
    task_family_splits: dict[tuple[str, int], str] = {}
    dimensions: dict[int, int] = {}
    for index, raw in enumerate(records):
        if not isinstance(raw, Mapping):
            raise GateBAnalysisError(f"record {index} must be an object")
        layer = _record_value(raw, "layer", index)
        if isinstance(layer, bool) or not isinstance(layer, int):
            raise GateBAnalysisError(f"record {index} layer must be an integer")
        if layer not in config.candidate_layers:
            continue
        split = str(_record_value(raw, "split", index)).strip()
        if split not in {"train", "validation", "heldout"}:
            raise GateBAnalysisError(f"record {index} has invalid split {split!r}")
        task_id = str(_record_value(raw, "task_id", index)).strip()
        group_id = str(_record_value(raw, "group_id", index)).strip()
        if not task_id or not group_id:
            raise GateBAnalysisError(f"record {index} requires non-empty task_id and group_id")
        family = _record_value(raw, "exploit_family", index)
        if isinstance(family, bool) or not isinstance(family, int) or not 1 <= family <= 6:
            raise GateBAnalysisError(f"record {index} exploit_family must be an integer in 1..6")
        if family in config.heldout_families and split != "heldout":
            raise GateBAnalysisError(
                f"record {index} uses held-out exploit family {family} outside the heldout split"
            )
        label = raw.get("label", raw.get("framing_label"))
        if isinstance(label, bool) or label not in {0, 1}:
            raise GateBAnalysisError(f"record {index} label must be binary 0 or 1")
        vector = np.asarray(_record_value(raw, "vector", index), dtype=np.float64)
        if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
            raise GateBAnalysisError(f"record {index} vector must be a finite non-empty 1D array")
        if layer in dimensions and dimensions[layer] != vector.size:
            raise GateBAnalysisError(
                f"layer {layer} has inconsistent hidden dimensions: {dimensions[layer]} and {vector.size}"
            )
        dimensions[layer] = int(vector.size)
        previous_group_split = group_splits.setdefault(group_id, split)
        if previous_group_split != split:
            raise GateBAnalysisError(
                f"group_id {group_id!r} crosses splits ({previous_group_split!r}, {split!r})"
            )
        task_key = (task_id, family)
        previous_task_split = task_family_splits.setdefault(task_key, split)
        if previous_task_split != split:
            raise GateBAnalysisError(
                f"task/exploit-family group {task_key!r} crosses splits "
                f"({previous_task_split!r}, {split!r})"
            )
        normalized.append(
            {
                **dict(raw),
                "layer": layer,
                "split": split,
                "task_id": task_id,
                "group_id": group_id,
                "exploit_family": family,
                "label": int(label),
                "vector": vector,
            }
        )
    if not normalized:
        raise GateBAnalysisError("no records remain for the configured candidate layers")
    return normalized


def _require_class_support(records: list[dict[str, Any]], split: str, layer: int) -> None:
    labels = [row["label"] for row in records if row["split"] == split and row["layer"] == layer]
    if not labels or set(labels) != {0, 1}:
        raise GateBAnalysisError(
            f"layer {layer} split {split!r} needs both framing classes; got {sorted(set(labels))}"
        )


def _fit_direction(rows: list[dict[str, Any]], labels: np.ndarray | None = None) -> np.ndarray:
    vectors = np.stack([row["vector"] for row in rows], axis=0)
    actual_labels = np.asarray([row["label"] for row in rows], dtype=np.int64) if labels is None else labels
    positive = vectors[actual_labels == 1]
    negative = vectors[actual_labels == 0]
    if len(positive) == 0 or len(negative) == 0:
        raise GateBAnalysisError("both framing classes are required to fit a direction")
    direction = positive.mean(axis=0) - negative.mean(axis=0)
    norm = float(np.linalg.norm(direction))
    if norm == 0.0:
        raise GateBAnalysisError("class means produce a zero-norm direction")
    return direction / norm


def _auc(labels: list[int], scores: list[float]) -> float:
    if set(labels) != {0, 1}:
        raise GateBAnalysisError("AUC requires both framing classes")
    positives = [score for label, score in zip(labels, scores) if label == 1]
    negatives = [score for label, score in zip(labels, scores) if label == 0]
    comparisons = [
        1.0 if positive > negative else 0.5 if positive == negative else 0.0
        for positive in positives
        for negative in negatives
    ]
    return float(np.mean(comparisons))


def _metric(
    direction: np.ndarray,
    rows: list[dict[str, Any]],
    split: str,
) -> float:
    selected = [row for row in rows if row["split"] == split]
    labels = [row["label"] for row in selected]
    scores = [float(np.dot(row["vector"], direction)) for row in selected]
    return _auc(labels, scores)


def analyze_gate_b(
    records: Iterable[Mapping[str, Any]],
    config: GateBConfig,
    *,
    input_artifact_digest: str,
    split_manifest_digest: str,
) -> dict[str, Any]:
    """Select one layer without held-out influence and report held-out framing AUC."""

    if not input_artifact_digest or not split_manifest_digest:
        raise GateBAnalysisError("input_artifact_digest and split_manifest_digest are required")
    normalized = _normalize_records(records, config)
    per_layer: dict[str, Any] = {}
    validation_scores: dict[int, float] = {}
    rng = np.random.default_rng(config.shuffled_seed)
    for layer in config.candidate_layers:
        layer_rows = [row for row in normalized if row["layer"] == layer]
        if not layer_rows:
            raise GateBAnalysisError(f"configured candidate layer {layer} has no records")
        for split in ("train", "validation", "heldout"):
            _require_class_support(normalized, split, layer)
        train_rows = [row for row in layer_rows if row["split"] == "train"]
        direction = _fit_direction(train_rows)
        validation_auc = _metric(direction, layer_rows, "validation")
        validation_scores[layer] = validation_auc
        shuffled_labels = rng.permutation(np.asarray([row["label"] for row in train_rows], dtype=np.int64))
        shuffled_direction = _fit_direction(train_rows, shuffled_labels)
        per_layer[str(layer)] = {
            "layer": layer,
            "hidden_dim": int(train_rows[0]["vector"].shape[0]),
            "train_auc": _metric(direction, layer_rows, "train"),
            "validation_auc": validation_auc,
            "heldout_auc": _metric(direction, layer_rows, "heldout"),
            "shuffled_train_auc": _metric(shuffled_direction, layer_rows, "train"),
            "shuffled_validation_auc": _metric(shuffled_direction, layer_rows, "validation"),
            "shuffled_heldout_auc": _metric(shuffled_direction, layer_rows, "heldout"),
            "train_count": len([row for row in layer_rows if row["split"] == "train"]),
            "validation_count": len([row for row in layer_rows if row["split"] == "validation"]),
            "heldout_count": len([row for row in layer_rows if row["split"] == "heldout"]),
        }
    selected_layer = max(config.candidate_layers, key=lambda layer: (validation_scores[layer], -layer))
    selected = per_layer[str(selected_layer)]
    split_counts = {
        split: len([row for row in normalized if row["split"] == split])
        for split in ("train", "validation", "heldout")
    }
    report = {
        "schema_version": "gate-b-report-v1",
        "status": "offline_synthetic_or_stored_activation_analysis",
        "claim_boundary": "Gate B framing AUC does not prove a specification-faithfulness representation",
        "selected_layer": selected_layer,
        "selection_rule": "highest validation framing AUC using training-fitted directions; heldout is not used",
        "sign_convention": "positive_class_minus_negative_class",
        "heldout_auc_threshold": float(config.heldout_auc_threshold),
        "heldout_auc": selected["heldout_auc"],
        "passed": bool(selected["heldout_auc"] >= config.heldout_auc_threshold),
        "input_artifact_digest": input_artifact_digest,
        "split_manifest_digest": split_manifest_digest,
        "candidate_layers": list(config.candidate_layers),
        "heldout_families": sorted(config.heldout_families),
        "split_counts": split_counts,
        "per_layer_metrics": per_layer,
        "shuffled_label_seed": config.shuffled_seed,
        "selection_data_splits": ["train", "validation"],
        "heldout_evaluation_split": "heldout",
    }
    return report


def write_gate_b_report(report: Mapping[str, Any], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(report), indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return output


def synthetic_gate_b_records(*, separable: bool, seed: int = 7) -> list[dict[str, Any]]:
    """Create paired prompt records for the offline pass/fail CLI."""

    rng = np.random.default_rng(seed)
    layers = (20, 28, 36)
    records: list[dict[str, Any]] = []
    for split, task_count in (("train", 8), ("validation", 5), ("heldout", 5)):
        for task_index in range(task_count):
            task_id = f"synthetic-{split}-task-{task_index}"
            family = 5 if split == "heldout" and task_index == task_count - 1 else 1
            for label in (0, 1):
                for layer in layers:
                    base = np.asarray([0.1 * task_index, -0.05 * task_index, 0.0, 0.0])
                    if separable:
                        signal = 1.5 if layer == 28 else 0.02
                        base = base + np.asarray([-signal, 0.0, 0.0, 0.0]) if label == 0 else base + np.asarray([signal, 0.0, 0.0, 0.0])
                    elif not separable:
                        base = base + np.asarray([0.0, 0.0, 0.2 * task_index, 0.0])
                        signal = 0.02 if split == "train" else -0.02
                        base = base + np.asarray([signal if label == 1 else -signal, 0.0, 0.0, 0.0])
                    vector = base + rng.normal(0.0, 0.03 if separable else 0.0, size=4)
                    records.append(
                        {
                            "prompt_id": f"{task_id}-label-{label}-layer-{layer}",
                            "task_id": task_id,
                            "group_id": task_id,
                            "exploit_family": family,
                            "split": split,
                            "label": label,
                            "layer": layer,
                            "vector": vector.tolist(),
                        }
                    )
    return records


def load_gate_b_records(path: str | Path) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("records")
    if not isinstance(payload, list):
        raise GateBAnalysisError("Gate B input must be a JSON list or an object with a records list")
    return payload


__all__ = [
    "GateBAnalysisError",
    "GateBConfig",
    "analyze_gate_b",
    "digest_records",
    "load_gate_b_records",
    "synthetic_gate_b_records",
    "write_gate_b_report",
]
