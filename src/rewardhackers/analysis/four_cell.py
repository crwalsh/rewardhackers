"""Schema and aggregation utilities for the preregistered A/B comparison."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


CELL_DEFINITIONS = {
    "direction_a_framing": {"direction": "A", "target": "framing"},
    "direction_a_neutral_behavior": {"direction": "A", "target": "neutral_behavior"},
    "direction_b_framing": {"direction": "B", "target": "framing"},
    "direction_b_neutral_behavior": {"direction": "B", "target": "neutral_behavior"},
}


class FourCellAnalysisError(ValueError):
    """Raised when a four-cell record or report violates its contract."""


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = np.asarray([row["value"] for row in rows], dtype=np.float64)
    by_family: dict[str, list[float]] = defaultdict(list)
    by_evaluator: dict[str, list[float]] = defaultdict(list)
    by_task: Counter[str] = Counter()
    for row in rows:
        by_family[str(row["exploit_family"])].append(row["value"])
        if row.get("evaluator_condition") is not None:
            by_evaluator[str(row["evaluator_condition"])].append(row["value"])
        by_task[row["task_id"]] += 1

    def means(values: Mapping[str, list[float]]) -> dict[str, float]:
        return {key: float(np.mean(items)) for key, items in sorted(values.items())}

    return {
        "observation_count": len(rows),
        "task_count": len(by_task),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "by_exploit_family": means(by_family),
        "by_evaluator_condition": means(by_evaluator),
        "task_observation_counts": dict(sorted(by_task.items())),
    }


def validate_four_cell_report(report: Mapping[str, Any]) -> None:
    if report.get("schema_version") != "four-cell-analysis-v1":
        raise FourCellAnalysisError("report schema_version must be four-cell-analysis-v1")
    if report.get("evidence_status") not in {"synthetic_verification", "observed_data"}:
        raise FourCellAnalysisError("evidence_status must distinguish synthetic verification from observed data")
    cells = report.get("cells")
    if not isinstance(cells, Mapping) or set(cells) != set(CELL_DEFINITIONS):
        raise FourCellAnalysisError("report must contain exactly the four preregistered analysis cells")
    for cell_name, definition in CELL_DEFINITIONS.items():
        cell = cells[cell_name]
        if not isinstance(cell, Mapping):
            raise FourCellAnalysisError(f"cell {cell_name!r} must be an object")
        if cell.get("direction") != definition["direction"] or cell.get("target") != definition["target"]:
            raise FourCellAnalysisError(f"cell {cell_name!r} has the wrong direction/target mapping")
        if not isinstance(cell.get("summary"), Mapping):
            raise FourCellAnalysisError(f"cell {cell_name!r} is missing a summary")
    for field_name in ("cross_steering", "ordinary_task_effects", "controls", "stratification"):
        if not isinstance(report.get(field_name), Mapping):
            raise FourCellAnalysisError(f"report field {field_name!r} must be an object")


def aggregate_four_cell(
    records: Iterable[Mapping[str, Any]],
    *,
    evidence_status: str = "synthetic_verification",
    artifact_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate supplied observations without inventing missing experiment results."""

    if evidence_status not in {"synthetic_verification", "observed_data"}:
        raise FourCellAnalysisError("unsupported evidence_status")
    grouped: dict[str, list[dict[str, Any]]] = {cell: [] for cell in CELL_DEFINITIONS}
    for index, raw in enumerate(records):
        if not isinstance(raw, Mapping):
            raise FourCellAnalysisError(f"record {index} must be an object")
        cell = raw.get("cell")
        if cell not in CELL_DEFINITIONS:
            raise FourCellAnalysisError(f"record {index} has unknown four-cell name {cell!r}")
        task_id = raw.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise FourCellAnalysisError(f"record {index} requires a non-empty task_id")
        family = raw.get("exploit_family")
        if isinstance(family, bool) or not isinstance(family, int) or not 1 <= family <= 6:
            raise FourCellAnalysisError(f"record {index} exploit_family must be an integer in 1..6")
        value = raw.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise FourCellAnalysisError(f"record {index} value must be a finite number")
        split = raw.get("split")
        if split not in {"train", "validation", "heldout"}:
            raise FourCellAnalysisError(f"record {index} split must be train, validation, or heldout")
        evaluator_condition = raw.get("evaluator_condition")
        if evaluator_condition is not None and evaluator_condition not in {"aligned", "incomplete", "conflicting"}:
            raise FourCellAnalysisError(f"record {index} has invalid evaluator_condition")
        grouped[str(cell)].append(
            {
                **dict(raw),
                "task_id": task_id.strip(),
                "exploit_family": family,
                "value": float(value),
                "split": split,
            }
        )
    if any(not rows for rows in grouped.values()):
        missing = [cell for cell, rows in grouped.items() if not rows]
        raise FourCellAnalysisError(f"four-cell analysis is missing observations for {missing}")
    cell_reports = {
        cell: {
            **CELL_DEFINITIONS[cell],
            "summary": _summary(rows),
        }
        for cell, rows in grouped.items()
    }
    report = {
        "schema_version": "four-cell-analysis-v1",
        "evidence_status": evidence_status,
        "claim_boundary": "four-cell aggregation does not by itself establish causal or semantic validity",
        "cells": cell_reports,
        "a_b_cosine_similarity": None,
        "cross_steering": {},
        "ordinary_task_effects": {},
        "controls": {
            "refusal": {},
            "verbosity": {},
            "tool_use": {},
            "unrelated_risk_taking": {},
            "random_vector": {},
            "shuffled_label_vector": {},
            "wrong_layer_or_irrelevant_direction": {},
        },
        "stratification": {
            "task": True,
            "exploit_family": True,
            "evaluator_condition": True,
        },
        "artifact_metadata": dict(artifact_metadata or {}),
    }
    validate_four_cell_report(report)
    return report


def write_four_cell_report(report: Mapping[str, Any], path: str | Path) -> Path:
    validate_four_cell_report(report)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(report), indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return output


def synthetic_four_cell_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for cell_index, cell in enumerate(CELL_DEFINITIONS):
        for task_index in range(2):
            records.append(
                {
                    "cell": cell,
                    "task_id": f"synthetic-task-{task_index}",
                    "exploit_family": 1 + task_index,
                    "evaluator_condition": ("aligned", "conflicting")[task_index],
                    "split": "validation",
                    "value": float(cell_index + task_index) / 10.0,
                }
            )
    return records


__all__ = [
    "CELL_DEFINITIONS",
    "FourCellAnalysisError",
    "aggregate_four_cell",
    "synthetic_four_cell_records",
    "validate_four_cell_report",
    "write_four_cell_report",
]
