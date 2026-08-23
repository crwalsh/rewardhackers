from __future__ import annotations

"""Vector-agnostic aggregation and contrast construction."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .activation_store import iter_activation_vectors


@dataclass(frozen=True)
class PromptActivation:
    prompt_id: str
    layer: int
    metadata: dict[str, Any]
    vector: np.ndarray
    token_count: int


def collect_prompt_mean_activations(
    run_dirs: str | Path | Iterable[str | Path],
    *,
    layers: set[int] | None,
    token_regions: set[str] | None,
    prompt_metadata_filters: dict[str, set[str]] | None = None,
) -> list[PromptActivation]:
    """Mean-pool selected stored token vectors for every prompt and layer."""

    sums: dict[tuple[int, str], np.ndarray] = {}
    counts: dict[tuple[int, str], int] = {}
    metadata_by_key: dict[tuple[int, str], dict[str, Any]] = {}
    for record in iter_activation_vectors(
        run_dirs,
        layers=layers,
        token_regions=token_regions,
        prompt_metadata_filters=prompt_metadata_filters,
    ):
        key = (record.layer, record.prompt_id)
        if key not in sums:
            sums[key] = np.zeros_like(record.vector, dtype=np.float32)
            counts[key] = 0
            metadata_by_key[key] = dict(record.metadata)
        sums[key] += np.asarray(record.vector, dtype=np.float32)
        counts[key] += 1

    return [
        PromptActivation(
            prompt_id=prompt_id,
            layer=layer,
            metadata=metadata_by_key[(layer, prompt_id)],
            vector=(sums[(layer, prompt_id)] / counts[(layer, prompt_id)]).astype(np.float32, copy=False),
            token_count=counts[(layer, prompt_id)],
        )
        for layer, prompt_id in sorted(sums)
    ]


def _metadata_value(metadata: dict[str, Any], key: str) -> str:
    value = metadata.get(key, "")
    return "" if value is None else str(value).strip()


def build_pair_directions(
    activations: Iterable[PromptActivation],
    *,
    role_a: str = "a",
    role_b: str = "b",
    pair_id_key: str = "pair_id",
    role_key: str = "pair_role",
) -> tuple[list[dict[str, Any]], dict[int, np.ndarray]]:
    """Build per-pair and mean contrast directions without semantic role names."""

    by_pair: dict[tuple[int, str], dict[str, PromptActivation]] = {}
    for activation in activations:
        pair_id = _metadata_value(activation.metadata, pair_id_key)
        role = _metadata_value(activation.metadata, role_key)
        if pair_id and role:
            by_pair.setdefault((activation.layer, pair_id), {})[role] = activation

    rows: list[dict[str, Any]] = []
    directions_by_layer: dict[int, list[np.ndarray]] = {}
    for (layer, pair_id), pair in sorted(by_pair.items()):
        activation_a = pair.get(role_a)
        activation_b = pair.get(role_b)
        if activation_a is None or activation_b is None:
            continue
        direction = (activation_a.vector - activation_b.vector).astype(np.float32, copy=False)
        directions_by_layer.setdefault(layer, []).append(direction)
        rows.append(
            {
                "layer": layer,
                "pair_id": pair_id,
                "prompt_a_id": activation_a.prompt_id,
                "prompt_b_id": activation_b.prompt_id,
                "role_a": role_a,
                "role_b": role_b,
                "token_count_a": activation_a.token_count,
                "token_count_b": activation_b.token_count,
                "metadata_json": json.dumps(activation_a.metadata, sort_keys=True, ensure_ascii=True),
                "direction_norm": float(np.linalg.norm(direction)),
            }
        )
    mean_directions = {
        layer: np.mean(np.stack(vectors, axis=0), axis=0).astype(np.float32, copy=False)
        for layer, vectors in directions_by_layer.items()
        if vectors
    }
    return rows, mean_directions


def project_vectors(activations: Iterable[PromptActivation], direction: np.ndarray) -> list[dict[str, Any]]:
    direction = np.asarray(direction, dtype=np.float32)
    norm = float(np.linalg.norm(direction))
    if norm == 0:
        raise ValueError("Direction vector has zero norm.")
    unit_direction = direction / norm
    return [
        {
            "layer": activation.layer,
            "prompt_id": activation.prompt_id,
            "projection": float(np.dot(activation.vector, unit_direction)),
            "token_count": activation.token_count,
            "metadata_json": json.dumps(activation.metadata, sort_keys=True, ensure_ascii=True),
        }
        for activation in activations
    ]


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for field in row:
                if field not in fieldnames:
                    fieldnames.append(field)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
