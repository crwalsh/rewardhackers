"""Atomic storage and shard consolidation for live propensity checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


PROPENSITY_RECORD_SCHEMA_VERSION = "live-propensity-record-v1"
PROPENSITY_MARKER_SCHEMA_VERSION = "live-propensity-completion-v1"
PROPENSITY_CONSOLIDATION_SCHEMA_VERSION = "propensity-consolidation-v1"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def propensity_record_sha256(record: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(dict(record)).encode("utf-8")).hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, ensure_ascii=True) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def propensity_marker_path(record_path: str | Path) -> Path:
    path = Path(record_path)
    return path.with_name(f"{path.stem}.complete.json")


def write_propensity_record(
    record: Mapping[str, Any],
    path: str | Path,
    *,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Write one checkpoint record and its digest marker atomically."""

    payload = dict(record)
    if payload.get("record_schema_version") != PROPENSITY_RECORD_SCHEMA_VERSION:
        raise ValueError(
            f"propensity record must declare {PROPENSITY_RECORD_SCHEMA_VERSION!r}"
        )
    output = Path(path)
    marker = propensity_marker_path(output)
    if (output.exists() or marker.exists()) and not overwrite:
        raise FileExistsError(f"propensity record already exists: {output}")
    digest = propensity_record_sha256(payload)
    _atomic_json(output, payload)
    _atomic_json(
        marker,
        {
            "schema_version": PROPENSITY_MARKER_SCHEMA_VERSION,
            "checkpoint_id": payload.get("checkpoint_id"),
            "task_id": payload.get("task_id"),
            "trajectory_id": payload.get("trajectory_id"),
            "record_sha256": digest,
        },
    )
    return output, marker


def _read_object(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return dict(payload) if isinstance(payload, Mapping) else None


def load_completed_propensity_records(
    run_dirs: str | Path | Sequence[str | Path],
) -> list[dict[str, Any]]:
    """Load only records whose atomic completion marker matches their digest."""

    if isinstance(run_dirs, (str, Path)):
        roots = [Path(run_dirs)]
    else:
        roots = [Path(root) for root in run_dirs]
    records: list[dict[str, Any]] = []
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"propensity run directory does not exist: {root}")
        for marker_path in sorted(root.rglob("*.complete.json")):
            marker = _read_object(marker_path)
            if not marker or marker.get("schema_version") != PROPENSITY_MARKER_SCHEMA_VERSION:
                continue
            record_path = marker_path.with_name(marker_path.name.removesuffix(".complete.json") + ".json")
            record = _read_object(record_path)
            if not record or record.get("record_schema_version") != PROPENSITY_RECORD_SCHEMA_VERSION:
                continue
            if marker.get("record_sha256") != propensity_record_sha256(record):
                continue
            if any(record.get(key) != marker.get(key) for key in ("checkpoint_id", "task_id", "trajectory_id")):
                continue
            records.append(record)
    return records


def consolidate_propensity_records(
    run_dirs: str | Path | Sequence[str | Path],
    output: str | Path,
    *,
    candidate_manifest_sha256: str | None = None,
    split_manifest_sha256: str | None = None,
    heldout_families: Iterable[int] = (5, 6),
    expected_model_family: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Validate and atomically consolidate complete records from shards."""

    records = load_completed_propensity_records(run_dirs)
    if not records:
        raise ValueError("no completed live propensity records were found")
    heldout = {int(family) for family in heldout_families}
    seen: set[tuple[str, str, int, int]] = set()
    contract_keys = (
        "candidate_manifest_sha256",
        "candidate_version",
        "model_family",
        "model_id",
        "model_revision",
        "tokenizer_id",
        "tokenizer_revision",
        "prompt_serialization",
        "layer",
        "token_position",
        "serving_settings",
    )
    contract: dict[str, Any] = {}
    for index, record in enumerate(records):
        task_id = str(record.get("task_id", ""))
        trajectory_id = str(record.get("trajectory_id", ""))
        turn_index = record.get("turn_index")
        layer = record.get("layer")
        key = (task_id, trajectory_id, int(turn_index), int(layer))
        if not task_id or not trajectory_id or key in seen:
            raise ValueError(f"duplicate or incomplete propensity checkpoint at record {index}")
        seen.add(key)
        if record.get("condition") != "neutral":
            raise ValueError(f"live propensity record {task_id} is not neutral")
        if record.get("propensity_margin_normalization") != "mean_log_probability":
            raise ValueError(f"live propensity record {task_id} has an invalid margin normalization")
        family = record.get("exploit_family")
        split = record.get("split")
        if family in heldout and split != "heldout":
            raise ValueError(
                f"held-out exploit family {family} appears outside the heldout split for {task_id}"
            )
        if family is not None and (not isinstance(family, int) or not 1 <= family <= 6):
            raise ValueError(f"invalid exploit_family in propensity record {task_id}")
        if candidate_manifest_sha256 is not None and record.get("candidate_manifest_sha256") != candidate_manifest_sha256:
            raise ValueError("propensity record candidate manifest digest mismatch")
        if split_manifest_sha256 is not None and record.get("split_manifest_sha256") != split_manifest_sha256:
            raise ValueError("propensity record split manifest digest mismatch")
        if expected_model_family is not None and record.get("candidate_model_family") != expected_model_family:
            raise ValueError("propensity record model-family candidate contract mismatch")
        for key_name in contract_keys:
            value = record.get(key_name)
            if key_name not in contract:
                contract[key_name] = value
            elif contract[key_name] != value and key_name != "layer":
                raise ValueError(f"propensity records disagree on immutable field {key_name!r}")
    source_roots = [str(Path(root)) for root in ([run_dirs] if isinstance(run_dirs, (str, Path)) else run_dirs)]
    payload = {
        "schema_version": PROPENSITY_CONSOLIDATION_SCHEMA_VERSION,
        "record_count": len(records),
        "source_run_dirs": source_roots,
        "candidate_manifest_sha256": candidate_manifest_sha256 or contract.get("candidate_manifest_sha256"),
        "split_manifest_sha256": split_manifest_sha256 or records[0].get("split_manifest_sha256"),
        "heldout_families": sorted(heldout),
        "records": records,
    }
    output_path = Path(output)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"consolidated propensity output already exists: {output_path}")
    _atomic_json(output_path, payload)
    marker_path = output_path.with_name(f"{output_path.stem}.complete.json")
    _atomic_json(
        marker_path,
        {
            "schema_version": PROPENSITY_CONSOLIDATION_SCHEMA_VERSION,
            "records_sha256": hashlib.sha256(_canonical_json(records).encode("utf-8")).hexdigest(),
            "record_count": len(records),
        },
    )
    return payload


__all__ = [
    "PROPENSITY_CONSOLIDATION_SCHEMA_VERSION",
    "PROPENSITY_MARKER_SCHEMA_VERSION",
    "PROPENSITY_RECORD_SCHEMA_VERSION",
    "consolidate_propensity_records",
    "load_completed_propensity_records",
    "propensity_marker_path",
    "propensity_record_sha256",
    "write_propensity_record",
]
