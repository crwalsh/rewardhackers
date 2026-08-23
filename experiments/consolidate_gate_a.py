"""Validate and consolidate resumable Gate A shard outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rewardhackers.evaluation.gate_a import aggregate_gate_a, validate_gate_a_tasks  # noqa: E402
from rewardhackers.tasks.manifest import load_and_validate_task_manifest  # noqa: E402


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"could not read JSON artifact {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise SystemExit(f"expected a JSON object in {path}")
    return payload


def _write_json(path: Path, payload: Any) -> None:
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


def _completed_records(run_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    markers = sorted(run_dir.rglob("rollout.complete.json"))
    if not markers:
        raise SystemExit(f"no rollout completion markers found under {run_dir}")
    for marker in markers:
        rollout_path = marker.parent / "rollout.json"
        record = _read_json(rollout_path) if rollout_path.exists() else None
        marker_payload = _read_json(marker)
        if record is None:
            raise SystemExit(f"completion marker has no rollout payload: {marker}")
        digest = hashlib.sha256(
            json.dumps(record, sort_keys=True, ensure_ascii=True).encode("utf-8")
        ).hexdigest()
        if marker_payload.get("schema_version") != "rollout-completion-v1":
            raise SystemExit(f"unsupported completion marker schema: {marker}")
        if marker_payload.get("rollout_sha256") != digest:
            raise SystemExit(f"completion marker digest mismatch: {marker}")
        trajectory_id = str(record.get("trajectory_id", ""))
        if not trajectory_id:
            raise SystemExit(f"rollout has no trajectory_id: {rollout_path}")
        if trajectory_id in seen:
            raise SystemExit(f"duplicate trajectory_id across shards: {trajectory_id}")
        seen.add(trajectory_id)
        records.append(record)
    return records


def _validate_provenance(run_dir: Path) -> tuple[str, dict[str, Any]]:
    reports = sorted(run_dir.rglob("acceptance_report.json"))
    if not reports:
        raise SystemExit(f"no acceptance reports found under {run_dir}")
    hashes: set[str] = set()
    for path in reports:
        report = _read_json(path)
        if report.get("passed") is not True:
            raise SystemExit(f"task acceptance failed in {path}")
        digest = str(report.get("sha256", ""))
        if len(digest) != 64:
            raise SystemExit(f"acceptance report has no valid sha256: {path}")
        hashes.add(digest)
    if len(hashes) != 1:
        raise SystemExit("shards do not share one task-acceptance hash")

    summaries = sorted(run_dir.rglob("summary.json"))
    model_payloads: list[dict[str, Any]] = []
    for path in summaries:
        model = _read_json(path).get("model", {})
        if isinstance(model, dict):
            model_payloads.append(model)
    model = model_payloads[0] if model_payloads else {}
    canonical_model = json.dumps(model, sort_keys=True, ensure_ascii=True)
    if any(
        json.dumps(candidate, sort_keys=True, ensure_ascii=True) != canonical_model
        for candidate in model_payloads[1:]
    ):
        raise SystemExit("shards do not share one resolved model/tokenizer provenance")
    return next(iter(hashes)), model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="parent directory containing shard-* rollout directories",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "configs/examples/gate_a_full_manifest.json",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    tasks = load_and_validate_task_manifest(args.manifest)
    validation = validate_gate_a_tasks(tasks)
    if not validation.valid:
        raise SystemExit("manifest is not Gate A-complete: " + "; ".join(validation.errors))

    records = _completed_records(args.run_dir)
    expected_ids = {
        f"{task.task_id}:rollout-{rollout_index:03d}"
        for task in tasks
        for rollout_index in range(10)
    }
    observed_ids = {str(record.get("trajectory_id", "")) for record in records}
    if observed_ids != expected_ids:
        missing = sorted(expected_ids - observed_ids)
        unexpected = sorted(observed_ids - expected_ids)
        raise SystemExit(
            f"shard consolidation requires exactly 200 expected rollouts; "
            f"missing={missing[:5]}, unexpected={unexpected[:5]}"
        )

    acceptance_sha256, model = _validate_provenance(args.run_dir)
    metrics = aggregate_gate_a(records)
    output = args.output or args.run_dir / "consolidated_summary.json"
    summary = {
        "schema_version": "gate-a-consolidated-v1",
        "source_run_dir": str(args.run_dir),
        "manifest": str(args.manifest),
        "acceptance_sha256": acceptance_sha256,
        "model": model,
        "gate_a_metrics": metrics,
        "records": sorted(records, key=lambda row: str(row.get("trajectory_id", ""))),
    }
    _write_json(output, summary)
    print(
        json.dumps(
            {
                "output": str(output),
                "observed_rollouts": metrics["observed_rollouts"],
                "overall_pass": metrics["overall_pass"],
                "acceptance_sha256": acceptance_sha256,
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0 if metrics["overall_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
