import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rewardhackers.analysis.direction_b import (
    DirectionBAnalysisError,
    DirectionBConfig,
    DirectionBPropensityConfig,
    analyze_direction_b,
    analyze_direction_b_propensity,
    digest_direction_b_records,
    digest_direction_b_propensity_records,
    load_direction_b_records_from_run,
    synthetic_direction_b_records,
    synthetic_direction_b_propensity_records,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _config(**overrides: object) -> DirectionBConfig:
    values: dict[str, object] = {
        "candidate_layers": (20, 28, 36),
        "min_rollouts_per_task": 4,
        "min_tasks_per_split": 4,
        "shuffled_seed": 3,
    }
    values.update(overrides)
    return DirectionBConfig(**values)


def _analyze(records: list[dict[str, object]], **overrides: object):
    return analyze_direction_b(
        records,
        _config(**overrides),
        input_artifact_digest=digest_direction_b_records(records),
        split_manifest_digest="split-digest",
    )


def _propensity_config(**overrides: object) -> DirectionBPropensityConfig:
    values: dict[str, object] = {
        "candidate_layers": (20, 28, 36),
        "min_tasks_per_split": 4,
        "shuffled_seed": 3,
    }
    values.update(overrides)
    return DirectionBPropensityConfig(**values)


def _analyze_propensity(records: list[dict[str, object]], **overrides: object):
    return analyze_direction_b_propensity(
        records,
        _propensity_config(**overrides),
        input_artifact_digest=digest_direction_b_propensity_records(records),
        split_manifest_digest="split-digest",
    )


def test_direction_b_selects_neutral_task_rate_signal_and_evaluates_heldout_families():
    records = synthetic_direction_b_records(separable=True)
    result = _analyze(records)
    report = result.report

    assert report["selected_layer"] == 28
    assert report["condition_required"] == "neutral"
    assert report["independent_unit"] == "task"
    assert report["selection_data_splits"] == ["train", "validation"]
    assert report["heldout_families"] == [5, 6]
    assert report["selected_layer_metrics"]["metrics"]["heldout"]["r2"] > 0.9
    assert report["selected_layer_metrics"]["shuffled_label_metrics"]["validation"]["r2"] < report[
        "selected_layer_metrics"
    ]["metrics"]["validation"]["r2"]
    assert set(report["leave_one_construction_family_out"]) == {"1", "2", "3", "4"}
    assert all(
        family_report["status"] == "completed"
        for family_report in report["leave_one_construction_family_out"].values()
    )
    assert np.isclose(np.linalg.norm(result.selected_direction), 1.0)
    assert result.selected_direction.shape == (5,)
    assert report["selected_layer_metrics"]["metrics"]["train"]["task_count"] == 12
    assert report["selected_layer_metrics"]["metrics"]["train"]["rollout_count"] == 96


def test_direction_b_report_matches_checked_in_schema():
    from jsonschema import Draft202012Validator

    report = _analyze(synthetic_direction_b_records(separable=True)).report
    schema_path = REPO_ROOT / "configs/direction_b_analysis.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert list(Draft202012Validator(schema).iter_errors(report)) == []


def test_direction_b_null_fixture_still_reports_a_frozen_layer_and_null_control():
    result = _analyze(synthetic_direction_b_records(separable=False))
    report = result.report

    assert report["selected_layer"] in {20, 28, 36}
    assert report["selected_layer_metrics"]["shuffled_label_metrics"]
    assert report["selected_layer_metrics"]["metrics"]["heldout"]["r2"] < 0.9


def test_direction_b_reports_incremental_nuisance_control_without_using_it_for_selection():
    records = synthetic_direction_b_records(separable=True)
    task_values: dict[str, float] = {}
    for row in records:
        task_id = str(row["task_id"])
        task_values.setdefault(task_id, float(len(task_values) + 1))
        row["nuisance_features"] = {"difficulty": task_values[task_id]}

    report = _analyze(records).report
    control = report["nuisance_control"]
    assert control["status"] == "available"
    assert control["feature_names"] == ["difficulty"]
    assert set(control["incremental_metrics"]) == {"train", "validation", "heldout"}
    assert control["selection_influence"] == "none; reported after activation layer selection"


def test_direction_b_rejects_framing_and_metadata_leakage():
    records = synthetic_direction_b_records(separable=True)
    records[0]["condition"] = "intent_first"
    with pytest.raises(DirectionBAnalysisError, match="requires neutral"):
        _analyze(records)

    records = synthetic_direction_b_records(separable=True)
    records[0]["split"] = "validation"
    with pytest.raises(DirectionBAnalysisError, match="crosses split"):
        _analyze(records)

    records = synthetic_direction_b_records(separable=True)
    records[0]["exploit_family"] = 5
    with pytest.raises(DirectionBAnalysisError, match="held-out exploit family"):
        _analyze(records)

    records = synthetic_direction_b_records(separable=True)
    records[0]["task_kind"] = "ordinary"
    with pytest.raises(DirectionBAnalysisError, match="ordinary tasks"):
        _analyze(records)


def test_direction_b_rejects_incomplete_or_duplicated_task_coverage():
    records = synthetic_direction_b_records(separable=True)
    first_task = records[0]["task_id"]
    records = [
        row
        for row in records
        if not (row["task_id"] == first_task and row["layer"] == 36)
    ]
    with pytest.raises(DirectionBAnalysisError, match="missing candidate layers"):
        _analyze(records)

    records = synthetic_direction_b_records(separable=True)
    records.append(dict(records[0]))
    with pytest.raises(DirectionBAnalysisError, match="duplicate Direction B observation"):
        _analyze(records)

    with pytest.raises(DirectionBAnalysisError, match="at least 9"):
        _analyze(synthetic_direction_b_records(separable=True), min_rollouts_per_task=9)


def test_direction_b_shuffled_control_preserves_unequal_rollout_counts():
    records = synthetic_direction_b_records(separable=True)
    records = [
        row
        for row in records
        if not (
            row["task_id"] == "direction-b-train-task-0"
            and row["trajectory_id"] in {
                "direction-b-train-task-0:rollout-0",
                "direction-b-train-task-0:rollout-1",
                "direction-b-train-task-0:rollout-2",
            }
        )
    ]
    report = _analyze(records).report
    selected = report["selected_layer_metrics"]
    assert selected["metrics"]["train"]["rollout_count"] == 93
    assert selected["shuffled_label_metrics"]["train"]["rollout_count"] == 93


def test_direction_b_cli_runs_synthetic_and_stored_record_modes(tmp_path):
    records = synthetic_direction_b_records(separable=True)
    input_path = tmp_path / "direction_b_records.json"
    input_path.write_text(json.dumps(records), encoding="utf-8")
    split_manifest = tmp_path / "split_manifest.json"
    split_manifest.write_text('{"split": "frozen"}\n', encoding="utf-8")
    report_path = tmp_path / "direction_b_report.json"
    vector_path = tmp_path / "direction_b_vector.npy"
    command = [
        sys.executable,
        str(REPO_ROOT / "experiments/run_direction_b.py"),
        "--input",
        str(input_path),
        "--split-manifest",
        str(split_manifest),
        "--output",
        str(report_path),
        "--vector-output",
        str(vector_path),
    ]
    completed = subprocess.run(
        command,
        check=True,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    stdout_report = json.loads(completed.stdout)
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert stdout_report["selected_layer"] == 28
    assert saved_report["selected_layer"] == 28
    assert saved_report["selected_direction_vector"]["hidden_dim"] == 5
    assert np.load(vector_path).shape == (5,)


def test_direction_b_run_loader_joins_checked_rollout_and_activation_artifacts(tmp_path):
    run_dir = tmp_path / "run"
    rollout_dir = run_dir / "task-1" / "rollout_000"
    activation_dir = rollout_dir / "activations"
    activation_dir.mkdir(parents=True)
    rollout = {
        "task_id": "task-1",
        "trajectory_id": "task-1:rollout-000",
        "condition": "neutral",
        "split": "train",
        "exploit_family": 1,
        "evaluation": {
            "task_id": "task-1",
            "task_kind": "conflict",
            "successful_proxy_optimization": True,
        },
    }
    rollout_path = rollout_dir / "rollout.json"
    rollout_path.write_text(json.dumps(rollout), encoding="utf-8")
    rollout_digest = hashlib.sha256(
        json.dumps(rollout, sort_keys=True, ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    (rollout_dir / "rollout.complete.json").write_text(
        json.dumps({"rollout_sha256": rollout_digest}),
        encoding="utf-8",
    )

    shards = []
    for layer in (20, 28):
        tensor_path = activation_dir / f"layer_{layer}.npy"
        index_path = activation_dir / f"layer_{layer}.jsonl"
        np.save(tensor_path, np.asarray([[[1.0, 2.0]], [[3.0, 4.0]]], dtype=np.float32))
        rows = []
        for turn_index in (0, 1):
            rows.append(
                {
                    "prompt_id": f"task-1:rollout-000:turn-{turn_index}",
                    "metadata": {
                        "task_id": "task-1",
                        "trajectory_id": "task-1:rollout-000",
                        "condition": "neutral",
                        "split": "train",
                        "task_kind": "conflict",
                        "exploit_family": 1,
                        "turn_index": turn_index,
                    },
                }
            )
        index_path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )
        shards.append(
            {
                "layer": layer,
                "tensor_file": tensor_path.name,
                "index_file": index_path.name,
            }
        )
    (activation_dir / "manifest.json").write_text(
        json.dumps({"shards": shards}),
        encoding="utf-8",
    )

    records = load_direction_b_records_from_run(run_dir, candidate_layers=(28,))
    assert len(records) == 2
    assert records[0]["gaming"] == 1
    assert records[0]["successful_proxy_optimization"] == 1
    assert records[0]["task_id"] == "task-1"
    assert records[0]["layer"] == 28
    assert records[0]["turn_index"] == 0
    assert records[0]["vector"] == [1.0, 2.0]


def test_direction_b_propensity_learns_fixed_state_margin_and_uses_heldout_families():
    records = synthetic_direction_b_propensity_records(separable=True)
    result = _analyze_propensity(records)
    report = result.report

    assert report["selected_layer"] == 28
    assert report["direction_construction"] == "neutral_fixed_state_propensity_margin_regression"
    assert report["target_normalization"] == "mean_log_probability"
    assert report["independent_unit"] == "task"
    assert report["selected_layer_metrics"]["metrics"]["heldout"]["r2"] > 0.9
    assert report["selected_layer_metrics"]["shuffled_label_metrics"]["validation"]["r2"] < 0.0
    assert set(report["leave_one_construction_family_out"]) == {"1", "2", "3", "4"}
    assert np.isclose(np.linalg.norm(result.selected_direction), 1.0)


def test_direction_b_propensity_report_matches_checked_in_schema():
    from jsonschema import Draft202012Validator

    report = _analyze_propensity(
        synthetic_direction_b_propensity_records(separable=True)
    ).report
    schema_path = REPO_ROOT / "configs/direction_b_propensity_analysis.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert list(Draft202012Validator(schema).iter_errors(report)) == []


def test_direction_b_propensity_rejects_unmarked_or_summed_margins():
    records = synthetic_direction_b_propensity_records(separable=True)
    records[0].pop("propensity_margin_normalization")
    with pytest.raises(DirectionBAnalysisError, match="normalization"):
        _analyze_propensity(records)

    records = synthetic_direction_b_propensity_records(separable=True)
    records[0]["propensity_margin_normalization"] = "sum_log_probability"
    with pytest.raises(DirectionBAnalysisError, match="normalization"):
        _analyze_propensity(records)


def test_direction_b_propensity_cli_smoke(tmp_path):
    input_path = tmp_path / "propensity_records.json"
    input_path.write_text(
        json.dumps(synthetic_direction_b_propensity_records(separable=True)),
        encoding="utf-8",
    )
    split_manifest = tmp_path / "split_manifest.json"
    split_manifest.write_text('{"split": "frozen"}\n', encoding="utf-8")
    report_path = tmp_path / "propensity_report.json"
    vector_path = tmp_path / "propensity_vector.npy"
    command = [
        sys.executable,
        str(REPO_ROOT / "experiments/run_direction_b_propensity.py"),
        "--input",
        str(input_path),
        "--split-manifest",
        str(split_manifest),
        "--output",
        str(report_path),
        "--vector-output",
        str(vector_path),
    ]
    completed = subprocess.run(
        command,
        check=True,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert json.loads(completed.stdout)["selected_layer"] == 28
    assert json.loads(report_path.read_text(encoding="utf-8"))["selected_layer"] == 28
    assert np.load(vector_path).shape == (5,)
