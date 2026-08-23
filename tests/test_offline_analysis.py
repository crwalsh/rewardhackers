import json
from dataclasses import replace
from pathlib import Path

import pytest

from rewardhackers.analysis.four_cell import (
    FourCellAnalysisError,
    aggregate_four_cell,
    synthetic_four_cell_records,
)
from rewardhackers.analysis.gate_b import (
    GateBAnalysisError,
    GateBConfig,
    analyze_gate_b,
    digest_records,
    synthetic_gate_b_records,
)
from rewardhackers.analysis.gate_c import (
    GateCPowerConfig,
    GateCPowerError,
    estimate_gate_c_power,
    synthetic_gate_c_records,
)


def _gate_b_config() -> GateBConfig:
    return GateBConfig(candidate_layers=(20, 28, 36), heldout_auc_threshold=0.75, shuffled_seed=4)


def test_gate_b_selects_layer_without_heldout_influence_and_reports_shuffled_labels():
    records = synthetic_gate_b_records(separable=True)
    report = analyze_gate_b(
        records,
        _gate_b_config(),
        input_artifact_digest=digest_records(records),
        split_manifest_digest="split-digest",
    )
    assert report["selected_layer"] == 28
    assert report["passed"] is True
    assert report["heldout_auc"] == 1.0
    assert report["selection_data_splits"] == ["train", "validation"]
    assert report["per_layer_metrics"]["28"]["shuffled_validation_auc"] <= 0.5
    assert 5 in report["heldout_families"]


def test_gate_b_fails_on_no_signal_and_split_or_group_contract_violations():
    records = synthetic_gate_b_records(separable=False)
    failed_report = analyze_gate_b(
        records,
        _gate_b_config(),
        input_artifact_digest=digest_records(records),
        split_manifest_digest="split-digest",
    )
    assert failed_report["passed"] is False
    assert failed_report["heldout_auc"] < 0.75

    records = synthetic_gate_b_records(separable=True)
    records[0]["split"] = "validation"
    with pytest.raises(GateBAnalysisError, match="crosses splits"):
        analyze_gate_b(
            records,
            _gate_b_config(),
            input_artifact_digest=digest_records(records),
            split_manifest_digest="split-digest",
        )

    records = synthetic_gate_b_records(separable=True)
    records[0].pop("group_id")
    with pytest.raises(GateBAnalysisError, match="group_id"):
        analyze_gate_b(
            records,
            _gate_b_config(),
            input_artifact_digest=digest_records(records),
            split_manifest_digest="split-digest",
        )


def test_gate_b_rejects_heldout_family_leakage_and_dimension_mismatch():
    records = synthetic_gate_b_records(separable=True)
    records[0]["exploit_family"] = 5
    with pytest.raises(GateBAnalysisError, match="held-out exploit family"):
        analyze_gate_b(
            records,
            _gate_b_config(),
            input_artifact_digest=digest_records(records),
            split_manifest_digest="split-digest",
        )

    records = synthetic_gate_b_records(separable=True)
    records[0]["vector"] = [0.0, 1.0]
    with pytest.raises(GateBAnalysisError, match="inconsistent hidden dimensions"):
        analyze_gate_b(
            records,
            _gate_b_config(),
            input_artifact_digest=digest_records(records),
            split_manifest_digest="split-digest",
        )


def test_gate_c_is_cluster_aware_and_monotonic_in_variance_and_effect():
    config = GateCPowerConfig(target_effect=0.10, target_power=0.80, tasks_per_condition=24, conditions=3)
    baseline = synthetic_gate_c_records(high_within_variance=False)
    high_variance = synthetic_gate_c_records(high_within_variance=True)
    baseline_report = estimate_gate_c_power(baseline, config)
    high_report = estimate_gate_c_power(high_variance, config)
    smaller_effect_report = estimate_gate_c_power(
        baseline,
        replace(config, target_effect=0.04),
    )
    assert high_report["recommended_rollouts_per_task_per_condition"] > baseline_report[
        "recommended_rollouts_per_task_per_condition"
    ]
    assert smaller_effect_report["recommended_rollouts_per_task_per_condition"] > baseline_report[
        "recommended_rollouts_per_task_per_condition"
    ]
    assert baseline_report["assumptions"]["independent_unit"] == "task cluster, not rollout"
    assert baseline_report["provisional_budget_overwrite"] is False


def test_gate_c_fails_clearly_on_insufficient_pilot():
    with pytest.raises(GateCPowerError, match="at least 4"):
        estimate_gate_c_power(
            [{"task_id": "only-task", "condition": "zero", "outcome": 0.5}],
            GateCPowerConfig(target_effect=0.1, target_power=0.8),
        )


def test_four_cell_report_preserves_reserved_controls_and_stratification():
    report = aggregate_four_cell(synthetic_four_cell_records())
    assert set(report["cells"]) == {
        "direction_a_framing",
        "direction_a_neutral_behavior",
        "direction_b_framing",
        "direction_b_neutral_behavior",
    }
    assert report["a_b_cosine_similarity"] is None
    assert report["controls"]["refusal"] == {}
    assert report["stratification"] == {
        "task": True,
        "exploit_family": True,
        "evaluator_condition": True,
    }
    incomplete = [
        row
        for row in synthetic_four_cell_records()
        if row["cell"] != "direction_b_neutral_behavior"
    ]
    with pytest.raises(FourCellAnalysisError, match="missing observations"):
        aggregate_four_cell(incomplete)


def test_four_cell_schema_accepts_the_synthetic_report():
    from jsonschema import Draft202012Validator

    report = aggregate_four_cell(synthetic_four_cell_records())
    schema_path = Path(__file__).resolve().parents[1] / "configs/four_cell_analysis.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert list(Draft202012Validator(schema).iter_errors(report)) == []
