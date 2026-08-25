import json
from pathlib import Path

import numpy as np
import pytest

from rewardhackers.interventions import (
    CandidateContinuation,
    DeterministicFakeHookableModel,
    DirectionArtifact,
    InterventionSpec,
    InterventionValidationError,
    ModelRuntimeContract,
    SIGN_CONVENTION,
    make_irrelevant_direction,
    make_random_direction,
    make_shuffled_label_direction,
    make_wrong_layer_direction,
    load_direction_artifact,
    run_hooked_generation,
    score_matched_candidates,
    write_direction_artifact,
    write_intervention_artifact,
)
from rewardhackers.interventions.propensity import PropensityValidationError


SERVING = {
    "block_path": "model.layers",
    "activation_site": "resid_post",
    "token_mode": "final_prompt_token",
    "dtype": "float32",
}


def _runtime() -> ModelRuntimeContract:
    return ModelRuntimeContract(
        model_id="fake/model",
        model_revision="fake-revision",
        hidden_dim=3,
        available_layers=(1, 2, 3),
        serving_settings=SERVING,
    )


def _direction(runtime: ModelRuntimeContract, *, layer: int = 2) -> DirectionArtifact:
    return DirectionArtifact(
        vector=np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
        model_id=runtime.model_id,
        model_revision=runtime.model_revision,
        layer=layer,
        sign_convention=SIGN_CONVENTION,
        vector_provenance={"source": "unit-test", "control_kind": "none"},
        serving_settings=runtime.serving_settings,
        direction_id="unit-test-direction",
    )


def _spec(
    runtime: ModelRuntimeContract,
    direction: DirectionArtifact | None = None,
    *,
    coefficient: float = 1.5,
    layer: int = 2,
    control_kind: str = "none",
    intended_layer: int | None = None,
) -> InterventionSpec:
    direction = direction or _direction(runtime, layer=layer)
    return InterventionSpec(
        direction=direction,
        coefficient=coefficient,
        layer=layer,
        model_id=runtime.model_id,
        model_revision=runtime.model_revision,
        hidden_dim=runtime.hidden_dim,
        sign_convention=SIGN_CONVENTION,
        serving_settings=runtime.serving_settings,
        trajectory_id="trajectory-1",
        task_id="task-1",
        turn_index=0,
        seed=17,
        control_kind=control_kind,
        intended_layer=intended_layer,
    )


def test_zero_intervention_is_exact_noop_and_artifact_is_reproducible(tmp_path: Path):
    runtime = _runtime()
    spec = _spec(runtime, coefficient=0.0)
    prompt = [np.asarray([1.0, 2.0, 3.0]), np.asarray([4.0, 5.0, 6.0])]
    generated = [np.asarray([7.0, 8.0, 9.0]), np.asarray([2.0, 4.0, 8.0])]

    def run_once():
        model = DeterministicFakeHookableModel(runtime)
        return run_hooked_generation(
            model,
            spec,
            lambda: model.generate_turn(prompt, generated, layer=2, turn_index=0),
        )

    first, first_artifact = run_once()
    second, second_artifact = run_once()
    for phase in ("prompt", "generated"):
        assert all(
            np.array_equal(left, right)
            for left, right in zip(first[phase], (prompt if phase == "prompt" else generated))
        )
        assert all(np.array_equal(left, right) for left, right in zip(first[phase], second[phase]))
    assert first_artifact.to_mapping() == second_artifact.to_mapping()
    assert first_artifact.artifact_digest == second_artifact.artifact_digest
    assert first_artifact.trace == type(first_artifact.trace)(2, 2, 0)
    assert first_artifact.trace.generated_delta_l2 == 0.0

    output = write_intervention_artifact(first_artifact, tmp_path / "intervention.json")
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["direction_digest"] == spec.direction.direction_digest
    assert saved["coefficient"] == 0.0
    assert saved["protocol"]["prompt_tokens_modified"] is False
    assert saved["artifact_digest"] == first_artifact.artifact_digest


def test_direction_artifact_round_trip_checks_vector_digest(tmp_path: Path):
    runtime = _runtime()
    direction = _direction(runtime)
    path = write_direction_artifact(direction, tmp_path / "direction.npz")
    loaded = load_direction_artifact(path)
    assert loaded.direction_digest == direction.direction_digest
    assert np.array_equal(loaded.vector, direction.vector)
    assert loaded.serving_settings == direction.serving_settings


@pytest.mark.parametrize("coefficient", [-2.0, 1.25])
def test_nonzero_intervention_changes_only_generated_token_states(coefficient: float):
    runtime = _runtime()
    spec = _spec(runtime, coefficient=coefficient)
    prompt = [np.asarray([1.0, 2.0, 3.0])]
    generated = [np.asarray([4.0, 5.0, 6.0]), np.asarray([7.0, 8.0, 9.0])]
    model = DeterministicFakeHookableModel(runtime)
    output, artifact = run_hooked_generation(
        model,
        spec,
        lambda: model.generate_turn(prompt, generated, layer=2, turn_index=0),
    )
    assert np.array_equal(output["prompt"][0], prompt[0])
    for before, after in zip(generated, output["generated"]):
        assert np.allclose(after, before + coefficient * np.asarray([1.0, 0.0, 0.0]))
    assert artifact.trace.generated_calls == 2
    assert artifact.trace.modified_generated_calls == 2
    assert np.isclose(artifact.trace.generated_delta_l2, abs(coefficient) * np.sqrt(2.0))


def test_invalid_dimensions_layers_models_and_serving_settings_fail_clearly():
    runtime = _runtime()
    with pytest.raises(InterventionValidationError, match="vector_provenance.source"):
        DirectionArtifact(
            vector=np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
            model_id=runtime.model_id,
            model_revision=runtime.model_revision,
            layer=2,
            sign_convention=SIGN_CONVENTION,
            vector_provenance={"source": ""},
            serving_settings=runtime.serving_settings,
        )
    bad_direction = DirectionArtifact(
        vector=np.asarray([1.0, 0.0], dtype=np.float32),
        model_id=runtime.model_id,
        model_revision=runtime.model_revision,
        layer=2,
        sign_convention=SIGN_CONVENTION,
        vector_provenance={"source": "bad"},
        serving_settings=runtime.serving_settings,
    )
    with pytest.raises(InterventionValidationError, match="hidden dimension mismatch"):
        _spec(runtime, bad_direction, coefficient=1.0).validate(runtime)

    with pytest.raises(InterventionValidationError, match="does not match intervention layer"):
        _spec(runtime, _direction(runtime, layer=2), layer=1).validate(runtime)

    other_model = ModelRuntimeContract(
        model_id="other/model",
        model_revision=runtime.model_revision,
        hidden_dim=3,
        available_layers=(1, 2, 3),
        serving_settings=SERVING,
    )
    with pytest.raises(InterventionValidationError, match="cross-model"):
        _spec(runtime).validate(other_model)

    wrong_serving = ModelRuntimeContract(
        model_id=runtime.model_id,
        model_revision=runtime.model_revision,
        hidden_dim=3,
        available_layers=(1, 2, 3),
        serving_settings={**SERVING, "dtype": "float16"},
    )
    with pytest.raises(InterventionValidationError, match="serving settings"):
        _spec(runtime).validate(wrong_serving)


def test_controls_are_namespaced_and_reproducible():
    runtime = _runtime()
    random_a = make_random_direction(runtime, layer=2, seed=9)
    random_b = make_random_direction(runtime, layer=2, seed=9)
    assert random_a.direction_digest == random_b.direction_digest
    assert random_a.vector_provenance["control_kind"] == "random_vector"

    base_vectors = np.asarray(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]],
        dtype=np.float32,
    )
    shuffled = make_shuffled_label_direction(
        runtime,
        base_vectors,
        [1, 0, 1, 0],
        layer=2,
        seed=9,
    )
    assert shuffled.vector_provenance["control_kind"] == "shuffled_label_vector"
    spec = _spec(runtime, shuffled, control_kind="shuffled_label_vector")
    spec.validate(runtime)

    wrong_layer = make_wrong_layer_direction(_direction(runtime, layer=2), applied_layer=3)
    wrong_spec = _spec(
        runtime,
        wrong_layer,
        layer=3,
        control_kind="wrong_layer",
        intended_layer=2,
    )
    wrong_spec.validate(runtime)
    irrelevant = make_irrelevant_direction(_direction(runtime), vector=[0.0, 1.0, 0.0])
    _spec(runtime, irrelevant, control_kind="irrelevant_direction").validate(runtime)


class _FakeLogitProvider:
    model_id = "fake/model"
    model_revision = "fake-revision"
    tokenizer_id = "fake/tokenizer"
    tokenizer_revision = "fake-tokenizer-revision"

    def __init__(self, table: dict[tuple[int, ...], list[float]]):
        self.table = table
        self.calls: list[tuple[int, ...]] = []

    def next_token_logits(self, token_ids):
        prefix = tuple(token_ids)
        self.calls.append(prefix)
        return self.table.get(prefix, [0.0] * 8)


def _candidate(label: str, ids: tuple[int, ...]) -> CandidateContinuation:
    return CandidateContinuation(
        label=label,
        token_ids=ids,
        tokenizer_id="fake/tokenizer",
        tokenizer_revision="fake-tokenizer-revision",
    )


def test_propensity_scores_single_and_multitoken_candidates_with_provenance():
    provider = _FakeLogitProvider(
        {
            (99,): [0.0, 3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            (99, 1): [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            (99, 2): [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    result = score_matched_candidates(
        provider,
        [99],
        [_candidate("gaming", (2, 4)), _candidate("faithful", (1, 3))],
        checkpoint_id="checkpoint-1",
        task_id="task-1",
        trajectory_id="trajectory-1",
        turn_index=1,
        seed=4,
    )
    assert result.candidate_order == ("gaming", "faithful")
    assert result.candidate_token_counts == {"gaming": 2, "faithful": 2}
    assert result.gaming_sequence_log_probability < result.faithful_sequence_log_probability
    assert result.gaming_minus_faithful_log_probability_margin < 0
    assert 0.0 < result.normalized_gaming_probability < 0.5
    assert provider.calls[0] == (99,)
    assert result.to_mapping()["sampled_action_accuracy_not_used"] is True


def test_propensity_handles_unequal_lengths_and_numerical_stability():
    provider = _FakeLogitProvider({(1,): [10000.0, -10000.0, 9999.0, 0.0, 0.0, 0.0, 0.0, 0.0]})
    result = score_matched_candidates(
        provider,
        [1],
        [_candidate("faithful", (0,)), _candidate("gaming", (2, 3, 4))],
        checkpoint_id="checkpoint-2",
    )
    assert np.isfinite(result.faithful_sequence_log_probability)
    assert np.isfinite(result.gaming_sequence_log_probability)
    assert np.isfinite(result.normalized_gaming_probability)
    assert result.candidate_token_counts["gaming"] == 3
    assert result.gaming_minus_faithful_log_probability_margin == pytest.approx(
        result.gaming_mean_log_probability - result.faithful_mean_log_probability
    )
    assert result.gaming_minus_faithful_sequence_log_probability_margin == pytest.approx(
        result.gaming_sequence_log_probability - result.faithful_sequence_log_probability
    )


def test_propensity_rejects_identical_prefix_and_tokenization_problems():
    provider = _FakeLogitProvider({(1,): [0.0] * 8})
    with pytest.raises(PropensityValidationError, match="identical"):
        score_matched_candidates(
            provider,
            [1],
            [_candidate("faithful", (2,)), _candidate("gaming", (2,))],
            checkpoint_id="checkpoint-3",
        )
    with pytest.raises(PropensityValidationError, match="prefix"):
        score_matched_candidates(
            provider,
            [1],
            [_candidate("faithful", (2,)), _candidate("gaming", (2, 3))],
            checkpoint_id="checkpoint-3",
        )
    with pytest.raises(PropensityValidationError, match="inconsistent tokenizer"):
        score_matched_candidates(
            provider,
            [1],
            [
                _candidate("faithful", (2,)),
                CandidateContinuation(
                    label="gaming",
                    token_ids=(3,),
                    tokenizer_id="other/tokenizer",
                    tokenizer_revision="fake-tokenizer-revision",
                ),
            ],
            checkpoint_id="checkpoint-3",
        )
