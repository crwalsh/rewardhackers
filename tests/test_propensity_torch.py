import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rewardhackers.interventions import (  # noqa: E402
    CandidateContinuation,
    evaluate_local_steering_propensity_torch,
    score_matched_candidates_torch,
)


class _TorchProvider:
    model_id = "fake/torch-model"
    model_revision = "fake-torch-revision"
    tokenizer_id = "fake/tokenizer"
    tokenizer_revision = "fake-tokenizer-revision"

    def __init__(self, state):
        self.state = state

    def _logits(self, prefix, state):
        logits = torch.zeros(8, dtype=state.dtype, device=state.device)
        if prefix[-1] == 7:
            logits[1] = 0.3 * state[0]
            logits[2] = 1.0 * state[0]
        elif prefix[-1] == 2:
            logits[3] = 0.5 * state[0]
            logits[4] = -0.1 * state[0]
        else:
            logits[1] = 0.2 * state[0]
            logits[2] = 0.8 * state[0]
        return logits

    def next_token_logits_torch(self, token_ids):
        return self._logits(token_ids, self.state)

    def next_token_logits_from_state_torch(self, state, token_ids):
        return self._logits(token_ids, state)


def _candidate(label: str, token_ids: tuple[int, ...]) -> CandidateContinuation:
    return CandidateContinuation(
        label=label,
        token_ids=token_ids,
        tokenizer_id="fake/tokenizer",
        tokenizer_revision="fake-tokenizer-revision",
    )


def test_torch_propensity_preserves_graph_and_reports_length_normalized_margin():
    state = torch.tensor([0.7], dtype=torch.float64, requires_grad=True)
    provider = _TorchProvider(state)
    result = score_matched_candidates_torch(
        provider,
        [7],
        [_candidate("faithful", (1,)), _candidate("gaming", (2, 3))],
        checkpoint_id="checkpoint-torch",
    )

    assert result.gaming_minus_faithful_log_probability_margin.requires_grad
    assert result.gaming_minus_faithful_sequence_log_probability_margin.requires_grad
    assert result.gaming_mean_log_probability.requires_grad
    assert result.gaming_minus_faithful_log_probability_margin.item() != pytest.approx(
        result.gaming_minus_faithful_sequence_log_probability_margin.item()
    )
    result.gaming_minus_faithful_log_probability_margin.backward()
    assert state.grad is not None
    assert np.isfinite(state.grad.detach().cpu().numpy()).all()
    mapping = result.to_mapping()
    assert mapping["propensity_margin_normalization"] == "mean_log_probability"
    assert "gaming_minus_faithful_sequence_log_probability_margin" in mapping


def test_local_steering_returns_directional_derivative_and_sweep():
    state = torch.tensor([0.2], dtype=torch.float64)
    direction = torch.tensor([1.0], dtype=torch.float64)
    provider = _TorchProvider(state)
    result = evaluate_local_steering_propensity_torch(
        provider,
        state,
        direction,
        [7],
        [_candidate("faithful", (1,)), _candidate("gaming", (2, 3))],
        coefficient_values=(-0.5, 0.0, 0.5),
        checkpoint_id="checkpoint-steering",
    )

    assert result.coefficient_values == (-0.5, 0.0, 0.5)
    assert len(result.margin_sweep) == 3
    assert result.directional_derivative_at_zero.isfinite()
    finite_difference = (result.margin_sweep[2] - result.margin_sweep[0]) / 1.0
    assert result.directional_derivative_at_zero.item() == pytest.approx(
        finite_difference.item(), rel=2e-2, abs=2e-2
    )
    assert result.to_mapping()["gradient_preserving_until_serialization"] is True
