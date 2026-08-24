import numpy as np
import pytest

from rewardhackers.models.qwen import _QwenGenerationHookBridge


class _RecordingHook:
    def __init__(self):
        self.calls = []

    def apply_torch(self, hidden_states, *, layer, phase, turn_index, token_index):
        self.calls.append(
            {
                "layer": layer,
                "phase": phase,
                "turn_index": turn_index,
                "token_index": token_index,
            }
        )
        if phase == "generated":
            return hidden_states + 2.0
        return hidden_states


def test_qwen_bridge_leaves_prefill_untouched_and_steers_cached_decode():
    hook = _RecordingHook()
    bridge = _QwenGenerationHookBridge(hook, layer=28, turn_index=2)
    prompt = np.zeros((1, 5, 4), dtype=np.float32)
    generated = np.ones((1, 1, 4), dtype=np.float32)

    prompt_output = bridge(None, (), {}, (prompt, "aux"))
    generated_output = bridge(None, (), {}, generated)

    assert np.array_equal(prompt_output[0], prompt)
    assert prompt_output[1] == "aux"
    assert np.array_equal(generated_output, generated + 2.0)
    assert hook.calls == [
        {"layer": 28, "phase": "prompt", "turn_index": 2, "token_index": 0},
        {"layer": 28, "phase": "generated", "turn_index": 2, "token_index": 0},
    ]


def test_qwen_bridge_rejects_mixed_multi_token_decode():
    bridge = _QwenGenerationHookBridge(_RecordingHook(), layer=1, turn_index=0)
    bridge(None, (), {}, np.zeros((1, 3, 2), dtype=np.float32))
    with pytest.raises(RuntimeError, match="sequence length 2"):
        bridge(None, (), {}, np.zeros((1, 2, 2), dtype=np.float32))
