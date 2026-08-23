from __future__ import annotations

import numpy as np

from activation_analysis.vector_analysis import PromptActivation, build_pair_directions


def test_pair_direction_uses_opaque_roles():
    activations = [
        PromptActivation("a", 3, {"pair_id": "p", "pair_role": "a"}, np.array([2.0, 1.0]), 1),
        PromptActivation("b", 3, {"pair_id": "p", "pair_role": "b"}, np.array([1.0, 1.0]), 1),
    ]
    rows, means = build_pair_directions(activations)
    assert len(rows) == 1
    np.testing.assert_allclose(means[3], np.array([1.0, 0.0], dtype=np.float32))
