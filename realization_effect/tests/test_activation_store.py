from __future__ import annotations

import json

import numpy as np

from activation_analysis.activation_store import iter_activation_vectors, validate_activation_run


def test_activation_run_validates_and_iterates_token_vectors(tmp_path):
    run = tmp_path / "run"
    layer_dir = run / "activations" / "layer_03"
    layer_dir.mkdir(parents=True)
    array = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    np.save(layer_dir / "batch_000000.npy", array)
    prompts = [{"prompt_id": "p0"}, {"prompt_id": "p1"}]
    (run / "prompts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in prompts), encoding="utf-8")
    index_rows = [
        {"prompt_id": "p0", "token_mode": "nonpad", "activation_site": "resid_post", "token_ids": [1, 2], "token_positions": [0, 1], "token_regions": ["prompt", "prompt"], "num_tokens": 2, "metadata": {"split": "train", "pair_id": "pair0", "pair_role": "a"}},
        {"prompt_id": "p1", "token_mode": "nonpad", "activation_site": "resid_post", "token_ids": [3, 4], "token_positions": [0, 1], "token_regions": ["prompt", "prompt"], "num_tokens": 2, "metadata": {"split": "train", "pair_id": "pair0", "pair_role": "b"}},
    ]
    (layer_dir / "batch_000000.jsonl").write_text("".join(json.dumps(row) + "\n" for row in index_rows), encoding="utf-8")
    manifest = {
        "model": {"d_model": 2},
        "extraction": {"layers": [3], "token_mode": "nonpad", "activation_site": "resid_post", "storage_dtype": "float32"},
        "stats": {"total_prompts": 2, "total_shards": 1},
        "shards": [{"layer": 3, "tensor_file": "activations/layer_03/batch_000000.npy", "index_file": "activations/layer_03/batch_000000.jsonl", "shape": [2, 2, 2], "dtype": "float32"}],
    }
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    assert validate_activation_run(run) == []
    records = list(iter_activation_vectors(run, layers={3}, token_regions={"prompt"}))
    assert len(records) == 4
    assert records[0].vector.shape == (2,)
