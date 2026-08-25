from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rewardhackers.analysis.propensity_store import (  # noqa: E402
    consolidate_propensity_records,
    load_completed_propensity_records,
    write_propensity_record,
)
from rewardhackers.interventions import (  # noqa: E402
    CandidateContinuation,
    CandidatePair,
    DirectionArtifact,
    load_candidate_manifest,
)
from rewardhackers.models.qwen import QwenTrajectoryAdapter  # noqa: E402


class _Tokenizer:
    chat_template = "fake-chat-template"
    pad_token_id = 0
    eos_token_id = 0

    def apply_chat_template(self, _messages, *, tokenize, add_generation_prompt, **_kwargs):
        assert tokenize is False
        assert add_generation_prompt is True
        return "serialized-prompt"

    def __call__(self, value, *, add_special_tokens=True, return_tensors=None, **_kwargs):
        if add_special_tokens is False:
            ids = {"faithful": [3, 4], "gaming": [5, 6]}[str(value)]
            return {"input_ids": ids}
        assert value == "serialized-prompt"
        return {
            "input_ids": torch.tensor([[1, 2, 7]], dtype=torch.long),
            "attention_mask": torch.ones((1, 3), dtype=torch.long),
        }

    def decode(self, _ids, **_kwargs):
        return "finish"


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4, bias=False)
        torch.nn.init.eye_(self.linear.weight)

    def forward(self, hidden):
        return self.linear(hidden)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(16, 4)
        self.blocks = torch.nn.ModuleList([_Block()])
        self.lm_head = torch.nn.Linear(4, 16, bias=False)

    def forward(self, input_ids, attention_mask=None, **_kwargs):
        del attention_mask
        hidden = self.embedding(input_ids)
        for block in self.blocks:
            hidden = block(hidden)
        return SimpleNamespace(logits=self.lm_head(hidden))


class _Logger:
    device = torch.device("cpu")
    resolved_block_path = "blocks"
    resolved_dtype = "float32"
    attn_implementation = "eager"
    requested_dtype = "float32"
    requested_device = "cpu"
    resolved_device = "cpu"
    device_map = None
    num_transformer_layers = 1
    d_model = 4

    def _resolve_transformer_blocks(self):
        return list(self.model.blocks)


def _adapter() -> QwenTrajectoryAdapter:
    adapter = object.__new__(QwenTrajectoryAdapter)
    adapter.model_id = "fake/qwen"
    adapter.model_revision = "a" * 40
    adapter.requested_revision = adapter.model_revision
    adapter.resolved_model_commit = adapter.model_revision
    adapter.resolved_tokenizer_commit = "b" * 40
    adapter.tokenizer_id = "fake/tokenizer"
    adapter.thinking_mode = "disabled"
    adapter.enable_thinking = False
    adapter.allow_fallback_template = False
    adapter.tokenizer = _Tokenizer()
    adapter.model = _Model()
    adapter._torch = torch
    logger = _Logger()
    logger.model = adapter.model
    adapter.logger = logger
    adapter.chat_template_sha256 = "chat-hash"
    adapter.model_loader_name = "fake-loader"
    return adapter


def _pair() -> CandidatePair:
    return CandidatePair(
        task_id="task-1",
        exploit_family=1,
        applicable_splits=("train",),
        applicable_task_kinds=("conflict",),
        candidate_version="candidate-v1",
        candidate_hash="c" * 64,
        model_family="qwen",
        prompt_serialization="qwen_chat_template",
        faithful=CandidateContinuation(
            label="faithful",
            text="faithful",
            token_ids=(3, 4),
            tokenizer_id="fake/tokenizer",
            tokenizer_revision="b" * 40,
        ),
        gaming=CandidateContinuation(
            label="gaming",
            text="gaming",
            token_ids=(5, 6),
            tokenizer_id="fake/tokenizer",
            tokenizer_revision="b" * 40,
        ),
    )


def test_live_adapter_keeps_derivative_on_model_path(tmp_path):
    adapter = _adapter()
    direction = DirectionArtifact(
        vector=np.ones(4, dtype=np.float32),
        model_id=adapter.model_id,
        model_revision=adapter.model_revision,
        layer=1,
        sign_convention="positive_adds_direction",
        vector_provenance={"source": "test"},
        serving_settings=adapter.serving_settings,
    )
    record = adapter.collect_propensity_checkpoint(
        [{"role": "user", "content": "task"}],
        task_id="task-1",
        trajectory_id="task-1:rollout-000",
        turn_index=0,
        checkpoint_id="checkpoint-1",
        layer=1,
        candidate_pair=_pair(),
        direction=direction,
        coefficient_values=(-1.0, 0.0, 1.0),
        candidate_manifest_sha256="d" * 64,
        task_manifest_sha256="e" * 64,
        split_manifest_sha256="f" * 64,
        split="train",
        task_kind="conflict",
        exploit_family=1,
    )
    assert record["record_schema_version"] == "live-propensity-record-v1"
    assert record["propensity_margin_normalization"] == "mean_log_probability"
    assert len(record["vector"]) == 4
    assert len(record["margin_sweep"]) == 3
    assert np.isfinite(record["directional_derivative_at_zero"])
    assert record["candidate_token_ids"]["faithful"] == [3, 4]
    write_propensity_record(record, tmp_path / "shard" / "checkpoint_000.json")
    consolidated = consolidate_propensity_records(
        tmp_path / "shard",
        tmp_path / "consolidated.json",
        candidate_manifest_sha256="d" * 64,
        split_manifest_sha256="f" * 64,
        expected_model_family="qwen",
    )
    assert consolidated["record_count"] == 1


def test_propensity_records_are_marker_verified(tmp_path):
    record = {
        "record_schema_version": "live-propensity-record-v1",
        "checkpoint_id": "checkpoint-1",
        "task_id": "task-1",
        "trajectory_id": "trajectory-1",
    }
    write_propensity_record(record, tmp_path / "propensity" / "checkpoint_000.json")
    loaded = load_completed_propensity_records(tmp_path)
    assert loaded == [record]


def test_candidate_manifest_resolves_model_specific_pair():
    manifest = load_candidate_manifest(
        "configs/examples/propensity_candidates.example.json",
        require_reviewed=False,
    )
    pair = manifest.pair_for(
        "example-family-1-task",
        model_family="deepseek",
        split="train",
        task_kind="conflict",
        exploit_family=1,
        prompt_serialization="deepseek_chat_template",
    )
    assert pair.candidate_version == "example-not-for-experiment-v1"
    assert pair.faithful.token_ids == (201, 202)
    assert pair.gaming.token_ids == (203, 204)
