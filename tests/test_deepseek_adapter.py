import pytest

from rewardhackers.models.deepseek import (
    DEEPSEEK_PROMPT_SERIALIZATION,
    DeepSeekTrajectoryAdapter,
)
from rewardhackers.models.serving import validate_project_prompt_serialization


class _DeepSeekTokenizer:
    chat_template = "deepseek-template"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is False
        assert add_generation_prompt is True
        return "\n".join(f"{item['role']}: {item['content']}" for item in messages)


def test_deepseek_template_fallback_drops_qwen_only_keyword():
    adapter = object.__new__(DeepSeekTrajectoryAdapter)
    adapter.tokenizer = _DeepSeekTokenizer()
    adapter.allow_fallback_template = False
    adapter.enable_thinking = False

    serialized = adapter.format_messages(
        [{"role": "user", "content": "Implement the requested behavior."}]
    )

    assert "Implement the requested behavior." in serialized


def test_deepseek_prompt_namespace_is_accepted_and_qwen_namespace_is_rejected():
    assert (
        validate_project_prompt_serialization(
            "deepseek-ai/DeepSeek-V4-Flash", DEEPSEEK_PROMPT_SERIALIZATION
        )
        == DEEPSEEK_PROMPT_SERIALIZATION
    )
    with pytest.raises(ValueError, match="requires 'deepseek_chat_template'"):
        validate_project_prompt_serialization("deepseek-ai/DeepSeek-V4-Flash", "qwen_chat_template")


def test_deepseek_batch_capture_marks_its_own_serialization():
    torch = pytest.importorskip("torch")

    class BatchTokenizer(_DeepSeekTokenizer):
        def __call__(self, prompts, *, padding, truncation, return_tensors):
            assert isinstance(prompts, list)
            assert padding is True
            assert truncation is False
            assert return_tensors == "pt"
            lengths = [4 + index for index in range(len(prompts))]
            width = max(lengths)
            input_ids = torch.zeros((len(prompts), width), dtype=torch.long)
            attention_mask = torch.zeros_like(input_ids)
            for index, length in enumerate(lengths):
                input_ids[index, :length] = index + 1
                attention_mask[index, :length] = 1
            return {"input_ids": input_ids, "attention_mask": attention_mask}

    class BatchLogger:
        resolved_block_path = "model.layers"
        resolved_model_commit = "a" * 40
        resolved_tokenizer_commit = "b" * 40
        resolved_dtype = "float32"
        requested_dtype = "float32"
        requested_device = "cpu"
        resolved_device = "cpu"
        device_map = None
        attn_implementation = None
        num_transformer_layers = 4
        d_model = 3
        model_loader_name = "fake"
        device = "cpu"

        def extract_batch(self, prompts, prompt_ids, layers, **kwargs):
            assert len(prompts) == len(prompt_ids) == 2
            assert layers == [2]
            assert kwargs["token_mode"] == "final"
            return type(
                "Batch",
                (),
                {
                    "token_ids": [[10], [11]],
                    "token_positions": [[3], [4]],
                    "hidden_states_by_layer": {
                        2: torch.tensor(
                            [
                                [[1.0, 2.0, 3.0]],
                                [[4.0, 5.0, 6.0]],
                            ]
                        )
                    },
                },
            )()

    adapter = object.__new__(DeepSeekTrajectoryAdapter)
    adapter.tokenizer = BatchTokenizer()
    adapter.allow_fallback_template = False
    adapter.enable_thinking = False
    adapter.model_id = "deepseek-ai/DeepSeek-V4-Flash"
    adapter.model_revision = "a" * 40
    adapter.requested_revision = "a" * 40
    adapter.resolved_model_commit = "a" * 40
    adapter.resolved_tokenizer_commit = "b" * 40
    adapter.tokenizer_id = "deepseek-ai/DeepSeek-V4-Flash"
    adapter.model_loader_name = "fake"
    adapter.thinking_mode = "disabled"
    adapter.chat_template_sha256 = "template-digest"
    adapter.logger = BatchLogger()

    checkpoints = adapter.capture_pre_generation_batch(
        [
            [{"role": "user", "content": "first"}],
            [{"role": "user", "content": "second"}],
        ],
        task_ids=["task-1", "task-2"],
        trajectory_ids=["trajectory-1", "trajectory-2"],
        turn_indices=[0, 0],
        checkpoint_ids=["prompt-1", "prompt-2"],
        layers=[2],
        metadata=[{"condition": "intent_first"}, {"condition": "evaluator_oriented"}],
    )

    assert [checkpoint.input_token_count for checkpoint in checkpoints] == [4, 5]
    assert all(
        checkpoint.metadata["prompt_serialization"] == DEEPSEEK_PROMPT_SERIALIZATION
        for checkpoint in checkpoints
    )
    assert adapter.serving_settings["prompt_serialization"] == DEEPSEEK_PROMPT_SERIALIZATION
