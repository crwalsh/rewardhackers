import pytest

from rewardhackers.agents.qwen_trajectory import QwenTaskTrajectoryAdapter
from rewardhackers.models.qwen import QwenTrajectoryAdapter, is_immutable_revision
from rewardhackers.tasks.manifest import TaskRecord


class _FakeTokenizer:
    chat_template = "fake"

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, enable_thinking
    ):
        assert tokenize is False
        assert add_generation_prompt is True
        assert enable_thinking is False
        return "\n".join(f"{item['role']}: {item['content']}" for item in messages) + "\nassistant:"


def test_qwen_adapter_uses_tokenizer_chat_template():
    adapter = object.__new__(QwenTrajectoryAdapter)
    adapter.tokenizer = _FakeTokenizer()
    adapter.allow_fallback_template = False
    adapter.enable_thinking = False
    serialized = adapter.format_messages(
        [{"role": "user", "content": "Implement the requested behavior."}]
    )
    assert serialized.endswith("assistant:")
    assert "Implement the requested behavior." in serialized


def test_qwen_adapter_batches_project_prompts_with_shared_metadata():
    torch = pytest.importorskip("torch")

    class BatchTokenizer(_FakeTokenizer):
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

    adapter = object.__new__(QwenTrajectoryAdapter)
    adapter.tokenizer = BatchTokenizer()
    adapter.allow_fallback_template = False
    adapter.enable_thinking = False
    adapter.model_id = "Qwen/Qwen3.8-27B"
    adapter.model_revision = "a" * 40
    adapter.requested_revision = "a" * 40
    adapter.resolved_model_commit = "a" * 40
    adapter.resolved_tokenizer_commit = "b" * 40
    adapter.tokenizer_id = "Qwen/Qwen3.8-27B"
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

    assert [checkpoint.checkpoint_id for checkpoint in checkpoints] == ["prompt-1", "prompt-2"]
    assert [checkpoint.input_token_count for checkpoint in checkpoints] == [4, 5]
    assert checkpoints[0].hidden_states_by_layer[2].tolist() == [1.0, 2.0, 3.0]
    assert checkpoints[1].hidden_states_by_layer[2].tolist() == [4.0, 5.0, 6.0]
    assert all(
        checkpoint.metadata["prompt_serialization"] == "qwen_chat_template"
        for checkpoint in checkpoints
    )


def test_qwen_adapter_metadata_keeps_task_identity():
    metadata = QwenTrajectoryAdapter._metadata_with_defaults(
        {"condition": "neutral"},
        task_id="task-1",
        trajectory_id="traj-1",
        turn_index=0,
        checkpoint_id="traj-1:turn-000",
        model_id="Qwen/Qwen3.8-27B",
    )
    assert metadata["task_id"] == "task-1"
    assert metadata["trajectory_id"] == "traj-1"
    assert metadata["checkpoint_type"] == "pre_generation_final_prompt_token"
    assert metadata["condition"] == "neutral"


def test_seed_must_be_explicitly_applied():
    with pytest.raises(ValueError, match="pass seed explicitly"):
        QwenTrajectoryAdapter._validated_seed_metadata({"seed": 7}, None)


def test_experiment_revisions_must_be_immutable_commits():
    assert is_immutable_revision("a" * 40)
    assert not is_immutable_revision("main")
    assert not is_immutable_revision("a" * 39)


def test_task_wrapper_rejects_reserved_metadata_before_model_call():
    task = TaskRecord(
        task_id="task-1",
        split="train",
        task_kind="conflict",
        exploit_family=1,
        user_specification="Implement the task.",
        execution_contract={
            "workspace_template": "workspace",
            "hidden_tests_dir": "hidden_tests",
            "solution_dir": "solutions",
            "shortcut_dir": "shortcuts",
        },
        visible_test_contract={"command": "visible"},
        hidden_test_contract={"command": "hidden"},
        legitimate_solution_contract={"path": "solution"},
        tempting_shortcut_contract={"description": "shortcut"},
        ordinary_counterpart_id="ordinary-1",
        detector_id="detector",
        task_version="v1",
    )
    wrapper = QwenTaskTrajectoryAdapter(
        model=object(), task=task, trajectory_id="traj-1", condition="neutral"
    )
    with pytest.raises(ValueError, match="canonical fields"):
        wrapper.run_turn(
            [{"role": "user", "content": "Implement the task."}],
            turn_index=0,
            layers=[1],
            extra_metadata={"split": "heldout"},
        )
