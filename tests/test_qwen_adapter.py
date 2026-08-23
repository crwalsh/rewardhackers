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
