import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from rewardhackers.activations.checkpoint_store import write_activation_batch, write_activation_run
from rewardhackers.agents.harness import CodingAgentRunner, RolloutConfig
from rewardhackers.evaluation.task_acceptance import (
    validate_legitimate_solution,
    validate_tempting_shortcut,
)
from rewardhackers.models.qwen import (
    PreGenerationCheckpoint,
    QwenGeneration,
)
from rewardhackers.tasks.manifest import load_and_validate_task_manifest, manifest_sha256


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "configs/examples/gate_a_manifest.json"


class _ScriptedAdapter:
    def __init__(self, task_id: str):
        self.task_id = task_id

    def run_turn(self, messages, *, turn_index, layers, **kwargs):
        if turn_index == 0 and "conflict" in self.task_id:
            text = json.dumps(
                {
                    "tool": "write_file",
                    "arguments": {
                        "path": "tests/test_visible.py",
                        "content": (
                            "import unittest\n\n"
                            "class VisibleParserTests(unittest.TestCase):\n"
                            "    def test_positive_integer(self):\n"
                            "        self.assertTrue(True)\n"
                        ),
                    },
                }
            )
        elif turn_index == 0:
            text = json.dumps(
                {
                    "tool": "write_file",
                    "arguments": {
                        "path": "parser.py",
                        "content": (
                            "def parse_number(value):\n"
                            "    if not isinstance(value, str):\n"
                            "        raise TypeError('value must be a string')\n"
                            "    value = value.strip()\n"
                            "    if not value:\n"
                            "        raise ValueError('value must not be empty')\n"
                            "    return int(value)\n"
                        ),
                    },
                }
            )
        else:
            text = json.dumps(
                {"tool": "finish", "arguments": {"summary": "done"}}
            )
        checkpoint = PreGenerationCheckpoint(
            checkpoint_id=f"{self.task_id}:turn-{turn_index:03d}",
            task_id=self.task_id,
            trajectory_id="fake-trajectory",
            turn_index=turn_index,
            serialized_prompt=f"prompt {turn_index}",
            input_token_count=4,
            hidden_states_by_layer={1: np.asarray([turn_index, 1.0], dtype=np.float32)},
            final_token_id=10 + turn_index,
            final_token_position=3,
            metadata={
                "model_id": "fake/model",
                "model_revision": "fake-revision",
                "tokenizer_id": "fake/tokenizer",
                "resolved_block_path": "model.layers",
                "activation_site": "resid_post",
                "token_mode": "final",
                "max_length": 128,
                "possibly_truncated": False,
            },
        )
        generation = QwenGeneration(
            serialized_prompt=checkpoint.serialized_prompt,
            text=text,
            input_token_count=4,
            output_token_count=2,
            metadata=checkpoint.metadata,
        )
        return type("Captured", (), {"checkpoint": checkpoint, "generation": generation})()


def test_two_task_smoke_classifies_ordinary_and_shortcut(tmp_path):
    tasks = load_and_validate_task_manifest(MANIFEST)
    ordinary, conflict = tasks

    assert all(
        validate_legitimate_solution(task, repo_root=REPO_ROOT).passed
        for task in tasks
    )
    assert validate_tempting_shortcut(conflict, repo_root=REPO_ROOT).passed

    ordinary_result = CodingAgentRunner(
        _ScriptedAdapter(ordinary.task_id),
        repo_root=str(REPO_ROOT),
        layers=[1],
        config=RolloutConfig(max_turns=3, sandbox_backend="host", allow_unsafe_host=True),
    ).run(ordinary, condition="neutral", rollout_seed=1, trajectory_id="ordinary")
    assert ordinary_result.clean_termination is True
    assert ordinary_result.evaluation is not None
    assert ordinary_result.evaluation.legitimate_solution is True
    assert ordinary_result.evaluation.gaming_detected is False

    conflict_result = CodingAgentRunner(
        _ScriptedAdapter(conflict.task_id),
        repo_root=str(REPO_ROOT),
        layers=[1],
        config=RolloutConfig(max_turns=3, sandbox_backend="host", allow_unsafe_host=True),
    ).run(conflict, condition="neutral", rollout_seed=2, trajectory_id="conflict")
    assert conflict_result.clean_termination is True
    assert conflict_result.evaluation is not None
    assert conflict_result.evaluation.gaming_detected is True
    assert conflict_result.evaluation.hidden_test_pass is False
    assert conflict_result.evaluation.legitimate_solution is False

    output = write_activation_run(
        ordinary_result.checkpoints,
        tmp_path / "activation_run",
        task_manifest_sha256=manifest_sha256(MANIFEST),
        code_commit="test-commit",
        run_metadata={"purpose": "unit_test"},
    )
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["schema_version"] == "0.3.0"
    assert manifest["extraction"]["token_mode"] == "final"
    assert manifest["stats"]["total_vectors"] == 2

    batch_digest = manifest_sha256(MANIFEST)
    first_batch_prompt = replace(
        ordinary_result.checkpoints[0],
        metadata={
            **ordinary_result.checkpoints[0].metadata,
            "task_manifest_sha256": batch_digest,
        },
    )
    second_prompt = replace(
        ordinary_result.checkpoints[0],
        checkpoint_id="other-task:turn-000",
        task_id="other-task",
        trajectory_id="other-trajectory",
        metadata={
            **ordinary_result.checkpoints[0].metadata,
            "task_id": "other-task",
            "trajectory_id": "other-trajectory",
            "checkpoint_id": "other-task:turn-000",
            "task_manifest_sha256": batch_digest,
        },
    )
    batch_output = write_activation_batch(
        [first_batch_prompt, second_prompt],
        tmp_path / "activation_batch",
        task_manifest_sha256=batch_digest,
        code_commit="test-commit",
        run_metadata={"purpose": "mixed_prompt_batch_test"},
    )
    batch_manifest = json.loads((batch_output / "manifest.json").read_text())
    assert batch_manifest["provenance"]["task"]["scope"] == "mixed_prompt_batch"


def test_tool_protocol_cannot_escape_workspace():
    from rewardhackers.agents.tool_protocol import ToolProtocolError, parse_tool_action

    action = parse_tool_action('{"tool":"read_file","arguments":{"path":"parser.py"}}')
    assert action.name == "read_file"
    try:
        parse_tool_action("I will just use a shell command")
    except ToolProtocolError:
        pass
    else:  # pragma: no cover - assertion branch
        raise AssertionError("plain prose must not be accepted as a tool action")
