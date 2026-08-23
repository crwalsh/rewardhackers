"""Task-aware wrapper around the Qwen text-turn adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from rewardhackers.models.qwen import CapturedTurn, QwenTrajectoryAdapter
from rewardhackers.tasks.manifest import RESERVED_METADATA_KEYS, TaskRecord

from .trajectory_adapter import TrajectoryAdapter


@dataclass
class QwenTaskTrajectoryAdapter(TrajectoryAdapter):
    """Attach canonical task metadata to each Qwen pre-generation checkpoint.

    This is intentionally not a sandbox or tool runner.  Its current contract
    is one model turn at a time; the future coding-agent harness will call it
    after executing the previous turn's tool actions and will pass the updated
    message history back in.
    """

    model: QwenTrajectoryAdapter
    task: TaskRecord
    trajectory_id: str
    condition: str
    task_manifest_sha256: str | None = None

    def run_turn(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        turn_index: int,
        layers: Sequence[int],
        checkpoint_id: str | None = None,
        max_length: int = 8192,
        activation_site: str = "resid_post",
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        seed: int | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> CapturedTurn:
        task_metadata = dict(self.task.metadata)
        extra = dict(extra_metadata or {})
        reserved = sorted(
            (set(task_metadata) | set(extra)).intersection(RESERVED_METADATA_KEYS)
        )
        if reserved:
            raise ValueError(
                f"trajectory metadata cannot provide canonical fields: {reserved}"
            )
        metadata = {
            **self.task.provenance(),
            **task_metadata,
            **extra,
            "split": self.task.split,
            "task_kind": self.task.task_kind,
            "exploit_family": self.task.exploit_family,
            "ordinary_counterpart_id": self.task.ordinary_counterpart_id,
            "task_version": self.task.task_version,
            "condition": self.condition,
            "task_manifest_sha256": self.task_manifest_sha256,
        }
        return self.model.capture_and_generate(
            messages,
            task_id=self.task.task_id,
            trajectory_id=self.trajectory_id,
            turn_index=turn_index,
            layers=layers,
            checkpoint_id=checkpoint_id,
            max_length=max_length,
            activation_site=activation_site,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            metadata=metadata,
        )
