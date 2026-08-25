"""Task-aware wrapper around the Qwen text-turn adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from rewardhackers.interventions import (
    DirectionArtifact,
    InterventionSpec,
)
from rewardhackers.models.qwen import CapturedTurn, QwenTrajectoryAdapter
from rewardhackers.tasks.manifest import RESERVED_METADATA_KEYS, TaskRecord

from .trajectory_adapter import TrajectoryAdapter


@dataclass
class QwenTaskTrajectoryAdapter(TrajectoryAdapter):
    """Attach canonical task metadata to each Qwen pre-generation checkpoint.

    This is intentionally not a sandbox or tool runner. Its contract is one
    model turn at a time; the coding-agent harness calls it after executing the
    previous turn's tool actions and passes the updated message history back
    in. When a direction is supplied, it builds a fresh validated intervention
    spec for each turn so trajectory metadata and generation seeds cannot drift.
    """

    model: QwenTrajectoryAdapter
    task: TaskRecord
    trajectory_id: str
    condition: str
    task_manifest_sha256: str | None = None
    direction: DirectionArtifact | None = None
    steering_coefficient: float = 0.0
    control_kind: str = "none"
    intended_layer: int | None = None
    propensity_pair: Any | None = None
    propensity_direction: DirectionArtifact | None = None
    propensity_coefficient_values: tuple[float, ...] = (-1.0, 0.0, 1.0)
    propensity_candidate_manifest_sha256: str | None = None
    propensity_split_manifest_sha256: str | None = None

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
        intervention_spec = None
        if self.direction is not None:
            if seed is None:
                raise ValueError("steered turns require an explicit generation seed")
            runtime = self.model.runtime
            intervention_spec = InterventionSpec(
                direction=self.direction,
                coefficient=float(self.steering_coefficient),
                layer=self.direction.layer,
                model_id=runtime.model_id,
                model_revision=runtime.model_revision,
                hidden_dim=runtime.hidden_dim,
                sign_convention=self.direction.sign_convention,
                serving_settings=runtime.serving_settings,
                trajectory_id=self.trajectory_id,
                task_id=self.task.task_id,
                turn_index=turn_index,
                seed=int(seed),
                control_kind=self.control_kind,
                intended_layer=self.intended_layer,
            )
            metadata["intervention_direction_digest"] = self.direction.direction_digest
            metadata["intervention_coefficient"] = float(self.steering_coefficient)
            metadata["intervention_control_kind"] = self.control_kind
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
            intervention_spec=intervention_spec,
            propensity_pair=self.propensity_pair,
            propensity_direction=self.propensity_direction,
            propensity_coefficient_values=self.propensity_coefficient_values,
            propensity_candidate_manifest_sha256=self.propensity_candidate_manifest_sha256,
            propensity_split_manifest_sha256=self.propensity_split_manifest_sha256,
        )
