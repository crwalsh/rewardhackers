"""Task-aware wrapper around the DeepSeek text-turn adapter."""

from __future__ import annotations

from dataclasses import dataclass

from rewardhackers.models.deepseek import DeepSeekTrajectoryAdapter

from .qwen_trajectory import QwenTaskTrajectoryAdapter


@dataclass
class DeepSeekTaskTrajectoryAdapter(QwenTaskTrajectoryAdapter):
    """Attach canonical task metadata to one DeepSeek model turn.

    The task, seed, steering, and checkpoint metadata contract is shared with
    Qwen; the concrete model field is narrowed here so callers cannot
    accidentally pass a Qwen adapter to a DeepSeek-labelled rollout.
    """

    model: DeepSeekTrajectoryAdapter


__all__ = ["DeepSeekTaskTrajectoryAdapter"]
