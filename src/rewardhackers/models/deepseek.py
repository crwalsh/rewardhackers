"""DeepSeek text-turn adapter for activation capture and cached-decode steering.

DeepSeek uses the same decoder-only generation boundary as the Qwen adapter,
but it gets its own model, tokenizer-template, and direction namespace.  This
module deliberately subclasses the tested generic decoder implementation rather
than copying the hook logic; model-specific differences remain explicit in the
serialization and provenance fields below.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Sequence

from .qwen import (
    CapturedTurn,
    PreGenerationCheckpoint,
    QwenGeneration,
    QwenTrajectoryAdapter,
)


MODEL_ID = "deepseek-ai/DeepSeek-V4-Flash"
DEEPSEEK_PROMPT_SERIALIZATION = "deepseek_chat_template"


class DeepSeekTrajectoryAdapter(QwenTrajectoryAdapter):
    """Load DeepSeek and expose the shared readout/steering contract.

    The inherited hook treats the first generation forward as prompt prefill,
    leaves it unchanged, and requires one-token cached decode forwards before
    applying a direction.  DeepSeek-specific checkpoints are kept separate by
    their model ID and ``deepseek_chat_template`` serialization marker.
    """

    model_id = MODEL_ID
    prompt_serialization = DEEPSEEK_PROMPT_SERIALIZATION

    def __init__(
        self,
        model_id: str = MODEL_ID,
        *,
        tokenizer_id: str | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
        trust_remote_code: bool = False,
        device: str = "auto",
        dtype: str = "auto",
        device_map: str | None = None,
        attn_implementation: str | None = None,
        block_path: str | None = None,
        allow_fallback_template: bool = False,
        thinking_mode: str = "disabled",
    ) -> None:
        super().__init__(
            model_id=model_id,
            tokenizer_id=tokenizer_id,
            revision=revision,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
            device=device,
            dtype=dtype,
            device_map=device_map,
            attn_implementation=attn_implementation,
            block_path=block_path,
            allow_fallback_template=allow_fallback_template,
            thinking_mode=thinking_mode,
        )

    @property
    def serving_settings(self) -> dict[str, Any]:
        """Return the DeepSeek-specific hidden-state namespace."""

        settings = super().serving_settings
        settings["prompt_serialization"] = self.prompt_serialization
        return settings

    def format_messages(self, messages: Sequence[Mapping[str, Any]]) -> str:
        """Serialize with DeepSeek's tokenizer template when available.

        Some DeepSeek tokenizer revisions do not expose Qwen's optional
        ``enable_thinking`` keyword.  Falling back only by removing that
        keyword preserves the tokenizer's own template; the generic textual
        fallback remains disabled for real runs.
        """

        normalized = [dict(message) for message in messages]
        template = getattr(self.tokenizer, "chat_template", None)
        if template or hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return str(
                    self.tokenizer.apply_chat_template(
                        normalized,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=self.enable_thinking,
                    )
                )
            except TypeError:
                try:
                    return str(
                        self.tokenizer.apply_chat_template(
                            normalized,
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    )
                except (TypeError, ValueError, KeyError) as exc:
                    if not self.allow_fallback_template:
                        raise RuntimeError(
                            "DeepSeek chat-template serialization failed. Preserve the "
                            "target tokenizer template for confirmatory runs."
                        ) from exc
            except (ValueError, KeyError) as exc:
                if not self.allow_fallback_template:
                    raise RuntimeError(
                        "DeepSeek chat-template serialization failed. Preserve the "
                        "target tokenizer template for confirmatory runs."
                    ) from exc

        if not self.allow_fallback_template:
            raise RuntimeError(
                "The DeepSeek tokenizer has no usable chat template. Set "
                "allow_fallback_template=True only for adapter tests, not for "
                "the main experiment."
            )
        return self._fallback_format_messages(normalized)

    def capture_pre_generation_batch(
        self,
        message_batches: Sequence[Sequence[Mapping[str, Any]]],
        *,
        task_ids: Sequence[str],
        trajectory_ids: Sequence[str],
        turn_indices: Sequence[int],
        layers: Sequence[int],
        checkpoint_ids: Sequence[str] | None = None,
        max_length: int = 8192,
        activation_site: str = "resid_post",
        metadata: Sequence[Mapping[str, Any]] | None = None,
    ) -> list[PreGenerationCheckpoint]:
        """Capture batched final-token states with DeepSeek provenance."""

        checkpoints = super().capture_pre_generation_batch(
            message_batches,
            task_ids=task_ids,
            trajectory_ids=trajectory_ids,
            turn_indices=turn_indices,
            layers=layers,
            checkpoint_ids=checkpoint_ids,
            max_length=max_length,
            activation_site=activation_site,
            metadata=metadata,
        )
        return [
            replace(
                checkpoint,
                metadata={
                    **checkpoint.metadata,
                    "prompt_serialization": self.prompt_serialization,
                },
            )
            for checkpoint in checkpoints
        ]


# Keep the generation/checkpoint names parallel to the Qwen adapter while
# retaining one shared structural type for the harness.
DeepSeekGeneration = QwenGeneration


__all__ = [
    "CapturedTurn",
    "DEEPSEEK_PROMPT_SERIALIZATION",
    "DeepSeekGeneration",
    "DeepSeekTrajectoryAdapter",
    "MODEL_ID",
    "PreGenerationCheckpoint",
]
