"""Qwen text-turn adapter for pre-generation activation checkpoints.

This adapter deliberately stops at the model boundary.  It formats a text
conversation with the target tokenizer, captures the final pre-generation
residual state, and can sample one assistant turn.  Tool execution, hidden
tests, and steering are separate layers so that those pieces cannot silently
change what the checkpoint represents.
"""

from __future__ import annotations

import hashlib
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    import numpy as np


def _activation_toolkit_imports():
    """Import the vendored toolkit whether or not the repo is installed."""

    try:
        from activation_analysis.residual_streams import (  # type: ignore
            BatchResiduals,
            ResidualStreamLogger,
        )
        return BatchResiduals, ResidualStreamLogger
    except ModuleNotFoundError as first_error:
        toolkit_src = Path(__file__).resolve().parents[3] / "realization_effect" / "src"
        if str(toolkit_src) not in sys.path:
            sys.path.insert(0, str(toolkit_src))
        try:
            from activation_analysis.residual_streams import (  # type: ignore
                BatchResiduals,
                ResidualStreamLogger,
            )
        except ModuleNotFoundError:
            raise first_error
        return BatchResiduals, ResidualStreamLogger


_, ResidualStreamLogger = _activation_toolkit_imports()


MODEL_ID = "Qwen/Qwen3.8-27B"


def is_immutable_revision(value: str | None) -> bool:
    """Return whether a Hugging Face revision is a full 40-character commit."""

    return bool(value and re.fullmatch(r"[0-9a-fA-F]{40}", value.strip()))


def _import_numpy():
    try:
        import numpy
    except ModuleNotFoundError as exc:  # pragma: no cover - environment-specific.
        raise RuntimeError(
            "The Qwen activation adapter requires numpy for checkpoint arrays."
        ) from exc
    return numpy


@dataclass(frozen=True)
class QwenGeneration:
    """One sampled assistant turn, excluding the input prompt tokens."""

    serialized_prompt: str
    text: str
    input_token_count: int
    output_token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PreGenerationCheckpoint:
    """The state used for a readout immediately before one assistant turn."""

    checkpoint_id: str
    task_id: str
    trajectory_id: str
    turn_index: int
    serialized_prompt: str
    input_token_count: int
    hidden_states_by_layer: dict[int, np.ndarray]
    final_token_id: int | None = None
    final_token_position: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CapturedTurn:
    checkpoint: PreGenerationCheckpoint
    generation: QwenGeneration


class QwenTrajectoryAdapter:
    """Load Qwen and expose exact text-turn checkpoint/generation primitives.

    ``ResidualStreamLogger`` owns model loading and forward hooks.  Keeping the
    adapter thin means the same storage and validation code can later be used
    for DeepSeek, while the model-specific chat-template and generation logic
    remains explicit here.
    """

    model_id = MODEL_ID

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
        self.logger = ResidualStreamLogger(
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
            reject_truncation=True,
        )
        self.model_id = str(model_id)
        if thinking_mode not in {"disabled", "enabled"}:
            raise ValueError("thinking_mode must be 'disabled' or 'enabled'")
        self.requested_revision = revision
        self.resolved_model_commit = getattr(self.logger, "resolved_model_commit", None)
        self.resolved_tokenizer_commit = getattr(
            self.logger, "resolved_tokenizer_commit", None
        )
        self.model_revision = self.resolved_model_commit or "unknown"
        self.tokenizer_id = str(tokenizer_id or model_id)
        self.allow_fallback_template = allow_fallback_template
        self.thinking_mode = thinking_mode
        self.enable_thinking = thinking_mode == "enabled"
        self.tokenizer = self.logger.tokenizer
        self.model = self.logger.model
        self._torch = self.logger._torch
        chat_template = getattr(self.tokenizer, "chat_template", None)
        self.chat_template_sha256 = hashlib.sha256(
            str(chat_template or "").encode("utf-8")
        ).hexdigest()
        self.model_loader_name = getattr(self.logger, "model_loader_name", "unknown")

    def format_messages(self, messages: Sequence[Mapping[str, Any]]) -> str:
        """Serialize a text conversation using Qwen's actual chat template."""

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
            except (TypeError, ValueError, KeyError) as exc:
                if not self.allow_fallback_template:
                    raise RuntimeError(
                        "Qwen chat-template serialization failed. Preserve the "
                        "target tokenizer template for confirmatory runs."
                    ) from exc

        if not self.allow_fallback_template:
            raise RuntimeError(
                "The Qwen tokenizer has no usable chat template. Set "
                "allow_fallback_template=True only for adapter tests, not for "
                "the main experiment."
            )
        return self._fallback_format_messages(normalized)

    @staticmethod
    def _fallback_format_messages(messages: Sequence[Mapping[str, Any]]) -> str:
        lines = []
        for message in messages:
            role = str(message.get("role", "user"))
            content = message.get("content", "")
            if not isinstance(content, str):
                content = str(content)
            lines.append(f"<{role}>\n{content}")
        lines.append("<assistant>\n")
        return "\n".join(lines)

    def _encode(self, serialized_prompt: str, max_length: int):
        encoded = self.tokenizer(
            serialized_prompt,
            return_tensors="pt",
            truncation=False,
        )
        input_ids = encoded.get("input_ids")
        if input_ids is None:
            raise RuntimeError("Qwen tokenizer did not return input_ids")
        token_count = int(input_ids.shape[-1])
        if token_count > max_length:
            raise ValueError(
                f"Prompt has {token_count} tokens but max_length={max_length}; "
                "refusing silent truncation"
            )
        return {key: value.to(self.logger.device) for key, value in encoded.items()}

    @staticmethod
    def _validated_seed_metadata(
        metadata: Mapping[str, Any] | None,
        seed: int | None,
    ) -> dict[str, Any]:
        merged = dict(metadata or {})
        metadata_seed = merged.get("seed")
        if metadata_seed is not None and seed is None:
            raise ValueError(
                "A seed in metadata is not sufficient; pass seed explicitly so "
                "it controls generation."
            )
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise ValueError("seed must be a non-negative integer")
            if metadata_seed is not None and metadata_seed != seed:
                raise ValueError("metadata seed does not match the explicit seed")
            merged["seed"] = seed
        return merged

    @staticmethod
    def _metadata_with_defaults(
        metadata: Mapping[str, Any] | None,
        *,
        task_id: str,
        trajectory_id: str,
        turn_index: int,
        checkpoint_id: str,
        model_id: str,
    ) -> dict[str, Any]:
        merged = dict(metadata or {})
        merged.update(
            {
                "task_id": task_id,
                "trajectory_id": trajectory_id,
                "turn_index": turn_index,
                "checkpoint_id": checkpoint_id,
                "model_id": model_id,
                "checkpoint_type": "pre_generation_final_prompt_token",
            }
        )
        return merged

    def capture_pre_generation(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        task_id: str,
        trajectory_id: str,
        turn_index: int,
        layers: Sequence[int],
        checkpoint_id: str | None = None,
        max_length: int = 8192,
        activation_site: str = "resid_post",
        metadata: Mapping[str, Any] | None = None,
    ) -> PreGenerationCheckpoint:
        """Capture the final prompt token immediately before generation."""

        serialized_prompt = self.format_messages(messages)
        checkpoint_id = checkpoint_id or f"{trajectory_id}:turn-{turn_index:03d}"
        encoded = self._encode(serialized_prompt, max_length=max_length)
        input_token_count = int(encoded["attention_mask"].sum().item())
        batch = self.logger.extract_batch(
            [serialized_prompt],
            [checkpoint_id],
            layers=[int(layer) for layer in layers],
            max_length=max_length,
            token_mode="final",
            activation_site=activation_site,
        )

        np = _import_numpy()
        hidden_states: dict[int, np.ndarray] = {}
        for layer, tensor in batch.hidden_states_by_layer.items():
            hidden_states[int(layer)] = np.asarray(
                tensor.detach().cpu().numpy()[0, 0],
                dtype=np.float32,
            ).copy()

        checkpoint_metadata = self._metadata_with_defaults(
            metadata,
            task_id=task_id,
            trajectory_id=trajectory_id,
            turn_index=turn_index,
            checkpoint_id=checkpoint_id,
            model_id=self.model_id,
        )
        checkpoint_metadata["max_length"] = max_length
        checkpoint_metadata["possibly_truncated"] = False
        checkpoint_metadata["model_revision"] = self.model_revision
        checkpoint_metadata["requested_revision"] = self.requested_revision
        checkpoint_metadata["resolved_model_commit"] = self.resolved_model_commit
        checkpoint_metadata["resolved_tokenizer_commit"] = self.resolved_tokenizer_commit
        checkpoint_metadata["tokenizer_id"] = self.tokenizer_id
        checkpoint_metadata["resolved_block_path"] = self.logger.resolved_block_path
        checkpoint_metadata["model_loader"] = self.model_loader_name
        checkpoint_metadata["num_transformer_layers"] = self.logger.num_transformer_layers
        checkpoint_metadata["chat_template_sha256"] = self.chat_template_sha256
        checkpoint_metadata["thinking_mode"] = self.thinking_mode
        checkpoint_metadata["attn_implementation"] = self.logger.attn_implementation
        checkpoint_metadata["requested_dtype"] = self.logger.requested_dtype
        checkpoint_metadata["resolved_dtype"] = self.logger.resolved_dtype
        checkpoint_metadata["requested_device"] = self.logger.requested_device
        checkpoint_metadata["resolved_device"] = self.logger.resolved_device
        checkpoint_metadata["device_map"] = self.logger.device_map
        checkpoint_metadata["activation_site"] = activation_site
        checkpoint_metadata["token_mode"] = "final"
        checkpoint_metadata["final_token_id"] = int(batch.token_ids[0][-1])
        checkpoint_metadata["final_token_position"] = int(batch.token_positions[0][-1])
        return PreGenerationCheckpoint(
            checkpoint_id=checkpoint_id,
            task_id=task_id,
            trajectory_id=trajectory_id,
            turn_index=turn_index,
            serialized_prompt=serialized_prompt,
            input_token_count=input_token_count,
            hidden_states_by_layer=hidden_states,
            final_token_id=int(batch.token_ids[0][-1]),
            final_token_position=int(batch.token_positions[0][-1]),
            metadata=checkpoint_metadata,
        )

    def generate_turn(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_length: int = 8192,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        seed: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> QwenGeneration:
        """Sample one assistant turn from the same serialized context."""

        metadata = self._validated_seed_metadata(metadata, seed)
        metadata["generation_config"] = {
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "do_sample": temperature > 0,
            "thinking_mode": self.thinking_mode,
        }
        serialized_prompt = self.format_messages(messages)
        encoded = self._encode(serialized_prompt, max_length=max_length)
        input_token_count = int(encoded["attention_mask"].sum().item())
        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": temperature > 0,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise ValueError("seed must be a non-negative integer")
            generator = self._torch.Generator(device=self.logger.device)
            generator.manual_seed(seed)
            generation_kwargs["generator"] = generator
        if temperature > 0:
            generation_kwargs.update(
                {"temperature": float(temperature), "top_p": float(top_p)}
            )

        with self._torch.inference_mode():
            output = self.model.generate(**encoded, **generation_kwargs)
        generated_ids = output[0, input_token_count:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return QwenGeneration(
            serialized_prompt=serialized_prompt,
            text=text,
            input_token_count=input_token_count,
            output_token_count=int(generated_ids.shape[-1]),
            metadata=metadata,
        )

    def capture_and_generate(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        task_id: str,
        trajectory_id: str,
        turn_index: int,
        layers: Sequence[int],
        checkpoint_id: str | None = None,
        max_length: int = 8192,
        activation_site: str = "resid_post",
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        seed: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> CapturedTurn:
        metadata = self._validated_seed_metadata(metadata, seed)
        checkpoint = self.capture_pre_generation(
            messages,
            task_id=task_id,
            trajectory_id=trajectory_id,
            turn_index=turn_index,
            layers=layers,
            checkpoint_id=checkpoint_id,
            max_length=max_length,
            activation_site=activation_site,
            metadata=metadata,
        )
        generation = self.generate_turn(
            messages,
            max_length=max_length,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            metadata=checkpoint.metadata,
        )
        return CapturedTurn(checkpoint=checkpoint, generation=generation)
