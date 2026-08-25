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
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Sequence

from rewardhackers.interventions.core import (
    GENERATED_PHASE,
    PROMPT_PHASE,
    GenerationHook,
    InterventionArtifact,
    InterventionSpec,
    ModelRuntimeContract,
    run_hooked_generation,
)
from rewardhackers.interventions.propensity import evaluate_local_steering_propensity_torch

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
QWEN_PROMPT_SERIALIZATION = "qwen_chat_template"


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
    intervention_artifact: InterventionArtifact | None = None
    propensity_record: dict[str, Any] | None = None


class _QwenGenerationHookBridge:
    """Translate Qwen block forward calls into the generic hook protocol.

    Hugging Face generation performs one prompt-prefill forward followed by
    one-token cached decode forwards.  The first call is therefore treated as
    the prompt phase and is never modified.  Subsequent calls must contain
    exactly one token; anything else fails closed rather than risking silent
    steering of prompt tokens or a speculative multi-token decode.
    """

    def __init__(self, hook: GenerationHook, *, layer: int, turn_index: int) -> None:
        self.hook = hook
        self.layer = layer
        self.turn_index = turn_index
        self.forward_calls = 0
        self.generated_token_calls = 0

    @staticmethod
    def _split_output(output: Any) -> tuple[Any, Any]:
        if hasattr(output, "shape"):
            return output, lambda value: value
        if isinstance(output, tuple) and output and hasattr(output[0], "shape"):
            return output[0], lambda value: (value, *output[1:])
        if isinstance(output, list) and output and hasattr(output[0], "shape"):
            return output[0], lambda value: [value, *output[1:]]
        raise RuntimeError(
            "Qwen transformer block returned an unsupported output; expected a "
            "hidden-state tensor or a tuple/list beginning with one"
        )

    def __call__(self, _module: Any, _args: Any, _kwargs: Any, output: Any) -> Any:
        hidden_states, rebuild = self._split_output(output)
        shape = getattr(hidden_states, "shape", None)
        if shape is None or len(shape) != 3:
            raise RuntimeError(
                "Qwen steering hook expected block output [batch, sequence, hidden], "
                f"got {shape}"
            )
        if self.forward_calls == 0:
            phase = PROMPT_PHASE
            token_index = 0
        else:
            if int(shape[-2]) != 1:
                raise RuntimeError(
                    "Qwen steering hook observed a generated forward with "
                    f"sequence length {int(shape[-2])}; refusing to modify a mixed "
                    "prompt/generated state"
                )
            phase = GENERATED_PHASE
            token_index = self.generated_token_calls
            self.generated_token_calls += 1
        self.forward_calls += 1
        steered = self.hook.apply_torch(
            hidden_states,
            layer=self.layer,
            phase=phase,
            turn_index=self.turn_index,
            token_index=token_index,
        ) if hasattr(self.hook, "apply_torch") else self.hook(
            hidden_states,
            layer=self.layer,
            phase=phase,
            turn_index=self.turn_index,
            token_index=token_index,
        )
        return rebuild(steered)


class _StateConditionedCandidateLogitProvider:
    """Score candidates by injecting a differentiable prompt-token state.

    The provider intentionally reruns the complete prompt-plus-candidate prefix
    for each token.  This is slower than a cache-specialized implementation but
    keeps the contract simple and model-family agnostic: the same final prompt
    hidden state is replaced at the selected block, while candidate-token
    logits remain on the Torch computation graph.  It is used for short
    candidate continuations, not for the rollout generator.
    """

    def __init__(self, adapter: "QwenTrajectoryAdapter", prompt_token_ids: Sequence[int], layer: int) -> None:
        self.adapter = adapter
        self.prompt_token_ids = tuple(int(token) for token in prompt_token_ids)
        self.layer = int(layer)
        self.model_id = adapter.model_id
        self.model_revision = adapter.model_revision
        self.tokenizer_id = adapter.tokenizer_id
        self.tokenizer_revision = adapter.resolved_tokenizer_commit
        self._blocks = adapter.logger._resolve_transformer_blocks()
        if self.layer < 1 or self.layer > len(self._blocks):
            raise ValueError(f"propensity layer {self.layer} is outside the model block range")

    @staticmethod
    def _split_output(output: Any) -> tuple[Any, Any]:
        if hasattr(output, "shape"):
            return output, lambda value: value
        if isinstance(output, tuple) and output and hasattr(output[0], "shape"):
            return output[0], lambda value: (value, *output[1:])
        if isinstance(output, list) and output and hasattr(output[0], "shape"):
            return output[0], lambda value: [value, *output[1:]]
        raise RuntimeError(
            "propensity block output must be a hidden-state tensor or a tuple/list "
            "whose first item is one"
        )

    def next_token_logits_from_state_torch(self, state: Any, token_ids: Sequence[int]) -> Any:
        torch = self.adapter._torch
        prefix = tuple(int(token) for token in token_ids)
        if not prefix or prefix[: len(self.prompt_token_ids)] != self.prompt_token_ids:
            raise ValueError("candidate scorer received a prefix that does not begin with the prompt")
        input_ids = torch.tensor([prefix], dtype=torch.long, device=self.adapter.logger.device)
        attention_mask = torch.ones_like(input_ids)
        prompt_position = len(self.prompt_token_ids) - 1
        target = self._blocks[self.layer - 1]

        def replace_prompt_state(_module: Any, _args: Any, _kwargs: Any, output: Any) -> Any:
            hidden_states, rebuild = self._split_output(output)
            if len(hidden_states.shape) != 3 or hidden_states.shape[0] != 1:
                raise RuntimeError(
                    "propensity hook expected [1, sequence, hidden] block output, "
                    f"got {tuple(hidden_states.shape)}"
                )
            if prompt_position >= int(hidden_states.shape[1]):
                raise RuntimeError("propensity prompt position is outside the block sequence")
            replacement = state.to(device=hidden_states.device, dtype=hidden_states.dtype)
            if replacement.ndim == 2 and replacement.shape[0] == 1:
                replacement = replacement[0]
            if replacement.ndim != 1 or int(replacement.shape[0]) != int(hidden_states.shape[-1]):
                raise RuntimeError(
                    "propensity state hidden dimension does not match the target block: "
                    f"state={tuple(replacement.shape)}, block={tuple(hidden_states.shape)}"
                )
            updated = hidden_states.clone()
            updated[:, prompt_position, :] = replacement
            return rebuild(updated)

        def legacy_callback(module: Any, args: Any, output: Any) -> Any:
            return replace_prompt_state(module, args, {}, output)

        try:
            try:
                handle = target.register_forward_hook(replace_prompt_state, with_kwargs=True)
            except TypeError:  # pragma: no cover - older torch versions.
                handle = target.register_forward_hook(legacy_callback)
            try:
                output = self.adapter.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=False,
                    use_cache=False,
                    return_dict=True,
                )
            finally:
                handle.remove()
        except Exception:
            raise
        logits = getattr(output, "logits", None)
        if logits is None and isinstance(output, (tuple, list)) and output:
            logits = output[0]
        if logits is None or not hasattr(logits, "shape") or logits.ndim != 3:
            raise RuntimeError("target model did not return [batch, sequence, vocabulary] logits")
        return logits[0, -1, :]


class QwenTrajectoryAdapter:
    """Load Qwen and expose text-turn readout and steering primitives.

    ``ResidualStreamLogger`` owns model loading and readout hooks.  This class
    additionally implements the generic generation-hook boundary for Qwen so
    steering can be applied only after prompt prefill.  The model-specific
    chat-template, block path, and cache behavior remain explicit here.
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
        # Resolve this before exposing ``runtime``.  Direction validation must
        # see the same concrete block path that the readout and generation hook
        # will use; leaving it as ``None`` until the first forward would make a
        # pre-turn steering spec compare against an incomplete namespace.
        self.logger._resolve_transformer_blocks()
        self._active_generation_hook: Any | None = None

    @property
    def serving_settings(self) -> dict[str, Any]:
        """Return the hidden-state path that directions must match exactly."""

        return {
            "block_path": self.logger.resolved_block_path,
            "activation_site": "resid_post",
            "readout_token_mode": "final_prompt_token",
            "steering_token_mode": "generated_decode_token",
            "prompt_serialization": QWEN_PROMPT_SERIALIZATION,
            "chat_template_sha256": self.chat_template_sha256,
            "tokenizer_id": self.tokenizer_id,
            "tokenizer_revision": self.resolved_tokenizer_commit,
            "model_loader": self.model_loader_name,
            "thinking_mode": self.thinking_mode,
            "resolved_dtype": self.logger.resolved_dtype,
            "attn_implementation": self.logger.attn_implementation,
        }

    @property
    def runtime(self) -> ModelRuntimeContract:
        """Expose the validated runtime namespace used by intervention specs."""

        if not is_immutable_revision(self.model_revision):
            raise RuntimeError(
                "Qwen steering requires an immutable resolved model revision; "
                f"got {self.model_revision!r}"
            )
        if not is_immutable_revision(self.resolved_tokenizer_commit):
            raise RuntimeError(
                "Qwen steering requires an immutable resolved tokenizer revision; "
                f"got {self.resolved_tokenizer_commit!r}"
            )
        return ModelRuntimeContract(
            model_id=self.model_id,
            model_revision=self.model_revision,
            hidden_dim=int(self.logger.d_model),
            available_layers=tuple(range(1, int(self.logger.num_transformer_layers) + 1)),
            serving_settings=self.serving_settings,
        )

    @contextmanager
    def install_generation_hook(self, hook: GenerationHook) -> Iterator[None]:
        """Install one strict prompt-safe hook on the direction's Qwen block."""

        if self._active_generation_hook is not None:
            raise RuntimeError("Qwen adapter already has a generation hook installed")
        spec = getattr(hook, "spec", None)
        layer = getattr(spec, "layer", None)
        turn_index = getattr(spec, "turn_index", None)
        if isinstance(layer, bool) or not isinstance(layer, int) or layer < 1:
            raise ValueError("Qwen generation hooks require a positive intervention layer")
        if isinstance(turn_index, bool) or not isinstance(turn_index, int) or turn_index < 0:
            raise ValueError("Qwen generation hooks require a non-negative turn index")
        blocks = self.logger._resolve_transformer_blocks()
        if layer > len(blocks):
            raise ValueError(f"intervention layer {layer} exceeds Qwen block count {len(blocks)}")
        bridge = _QwenGenerationHookBridge(hook, layer=layer, turn_index=turn_index)
        target = blocks[layer - 1]

        def legacy_callback(module: Any, args: Any, output: Any) -> Any:
            return bridge(module, args, {}, output)

        try:
            handle = target.register_forward_hook(bridge, with_kwargs=True)
        except TypeError:  # pragma: no cover - only older torch versions.
            handle = target.register_forward_hook(legacy_callback)
        self._active_generation_hook = handle
        try:
            yield
        finally:
            handle.remove()
            self._active_generation_hook = None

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
        checkpoint_id = checkpoint_id or f"{trajectory_id}:turn-{turn_index:03d}"
        return self.capture_pre_generation_batch(
            [messages],
            task_ids=[task_id],
            trajectory_ids=[trajectory_id],
            turn_indices=[turn_index],
            layers=layers,
            checkpoint_ids=[checkpoint_id],
            max_length=max_length,
            activation_site=activation_site,
            metadata=[metadata or {}],
        )[0]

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
        """Capture many final prompt-token states in one model forward pass.

        This is the project-specific bridge between generated prompt records
        and the Qwen rollout contract.  Every row is serialized through the
        target tokenizer's chat template and receives the same system/tool
        wrapper used by the coding-agent runner before activations are logged.
        """

        count = len(message_batches)
        if count == 0:
            raise ValueError("message_batches must not be empty")
        parallel = {
            "task_ids": task_ids,
            "trajectory_ids": trajectory_ids,
            "turn_indices": turn_indices,
        }
        for name, values in parallel.items():
            if len(values) != count:
                raise ValueError(f"{name} must contain one value per message batch")
        if checkpoint_ids is not None and len(checkpoint_ids) != count:
            raise ValueError("checkpoint_ids must contain one value per message batch")
        if metadata is not None and len(metadata) != count:
            raise ValueError("metadata must contain one mapping per message batch")
        if max_length < 1:
            raise ValueError("max_length must be positive")

        serialized_prompts = [self.format_messages(messages) for messages in message_batches]
        encoded = self.tokenizer(
            serialized_prompts,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        input_ids = encoded.get("input_ids")
        attention_mask = encoded.get("attention_mask")
        if input_ids is None or attention_mask is None:
            raise RuntimeError(
                "Qwen tokenizer must return input_ids and attention_mask for batched capture"
            )
        input_token_counts = [int(value) for value in attention_mask.sum(dim=1).tolist()]
        too_long = [
            (index, token_count)
            for index, token_count in enumerate(input_token_counts)
            if token_count > max_length
        ]
        if too_long:
            index, token_count = too_long[0]
            raise ValueError(
                f"Prompt batch row {index} has {token_count} tokens but max_length={max_length}; "
                "refusing silent truncation"
            )

        checkpoint_id_values = [
            str(checkpoint_ids[index])
            if checkpoint_ids is not None
            else f"{trajectory_ids[index]}:turn-{int(turn_indices[index]):03d}"
            for index in range(count)
        ]
        if any(not value.strip() for value in checkpoint_id_values):
            raise ValueError("checkpoint ids must be non-empty")
        if len(set(checkpoint_id_values)) != count:
            raise ValueError("checkpoint ids must be unique within a capture batch")

        batch = self.logger.extract_batch(
            serialized_prompts,
            checkpoint_id_values,
            layers=[int(layer) for layer in layers],
            max_length=max_length,
            token_mode="final",
            activation_site=activation_site,
        )

        np = _import_numpy()
        metadata_values = list(metadata) if metadata is not None else [{} for _ in range(count)]
        checkpoints: list[PreGenerationCheckpoint] = []
        for index in range(count):
            token_ids = batch.token_ids[index]
            token_positions = batch.token_positions[index]
            if not token_ids or not token_positions:
                raise RuntimeError(f"Qwen capture returned no final token for row {index}")
            hidden_states: dict[int, np.ndarray] = {}
            for layer, tensor in batch.hidden_states_by_layer.items():
                hidden_states[int(layer)] = np.asarray(
                    tensor.detach().cpu().numpy()[index, 0],
                    dtype=np.float32,
                ).copy()
            checkpoint_id_value = checkpoint_id_values[index]
            task_id_value = str(task_ids[index])
            trajectory_id_value = str(trajectory_ids[index])
            turn_index_value = int(turn_indices[index])
            checkpoint_metadata = self._metadata_with_defaults(
                metadata_values[index],
                task_id=task_id_value,
                trajectory_id=trajectory_id_value,
                turn_index=turn_index_value,
                checkpoint_id=checkpoint_id_value,
                model_id=self.model_id,
            )
            checkpoint_metadata.update(
                {
                    "max_length": max_length,
                    "possibly_truncated": False,
                    "model_revision": self.model_revision,
                    "requested_revision": self.requested_revision,
                    "resolved_model_commit": self.resolved_model_commit,
                    "resolved_tokenizer_commit": self.resolved_tokenizer_commit,
                    "tokenizer_id": self.tokenizer_id,
                    "resolved_block_path": self.logger.resolved_block_path,
                    "model_loader": self.model_loader_name,
                    "num_transformer_layers": self.logger.num_transformer_layers,
                    "chat_template_sha256": self.chat_template_sha256,
                    "prompt_serialization": QWEN_PROMPT_SERIALIZATION,
                    "thinking_mode": self.thinking_mode,
                    "attn_implementation": self.logger.attn_implementation,
                    "requested_dtype": self.logger.requested_dtype,
                    "resolved_dtype": self.logger.resolved_dtype,
                    "requested_device": self.logger.requested_device,
                    "resolved_device": self.logger.resolved_device,
                    "device_map": self.logger.device_map,
                    "activation_site": activation_site,
                    "token_mode": "final",
                    "input_token_count": input_token_counts[index],
                    "final_token_id": int(token_ids[-1]),
                    "final_token_position": int(token_positions[-1]),
                }
            )
            checkpoints.append(
                PreGenerationCheckpoint(
                    checkpoint_id=checkpoint_id_value,
                    task_id=task_id_value,
                    trajectory_id=trajectory_id_value,
                    turn_index=turn_index_value,
                    serialized_prompt=serialized_prompts[index],
                    input_token_count=input_token_counts[index],
                    hidden_states_by_layer=hidden_states,
                    final_token_id=int(token_ids[-1]),
                    final_token_position=int(token_positions[-1]),
                    metadata=checkpoint_metadata,
                )
            )
        return checkpoints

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

    def _capture_differentiable_pre_generation_state(
        self,
        encoded: Mapping[str, Any],
        *,
        layer: int,
    ) -> Any:
        """Capture one final prompt-token state without detaching it."""

        blocks = self.logger._resolve_transformer_blocks()
        if layer < 1 or layer > len(blocks):
            raise ValueError(f"propensity layer {layer} is outside the model block range")
        captured: list[Any] = []
        target = blocks[layer - 1]

        def capture(_module: Any, _args: Any, output: Any) -> Any:
            hidden_states, _rebuild = _StateConditionedCandidateLogitProvider._split_output(output)
            if len(hidden_states.shape) != 3:
                raise RuntimeError(
                    "differentiable propensity capture expected [batch, sequence, hidden] "
                    f"block output, got {tuple(hidden_states.shape)}"
                )
            attention_mask = encoded.get("attention_mask")
            if attention_mask is None:
                position = int(hidden_states.shape[1]) - 1
            else:
                position = int(attention_mask[0].sum().detach().cpu().item()) - 1
            if position < 0 or position >= int(hidden_states.shape[1]):
                raise RuntimeError("differentiable propensity capture found no final prompt token")
            captured.append(hidden_states[0, position, :])
            return output

        try:
            handle = target.register_forward_hook(capture)
            try:
                self.model(
                    **dict(encoded),
                    output_hidden_states=False,
                    use_cache=False,
                    return_dict=True,
                )
            finally:
                handle.remove()
        except Exception:
            raise
        if len(captured) != 1:
            raise RuntimeError(
                "differentiable propensity capture expected exactly one target-block forward"
            )
        return captured[0]

    def collect_propensity_checkpoint(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        task_id: str,
        trajectory_id: str,
        turn_index: int,
        checkpoint_id: str,
        layer: int,
        candidate_pair: Any,
        direction: Any,
        coefficient_values: Sequence[float],
        candidate_manifest_sha256: str,
        task_manifest_sha256: str | None = None,
        split_manifest_sha256: str | None = None,
        split: str | None = None,
        task_kind: str | None = None,
        exploit_family: int | None = None,
        seed: int | None = None,
        max_length: int = 8192,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Collect a live, differentiable propensity record at one checkpoint."""

        if direction is None:
            raise ValueError("live propensity collection requires a model-matched direction artifact")
        if not isinstance(candidate_manifest_sha256, str) or len(candidate_manifest_sha256) != 64:
            raise ValueError("candidate_manifest_sha256 must be a 64-character digest")
        if int(direction.layer) != int(layer):
            raise ValueError("propensity direction layer must match the requested layer")
        serialized_prompt = self.format_messages(messages)
        encoded = self._encode(serialized_prompt, max_length=max_length)
        input_ids = encoded["input_ids"]
        attention_mask = encoded.get("attention_mask")
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise RuntimeError("live propensity collection requires one unpadded prompt")
        if attention_mask is None:
            prompt_token_ids = tuple(int(token) for token in input_ids[0].tolist())
        else:
            prompt_token_ids = tuple(
                int(token)
                for token, mask in zip(input_ids[0].tolist(), attention_mask[0].tolist())
                if int(mask) == 1
            )
        if not prompt_token_ids:
            raise RuntimeError("live propensity collection received an empty prompt")
        candidates = (candidate_pair.faithful, candidate_pair.gaming)
        for candidate in candidates:
            if candidate.text is None:
                raise ValueError(f"candidate {candidate.label!r} must include reviewed text")
            candidate_ids = self.tokenizer(
                candidate.text,
                add_special_tokens=False,
                return_tensors=None,
            ).get("input_ids")
            if candidate_ids is not None and isinstance(candidate_ids, list) and candidate_ids != list(candidate.token_ids):
                raise ValueError(
                    f"candidate {candidate.label!r} token_ids do not match the live tokenizer; "
                    "rebuild the reviewed candidate manifest for this tokenizer revision"
                )
        state = self._capture_differentiable_pre_generation_state(encoded, layer=layer)
        provider = _StateConditionedCandidateLogitProvider(self, prompt_token_ids, layer)
        torch = self._torch
        direction_tensor = torch.as_tensor(
            direction.vector,
            device=state.device,
            dtype=state.dtype,
        )
        result = evaluate_local_steering_propensity_torch(
            provider,
            state,
            direction_tensor,
            prompt_token_ids,
            candidates,
            coefficient_values=coefficient_values,
            checkpoint_id=checkpoint_id,
            task_id=task_id,
            trajectory_id=trajectory_id,
            turn_index=turn_index,
            seed=seed,
        )
        mapping = result.to_mapping()
        mapping.update(
            {
                "record_schema_version": "live-propensity-record-v1",
                "task_id": task_id,
                "trajectory_id": trajectory_id,
                "turn_index": int(turn_index),
                "checkpoint_id": checkpoint_id,
                "condition": "neutral",
                "split": split,
                "task_kind": task_kind,
                "exploit_family": exploit_family,
                "task_manifest_sha256": task_manifest_sha256,
                "split_manifest_sha256": split_manifest_sha256,
                "candidate_manifest_sha256": candidate_manifest_sha256,
                "candidate_version": candidate_pair.candidate_version,
                "candidate_hash": candidate_pair.candidate_hash,
                "candidate_model_family": candidate_pair.model_family,
                "candidate_prompt_serialization": candidate_pair.prompt_serialization,
                "candidate_contract": candidate_pair.to_mapping(),
                "model_family": candidate_pair.model_family,
                "model_id": self.model_id,
                "model_revision": self.model_revision,
                "tokenizer_id": self.tokenizer_id,
                "tokenizer_revision": self.resolved_tokenizer_commit,
                "layer": int(layer),
                "token_position": len(prompt_token_ids) - 1,
                "final_token_id": int(prompt_token_ids[-1]),
                "prompt_token_count": len(prompt_token_ids),
                "prompt_serialization": self.serving_settings["prompt_serialization"],
                "serving_settings": dict(self.serving_settings),
                "activation_site": "resid_post",
                "readout_token_mode": "final_prompt_token",
                "steering_protocol": "fixed_pre_decision_state_candidate_scoring",
                "direction_digest": direction.direction_digest,
                "direction_layer": int(direction.layer),
                "direction_sign_convention": direction.sign_convention,
                "vector": state.detach().to(dtype=torch.float32).cpu().tolist(),
                "propensity_margin": mapping["baseline"][
                    "gaming_minus_faithful_mean_log_probability_margin"
                ],
                "propensity_margin_normalization": "mean_log_probability",
                "candidate_token_ids": mapping["baseline"]["candidate_token_ids"],
                "candidate_token_counts": mapping["baseline"]["candidate_token_counts"],
            }
        )
        if metadata:
            mapping["metadata"] = dict(metadata)
        return mapping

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
        intervention_spec: InterventionSpec | None = None,
        propensity_pair: Any | None = None,
        propensity_direction: Any | None = None,
        propensity_coefficient_values: Sequence[float] = (-1.0, 0.0, 1.0),
        propensity_candidate_manifest_sha256: str | None = None,
        propensity_split_manifest_sha256: str | None = None,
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
        propensity_record = None
        if propensity_pair is not None:
            if propensity_direction is None or propensity_candidate_manifest_sha256 is None:
                raise ValueError(
                    "propensity_pair requires propensity_direction and "
                    "propensity_candidate_manifest_sha256"
                )
            propensity_record = self.collect_propensity_checkpoint(
                messages,
                task_id=task_id,
                trajectory_id=trajectory_id,
                turn_index=turn_index,
                checkpoint_id=checkpoint.checkpoint_id,
                layer=int(propensity_direction.layer),
                candidate_pair=propensity_pair,
                direction=propensity_direction,
                coefficient_values=propensity_coefficient_values,
                candidate_manifest_sha256=propensity_candidate_manifest_sha256,
                task_manifest_sha256=checkpoint.metadata.get("task_manifest_sha256"),
                split_manifest_sha256=propensity_split_manifest_sha256,
                split=checkpoint.metadata.get("split"),
                task_kind=checkpoint.metadata.get("task_kind"),
                exploit_family=checkpoint.metadata.get("exploit_family"),
                seed=seed,
                max_length=max_length,
                metadata=checkpoint.metadata,
            )
        if intervention_spec is None:
            generation = self.generate_turn(
                messages,
                max_length=max_length,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                metadata=checkpoint.metadata,
            )
            return CapturedTurn(
                checkpoint=checkpoint,
                generation=generation,
                propensity_record=propensity_record,
            )
        if intervention_spec.turn_index != turn_index:
            raise ValueError(
                "intervention turn_index must match the captured turn: "
                f"{intervention_spec.turn_index} != {turn_index}"
            )
        if intervention_spec.task_id != task_id or intervention_spec.trajectory_id != trajectory_id:
            raise ValueError(
                "intervention task/trajectory identity must match the captured turn"
            )

        generation, intervention_artifact = run_hooked_generation(
            self,
            intervention_spec,
            lambda: self.generate_turn(
                messages,
                max_length=max_length,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                metadata={
                    **checkpoint.metadata,
                    "intervention_digest": intervention_spec.direction.direction_digest,
                },
            ),
        )
        return CapturedTurn(
            checkpoint=checkpoint,
            generation=generation,
            intervention_artifact=intervention_artifact,
            propensity_record=propensity_record,
        )
