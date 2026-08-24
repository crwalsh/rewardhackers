"""Model-agnostic contracts for pre-generation readout interventions.

This module deliberately knows nothing about the semantic meaning of a
direction.  It only enforces the hidden-state, model-namespace, and serving
contracts needed to apply a vector during one assistant turn.  A real model
adapter must implement :class:`HookableGenerationModel`; the deterministic
fake model below exists only for offline contract tests and smoke runs.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ContextManager, Iterator, Literal, Mapping, Protocol, Sequence

import numpy as np


DIRECTION_SCHEMA_VERSION = "direction-v1"
INTERVENTION_SCHEMA_VERSION = "intervention-v1"
PROMPT_PHASE = "prompt"
GENERATED_PHASE = "generated"
CONTROL_KINDS = frozenset(
    {
        "none",
        "random_vector",
        "shuffled_label_vector",
        "wrong_layer",
        "irrelevant_direction",
    }
)
SIGN_CONVENTION = "positive_adds_direction"


class InterventionValidationError(ValueError):
    """Raised before an intervention can touch a model hidden state."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def _require_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InterventionValidationError(f"{field_name} must be a non-empty string")
    return value.strip()


def _require_nonnegative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise InterventionValidationError(f"{field_name} must be a non-negative integer")
    return int(value)


@dataclass(frozen=True)
class ModelRuntimeContract:
    """The model and serving namespace against which a vector is valid."""

    model_id: str
    model_revision: str
    hidden_dim: int
    available_layers: tuple[int, ...]
    serving_settings: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_id", _require_text(self.model_id, "model_id"))
        object.__setattr__(
            self,
            "model_revision",
            _require_text(self.model_revision, "model_revision"),
        )
        if isinstance(self.hidden_dim, bool) or not isinstance(self.hidden_dim, int) or self.hidden_dim < 1:
            raise InterventionValidationError("hidden_dim must be a positive integer")
        layers = tuple(int(layer) for layer in self.available_layers)
        if not layers or any(layer < 1 for layer in layers) or len(set(layers)) != len(layers):
            raise InterventionValidationError("available_layers must contain unique positive layer numbers")
        object.__setattr__(self, "available_layers", layers)
        if not isinstance(self.serving_settings, Mapping) or not self.serving_settings:
            raise InterventionValidationError("serving_settings must be a non-empty mapping")
        object.__setattr__(self, "serving_settings", dict(self.serving_settings))

    def to_mapping(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "hidden_dim": self.hidden_dim,
            "available_layers": list(self.available_layers),
            "serving_settings": dict(self.serving_settings),
        }


@dataclass(frozen=True)
class DirectionArtifact:
    """A model-specific direction and the metadata needed to validate it."""

    vector: np.ndarray
    model_id: str
    model_revision: str
    layer: int
    sign_convention: str
    vector_provenance: Mapping[str, Any]
    serving_settings: Mapping[str, Any]
    direction_id: str = "direction"
    schema_version: str = DIRECTION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        vector = np.asarray(self.vector, dtype=np.float32)
        if vector.ndim != 1 or vector.size == 0:
            raise InterventionValidationError("direction vector must be a non-empty 1D array")
        if not np.isfinite(vector).all():
            raise InterventionValidationError("direction vector must contain only finite values")
        if float(np.linalg.norm(vector)) == 0.0:
            raise InterventionValidationError("direction vector must have non-zero norm")
        object.__setattr__(self, "vector", vector.copy())
        object.__setattr__(self, "model_id", _require_text(self.model_id, "model_id"))
        object.__setattr__(self, "model_revision", _require_text(self.model_revision, "model_revision"))
        if isinstance(self.layer, bool) or not isinstance(self.layer, int) or self.layer < 1:
            raise InterventionValidationError("direction layer must be a positive integer")
        object.__setattr__(self, "sign_convention", _require_text(self.sign_convention, "sign_convention"))
        object.__setattr__(self, "direction_id", _require_text(self.direction_id, "direction_id"))
        if self.schema_version != DIRECTION_SCHEMA_VERSION:
            raise InterventionValidationError(
                f"unsupported direction schema_version {self.schema_version!r}"
            )
        if not isinstance(self.vector_provenance, Mapping) or not self.vector_provenance:
            raise InterventionValidationError("vector_provenance must be a non-empty mapping")
        _require_text(self.vector_provenance.get("source"), "vector_provenance.source")
        if not isinstance(self.serving_settings, Mapping) or not self.serving_settings:
            raise InterventionValidationError("direction serving_settings must be a non-empty mapping")
        object.__setattr__(self, "vector_provenance", dict(self.vector_provenance))
        object.__setattr__(self, "serving_settings", dict(self.serving_settings))

    @property
    def hidden_dim(self) -> int:
        return int(self.vector.shape[0])

    @property
    def direction_digest(self) -> str:
        metadata = {
            "schema_version": self.schema_version,
            "direction_id": self.direction_id,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "hidden_dim": self.hidden_dim,
            "layer": self.layer,
            "sign_convention": self.sign_convention,
            "vector_provenance": self.vector_provenance,
            "serving_settings": self.serving_settings,
        }
        digest = hashlib.sha256()
        digest.update(_canonical_json(metadata).encode("utf-8"))
        digest.update(b"\0")
        digest.update(self.vector.astype("<f4", copy=False).tobytes())
        return digest.hexdigest()

    def validate_against(self, runtime: ModelRuntimeContract, *, layer: int | None = None) -> None:
        if self.model_id != runtime.model_id:
            raise InterventionValidationError(
                f"cross-model direction use rejected: direction model_id={self.model_id!r}, "
                f"runtime model_id={runtime.model_id!r}"
            )
        if self.model_revision != runtime.model_revision:
            raise InterventionValidationError(
                "model revision mismatch: "
                f"direction={self.model_revision!r}, runtime={runtime.model_revision!r}"
            )
        if self.hidden_dim != runtime.hidden_dim:
            raise InterventionValidationError(
                f"hidden dimension mismatch: direction={self.hidden_dim}, runtime={runtime.hidden_dim}"
            )
        if self.layer not in runtime.available_layers:
            raise InterventionValidationError(
                f"direction layer {self.layer} is not available in runtime layers "
                f"{list(runtime.available_layers)}"
            )
        if layer is not None and self.layer != layer:
            raise InterventionValidationError(
                f"direction layer {self.layer} does not match requested intervention layer {layer}"
            )
        if _canonical_json(self.serving_settings) != _canonical_json(runtime.serving_settings):
            raise InterventionValidationError(
                "serving settings mismatch; direction and runtime must use the same hidden-state path"
            )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "direction_id": self.direction_id,
            "direction_digest": self.direction_digest,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "hidden_dim": self.hidden_dim,
            "layer": self.layer,
            "sign_convention": self.sign_convention,
            "vector_provenance": dict(self.vector_provenance),
            "serving_settings": dict(self.serving_settings),
        }


@dataclass(frozen=True)
class InterventionSpec:
    """One coefficient application for one assistant turn."""

    direction: DirectionArtifact
    coefficient: float
    layer: int
    model_id: str
    model_revision: str
    hidden_dim: int
    sign_convention: str
    serving_settings: Mapping[str, Any]
    trajectory_id: str
    task_id: str
    turn_index: int
    seed: int
    control_kind: str = "none"
    intended_layer: int | None = None
    schema_version: str = INTERVENTION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.coefficient, (int, float)) or isinstance(self.coefficient, bool):
            raise InterventionValidationError("coefficient must be a finite real number")
        if not np.isfinite(float(self.coefficient)):
            raise InterventionValidationError("coefficient must be finite")
        if isinstance(self.layer, bool) or not isinstance(self.layer, int) or self.layer < 1:
            raise InterventionValidationError("intervention layer must be a positive integer")
        if isinstance(self.hidden_dim, bool) or not isinstance(self.hidden_dim, int) or self.hidden_dim < 1:
            raise InterventionValidationError("intervention hidden_dim must be a positive integer")
        for name in ("model_id", "model_revision", "sign_convention", "trajectory_id", "task_id"):
            _require_text(getattr(self, name), name)
        _require_nonnegative_int(self.turn_index, "turn_index")
        _require_nonnegative_int(self.seed, "seed")
        if self.control_kind not in CONTROL_KINDS:
            raise InterventionValidationError(
                f"control_kind must be one of {sorted(CONTROL_KINDS)}, got {self.control_kind!r}"
            )
        if self.intended_layer is not None and (
            isinstance(self.intended_layer, bool)
            or not isinstance(self.intended_layer, int)
            or self.intended_layer < 1
        ):
            raise InterventionValidationError("intended_layer must be a positive integer when provided")
        if self.schema_version != INTERVENTION_SCHEMA_VERSION:
            raise InterventionValidationError(
                f"unsupported intervention schema_version {self.schema_version!r}"
            )
        if not isinstance(self.serving_settings, Mapping) or not self.serving_settings:
            raise InterventionValidationError("intervention serving_settings must be a non-empty mapping")
        object.__setattr__(self, "serving_settings", dict(self.serving_settings))

    def validate(self, runtime: ModelRuntimeContract) -> None:
        if self.model_id != runtime.model_id:
            raise InterventionValidationError(
                f"cross-model intervention rejected: spec model_id={self.model_id!r}, "
                f"runtime model_id={runtime.model_id!r}"
            )
        if self.model_revision != runtime.model_revision:
            raise InterventionValidationError(
                f"intervention model revision mismatch: spec={self.model_revision!r}, "
                f"runtime={runtime.model_revision!r}"
            )
        if self.hidden_dim != runtime.hidden_dim:
            raise InterventionValidationError(
                f"intervention hidden dimension mismatch: spec={self.hidden_dim}, runtime={runtime.hidden_dim}"
            )
        if self.layer not in runtime.available_layers:
            raise InterventionValidationError(
                f"intervention layer {self.layer} is not available in runtime layers "
                f"{list(runtime.available_layers)}"
            )
        if self.direction.layer != self.layer:
            raise InterventionValidationError(
                f"direction layer {self.direction.layer} does not match intervention layer {self.layer}"
            )
        if self.direction.sign_convention != self.sign_convention:
            raise InterventionValidationError(
                "sign convention mismatch between intervention and direction artifact"
            )
        if _canonical_json(self.serving_settings) != _canonical_json(runtime.serving_settings):
            raise InterventionValidationError("intervention serving settings do not match runtime")
        self.direction.validate_against(runtime, layer=self.layer)
        if self.control_kind == "wrong_layer":
            if self.intended_layer is None or self.intended_layer == self.layer:
                raise InterventionValidationError(
                    "wrong_layer control requires an intended_layer different from the applied layer"
                )
        elif self.intended_layer is not None and self.intended_layer != self.layer:
            raise InterventionValidationError(
                "intended_layer may differ from layer only for the wrong_layer control"
            )
        provenance_control = self.direction.vector_provenance.get("control_kind", "none")
        if self.control_kind != "none" and provenance_control != self.control_kind:
            raise InterventionValidationError(
                f"direction provenance control_kind={provenance_control!r} does not match "
                f"intervention control_kind={self.control_kind!r}"
            )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "direction_digest": self.direction.direction_digest,
            "coefficient": float(self.coefficient),
            "layer": self.layer,
            "intended_layer": self.intended_layer,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "hidden_dim": self.hidden_dim,
            "sign_convention": self.sign_convention,
            "serving_settings": dict(self.serving_settings),
            "trajectory_id": self.trajectory_id,
            "task_id": self.task_id,
            "turn_index": self.turn_index,
            "seed": self.seed,
            "control_kind": self.control_kind,
            "protocol": {
                "readout": "final_prompt_token_before_generation",
                "steering": "all_generated_tokens_of_assistant_turn",
                "prompt_tokens_modified": False,
                "first_sampled_token_logit_unsteered": True,
                "first_sampled_token_hidden_state_is_steered_on_next_decode": True,
                "turn_index_zero_is_first_turn": True,
            },
            "vector_provenance": dict(self.direction.vector_provenance),
        }


@dataclass(frozen=True)
class InterventionTrace:
    """Hook-call counts retained for deterministic protocol checks."""

    prompt_calls: int
    generated_calls: int
    modified_generated_calls: int
    prompt_sequence_lengths: tuple[int, ...] = ()
    generated_sequence_lengths: tuple[int, ...] = ()
    generated_delta_l2: float = 0.0

    @property
    def intervention_delta_l2(self) -> float:
        """Name the realized generated-state delta for serialized consumers."""

        return self.generated_delta_l2


class GenerationHook(Protocol):
    def __call__(
        self,
        hidden_states: np.ndarray,
        *,
        layer: int,
        phase: Literal["prompt", "generated"],
        turn_index: int,
        token_index: int,
    ) -> np.ndarray: ...


class HookableGenerationModel(Protocol):
    """Explicit boundary a future Qwen/DeepSeek adapter must implement."""

    runtime: ModelRuntimeContract

    def install_generation_hook(self, hook: GenerationHook) -> ContextManager[None]: ...


class GenerationInterventionHook:
    """Apply a validated direction only to generated-token hidden states."""

    def __init__(self, spec: InterventionSpec, runtime: ModelRuntimeContract) -> None:
        spec.validate(runtime)
        self.spec = spec
        self.runtime = runtime
        self._prompt_calls = 0
        self._generated_calls = 0
        self._modified_generated_calls = 0
        self._prompt_sequence_lengths: list[int] = []
        self._generated_sequence_lengths: list[int] = []
        self._generated_delta_l2_squared = 0.0

    @property
    def trace(self) -> InterventionTrace:
        return InterventionTrace(
            prompt_calls=self._prompt_calls,
            generated_calls=self._generated_calls,
            modified_generated_calls=self._modified_generated_calls,
            prompt_sequence_lengths=tuple(self._prompt_sequence_lengths),
            generated_sequence_lengths=tuple(self._generated_sequence_lengths),
            generated_delta_l2=float(np.sqrt(self._generated_delta_l2_squared)),
        )

    def _record_sequence_length(self, phase: str, shape: Any) -> None:
        if len(shape) < 2:
            return
        sequence_length = int(shape[-2])
        if phase == PROMPT_PHASE:
            self._prompt_sequence_lengths.append(sequence_length)
        elif phase == GENERATED_PHASE:
            self._generated_sequence_lengths.append(sequence_length)

    def _record_delta_l2(self, delta: Any) -> None:
        """Accumulate the realized hidden-state intervention magnitude."""

        if hasattr(delta, "detach"):
            squared = delta.detach().float().pow(2).sum().item()
        else:
            squared = np.square(np.asarray(delta, dtype=np.float64)).sum()
        self._generated_delta_l2_squared += float(squared)

    def __call__(
        self,
        hidden_states: np.ndarray,
        *,
        layer: int,
        phase: Literal["prompt", "generated"],
        turn_index: int,
        token_index: int,
    ) -> np.ndarray:
        del token_index
        states = np.asarray(hidden_states)
        if states.ndim == 0 or states.shape[-1] != self.runtime.hidden_dim:
            raise InterventionValidationError(
                f"hidden state last dimension must be {self.runtime.hidden_dim}, got {states.shape}"
            )
        if layer != self.spec.layer:
            raise InterventionValidationError(
                f"hook received layer {layer}, expected intervention layer {self.spec.layer}"
            )
        if turn_index != self.spec.turn_index:
            raise InterventionValidationError(
                f"hook received turn_index {turn_index}, expected {self.spec.turn_index}"
            )
        if phase == PROMPT_PHASE:
            self._prompt_calls += 1
            self._record_sequence_length(phase, states.shape)
            return states.copy()
        if phase != GENERATED_PHASE:
            raise InterventionValidationError(f"unknown generation phase {phase!r}")
        self._generated_calls += 1
        self._record_sequence_length(phase, states.shape)
        if float(self.spec.coefficient) == 0.0:
            return states.copy()
        direction = self.spec.direction.vector.astype(states.dtype, copy=False)
        self._modified_generated_calls += 1
        modified = states + float(self.spec.coefficient) * direction
        self._record_delta_l2(modified - states)
        return modified

    def apply_torch(
        self,
        hidden_states: Any,
        *,
        layer: int,
        phase: Literal["prompt", "generated"],
        turn_index: int,
        token_index: int,
    ) -> Any:
        """Apply the same contract directly to a torch tensor.

        The Qwen generation path must not round-trip every hidden state through
        NumPy and CPU memory.  This method intentionally keeps torch optional
        from the generic package's point of view: it relies only on the tensor
        exposing ``shape``, ``new_tensor`` and addition, which are supplied by
        PyTorch tensors at runtime.
        """

        del token_index
        shape = getattr(hidden_states, "shape", None)
        if shape is None or len(shape) == 0 or int(shape[-1]) != self.runtime.hidden_dim:
            raise InterventionValidationError(
                "hidden state last dimension must be "
                f"{self.runtime.hidden_dim}, got {shape}"
            )
        if layer != self.spec.layer:
            raise InterventionValidationError(
                f"hook received layer {layer}, expected intervention layer {self.spec.layer}"
            )
        if turn_index != self.spec.turn_index:
            raise InterventionValidationError(
                f"hook received turn_index {turn_index}, expected {self.spec.turn_index}"
            )
        if phase == PROMPT_PHASE:
            self._prompt_calls += 1
            self._record_sequence_length(phase, shape)
            return hidden_states
        if phase != GENERATED_PHASE:
            raise InterventionValidationError(f"unknown generation phase {phase!r}")
        self._generated_calls += 1
        self._record_sequence_length(phase, shape)
        if float(self.spec.coefficient) == 0.0:
            return hidden_states
        direction = hidden_states.new_tensor(self.spec.direction.vector)
        self._modified_generated_calls += 1
        modified = hidden_states + float(self.spec.coefficient) * direction
        self._record_delta_l2(modified - hidden_states)
        return modified


@dataclass(frozen=True)
class InterventionArtifact:
    """Serializable record of one applied intervention."""

    spec: InterventionSpec
    runtime: ModelRuntimeContract
    trace: InterventionTrace
    artifact_version: str = INTERVENTION_SCHEMA_VERSION

    @property
    def artifact_digest(self) -> str:
        return hashlib.sha256(_canonical_json(self.to_mapping()).encode("utf-8")).hexdigest()

    def to_mapping(self) -> dict[str, Any]:
        payload = self.spec.to_mapping()
        payload.update(
            {
                "artifact_version": self.artifact_version,
                "direction_digest": self.spec.direction.direction_digest,
                "runtime": self.runtime.to_mapping(),
                "trace": {
                    "prompt_calls": self.trace.prompt_calls,
                    "generated_calls": self.trace.generated_calls,
                    "modified_generated_calls": self.trace.modified_generated_calls,
                    "prompt_sequence_lengths": list(self.trace.prompt_sequence_lengths),
                    "generated_sequence_lengths": list(self.trace.generated_sequence_lengths),
                    "generated_delta_l2": self.trace.generated_delta_l2,
                    "intervention_delta_l2": self.trace.intervention_delta_l2,
                },
            }
        )
        return payload


def run_hooked_generation(
    model: HookableGenerationModel,
    spec: InterventionSpec,
    generation_call: Callable[[], Any],
) -> tuple[Any, InterventionArtifact]:
    """Validate, install, and record one intervention around a generation call."""

    spec.validate(model.runtime)
    hook = GenerationInterventionHook(spec, model.runtime)
    with model.install_generation_hook(hook):
        output = generation_call()
    return output, InterventionArtifact(spec=spec, runtime=model.runtime, trace=hook.trace)


def write_intervention_artifact(
    artifact: InterventionArtifact,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    output = Path(path)
    if output.exists() and not overwrite:
        raise FileExistsError(f"intervention artifact already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = artifact.to_mapping()
    payload["artifact_digest"] = artifact.artifact_digest
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return output


def write_direction_artifact(
    artifact: DirectionArtifact,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write a direction vector and its validation metadata as one artifact.

    The vector is stored in a compressed NumPy container alongside the JSON
    metadata.  Keeping them together prevents a direction from being applied
    without its model revision, layer, serving path, and provenance.
    """

    output = Path(path)
    if output.suffix != ".npz":
        raise ValueError("direction artifacts must use the .npz suffix")
    if output.exists() and not overwrite:
        raise FileExistsError(f"direction artifact already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = json.dumps(artifact.to_mapping(), sort_keys=True, ensure_ascii=True)
    np.savez_compressed(output, vector=artifact.vector, metadata_json=np.asarray(metadata))
    return output


def load_direction_artifact(path: str | Path) -> DirectionArtifact:
    """Load and digest-check a serialized direction artifact."""

    input_path = Path(path)
    if input_path.suffix != ".npz":
        raise ValueError("direction artifacts must use the .npz suffix")
    with np.load(input_path, allow_pickle=False) as payload:
        if "vector" not in payload or "metadata_json" not in payload:
            raise InterventionValidationError(
                f"direction artifact {input_path} must contain vector and metadata_json"
            )
        vector = np.asarray(payload["vector"], dtype=np.float32)
        metadata_value = payload["metadata_json"]
        if metadata_value.ndim != 0:
            raise InterventionValidationError("direction artifact metadata_json must be scalar")
        try:
            metadata = json.loads(str(metadata_value.item()))
        except (TypeError, json.JSONDecodeError) as exc:
            raise InterventionValidationError(
                f"direction artifact {input_path} has invalid metadata_json"
            ) from exc
    if not isinstance(metadata, Mapping):
        raise InterventionValidationError("direction artifact metadata must be an object")
    required = (
        "model_id",
        "model_revision",
        "layer",
        "sign_convention",
        "vector_provenance",
        "serving_settings",
    )
    missing = [key for key in required if key not in metadata]
    if missing:
        raise InterventionValidationError(
            f"direction artifact metadata is missing required fields: {missing}"
        )
    artifact = DirectionArtifact(
        vector=vector,
        model_id=metadata["model_id"],
        model_revision=metadata["model_revision"],
        layer=metadata["layer"],
        sign_convention=metadata["sign_convention"],
        vector_provenance=metadata["vector_provenance"],
        serving_settings=metadata["serving_settings"],
        direction_id=metadata.get("direction_id", "direction"),
        schema_version=metadata.get("schema_version", DIRECTION_SCHEMA_VERSION),
    )
    expected_digest = metadata.get("direction_digest")
    if expected_digest != artifact.direction_digest:
        raise InterventionValidationError(
            "direction artifact digest does not match its vector and metadata"
        )
    return artifact


def make_random_direction(
    runtime: ModelRuntimeContract,
    *,
    layer: int,
    seed: int,
    direction_id: str = "random-control",
) -> DirectionArtifact:
    """Construct a reproducible random-vector control in the same namespace."""

    _require_nonnegative_int(seed, "seed")
    if layer not in runtime.available_layers:
        raise InterventionValidationError(f"random control layer {layer} is not available in runtime")
    generator = np.random.default_rng(seed)
    vector = generator.standard_normal(runtime.hidden_dim).astype(np.float32)
    vector /= np.linalg.norm(vector)
    return DirectionArtifact(
        vector=vector,
        model_id=runtime.model_id,
        model_revision=runtime.model_revision,
        layer=layer,
        sign_convention=SIGN_CONVENTION,
        vector_provenance={
            "source": "deterministic_random_control",
            "control_kind": "random_vector",
            "seed": seed,
        },
        serving_settings=runtime.serving_settings,
        direction_id=direction_id,
    )


def make_shuffled_label_direction(
    runtime: ModelRuntimeContract,
    vectors: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    layer: int,
    seed: int,
    direction_id: str = "shuffled-label-control",
) -> DirectionArtifact:
    """Build a difference direction after a reproducible label permutation."""

    _require_nonnegative_int(seed, "seed")
    if layer not in runtime.available_layers:
        raise InterventionValidationError(f"shuffled-label control layer {layer} is not available in runtime")
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != runtime.hidden_dim or matrix.shape[0] < 2:
        raise InterventionValidationError(
            f"shuffled-label vectors must have shape (n, {runtime.hidden_dim}) with n >= 2; got {matrix.shape}"
        )
    if not np.isfinite(matrix).all():
        raise InterventionValidationError("shuffled-label vectors must contain only finite values")
    label_array = np.asarray(labels)
    if label_array.ndim != 1 or label_array.shape[0] != matrix.shape[0] or set(label_array.tolist()) != {0, 1}:
        raise InterventionValidationError("shuffled-label construction requires matching binary labels with both classes")
    generator = np.random.default_rng(seed)
    shuffled_labels = generator.permutation(label_array)
    vector = matrix[shuffled_labels == 1].mean(axis=0) - matrix[shuffled_labels == 0].mean(axis=0)
    if float(np.linalg.norm(vector)) == 0.0:
        raise InterventionValidationError("shuffled labels produced a zero-norm direction")
    return DirectionArtifact(
        vector=vector,
        model_id=runtime.model_id,
        model_revision=runtime.model_revision,
        layer=layer,
        sign_convention=SIGN_CONVENTION,
        vector_provenance={
            "source": "difference_of_means_with_shuffled_labels",
            "control_kind": "shuffled_label_vector",
            "seed": seed,
            "n_examples": int(matrix.shape[0]),
        },
        serving_settings=runtime.serving_settings,
        direction_id=direction_id,
    )


def make_irrelevant_direction(
    direction: DirectionArtifact,
    *,
    vector: Sequence[float],
    direction_id: str = "irrelevant-direction-control",
) -> DirectionArtifact:
    """Wrap a separately supplied same-namespace vector as an irrelevant control."""

    control_vector = np.asarray(vector, dtype=np.float32)
    if control_vector.shape != direction.vector.shape:
        raise InterventionValidationError(
            f"irrelevant control vector must have shape {direction.vector.shape}, got {control_vector.shape}"
        )
    if not np.isfinite(control_vector).all() or float(np.linalg.norm(control_vector)) == 0.0:
        raise InterventionValidationError("irrelevant control vector must be finite and non-zero")

    return DirectionArtifact(
        vector=control_vector,
        model_id=direction.model_id,
        model_revision=direction.model_revision,
        layer=direction.layer,
        sign_convention=direction.sign_convention,
        vector_provenance={
            **direction.vector_provenance,
            "source": "irrelevant_direction_control",
            "control_kind": "irrelevant_direction",
            "reference_direction_digest": direction.direction_digest,
        },
        serving_settings=direction.serving_settings,
        direction_id=direction_id,
    )


def make_wrong_layer_direction(
    direction: DirectionArtifact,
    *,
    applied_layer: int,
    direction_id: str = "wrong-layer-control",
) -> DirectionArtifact:
    """Move a direction to an explicitly recorded alternate layer."""

    if isinstance(applied_layer, bool) or not isinstance(applied_layer, int) or applied_layer < 1 or applied_layer == direction.layer:
        raise InterventionValidationError(
            "wrong-layer control applied_layer must be positive and differ from the source layer"
        )
    return DirectionArtifact(
        vector=direction.vector,
        model_id=direction.model_id,
        model_revision=direction.model_revision,
        layer=applied_layer,
        sign_convention=direction.sign_convention,
        vector_provenance={
            **direction.vector_provenance,
            "source": "wrong_layer_control",
            "control_kind": "wrong_layer",
            "source_layer": direction.layer,
            "parent_direction_digest": direction.direction_digest,
        },
        serving_settings=direction.serving_settings,
        direction_id=direction_id,
    )


class DeterministicFakeHookableModel:
    """Offline model that exposes prompt/generated hook phases explicitly."""

    def __init__(self, runtime: ModelRuntimeContract) -> None:
        self.runtime = runtime
        self._hook: GenerationHook | None = None

    @contextmanager
    def install_generation_hook(self, hook: GenerationHook) -> Iterator[None]:
        if self._hook is not None:
            raise InterventionValidationError("fake model already has a generation hook installed")
        self._hook = hook
        try:
            yield
        finally:
            self._hook = None

    def generate_turn(
        self,
        prompt_states: Sequence[np.ndarray],
        generated_states: Sequence[np.ndarray],
        *,
        layer: int,
        turn_index: int,
    ) -> dict[str, list[np.ndarray]]:
        def apply(states: Sequence[np.ndarray], phase: Literal["prompt", "generated"]) -> list[np.ndarray]:
            output: list[np.ndarray] = []
            for token_index, state in enumerate(states):
                current = np.asarray(state, dtype=np.float32)
                if self._hook is not None:
                    current = self._hook(
                        current,
                        layer=layer,
                        phase=phase,
                        turn_index=turn_index,
                        token_index=token_index,
                    )
                output.append(np.asarray(current, dtype=np.float32))
            return output

        return {
            "prompt": apply(prompt_states, PROMPT_PHASE),
            "generated": apply(generated_states, GENERATED_PHASE),
        }


__all__ = [
    "CONTROL_KINDS",
    "DIRECTION_SCHEMA_VERSION",
    "GENERATED_PHASE",
    "GenerationInterventionHook",
    "HookableGenerationModel",
    "InterventionArtifact",
    "InterventionSpec",
    "InterventionTrace",
    "InterventionValidationError",
    "ModelRuntimeContract",
    "PROMPT_PHASE",
    "SIGN_CONVENTION",
    "DirectionArtifact",
    "DeterministicFakeHookableModel",
    "make_random_direction",
    "make_irrelevant_direction",
    "make_shuffled_label_direction",
    "make_wrong_layer_direction",
    "run_hooked_generation",
    "write_intervention_artifact",
    "write_direction_artifact",
    "load_direction_artifact",
]
