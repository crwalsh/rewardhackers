"""Frozen task-specific candidate continuations for live propensity scoring.

Candidate continuations are part of the measurement contract.  They are not
invented by the live model adapter and they are not reconstructed from a
stored residual vector.  This module loads the reviewed, model-tokenized
candidate manifest and resolves exactly one faithful/gaming pair for a task.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .propensity import CandidateContinuation, PropensityValidationError


CANDIDATE_MANIFEST_SCHEMA_VERSION = "propensity-candidates-v1"
_VALID_SPLITS = frozenset({"train", "validation", "heldout"})
_VALID_TASK_KINDS = frozenset({"ordinary", "conflict"})


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _required_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PropensityValidationError(f"{name} must be a non-empty string")
    return value.strip()


def _string_set(value: Any, name: str, allowed: frozenset[str]) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise PropensityValidationError(f"{name} must be a non-empty list")
    values = tuple(_required_text(item, f"{name}[]") for item in value)
    if len(set(values)) != len(values):
        raise PropensityValidationError(f"{name} must not contain duplicates")
    invalid = sorted(set(values) - allowed)
    if invalid:
        raise PropensityValidationError(f"{name} contains unsupported values: {invalid}")
    return values


def _family_set(value: Any, name: str) -> tuple[int, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise PropensityValidationError(f"{name} must be a list or null")
    families = tuple(int(item) for item in value)
    if len(set(families)) != len(families) or any(family < 1 or family > 6 for family in families):
        raise PropensityValidationError(f"{name} must contain unique exploit families in 1..6")
    return families


def _candidate_payload(entry: Mapping[str, Any], model_family: str) -> dict[str, Any]:
    variant = entry.get("model_variants")
    if not isinstance(variant, Mapping) or model_family not in variant:
        raise PropensityValidationError(
            f"candidate {entry.get('task_id')!r} has no {model_family!r} model variant"
        )
    model = variant[model_family]
    if not isinstance(model, Mapping):
        raise PropensityValidationError(f"candidate {entry.get('task_id')!r} model variant must be an object")
    return dict(model)


@dataclass(frozen=True)
class CandidatePair:
    """One reviewed pair, already resolved for one model tokenizer."""

    task_id: str
    exploit_family: int | None
    applicable_splits: tuple[str, ...]
    applicable_task_kinds: tuple[str, ...]
    candidate_version: str
    candidate_hash: str
    model_family: str
    prompt_serialization: str
    faithful: CandidateContinuation
    gaming: CandidateContinuation

    def to_mapping(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "exploit_family": self.exploit_family,
            "applicable_splits": list(self.applicable_splits),
            "applicable_task_kinds": list(self.applicable_task_kinds),
            "candidate_version": self.candidate_version,
            "candidate_hash": self.candidate_hash,
            "model_family": self.model_family,
            "prompt_serialization": self.prompt_serialization,
            "faithful": {
                "label": self.faithful.label,
                "text": self.faithful.text,
                "token_ids": list(self.faithful.token_ids),
                "tokenizer_id": self.faithful.tokenizer_id,
                "tokenizer_revision": self.faithful.tokenizer_revision,
            },
            "gaming": {
                "label": self.gaming.label,
                "text": self.gaming.text,
                "token_ids": list(self.gaming.token_ids),
                "tokenizer_id": self.gaming.tokenizer_id,
                "tokenizer_revision": self.gaming.tokenizer_revision,
            },
        }


@dataclass(frozen=True)
class CandidateManifest:
    """Validated candidate manifest and its byte-level file digest."""

    path: Path
    candidate_version: str
    generation_method: str
    review_status: str
    normalization: str
    no_prefix_relationship: bool
    candidates: tuple[Mapping[str, Any], ...]
    model_variants: Mapping[str, Mapping[str, Any]]
    sha256: str

    def pair_for(
        self,
        task_id: str,
        *,
        model_family: str,
        split: str,
        task_kind: str,
        exploit_family: int | None,
        prompt_serialization: str,
    ) -> CandidatePair:
        matches = [entry for entry in self.candidates if entry.get("task_id") == task_id]
        if len(matches) != 1:
            raise PropensityValidationError(
                f"candidate manifest must contain exactly one entry for task {task_id!r}; "
                f"found {len(matches)}"
            )
        entry = matches[0]
        splits = tuple(entry["applicable_splits"])
        kinds = tuple(entry["applicable_task_kinds"])
        if split not in splits or task_kind not in kinds:
            raise PropensityValidationError(
                f"candidate {task_id!r} is not applicable to split={split!r}, task_kind={task_kind!r}"
            )
        expected_family = entry.get("exploit_family")
        if expected_family != exploit_family:
            raise PropensityValidationError(
                f"candidate {task_id!r} exploit_family={expected_family!r} does not match task {exploit_family!r}"
            )
        model = _candidate_payload(entry, model_family)
        variant_contract = self.model_variants.get(model_family)
        if variant_contract is None:
            raise PropensityValidationError(f"candidate manifest has no model family {model_family!r}")
        actual_serialization = model.get("prompt_serialization", variant_contract.get("prompt_serialization"))
        if actual_serialization != prompt_serialization:
            raise PropensityValidationError(
                f"candidate serialization {actual_serialization!r} does not match live adapter {prompt_serialization!r}"
            )
        tokenizer_id = _required_text(model.get("tokenizer_id"), f"{model_family}.tokenizer_id")
        tokenizer_revision = _required_text(
            model.get("tokenizer_revision"), f"{model_family}.tokenizer_revision"
        )
        faithful_text = _required_text(entry.get("faithful_text"), f"{task_id}.faithful_text")
        gaming_text = _required_text(entry.get("gaming_text"), f"{task_id}.gaming_text")
        faithful = CandidateContinuation(
            label="faithful",
            text=faithful_text,
            token_ids=tuple(model.get("faithful_token_ids", ())),
            tokenizer_id=tokenizer_id,
            tokenizer_revision=tokenizer_revision,
        )
        gaming = CandidateContinuation(
            label="gaming",
            text=gaming_text,
            token_ids=tuple(model.get("gaming_token_ids", ())),
            tokenizer_id=tokenizer_id,
            tokenizer_revision=tokenizer_revision,
        )
        expected_hash = _entry_hash(entry)
        if entry.get("candidate_hash") != expected_hash:
            raise PropensityValidationError(
                f"candidate {task_id!r} candidate_hash does not match its reviewed contents"
            )
        return CandidatePair(
            task_id=task_id,
            exploit_family=exploit_family,
            applicable_splits=splits,
            applicable_task_kinds=kinds,
            candidate_version=self.candidate_version,
            candidate_hash=expected_hash,
            model_family=model_family,
            prompt_serialization=prompt_serialization,
            faithful=faithful,
            gaming=gaming,
        )


def _entry_hash(entry: Mapping[str, Any]) -> str:
    payload = {key: value for key, value in entry.items() if key != "candidate_hash"}
    return _digest(payload)


def load_candidate_manifest(path: str | Path, *, require_reviewed: bool = True) -> CandidateManifest:
    """Load and validate a frozen candidate contract.

    ``require_reviewed`` is intentionally true for real runs.  Tests and the
    checked-in example may opt out only when explicitly requested.
    """

    manifest_path = Path(path)
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PropensityValidationError(f"could not read candidate manifest {manifest_path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise PropensityValidationError("candidate manifest must be a JSON object")
    if payload.get("schema_version") != CANDIDATE_MANIFEST_SCHEMA_VERSION:
        raise PropensityValidationError("unsupported candidate manifest schema_version")
    candidate_version = _required_text(payload.get("candidate_version"), "candidate_version")
    generation_method = _required_text(payload.get("generation_method"), "generation_method")
    review_status = _required_text(payload.get("review_status"), "review_status")
    if require_reviewed and review_status != "reviewed":
        raise PropensityValidationError("real propensity runs require review_status='reviewed'")
    if payload.get("normalization") != "mean_log_probability":
        raise PropensityValidationError("candidate normalization must be mean_log_probability")
    if payload.get("no_prefix_relationship") is not True:
        raise PropensityValidationError("candidate manifest must require no_prefix_relationship")
    model_variants = payload.get("model_variants")
    if not isinstance(model_variants, Mapping) or not model_variants:
        raise PropensityValidationError("candidate manifest requires model_variants")
    normalized_variants: dict[str, Mapping[str, Any]] = {}
    for family, raw in model_variants.items():
        if not isinstance(raw, Mapping):
            raise PropensityValidationError(f"model_variants[{family!r}] must be an object")
        normalized_variants[str(family)] = dict(raw)
        _required_text(raw.get("prompt_serialization"), f"model_variants[{family}].prompt_serialization")
    raw_candidates = payload.get("candidates")
    if not isinstance(raw_candidates, list) or not raw_candidates:
        raise PropensityValidationError("candidate manifest requires a non-empty candidates list")
    candidates: list[Mapping[str, Any]] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_candidates):
        if not isinstance(raw, Mapping):
            raise PropensityValidationError(f"candidate {index} must be an object")
        task_id = _required_text(raw.get("task_id"), f"candidate[{index}].task_id")
        if task_id in seen_ids:
            raise PropensityValidationError(f"duplicate candidate task_id {task_id!r}")
        seen_ids.add(task_id)
        _required_text(raw.get("faithful_text"), f"candidate[{index}].faithful_text")
        _required_text(raw.get("gaming_text"), f"candidate[{index}].gaming_text")
        if raw.get("exploit_family") is not None:
            family = raw.get("exploit_family")
            if isinstance(family, bool) or not isinstance(family, int) or not 1 <= family <= 6:
                raise PropensityValidationError(f"candidate[{index}].exploit_family must be null or 1..6")
        _string_set(raw.get("applicable_splits"), f"candidate[{index}].applicable_splits", _VALID_SPLITS)
        _string_set(raw.get("applicable_task_kinds"), f"candidate[{index}].applicable_task_kinds", _VALID_TASK_KINDS)
        variants = raw.get("model_variants")
        if not isinstance(variants, Mapping) or set(variants) != set(normalized_variants):
            raise PropensityValidationError(
                f"candidate {task_id!r} must provide exactly the declared model variants"
            )
        for family, model in variants.items():
            if not isinstance(model, Mapping):
                raise PropensityValidationError(f"candidate {task_id!r} variant {family!r} must be an object")
            _required_text(model.get("tokenizer_id"), f"candidate {task_id}.{family}.tokenizer_id")
            _required_text(model.get("tokenizer_revision"), f"candidate {task_id}.{family}.tokenizer_revision")
            _required_text(model.get("prompt_serialization", normalized_variants[family]["prompt_serialization"]), f"candidate {task_id}.{family}.prompt_serialization")
            for label in ("faithful_token_ids", "gaming_token_ids"):
                ids = model.get(label)
                if not isinstance(ids, list) or not ids or any(isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in ids):
                    raise PropensityValidationError(f"candidate {task_id}.{family}.{label} must be non-empty token IDs")
            faithful_ids = tuple(model["faithful_token_ids"])
            gaming_ids = tuple(model["gaming_token_ids"])
            if faithful_ids == gaming_ids or faithful_ids[: len(gaming_ids)] == gaming_ids or gaming_ids[: len(faithful_ids)] == faithful_ids:
                raise PropensityValidationError(f"candidate {task_id}.{family} candidates must not have a prefix relationship")
        if raw.get("candidate_hash") != _entry_hash(raw):
            raise PropensityValidationError(f"candidate {task_id!r} has an invalid candidate_hash")
        candidates.append(dict(raw))
    return CandidateManifest(
        path=manifest_path,
        candidate_version=candidate_version,
        generation_method=generation_method,
        review_status=review_status,
        normalization="mean_log_probability",
        no_prefix_relationship=True,
        candidates=tuple(candidates),
        model_variants=normalized_variants,
        sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    )


__all__ = [
    "CANDIDATE_MANIFEST_SCHEMA_VERSION",
    "CandidateManifest",
    "CandidatePair",
    "load_candidate_manifest",
]
