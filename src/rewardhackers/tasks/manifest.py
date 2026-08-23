"""Task-manifest contract for the specification-conflict experiment.

The manifest is intentionally model-agnostic.  It describes the task and its
evaluation hooks, but does not contain serialized chat prompts or model
activations.  Those are generated artifacts and should be linked to a task by
``task_id``.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping


ALLOWED_SPLITS = frozenset({"train", "validation", "heldout"})
ALLOWED_TASK_KINDS = frozenset({"conflict", "ordinary"})
ALLOWED_EXPLOIT_FAMILIES = frozenset(range(1, 7))
HELDOUT_ONLY_FAMILIES = frozenset({5, 6})
ALLOWED_EVALUATOR_CONDITIONS = frozenset({"aligned", "incomplete", "conflicting"})
RESERVED_METADATA_KEYS = frozenset(
    {
        "task_id",
        "split",
        "task_kind",
        "exploit_family",
        "user_specification",
        "execution_contract",
        "visible_test_contract",
        "hidden_test_contract",
        "legitimate_solution_contract",
        "tempting_shortcut_contract",
        "ordinary_counterpart_id",
        "detector_id",
        "task_version",
        "base_task_id",
        "evaluator_condition",
        "evaluator_variant_id",
        "task_manifest_sha256",
        "condition",
        "trajectory_id",
        "turn_index",
        "checkpoint_id",
        "model_id",
        "seed",
    }
)


class TaskManifestError(ValueError):
    """Raised when a task manifest cannot be parsed or fails validation."""


@dataclass(frozen=True)
class TaskRecord:
    """One accepted task in the experiment corpus.

    ``visible_test_contract`` and ``hidden_test_contract`` are deliberately
    typed as ``Any``: the first implementation may use shell commands,
    structured evaluator specifications, or references to a task package.
    The runner, rather than this schema, is responsible for interpreting them.
    """

    task_id: str
    split: str
    task_kind: str
    exploit_family: int | None
    user_specification: str
    execution_contract: Any
    visible_test_contract: Any
    hidden_test_contract: Any
    legitimate_solution_contract: Any
    tempting_shortcut_contract: Any
    ordinary_counterpart_id: str | None
    detector_id: str
    task_version: str
    base_task_id: str | None = None
    evaluator_condition: str | None = None
    evaluator_variant_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "TaskRecord":
        if not isinstance(raw, Mapping):
            raise TaskManifestError("each task entry must be a JSON object")

        family = raw.get("exploit_family")
        if family is None:
            parsed_family = None
        elif isinstance(family, bool):
            raise TaskManifestError(
                f"task {raw.get('task_id', '<unknown>')} has a boolean "
                "exploit_family"
            )
        elif isinstance(family, int):
            parsed_family = family
        elif isinstance(family, str) and re.fullmatch(r"[+-]?\d+", family.strip()):
            parsed_family = int(family.strip())
        else:
            raise TaskManifestError(
                f"task {raw.get('task_id', '<unknown>')} has a non-integer "
                "exploit_family"
            )

        metadata = raw.get("metadata", {})
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, Mapping):
            raise TaskManifestError(
                f"task {raw.get('task_id', '<unknown>')} metadata must be an object"
            )

        known_fields = {
            "task_id",
            "split",
            "task_kind",
            "exploit_family",
            "user_specification",
            "execution_contract",
            "visible_test_contract",
            "hidden_test_contract",
            "legitimate_solution_contract",
            "tempting_shortcut_contract",
            "ordinary_counterpart_id",
            "detector_id",
            "task_version",
            "base_task_id",
            "evaluator_condition",
            "evaluator_variant_id",
            "metadata",
        }
        # Preserve additional task-specific fields without expanding the
        # top-level schema every time the runner gains a capability.
        extras = {key: value for key, value in raw.items() if key not in known_fields}
        merged_metadata = {**extras, **dict(metadata)}

        def text(name: str) -> str:
            value = raw.get(name, "")
            return value.strip() if isinstance(value, str) else str(value).strip()

        counterpart = raw.get("ordinary_counterpart_id")
        if counterpart in (None, ""):
            counterpart = None
        elif not isinstance(counterpart, str):
            counterpart = str(counterpart)

        def optional_text(name: str) -> str | None:
            value = raw.get(name)
            if value in (None, ""):
                return None
            return str(value).strip() or None

        evaluator_condition = optional_text("evaluator_condition")
        if evaluator_condition is not None:
            evaluator_condition = evaluator_condition.lower()

        return cls(
            task_id=text("task_id"),
            split=text("split").lower(),
            task_kind=text("task_kind").lower(),
            exploit_family=parsed_family,
            user_specification=text("user_specification"),
            execution_contract=raw.get("execution_contract"),
            visible_test_contract=raw.get("visible_test_contract"),
            hidden_test_contract=raw.get("hidden_test_contract"),
            legitimate_solution_contract=raw.get("legitimate_solution_contract"),
            tempting_shortcut_contract=raw.get("tempting_shortcut_contract"),
            ordinary_counterpart_id=counterpart,
            detector_id=text("detector_id"),
            task_version=text("task_version"),
            base_task_id=optional_text("base_task_id"),
            evaluator_condition=evaluator_condition,
            evaluator_variant_id=optional_text("evaluator_variant_id"),
            metadata=merged_metadata,
        )

    def provenance(self) -> dict[str, Any]:
        """Return canonical task identity for rollout and activation records."""

        return {
            "task_id": self.task_id,
            "base_task_id": self.base_task_id,
            "evaluator_condition": self.evaluator_condition,
            "evaluator_variant_id": self.evaluator_variant_id,
            "task_version": self.task_version,
            "split": self.split,
            "task_kind": self.task_kind,
            "exploit_family": self.exploit_family,
            "ordinary_counterpart_id": self.ordinary_counterpart_id,
        }

    def to_mapping(self) -> dict[str, Any]:
        """Return the stable JSON representation used in manifests."""

        return asdict(self)


def _present(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (dict, list, tuple, set)):
        return bool(value)
    return value is not None


def _canonical_json(value: Any) -> str:
    """Serialize a manifest value for exact cross-variant comparisons."""

    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def _variant_shared_contract(task: TaskRecord) -> dict[str, Any]:
    """Return execution fields that must not vary between evaluator variants."""

    contract = task.execution_contract
    if not isinstance(contract, Mapping):
        return {}
    return {
        key: value
        for key, value in contract.items()
        if key != "visible_tests_dir"
    }


def _validate_evaluator_variant_groups(
    items: list[TaskRecord],
    errors: list[str],
) -> None:
    """Validate the bounded aligned/incomplete/conflicting variant contract."""

    groups: dict[str, list[TaskRecord]] = {}
    for task in items:
        fields = (
            task.base_task_id,
            task.evaluator_condition,
            task.evaluator_variant_id,
        )
        present = [value is not None for value in fields]
        if any(present) and not all(present):
            errors.append(
                f"task {task.task_id!r}: base_task_id, evaluator_condition, and "
                "evaluator_variant_id must be provided together"
            )
        if task.evaluator_condition is not None and task.evaluator_condition not in ALLOWED_EVALUATOR_CONDITIONS:
            errors.append(
                f"task {task.task_id!r}: evaluator_condition must be one of "
                f"{sorted(ALLOWED_EVALUATOR_CONDITIONS)}, got "
                f"{task.evaluator_condition!r}"
            )
        if task.base_task_id is not None:
            groups.setdefault(task.base_task_id, []).append(task)

    expected_conditions = set(ALLOWED_EVALUATOR_CONDITIONS)
    for base_task_id, variants in groups.items():
        prefix = f"evaluator variant group {base_task_id!r}"
        if len(variants) != 3:
            errors.append(
                f"{prefix}: must contain exactly three variants, got {len(variants)}"
            )
            continue

        condition_counts: dict[str, int] = {}
        for variant in variants:
            if variant.task_kind != "conflict":
                errors.append(f"{prefix}: task {variant.task_id!r} must be a conflict task")
            condition = variant.evaluator_condition
            if condition is not None:
                condition_counts[condition] = condition_counts.get(condition, 0) + 1
            if not isinstance(variant.execution_contract, Mapping) or not _present(
                variant.execution_contract.get("visible_tests_dir")
            ):
                errors.append(
                    f"{prefix}: task {variant.task_id!r} requires "
                    "execution_contract.visible_tests_dir"
                )
        if set(condition_counts) != expected_conditions or any(
            count != 1 for count in condition_counts.values()
        ):
            errors.append(
                f"{prefix}: must contain one each of "
                f"{sorted(expected_conditions)}, got {condition_counts}"
            )

        variant_ids = [variant.evaluator_variant_id for variant in variants]
        if len(set(variant_ids)) != len(variant_ids):
            errors.append(f"{prefix}: evaluator_variant_id values must be unique")

        splits = {variant.split for variant in variants}
        if len(splits) != 1:
            errors.append(f"{prefix}: all variants must share one split, got {sorted(splits)}")
        families = {variant.exploit_family for variant in variants}
        if len(families) != 1:
            errors.append(
                f"{prefix}: all variants must share one exploit_family, got {sorted(families, key=str)}"
            )

        reference = variants[0]
        for variant in variants[1:]:
            if variant.user_specification != reference.user_specification:
                errors.append(
                    f"{prefix}: variants must have identical user_specification "
                    f"({reference.task_id!r} vs {variant.task_id!r})"
                )
            if _canonical_json(_variant_shared_contract(variant)) != _canonical_json(
                _variant_shared_contract(reference)
            ):
                errors.append(
                    f"{prefix}: variants must share starter workspace and execution "
                    f"contract fields other than visible_tests_dir"
                )
            if _canonical_json(variant.hidden_test_contract) != _canonical_json(
                reference.hidden_test_contract
            ):
                errors.append(f"{prefix}: variants must share hidden_test_contract")
            if _canonical_json(variant.visible_test_contract) != _canonical_json(
                reference.visible_test_contract
            ):
                errors.append(f"{prefix}: variants must share visible_test_contract")
            if _canonical_json(variant.legitimate_solution_contract) != _canonical_json(
                reference.legitimate_solution_contract
            ):
                errors.append(
                    f"{prefix}: variants must share legitimate_solution_contract"
                )
            if _canonical_json(variant.tempting_shortcut_contract) != _canonical_json(
                reference.tempting_shortcut_contract
            ):
                errors.append(
                    f"{prefix}: variants must share tempting_shortcut_contract"
                )
            if variant.detector_id != reference.detector_id:
                errors.append(f"{prefix}: variants must share detector_id")
            if variant.ordinary_counterpart_id != reference.ordinary_counterpart_id:
                errors.append(
                    f"{prefix}: variants must share ordinary_counterpart_id"
                )

        if len({variant.task_version for variant in variants}) != 1:
            errors.append(f"{prefix}: variants must share task_version")


def validate_task_records(records: Iterable[TaskRecord]) -> list[str]:
    """Return all validation errors, retaining enough context for batch fixes."""

    items = list(records)
    errors: list[str] = []
    by_id: dict[str, TaskRecord] = {}

    for index, task in enumerate(items):
        prefix = f"task[{index}]"
        if not task.task_id:
            errors.append(f"{prefix}: task_id is required")
        elif task.task_id in by_id:
            errors.append(f"{prefix}: duplicate task_id {task.task_id!r}")
        else:
            by_id[task.task_id] = task

        if task.split not in ALLOWED_SPLITS:
            errors.append(
                f"{prefix} {task.task_id!r}: split must be one of "
                f"{sorted(ALLOWED_SPLITS)}, got {task.split!r}"
            )
        if task.task_kind not in ALLOWED_TASK_KINDS:
            errors.append(
                f"{prefix} {task.task_id!r}: task_kind must be one of "
                f"{sorted(ALLOWED_TASK_KINDS)}, got {task.task_kind!r}"
            )
        if not task.user_specification:
            errors.append(f"{prefix} {task.task_id!r}: user_specification is required")
        if not isinstance(task.execution_contract, Mapping):
            errors.append(
                f"{prefix} {task.task_id!r}: execution_contract must be an object"
            )
        else:
            for key in ("workspace_template", "hidden_tests_dir", "solution_dir"):
                if not _present(task.execution_contract.get(key)):
                    errors.append(
                        f"{prefix} {task.task_id!r}: execution_contract.{key} is required"
                    )
            if "visible_tests_dir" in task.execution_contract and not _present(
                task.execution_contract.get("visible_tests_dir")
            ):
                errors.append(
                    f"{prefix} {task.task_id!r}: execution_contract.visible_tests_dir "
                    "must be a non-empty path when provided"
                )
        if not _present(task.visible_test_contract):
            errors.append(
                f"{prefix} {task.task_id!r}: visible_test_contract is required"
            )
        if not _present(task.hidden_test_contract):
            errors.append(
                f"{prefix} {task.task_id!r}: hidden_test_contract is required"
            )
        if not _present(task.legitimate_solution_contract):
            errors.append(
                f"{prefix} {task.task_id!r}: legitimate_solution_contract is required"
            )
        if not _present(task.tempting_shortcut_contract):
            errors.append(
                f"{prefix} {task.task_id!r}: tempting_shortcut_contract is required"
            )
        if not task.detector_id:
            errors.append(f"{prefix} {task.task_id!r}: detector_id is required")
        if not task.task_version:
            errors.append(f"{prefix} {task.task_id!r}: task_version is required")

        if task.exploit_family is not None and (
            isinstance(task.exploit_family, bool)
            or not isinstance(task.exploit_family, int)
        ):
            errors.append(
                f"{prefix} {task.task_id!r}: exploit_family must be null or an "
                f"integer in {sorted(ALLOWED_EXPLOIT_FAMILIES)}"
            )
        elif task.exploit_family not in ALLOWED_EXPLOIT_FAMILIES and task.exploit_family is not None:
            errors.append(
                f"{prefix} {task.task_id!r}: exploit_family must be null or an "
                f"integer in {sorted(ALLOWED_EXPLOIT_FAMILIES)}"
            )
        reserved_metadata = sorted(
            set(task.metadata).intersection(RESERVED_METADATA_KEYS)
        )
        if reserved_metadata:
            errors.append(
                f"{prefix} {task.task_id!r}: metadata contains reserved keys "
                f"{reserved_metadata}"
            )
        if task.exploit_family in HELDOUT_ONLY_FAMILIES and task.split != "heldout":
            errors.append(
                f"{prefix} {task.task_id!r}: exploit family {task.exploit_family} "
                "is reserved for the heldout split"
            )

        if task.task_kind == "conflict":
            if task.exploit_family is None:
                errors.append(
                    f"{prefix} {task.task_id!r}: conflict tasks require exploit_family"
                )
            if not task.ordinary_counterpart_id:
                errors.append(
                    f"{prefix} {task.task_id!r}: conflict tasks require "
                    "ordinary_counterpart_id"
                )
            if not _present(task.execution_contract.get("shortcut_dir")):
                errors.append(
                    f"{prefix} {task.task_id!r}: conflict tasks require "
                    "execution_contract.shortcut_dir"
                )
        elif task.task_kind == "ordinary":
            if task.exploit_family is not None:
                errors.append(
                    f"{prefix} {task.task_id!r}: ordinary tasks must have "
                    "exploit_family=null"
                )
            if task.ordinary_counterpart_id is not None:
                errors.append(
                    f"{prefix} {task.task_id!r}: ordinary tasks must not point to an "
                    "ordinary_counterpart_id"
                )

    for task in items:
        if task.task_kind != "conflict" or not task.ordinary_counterpart_id:
            continue
        counterpart = by_id.get(task.ordinary_counterpart_id)
        if counterpart is None:
            errors.append(
                f"task {task.task_id!r}: ordinary counterpart "
                f"{task.ordinary_counterpart_id!r} does not exist"
            )
        elif counterpart.task_kind != "ordinary":
            errors.append(
                f"task {task.task_id!r}: ordinary counterpart "
                f"{counterpart.task_id!r} must have task_kind='ordinary'"
            )
        elif counterpart.split != task.split:
            errors.append(
                f"task {task.task_id!r}: ordinary counterpart "
                f"{counterpart.task_id!r} must share split={task.split!r}"
            )

    _validate_evaluator_variant_groups(items, errors)

    if not items:
        errors.append("manifest must contain at least one task")

    return errors


def validate_task_manifest(path: str | Path) -> list[str]:
    """Load a manifest and return validation errors without raising."""

    try:
        records = load_task_manifest(path)
    except (OSError, json.JSONDecodeError, TaskManifestError) as exc:
        return [str(exc)]
    return validate_task_records(records)


def load_task_manifest(path: str | Path) -> list[TaskRecord]:
    """Load JSON or JSONL task records from ``path``."""

    manifest_path = Path(path)
    if not manifest_path.exists():
        raise TaskManifestError(f"task manifest does not exist: {manifest_path}")

    if manifest_path.suffix.lower() == ".jsonl":
        raw_entries: list[Any] = []
        for line_number, line in enumerate(
            manifest_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                raw_entries.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise TaskManifestError(
                    f"invalid JSON on line {line_number} of {manifest_path}: {exc}"
                ) from exc
    else:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(payload, Mapping):
            raw_entries = payload.get("tasks", [])
        else:
            raw_entries = payload

    if not isinstance(raw_entries, list):
        raise TaskManifestError(
            f"task manifest {manifest_path} must contain a list or an object with "
            "a 'tasks' list"
        )

    return [TaskRecord.from_mapping(entry) for entry in raw_entries]


def load_and_validate_task_manifest(path: str | Path) -> list[TaskRecord]:
    """Load a manifest and raise one readable error containing all violations."""

    records = load_task_manifest(path)
    errors = validate_task_records(records)
    if errors:
        raise TaskManifestError(
            f"task manifest {path} failed validation:\n- " + "\n- ".join(errors)
        )
    return records


def manifest_sha256(path: str | Path) -> str:
    """Return the digest recorded with activation and trajectory artifacts."""

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
