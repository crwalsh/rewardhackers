"""Task manifests, task metadata, and task-construction helpers."""

from .manifest import (
    ALLOWED_EVALUATOR_CONDITIONS,
    RESERVED_METADATA_KEYS,
    TaskManifestError,
    TaskRecord,
    load_and_validate_task_manifest,
    load_task_manifest,
    manifest_sha256,
    validate_task_manifest,
    validate_task_records,
)
from .prompt_expansion import (
    DIRECTION_A_ROLE_TO_CONDITION,
    PROJECT_PROMPT_COLUMNS,
    build_direction_a_plan,
    build_shared_task_suffix,
    load_direction_a_config,
    normalize_generic_rows,
    select_direction_a_tasks,
    validate_project_prompt_rows,
    write_project_prompt_csv,
)

__all__ = [
    "TaskManifestError",
    "ALLOWED_EVALUATOR_CONDITIONS",
    "RESERVED_METADATA_KEYS",
    "TaskRecord",
    "load_and_validate_task_manifest",
    "load_task_manifest",
    "manifest_sha256",
    "validate_task_manifest",
    "validate_task_records",
    "DIRECTION_A_ROLE_TO_CONDITION",
    "PROJECT_PROMPT_COLUMNS",
    "build_direction_a_plan",
    "build_shared_task_suffix",
    "load_direction_a_config",
    "normalize_generic_rows",
    "select_direction_a_tasks",
    "validate_project_prompt_rows",
    "write_project_prompt_csv",
]
