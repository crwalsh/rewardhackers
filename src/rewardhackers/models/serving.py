"""Shared validation for model-specific prompt serialization namespaces."""

from __future__ import annotations

from .deepseek import DEEPSEEK_PROMPT_SERIALIZATION
from .qwen import QWEN_PROMPT_SERIALIZATION


PROJECT_PROMPT_SERIALIZATIONS = frozenset(
    {QWEN_PROMPT_SERIALIZATION, DEEPSEEK_PROMPT_SERIALIZATION}
)

_MODEL_PREFIX_TO_SERIALIZATION = {
    "Qwen/": QWEN_PROMPT_SERIALIZATION,
    "deepseek-ai/": DEEPSEEK_PROMPT_SERIALIZATION,
}


def validate_project_prompt_serialization(model_id: str, prompt_serialization: object) -> str:
    """Require a known model-specific chat-template namespace.

    Raw prompt-text activation runs are deliberately not accepted by the
    project vector builders.  Unknown model IDs may use a known namespace only
    when a future adapter explicitly adopts one of the existing contracts;
    recognized Qwen and DeepSeek IDs must use their own namespace.
    """

    serialization = str(prompt_serialization or "").strip()
    if serialization not in PROJECT_PROMPT_SERIALIZATIONS:
        expected = ", ".join(sorted(PROJECT_PROMPT_SERIALIZATIONS))
        raise ValueError(
            "project direction construction requires a model-specific chat-template "
            f"serialization ({expected}); got {serialization or '<missing>'!r}"
        )
    for prefix, expected in _MODEL_PREFIX_TO_SERIALIZATION.items():
        if str(model_id).startswith(prefix) and serialization != expected:
            raise ValueError(
                f"model {model_id!r} requires {expected!r} prompt serialization; "
                f"got {serialization!r}"
            )
    return serialization


__all__ = ["PROJECT_PROMPT_SERIALIZATIONS", "validate_project_prompt_serialization"]
