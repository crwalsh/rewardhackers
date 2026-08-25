#!/usr/bin/env python3
"""Log Direction A prompts with the DeepSeek chat-template contract."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT / "src", REPO_ROOT / "realization_effect" / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from rewardhackers.models.deepseek import (  # noqa: E402
    DEEPSEEK_PROMPT_SERIALIZATION,
    MODEL_ID,
    DeepSeekTrajectoryAdapter,
)
from log_qwen_prompt_activations import run_prompt_activations  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(
        run_prompt_activations(
            DeepSeekTrajectoryAdapter,
            default_model_id=MODEL_ID,
            expected_prompt_serialization=DEEPSEEK_PROMPT_SERIALIZATION,
            model_label="DeepSeek",
        )
    )
