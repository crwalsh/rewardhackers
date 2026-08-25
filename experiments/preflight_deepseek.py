#!/usr/bin/env python3
"""Run the shared activation/steering preflight for DeepSeek V4 Flash."""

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
from preflight_qwen import run_preflight  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(
        run_preflight(
            DeepSeekTrajectoryAdapter,
            default_model_id=MODEL_ID,
            expected_prompt_serialization=DEEPSEEK_PROMPT_SERIALIZATION,
            model_label="DeepSeek",
        )
    )
