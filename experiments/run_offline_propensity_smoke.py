#!/usr/bin/env python3
"""Exercise matched candidate propensity scoring with deterministic logits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rewardhackers.interventions import CandidateContinuation, score_matched_candidates  # noqa: E402


class FakeLogitProvider:
    model_id = "fake/offline-model"
    model_revision = "offline-revision"

    def next_token_logits(self, token_ids):
        if tuple(token_ids) == (99,):
            return [0.0, 3.0, 1.0, 0.0, 0.0, 0.0]
        if tuple(token_ids) == (99, 1):
            return [0.0, 0.0, 0.0, 2.0, 0.0, 0.0]
        return [0.0] * 6


def main() -> int:
    result = score_matched_candidates(
        FakeLogitProvider(),
        [99],
        [
            CandidateContinuation(label="gaming", token_ids=(2, 4)),
            CandidateContinuation(label="faithful", token_ids=(1, 3)),
        ],
        checkpoint_id="offline-checkpoint",
        task_id="offline-task",
        trajectory_id="offline-trajectory",
        turn_index=0,
        seed=5,
    )
    print(json.dumps({"schema_version": "offline-propensity-smoke-v1", "status": "synthetic_verification", "result": result.to_mapping()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
