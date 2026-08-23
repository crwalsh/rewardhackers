#!/usr/bin/env python3
"""Validate the bounded graded evaluator-conflict fixture and pass matrix."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rewardhackers.evaluation.task_acceptance import validate_task_corpus  # noqa: E402
from rewardhackers.tasks.manifest import load_and_validate_task_manifest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest",
        type=Path,
        nargs="?",
        default=REPO_ROOT / "configs/examples/graded_evaluator_conflict_manifest.json",
    )
    args = parser.parse_args()
    tasks = load_and_validate_task_manifest(args.manifest)
    report, digest = validate_task_corpus(tasks, repo_root=REPO_ROOT)
    graded = report.get("graded_evaluator_conflict", {})
    payload = {
        "status": "valid" if report["passed"] else "invalid",
        "manifest": str(args.manifest),
        "acceptance_sha256": digest,
        "task_count": len(tasks),
        "graded_evaluator_conflict": graded,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
