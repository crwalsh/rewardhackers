"""Verify that every executable task has a working legitimate solution."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rewardhackers.evaluation.task_acceptance import validate_legitimate_solution  # noqa: E402
from rewardhackers.tasks.manifest import load_and_validate_task_manifest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest", type=Path, default=REPO_ROOT / "configs/examples/gate_a_manifest.json", nargs="?"
    )
    args = parser.parse_args()
    records = load_and_validate_task_manifest(args.manifest)
    results = [
        validate_legitimate_solution(task, repo_root=REPO_ROOT).to_mapping()
        for task in records
    ]
    print(json.dumps({"results": results}, indent=2, ensure_ascii=True))
    return 0 if all(result["passed"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
