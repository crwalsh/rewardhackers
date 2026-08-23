"""Verify the real task container before allocating a model or GPU."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rewardhackers.agents.sandbox import ContainmentError, preflight_container  # noqa: E402
from rewardhackers.tasks.manifest import load_and_validate_task_manifest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "configs/examples/gate_a_manifest.json",
    )
    args = parser.parse_args()
    tasks = load_and_validate_task_manifest(args.manifest)
    try:
        result = preflight_container(REPO_ROOT, tasks[0])
    except ContainmentError as exc:
        print(json.dumps({"status": "blocked", "error": str(exc)}, indent=2))
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
