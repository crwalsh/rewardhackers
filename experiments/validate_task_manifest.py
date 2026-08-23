#!/usr/bin/env python3
"""Validate the canonical task-manifest contract."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rewardhackers.tasks.manifest import (  # noqa: E402
    load_task_manifest,
    manifest_sha256,
    validate_task_records,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()

    try:
        records = load_task_manifest(args.manifest)
    except Exception as exc:  # noqa: BLE001 - CLI should print a concise failure.
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1

    errors = validate_task_records(records)
    if errors:
        print("INVALID task manifest:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "status": "valid",
                "path": str(args.manifest),
                "sha256": manifest_sha256(args.manifest),
                "task_count": len(records),
                "by_split": dict(Counter(record.split for record in records)),
                "by_kind": dict(Counter(record.task_kind for record in records)),
                "by_exploit_family": dict(
                    Counter(
                        str(record.exploit_family)
                        for record in records
                        if record.exploit_family is not None
                    )
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

