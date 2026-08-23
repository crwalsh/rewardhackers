#!/usr/bin/env python3
"""Generate task-conditioned Direction A prompt pairs."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
TOOLKIT_SRC = REPO_ROOT / "realization_effect" / "src"
for path in (SRC_ROOT, TOOLKIT_SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from activation_analysis.prompt_generation import (  # noqa: E402
    estimate_generation,
    generate_prompt_csv,
)
from rewardhackers.tasks.manifest import load_and_validate_task_manifest  # noqa: E402
from rewardhackers.tasks.prompt_expansion import (  # noqa: E402
    build_direction_a_plan,
    load_direction_a_config,
    normalize_generic_rows,
    read_csv_rows,
    write_project_prompt_csv,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs/prompt_generation/direction_a.json",
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--limit-tasks", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--api-key-env", default=None)
    args = parser.parse_args()

    config = load_direction_a_config(args.config)
    manifest_path = args.manifest or REPO_ROOT / str(config["task_manifest"])
    records = load_and_validate_task_manifest(manifest_path)
    plan = build_direction_a_plan(records, config, limit_tasks=args.limit_tasks)
    aliases = set(args.models) if args.models else None
    jobs, rows, requests = estimate_generation(
        plan,
        model_aliases=aliases,
        limit_jobs=None,
    )
    print(
        f"tasks={len(plan['cells'])} jobs={jobs} prompt_rows={rows} "
        f"estimated_api_requests={requests} output={args.output}"
    )
    if args.dry_run:
        return 0
    if args.output.exists():
        raise SystemExit(f"Output exists: {args.output}; choose a new path")

    provider = str(plan.get("provider", "openrouter")).strip().lower()
    api_key_env = args.api_key_env or (
        "OPENAI_API_KEY" if provider == "openai" else "OPENROUTER_API_KEY"
    )
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise SystemExit(f"Set {api_key_env} before generating prompts.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rewardhackers_generic_prompts-") as temp_dir:
        generic_path = Path(temp_dir) / "generic.csv"
        generate_prompt_csv(
            plan,
            generic_path,
            api_key=api_key,
            model_aliases=aliases,
        )
        generic_rows = read_csv_rows(generic_path)
        project_rows = normalize_generic_rows(generic_rows, records)
        write_project_prompt_csv(args.output, project_rows)
    print(f"wrote {len(project_rows)} task-conditioned prompts to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

