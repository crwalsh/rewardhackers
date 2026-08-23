#!/usr/bin/env python3
"""Generate only the held-out split of a generic synthetic prompt plan."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from activation_analysis.prompt_generation import estimate_generation, generate_prompt_csv, load_generation_plan


DEFAULT_PLAN = Path(__file__).resolve().parents[1] / "configs/activation_analysis/synthetic_prompt_generation.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate held-out synthetic activation prompts.")
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--limit-jobs", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--api-key-env", default=None)
    args = parser.parse_args()

    plan = load_generation_plan(args.plan)
    output = args.output or Path(str(plan.get("heldout_output", "results/activation_analysis/prompts/heldout.csv")))
    aliases = set(args.models) if args.models else None
    jobs, rows, requests = estimate_generation(plan, model_aliases=aliases, split="heldout", limit_jobs=args.limit_jobs)
    print(f"plan={args.plan} output={output} jobs={jobs} prompt_rows={rows} estimated_api_requests={requests}")
    if args.dry_run:
        return
    provider = str(plan.get("provider", "openrouter")).strip().lower()
    api_key_env = args.api_key_env or ("OPENAI_API_KEY" if provider == "openai" else "OPENROUTER_API_KEY")
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise SystemExit(f"Set {api_key_env} before generating prompts.")
    written = generate_prompt_csv(
        plan,
        output,
        api_key=api_key,
        model_aliases=aliases,
        split="heldout",
        limit_jobs=args.limit_jobs,
        resume=args.resume,
    )
    print(f"wrote {written} held-out prompts to {output}")


if __name__ == "__main__":
    main()
