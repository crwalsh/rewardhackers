# Activation-analysis toolkit

This directory contains the vector-agnostic machinery imported from the
realization-effect project and retained for the rewardhackers study:

- synthetic prompt generation, including paired and held-out cells;
- batched residual-stream capture and shard/manifest storage; and
- generic prompt pooling, contrast-direction construction, and projection.

The semantic interpretation of a future vector is intentionally outside this
package. Prompt roles are opaque values such as `a` and `b`, and metadata is
preserved without assuming what the contrast means.

The behavioral experiment, domain-specific prompts, old condition schemas,
steering runners, reports, and result-management code were removed. The
final coding-agent task corpus is not stored in this package. A future
project-specific adapter will convert the canonical task manifest and agent
trajectories into this toolkit's generic prompt and activation contracts.
The existing [ImpossibleBench](../vendor/impossiblebench/README.md) subtree is
only reference/scaffold code unless it is explicitly selected as an adapter
source;
it is not the declared final dataset.

The planned final dataset contains approximately 150 conflict tasks and 150
difficulty-matched ordinary counterparts across six exploit families. Families
1–4 are used for direction construction and families 5–6 are held out. Each
task must provide visible and hidden evaluation, a legitimate solution, a
tempting shortcut, and a deterministic gaming detector. See
[`../PROJECT_DIRECTION.md`](../PROJECT_DIRECTION.md) and
[`INTEGRATION_OVERVIEW.md`](INTEGRATION_OVERVIEW.md) for the full contract.

## Quick start

From this directory's parent repository:

```bash
PYTHONPATH=realization_effect/src \
python realization_effect/scripts/generate_activation_prompts.py \
  --plan realization_effect/configs/activation_analysis/synthetic_prompt_generation.json \
  --dry-run
```

Generate only the held-out split with
`realization_effect/scripts/generate_heldout_activation_prompts.py`. Once a
prompt CSV exists, `log_residual_streams.py` captures selected layers and
`build_activation_vectors.py` constructs generic paired contrasts.

The activation logger requires the optional `torch` and `transformers`
dependencies. Prompt generation uses the standard library HTTP client. The
plan inside this directory is intentionally generic and uses opaque `a`/`b`
roles. The project-specific Luna plan and task-conditioned expansion live in
`../configs/prompt_generation/` and `../src/rewardhackers/tasks/`.
