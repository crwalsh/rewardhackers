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
existing [ImpossibleBench](../impossiblebench/README.md) subtree remains the
separate source of coding tasks, agent scaffolds, sandbox execution, and task
scoring.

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
dependencies. Prompt generation uses the standard library HTTP client and an
OpenRouter-compatible API key.
