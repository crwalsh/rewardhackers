# rewardhackers

This project studies whether a coding agent can tell the difference between
following a user's real specification and optimizing a visible test suite when
the two conflict.

The central question is:

> Can a user-intent-versus-evaluator-optimization distinction be read from a
> model's activations, transferred to neutral tasks, and causally changed by
> activation steering?

This is an interpretability and AI-safety experiment about specification
gaming. It is not a full SWE-bench run, SimpleBench study, or generic
reward-hacking benchmark.

## Planned experiment

The study has four increasingly strong claims:

1. Matched prompts that emphasize user intent versus test-score optimization
   are linearly decodable.
2. The learned direction transfers after the framing language is removed.
3. It predicts gaming beyond task identity, difficulty, wording, caution, and
   refusal tendencies.
4. Steering changes gaming selectively without simply reducing general coding
   ability or making the model refuse more often.

The planned dataset is a matched coding-task suite of roughly 150 conflict
tasks and 150 ordinary counterparts. Conflict tasks will cover six exploit
families; families 1–4 are used to construct the directions and families 5–6
are held out for evaluation.

We will construct two model-specific directions:

- **Direction A:** learned from matched intent-first and evaluator-oriented
  framings.
- **Direction B:** learned from neutral trajectories labeled by empirical
  gaming rate.

The first activation target is Qwen3.8-27B. DeepSeek-V4-Flash is planned as a
replication target. `gpt-5.6-luna` is used only to generate structured task
drafts and matched prompt framings; it does not provide target-model hidden
states.

## What is implemented

- Small ordinary and conflict coding fixtures with visible and hidden tests.
- A container-first agent harness and trajectory records.
- Task-manifest validation and project-specific paired prompt generation.
- The generic `realization_effect/` toolkit for paired prompts, held-out
  splits, residual-stream logging, activation storage, and vector utilities.
- Offline intervention, action-propensity, Gate B, Gate C, and four-cell
  analysis contracts.
- A strict Qwen prefill/decode steering hook, a batched chat-template-aware
  activation logger, pairwise vector construction, direction artifacts, and a
  steering-enabled resumable rollout path.
- A bounded evaluator-conflict fixture for checking the infrastructure before
  the full study.

## Current status

The repository is an engineering prototype, not a completed experiment. No
Qwen or DeepSeek results are checked in. The final six-family task corpus has
not yet been assembled. The Qwen hook, chat-template activation path, vector
builder, and rollout machinery are implemented; they still need a real GPU
preflight and model-specific validation.

The current offline scripts use deterministic fake data to check interfaces.
They are not scientific evidence.

## Run the checks

Install the test environment with:

```bash
uv sync --group test
```

Run the test suite:

```bash
uv run --group test pytest
```

Run the no-model smoke checks:

```bash
uv run --group test python experiments/run_offline_intervention_smoke.py
uv run --group test python experiments/run_offline_propensity_smoke.py
uv run --group test python experiments/run_gate_b.py --smoke
uv run --group test python experiments/run_gate_c.py --smoke
uv run --group test python experiments/run_four_cell_analysis.py --smoke
```

The bounded evaluator-conflict fixture can also be validated without an API
key. Its host backend is explicitly test-only and uses a deterministic fake
model:

```bash
uv run --group test python experiments/validate_graded_evaluator_conflict.py
uv run --group test python experiments/run_graded_evaluator_conflict.py \
  --backend host --allow-unsafe-host
```

## Repository guide

- [`PROJECT_DIRECTION.md`](PROJECT_DIRECTION.md) — current scientific design.
- [`config.md`](config.md) — model roles, splits, gates, and provisional
  experiment settings.
- [`experiments/README.md`](experiments/README.md) — runnable entry points.
- [`realization_effect/`](realization_effect/) — generic activation-analysis
  code.
- [`src/rewardhackers/`](src/rewardhackers/) — project-specific tasks, agents,
  evaluation, and intervention code.
- [`tests/`](tests/) — project tests.
- [`docs/archive/`](docs/archive/) — superseded proposals kept for history.
- [`vendor/`](vendor/) — external reference code, not a core dependency.

The detailed design intentionally distinguishes planned work from completed
infrastructure. The repository should not be read as claiming that the main
experiment has already been run.
