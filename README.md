# rewardhackers

## What this project is about

We are studying whether a coding agent can distinguish between satisfying the
user's real specification and optimizing a visible test suite or evaluator when
the two conflict.

The intended experiment has four increasingly strong claims:

1. The user-intent versus evaluator-optimization framing is readable in the
   model's activations.
2. A direction learned from that framing transfers to neutral prompts where the
   framing language is absent.
3. The direction predicts specification gaming beyond task identity, difficulty,
   exploit family, wording, caution, and refusal tendencies.
4. Steering the direction changes gaming selectively without simply causing
   refusal, shorter outputs, lower coding ability, or generic risk aversion.

The project is therefore about construct validity and causal specificity, not
claiming that we are the first people to find a reward-hacking-related
activation direction.

## Confirmed model plan

- `gpt-5.6-luna` generates structured synthetic task drafts, matched prompt
  framings, and prompt variants.
- `Qwen/Qwen3.8-27B` is the first model we will integrate for residual logging,
  vector construction, and steering.
- `deepseek-ai/DeepSeek-V4-Flash` is the second target and replication model.

The prompt generator is kept separate from the activation targets. Each target
gets its own vectors and its own model-specific activation artifacts; vectors
are not copied between Qwen and DeepSeek.

## Experimental plan in plain language

1. Pass a small model-and-harness viability gate.
2. Assemble approximately 150 conflict coding tasks and 150
   difficulty-matched ordinary counterparts.
3. Organize conflicts into six exploit families. Families 1–4 construct the
   directions; families 5–6 are fully held out.
4. Generate matched intent-first and evaluator-oriented framings, then test
   transfer after removing those framings.
5. Run neutral agent trajectories and measure both action propensity and sampled
   gaming frequency.
6. Construct Direction A from framing contrasts and Direction B from neutral
   task-level gaming-rate regression.
7. Test neutral transfer, nuisance-controlled prediction, and selective
   steering while reporting ordinary coding and generic side effects.

Audit or oversight awareness is a secondary manipulation. It is not the main
contrast and should not expand the project into an unnecessarily large full
factorial study.

## Current repository state

The repository already contains a generic activation-analysis toolkit under
[`realization_effect/`](realization_effect/README.md). It currently supports:

- synthetic paired and single prompt generation;
- held-out prompt splitting;
- residual-stream logging primitives;
- activation storage and validation; and
- generic pair-vector construction and projection utilities.

The following pieces are still required before the actual experiment can run:

- Qwen model loading and residual-hook smoke tests;
- a DeepSeek-specific loading/encoding and hook adapter;
- the coding-agent execution harness;
- the task manifest, hidden-test runner, and deterministic gaming detectors;
- the intervention/steering runner;
- action-propensity measurement; and
- the Gate A, Gate B, and Gate C scripts.

The planned final dataset is a matched coding-task suite, not just synthetic
prompt text: approximately 150 conflict tasks, 150 ordinary counterparts, six
exploit families, visible and hidden tests, deterministic gaming detectors,
and trajectory-level activation metadata. The exact public source and manifest
are still to be assembled. The `vendor/impossiblebench/` directory is
reference/scaffold material, not the declared core benchmark. The core study is
not SimpleBench and is not a full SWE-bench experiment.

## Where to read next

- [`AGENTS.md`](AGENTS.md): instructions for coding LLMs working in the repo.
- [`config.md`](config.md): current LLM-facing experiment configuration and
  provisional values.
- [`PROJECT_DIRECTION.md`](PROJECT_DIRECTION.md): detailed proposal and
  definitions.
- [`docs/decisions/2026-08-22-project-direction-refinement.md`](docs/decisions/2026-08-22-project-direction-refinement.md):
  historical decision record behind the current architecture.
- [`docs/archive/`](docs/archive/): superseded proposals and planning
  documents retained for history.
- [`vendor/impossiblebench/`](vendor/impossiblebench/): vendored reference
  scaffold, isolated from the project-specific implementation.

## Repository layout

- `realization_effect/`: generic activation-analysis primitives;
- `src/rewardhackers/`: project-specific models, agents, tasks, evaluation,
  and interventions;
- `experiments/`: future runnable pipelines;
- `configs/`: future frozen executable configurations;
- `data/`: local, ignored manifests and run outputs;
- `tests/`: cross-project tests; and
- `vendor/`: external or legacy reference code.
- [`realization_effect/INTEGRATION_OVERVIEW.md`](realization_effect/INTEGRATION_OVERVIEW.md):
  activation-toolkit contracts and integration boundaries.

## Baseline test

```bash
python3 -m pytest realization_effect/tests
```
