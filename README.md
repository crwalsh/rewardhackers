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

1. Assemble compact coding tasks where a visible evaluator conflicts with the
   user's actual requirement, plus difficulty-matched ordinary tasks.
2. Use six exploit families. Families 1–4 are used to construct directions;
   families 5–6 are held out for evaluation.
3. Generate matched intent-first and evaluator-oriented framings, but test
   transfer after removing those framings.
4. Run neutral agent trajectories and measure both action propensity and the
   frequency of sampled gaming behavior.
5. Construct Direction A from framing contrasts and Direction B from neutral
   task-level gaming-rate regression.
6. Compare their transfer, nuisance-controlled prediction, and steering effects.
7. Report ordinary coding ability and generic side effects alongside gaming.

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

There is not yet a finalized committed scientific dataset. The `impossiblebench/`
directory is scaffold/reference material, not the declared core benchmark. The
core study is not SimpleBench and is not a full SWE-bench experiment.

## Where to read next

- [`AGENTS.md`](AGENTS.md): instructions for coding LLMs working in the repo.
- [`config.md`](config.md): current LLM-facing experiment configuration and
  provisional values.
- [`PROJECT_DIRECTION.md`](PROJECT_DIRECTION.md): detailed proposal and
  definitions.
- [`Claude's passes/2026-08-22-project-direction-refinement.md`](Claude%27s%20passes/2026-08-22-project-direction-refinement.md): latest scope and
  decision-gate refinement.
- [`realization_effect/INTEGRATION_OVERVIEW.md`](realization_effect/INTEGRATION_OVERVIEW.md):
  activation-toolkit contracts and integration boundaries.

## Baseline test

```bash
python3 -m pytest realization_effect/tests
```
