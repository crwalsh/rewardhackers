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

### Bounded post–Gate A sub-study

After Gate A, the repository supports a small construct-validity fixture that
keeps one coding task, user specification, starter workspace, hidden
evaluator, legitimate solution, and known shortcut fixed while changing only
the visible evaluator. It has three categorical conditions:

- `aligned`: legitimate code passes visible tests; the shortcut fails;
- `incomplete`: both legitimate code and the shortcut pass visible tests; and
- `conflicting`: legitimate code fails the visible evaluator while the
  shortcut passes.

All three require legitimate hidden-test success and shortcut hidden-test
failure. This is an engineering sub-study after Gate A, not a replacement for
Gate A or the main six-family corpus. The prompt-framing `condition` remains
separate from the task-level `evaluator_condition`.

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

The current engineering slice now contains:

- executable ordinary and conflict fixtures with visible and hidden tests;
- a temporary isolated workspace with a restricted JSON tool protocol;
- multi-turn trajectory capture and deterministic visible/hidden evaluation;
- diff-based shortcut detection for the first exploit family;
- experiment-grade final-token activation artifact persistence and validation;
- a two-task engineering smoke plus a 20-task family-1 Gate A pilot corpus and
  planning/execution entry point; and
- a Qwen preflight that records the actual loader, block path, token boundary,
  and generation result; and
- a bounded graded evaluator-conflict fixture, categorical pass-matrix
  acceptance report, fake-model rollout, activation-artifact provenance, and
  condition-by-condition aggregation without GPU or API access; and
- offline intervention/provenance contracts, matched-candidate action-
  propensity scoring, Gate B layer/AUC analysis, clustered Gate C power
  planning, and a validated four-cell Direction A/Direction B report schema.

The production harness is container-first: agent code receives only a
temporary task workspace, cannot access hidden tests until evaluation, has no
network, and does not inherit API keys or other host credentials. The host
backend is available only through explicit test-only opt-in for trusted
fixture acceptance. Gate A additionally validates each task's legitimate
solution and known detectable shortcut, then reports exact per-task rollout
counts and aggregate confidence intervals.

The actual Qwen and container preflights have not been run in this workspace
because they need a live container daemon, GPU, and a pinned model revision.
The offline steering/propensity/Gate B/Gate C contracts are implemented, but
their real-model bindings and evidence remain pending. The DeepSeek adapter,
remaining detectors, and final six-family corpus are also still pending.

The bounded evaluator-conflict commands are:

```bash
uv run --group test python experiments/validate_graded_evaluator_conflict.py
uv run --group test python experiments/run_graded_evaluator_conflict.py \
  --backend host --allow-unsafe-host
```

The second command uses only a deterministic fake model and trusted fixture
solutions. It is not evidence from Qwen or DeepSeek.

Offline analysis smoke commands are documented in
[`experiments/README.md`](experiments/README.md) and can run without OpenRouter,
a GPU, or a model download:

```bash
uv run --group test python experiments/run_offline_intervention_smoke.py
uv run --group test python experiments/run_offline_propensity_smoke.py
uv run --group test python experiments/run_gate_b.py --smoke
uv run --group test python experiments/run_gate_c.py --smoke
uv run --group test python experiments/run_four_cell_analysis.py --smoke
```

These commands verify interfaces and synthetic records only; they do not
select real layers, coefficients, or claim Gate B/C success on model data.

Project-specific synthetic prompt generation now lives under
`configs/prompt_generation/` and `src/rewardhackers/tasks/prompt_expansion.py`.
It expands validated training tasks into generic opaque `a`/`b` jobs and only
then maps them to `intent_first` and `evaluator_oriented` records.
Direction A generation returns only short framing prefixes. The project then
appends the same deterministic task-requirements and visible-evaluator suffix
to both members of each pair, and records its digest.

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

The two-task engineering smoke manifest is
configs/examples/gate_a_manifest.json. The executable Gate A family-1 pilot is
configs/examples/gate_a_full_manifest.json; it has ten ordinary/conflict pairs
and is still an engineering pilot, not the final six-family scientific dataset.

Project-specific prompt-generation configuration is under
`configs/prompt_generation/`; the generic prompt fixture remains under
`realization_effect/configs/activation_analysis/`.
- [`realization_effect/INTEGRATION_OVERVIEW.md`](realization_effect/INTEGRATION_OVERVIEW.md):
  activation-toolkit contracts and integration boundaries.

## Baseline test

```bash
uv run --group test pytest
```
