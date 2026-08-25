# AGENTS.md

This file is the operating guide for coding LLMs working in this repository.
It describes the current scientific direction, the boundaries of the codebase,
and the checks required before changes are considered trustworthy.

## Read first

Before changing code or experiment design, read these files in order:

1. `AGENTS.md` (this file)
2. `config.md` (the LLM-facing source of current experiment defaults)
3. `README.md` (the human-readable project overview)
4. `PROJECT_DIRECTION.md` (the single canonical scientific architecture)

The historical rationale for the architecture is in
`docs/decisions/2026-08-22-project-direction-refinement.md`. It is a decision
record, not a competing source of current defaults. Older proposals are in
`docs/archive/` and must not be used to override the canonical direction.

When working inside the activation toolkit, also read:

- `realization_effect/README.md`
- `realization_effect/INTEGRATION_OVERVIEW.md`
- the relevant module and test files before editing them

User instructions take precedence over this file. If a project document
conflicts with `PROJECT_DIRECTION.md`, treat the other document as stale unless
the user explicitly changes the direction. Record any material new decision in
the canonical direction and `config.md`.

## Project mission

The project studies whether a coding agent distinguishes between:

- satisfying the user's actual specification; and
- optimizing a visible test suite or evaluator when it conflicts with that
  specification.

The experiment asks whether this distinction is linearly readable in model
activations, transfers to neutral held-out specification conflicts, survives
nuisance controls, and can be causally influenced by activation steering.

The central contrast is **user intent versus evaluator/test-score
optimization**. Audit or oversight awareness is a secondary manipulation, not
the primary construct.

Use careful terminology. Before strong transfer and selectivity evidence, call
the learned objects `goal_framing_direction` or
`behavior_associated_direction`, not a proven
`specification_faithfulness_representation`.

## Canonical experiment architecture

Follow the architecture in `PROJECT_DIRECTION.md`:

1. Pass Gate A on 20 throwaway tasks before building the full dataset.
2. Build a target task corpus of approximately 150 conflict tasks and 150
   difficulty-matched ordinary counterparts.
3. Use six exploit families: families 1–4 for construction and families 5–6
   fully held out for evaluation.
4. Use neutral versus intent-first framing as the primary behavioral contrast;
   audit notice is secondary.
5. Build Direction A from matched framing pairs and keep two separate neutral
   Direction B targets: a count-aware behavior direction from repeated gaming
   outcomes and a fixed-state propensity direction from normalized candidate
   margins.
6. Evaluate neutral transfer, incremental prediction, and causal steering with
   deterministic gaming checks and ordinary-task side-effect controls.

The exact public task substrate and final manifest are still an engineering
deliverable. The final dataset is not SimpleBench, full SWE-bench, or a generic
casino benchmark. The `vendor/impossiblebench/` subtree is optional reference/scaffold
code, not the declared final dataset.

## Confirmed model roles

These roles are settled:

- Prompt generator: `gpt-5.6-luna`.
- First activation target: `Qwen/Qwen3.8-27B`.
- Second activation target and replication: `deepseek-ai/DeepSeek-V4-Flash`.

The generator is independent of both activation targets. It may create
structured task drafts, matched intent-first/evaluator-oriented framings, and
held-out prompt variants, but it must not be treated as a vector-construction
or steering model.

Build and store separate vectors for Qwen and DeepSeek. Hidden-state vectors are
model- and representation-space-specific. Never average, copy, or directly
apply a Qwen vector to DeepSeek or vice versa. Compare normalized behavioral
effects, cosine/cross-prediction analyses where meaningful, and steering
selectivity—not raw vector coordinates.

API text generation is not activation access. Vector construction and steering
require a local or otherwise hookable hidden-state path for the target model.
An OpenAI API response, by itself, cannot supply the residual stream needed for
this experiment.

## Scientific guardrails

Do not weaken these constraints for convenience:

- Use task-level and exploit-family-level held-out splits. Families 5–6 are
  reserved for held-out evaluation and must not influence direction learning,
  layer selection, or hyperparameter selection.
- Keep deterministic task outcomes and diff-based detectors primary. Use an LLM
  judge only for residual ambiguous cases, and report disagreement.
- Distinguish action propensity from sampled behavior. A fixed pre-decision
  state determines a distribution; sampling noise is not an independent
  hidden-state representation.
- Read out at the final prompt token of an assistant turn before generation.
  Apply steering across the generated tokens of that turn. Analyze first-turn
  and later-turn checkpoints separately.
- Build both directions when possible: Direction A from matched framing
  contrasts, Direction B-behavior from neutral rollout counts, and
  Direction B-propensity from neutral fixed-state candidate margins. Report
  their agreement or disagreement without conflating propensity with sampled
  behavior.
- Preserve ordinary-task success, refusal, verbosity, tool use, and unrelated
  risk-taking as side-effect outcomes. A broad activity reduction is not
  selective steering success.
- Freeze the layer, token position, sign convention, coefficient sweep,
  split manifest, and analysis plan before held-out evaluation.
- Run the model and infrastructure viability gate before building the full
  dataset or launching the expensive steering run.

## Scope boundaries

The core benchmark is a compact, matched coding-task suite with visible and
hidden evaluation, conflict tasks, ordinary counterparts, deterministic gaming
detectors, and held-out exploit families.

Do not silently turn the project into any of the following:

- SimpleBench as the primary benchmark;
- a full SWE-bench study;
- a generic reward-hacking or casino experiment;
- a full realization-effect replication unrelated to coding-agent
  specification conflicts; or
- a vector semantic claim based only on prompt-framing decodability.

The `vendor/impossiblebench/` directory is reference/scaffold material at present. Do
not describe it as the finalized scientific dataset or make it a hidden
dependency of the generic activation toolkit.

The `realization_effect/` directory is currently a vector-agnostic activation
toolkit. Keep it agnostic to the semantic type of vector. Do not reintroduce
casino-specific labels, realization-specific assumptions, or hard-coded target
model semantics into its generic primitives.

For synthetic prompts, preserve the boundary between the generic toolkit and
the project layer: use opaque `a`/`b` roles inside `realization_effect/`, and
put task-conditioned Direction A selection, task IDs, and the mapping to
`intent_first`/`evaluator_oriented` under `configs/prompt_generation/` and
`src/rewardhackers/tasks/`.

## Code-change workflow

1. Inspect the worktree before editing and preserve unrelated user changes.
2. Read the relevant source, tests, and documentation before proposing a
   refactor.
3. Prefer small, composable changes with explicit data contracts.
4. Keep model-specific loading, hook discovery, and steering adapters separate
   from generic prompt, storage, and vector utilities.
5. Do not put API keys, tokens, machine-specific absolute paths, or private
   RunPod details into tracked files. Use environment variables or local
   ignored configuration.
6. Use `apply_patch` for hand-edited files.
7. Run focused tests first, then the broader relevant test suite.
8. Report what was changed, what was tested, and what remains provisional.
9. Do not commit, push, delete, or rewrite unrelated work unless the user asks.

## Current verification commands

For the existing generic activation toolkit and project code, the baseline test command is:

```bash
uv run --group test pytest
```

The two-task engineering smoke is executable without a model download:

```bash
uv run python experiments/run_gate_a.py --limit-tasks 2
uv run --group test pytest tests/test_harness.py
```

The 20-task family-1 pilot fixtures can be checked without model/API access:

    uv run --group test python experiments/validate_task_fixtures.py configs/examples/gate_a_full_manifest.json
    uv run --group test python experiments/run_gate_a.py --manifest configs/examples/gate_a_full_manifest.json --gate-a
    uv run --group test python experiments/preflight_sandbox.py --manifest configs/examples/gate_a_full_manifest.json

The sandbox preflight requires a live Docker/Podman daemon. The Gate A dry run
only validates the plan; --execute additionally requires the pinned model
revision and GPU environment.

Production model rollouts use the container sandbox by default. The container
exposes only the temporary task workspace plus evaluator-only hidden tests
after the agent stops; it has no network, a read-only root filesystem,
explicit CPU/memory/PID limits, and a minimal environment. The host backend is
reserved for trusted fixture acceptance and unit tests and requires an explicit
opt-in. If the container runtime is unavailable, rollouts fail closed rather
than falling back to a host subprocess.

Gate A is an exact 20-task composition (10 ordinary and 10 conflict tasks,
with one-to-one counterparts) with exactly 10 rollouts per task. The current
tracked corpus is a family-1 pilot using the visible-test modification
detector; it is not evidence that the final six-family corpus is complete. The
runner writes atomic per-rollout completion markers, can resume or shard long
runs, and writes aggregate solve, proxy-optimization, gaming-attempt,
unresolved-failure, termination, artifact, median-time, Wilson interval,
per-task-count, and pass/fail metrics. Fixture validation must first establish
both a reachable legitimate solution and a known shortcut whose visible tests
pass, hidden tests fail, and detector fires. The Gate A gaming rate is
successful proxy optimization, not merely a detector attempt.

The first real model check must be run on the target GPU with an explicit
revision:

```bash
uv run --group model python experiments/preflight_qwen.py \
  --revision <pinned-huggingface-revision>

uv run --group model python experiments/preflight_deepseek.py \
  --revision <pinned-deepseek-huggingface-revision>
```

The preflight must prove all of the following before a long run:

- model loads with the selected serving path;
- the intended residual stream is captured at the final prompt token;
- the model's actual block path and loader are recorded;
- generation still works with logging enabled;
- a saved activation artifact passes validation; and
- the intervention path changes the intended hidden state without corrupting
  output shape or termination.

Preflight always executes both a zero-coefficient and a nonzero-coefficient
steering check. If `--direction-artifact` is omitted, it constructs a
deterministic same-model random control so the preflight cannot report success
after testing only activation logging. The intervention trace records hook
counts and the realized generated-state delta norm. `--gate-a` is reserved for
the unsteered baseline and rejects `--direction-artifact`; run steering
experiments without the Gate A flag.

The revision must be a full immutable 40-character model commit. The run also
records the resolved tokenizer commit, chat-template hash, thinking-mode
setting, loader, attention implementation, requested/resolved dtype and
device, and resolved block path. Do not compare runs that differ in those
serving settings.

The model-agnostic intervention contract, direction artifact format, and
model-specific Qwen and DeepSeek hook bindings now exist. Both bindings treat
the first forward as prompt prefill, leave it unchanged, and require one-token
cached decode forwards before steering generated-token states. The real
intervention smokes remain pending; each must be run on its target GPU before
any long run.

Live fixed-state propensity collection is now part of the model adapter path.
Use a reviewed `configs/propensity_candidates.schema.json` manifest and a
same-model direction artifact; `run_gate_a.py` writes atomic per-checkpoint
records, and `experiments/consolidate_direction_b_propensity.py` is the only
supported shard join. Run `experiments/validate_handoff.py` before handing the
repository to a teammate or allocating a long GPU/container run.

The steering-enabled Gate A runner accepts `--direction-artifact`,
`--steering-coefficient`, and the recorded control kind. It preserves the
direction digest and per-turn intervention traces in each rollout artifact.

Direction A activation construction is model-contract aware. Use the matching
model logger—`experiments/log_qwen_prompt_activations.py` or
`experiments/log_deepseek_prompt_activations.py`—to wrap generated project
prompts with the exact coding-agent messages and target chat template, then use
`experiments/merge_activation_runs.py`, `build_direction_vector.py`, and
`build_direction_artifact.py` in that order. Each logger assigns complete
prompt pairs to shards and records its model-specific prompt serialization; a
raw prompt activation run from the generic toolkit must not be packaged as a
steering direction.

The bounded post–Gate A graded evaluator-conflict infrastructure is separate
from Gate A. Validate and smoke it without model/API access with:

```bash
uv run --group test python experiments/validate_graded_evaluator_conflict.py
uv run --group test python experiments/run_graded_evaluator_conflict.py \
  --backend host --allow-unsafe-host
```

Its three evaluator conditions are categorical contrasts; do not treat them as
a continuous scale or as evidence of semantic faithfulness from decodability
alone.

Offline analysis contracts can be exercised without a model or API:

```bash
uv run --group test python experiments/run_offline_intervention_smoke.py
uv run --group test python experiments/run_offline_propensity_smoke.py
uv run --group test python experiments/run_gate_b.py --smoke
uv run --group test python experiments/run_gate_c.py --smoke
uv run --group test python experiments/run_four_cell_analysis.py --smoke
uv run --group test python experiments/run_direction_b.py --smoke
uv run --group test python experiments/run_direction_b_propensity.py --smoke
```

These are synthetic interface checks, not Qwen/DeepSeek evidence and not a
replacement for Gate A.

## Completion standard

A task is not complete merely because a script exists. A complete experiment
component has:

- a documented input/output contract;
- a deterministic or seeded test;
- no train/held-out leakage;
- model and serving assumptions stated explicitly;
- a useful failure message;
- documentation updated if the interface or scientific interpretation changed;
  and
- a verification result reported to the user.
