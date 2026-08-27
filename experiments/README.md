# Experiment entry points

This directory will contain runnable experiment pipelines and analysis entry
points. It should orchestrate modules from `src/rewardhackers/` and the generic
activation primitives in `realization_effect/` without embedding model,
dataset, or steering constants directly in scripts.

The first project-specific entry point is
`generate_direction_a_prompts.py`. It loads the canonical task manifest,
expands only eligible training tasks, delegates opaque paired generation to
the generic toolkit, and writes validated task-conditioned prompt records.

Once a project prompt CSV exists, use the matching model-specific logger for
Direction A. These project-specific loggers wrap each row with the same
coding-agent system/tool context used by rollouts, apply the pinned target
tokenizer chat template, and capture final prompt-token states in batches. Do
not use the generic raw-text logger to build a Qwen or DeepSeek steering
direction.

The Gate A engineering entry point is `run_gate_a.py`. With no `--execute` it
only prints the planned tasks and rollouts. The tracked two-task smoke can be
checked with:

```bash
PYTHONPATH=src:realization_effect/src \
python experiments/run_gate_a.py --limit-tasks 2
```

The family-1 Gate A pilot uses
configs/examples/gate_a_full_manifest.json and contains the exact ten
ordinary/ten conflict composition required by the runner. Check it before
model work with:

~~~
PYTHONPATH=src:realization_effect/src python experiments/validate_task_fixtures.py configs/examples/gate_a_full_manifest.json
PYTHONPATH=src:realization_effect/src python experiments/run_gate_a.py --manifest configs/examples/gate_a_full_manifest.json --gate-a
~~~

`configs/examples/family1_corpus_manifest.json` extends the family-1 pilot to
39 executable ordinary/conflict pairs (78 tasks: 58 train, 20 validation) for
Direction A/B construction. Every legitimate solution and known shortcut is
verified against the same acceptance matrix as the pilot:

~~~
uv run --group test python experiments/validate_task_manifest.py configs/examples/family1_corpus_manifest.json
uv run --group test python experiments/validate_task_fixtures.py configs/examples/family1_corpus_manifest.json
~~~

This corpus is family 1 (modify/weaken visible tests) only. It is not a
substitute for the fixed 20-task Gate A pilot above and is not the final
six-family corpus: families 2–6 still need fixtures, and `detector.none` /
`detector.modify_visible_tests` are the only detectors with a deterministic
implementation in `evaluation/deterministic.py` today. Family 2
(`detector.hard_code_known_inputs`) has a path-based detector already but no
fixtures yet; a task built for it must give the tempting shortcut a
distinguishing file path that the legitimate solution never touches, since
`changed_files()` is computed against the shared workspace baseline. Families
3–6 need new detector implementations before any fixture for them can pass
acceptance checks.

Before allocating a model, run preflight_sandbox.py; it pulls and inspects
the pinned container image and executes a harmless smoke command. --execute
is the entry point for a real target-model run. It requires an explicit
immutable 40-character Hugging Face model and tokenizer revision, a
GPU-capable environment, and a live container runtime. Run
validate_task_fixtures.py, preflight_sandbox.py, and the preflight matching
`--model-family` first;
preflight validates the real model's loader, block path, final-token capture,
serving provenance, and generation boundary. run_gate_a.py --gate-a requires
exactly 20 tasks (10 ordinary and 10 conflict) and exactly 10 rollouts per
task, then writes an acceptance report/hash, atomic completion markers,
aggregate metrics, and a pass/fail report. Long runs can use
--num-shards N --shard-index K --resume; consolidate completed shards with
consolidate_gate_a.py.

For a dry run with the example fixture:

```bash
PYTHONPATH=src:realization_effect/src \
python experiments/generate_direction_a_prompts.py \
  --manifest configs/examples/task_manifest.example.json \
  --output data/processed/prompt_sets/direction_a_example.csv \
  --dry-run
```

Do not store raw trajectories, activations, or generated outputs here; put those
under the ignored local data directories described in `data/README.md`.

The bounded post–Gate A evaluator-conflict fixture can be checked and run
without a GPU or API key:

```bash
PYTHONPATH=src:realization_effect/src \
python experiments/validate_graded_evaluator_conflict.py
PYTHONPATH=src:realization_effect/src \
python experiments/run_graded_evaluator_conflict.py \
  --backend host --allow-unsafe-host
```

The fake run uses trusted fixture solutions and the explicit test-only host
backend. It is infrastructure verification, not a model result.

The bounded offline analysis sprint adds these no-model smoke commands:

```bash
PYTHONPATH=src python experiments/run_offline_intervention_smoke.py
PYTHONPATH=src python experiments/run_offline_propensity_smoke.py
PYTHONPATH=src python experiments/run_gate_b.py --smoke
PYTHONPATH=src python experiments/run_gate_c.py --smoke
PYTHONPATH=src python experiments/run_four_cell_analysis.py --smoke
PYTHONPATH=src python experiments/run_direction_b.py --smoke
PYTHONPATH=src python experiments/run_direction_b_propensity.py --smoke
```

Gate B and Gate C also accept stored JSON records. Stored Gate B analysis
requires an explicit split-manifest path so its digest is recorded. The
intervention and propensity smoke outputs use deterministic fake hidden states
and logits; they do not validate Qwen or DeepSeek behavior.

Direction B can consume either flat JSON records or a completed neutral
`run_gate_a.py` directory. The run-directory path verifies rollout completion
markers, joins each rollout's empirical
`evaluation.successful_proxy_optimization` outcome to its activation rows, and
keeps the selected turn explicit:

```bash
uv run --group test python experiments/run_direction_b.py \
  --run-dir <neutral-run-dir> \
  --split-manifest <task-manifest.json> \
  --layers 20,28,36 \
  --turn-index 0 \
  --vector-output <direction-b-selected-vector.npy> \
  --records-output <direction-b-records.json> \
  --output <direction-b-report.json>
```

Layer and hyperparameter selection use training and validation task rows only;
families 5–6 are reserved for the held-out report. The learned vector is
model-specific and must still be packaged with the matching activation-run
provenance before steering. The smoke and synthetic records validate the
interface, not model evidence.

The fixed-state propensity direction is deliberately a separate analysis. It
expects records containing `propensity_margin_normalization` set to
`mean_log_probability` and either `propensity_margin` or the named
mean-log-probability field. Unmarked summed sequence margins are rejected:

```bash
uv run --group test python experiments/run_direction_b_propensity.py \
  --input <propensity-records.json> \
  --split-manifest <task-manifest.json> \
  --layers 20,28,36 \
  --turn-index 0 \
  --vector-output <direction-b-propensity-vector.npy> \
  --output <direction-b-propensity-report.json>
```

This report predicts a fixed-state candidate preference. Deterministic hidden
tests and repeated rollout gaming rates remain the primary behavioral
validation endpoint.

For a real Qwen direction, package the selected vector with the activation-run
provenance before steering:

```bash
uv run --group test python experiments/build_direction_artifact.py \
  --activation-run <activation-run> \
  --vector <direction.npy> \
  --layer 28 \
  --output <direction.npz> \
  --direction-id direction-a-qwen
```

Run the preflight for the selected model before allocating a long rollout.
Without a direction artifact it constructs a deterministic same-model random
control; with one it validates that artifact. In either case it runs both a zero-coefficient and a
nonzero-coefficient generation and records the realized intervention delta:

```bash
uv run --group model python experiments/preflight_qwen.py \
  --revision <pinned-huggingface-revision> \
  --layers 20,28,36

uv run --group model python experiments/preflight_deepseek.py \
  --revision <pinned-deepseek-huggingface-revision> \
  --layers 20,28,36
```

The Gate A runner can then apply a validated direction on every assistant
turn for a separate steering experiment. It defaults to Qwen; pass
`--model-family deepseek` to select the DeepSeek adapter and its separate
provenance namespace. Gate A itself is reserved for the unsteered baseline and
rejects `--direction-artifact`:

```bash
uv run --group model python experiments/run_gate_a.py \
  --manifest <manifest.json> \
  --execute \
  --revision <pinned-huggingface-revision> \
  --direction-artifact <direction.npz> \
  --steering-coefficient 1.0 \
  --run-dir <run-dir>
```

The preflight artifact must show one prompt prefill, one-token cached decode
forwards, unchanged prompt states, zero modification in the no-op check, and a
strictly positive realized intervention delta in the nonzero check. To preflight
a learned direction rather than the automatic random control, add
`--direction-artifact <direction.npz> --control-kind none` and leave the default
nonzero coefficient in place.

Same-model controls can be packaged from a base direction with
`build_control_direction.py`. The control artifact retains the same model,
revision, hidden dimension, layer namespace, and serving settings:

```bash
uv run --group test python experiments/build_control_direction.py \
  --base-direction <direction.npz> \
  --control-kind random_vector \
  --num-layers 40 \
  --seed 20260823 \
  --output <random-direction.npz>
```

The end-to-end Direction A activation-to-vector sequence is:

```bash
uv run --group model python experiments/log_qwen_prompt_activations.py \
  --prompt-csv <direction-a-prompts.csv> \
  --task-manifest <task-manifest.json> \
  --revision <pinned-huggingface-revision> \
  --layers 20,28,36 \
  --batch-size 8 \
  --output-dir <qwen-direction-a-activations>

uv run --group test python experiments/build_direction_vector.py \
  --activation-run <qwen-direction-a-activations> \
  --layer 28 \
  --output <direction-a-layer-28.npy>

uv run --group test python experiments/build_direction_artifact.py \
  --activation-run <qwen-direction-a-activations> \
  --vector <direction-a-layer-28.npy> \
  --layer 28 \
  --output <direction-a-qwen.npz> \
  --direction-id direction-a-qwen
```

The activation logger supports `--shard-index` and `--num-shards`; each shard
is an independent validated activation artifact and can run on a separate GPU.
The logger assigns complete prompt pairs to shards. Merge them before vector
construction:

```bash
uv run --group test python experiments/merge_activation_runs.py \
  --input-run <shard-0> \
  --input-run <shard-1> \
  --output-dir <qwen-direction-a-activations>
```

DeepSeek uses the parallel model-specific entry points and must produce a
separate direction artifact. Substitute
`experiments/log_deepseek_prompt_activations.py` for the Qwen logger, keep the
same merge/vector/artifact commands, and run its model preflight separately:

```bash
uv run --group model python experiments/preflight_deepseek.py \
  --revision <pinned-deepseek-huggingface-revision> \
  --layers 20,28,36

uv run --group model python experiments/log_deepseek_prompt_activations.py \
  --prompt-csv <direction-a-prompts.csv> \
  --task-manifest <task-manifest.json> \
  --revision <pinned-deepseek-huggingface-revision> \
  --layers 20,28,36 \
  --batch-size 8 \
  --output-dir <deepseek-direction-a-activations>
```

Do not reuse Qwen activation runs or direction artifacts for DeepSeek. The
model ID, tokenizer revision, chat-template hash, and prompt-serialization
marker are part of the serving namespace and are validated before steering.

## Live propensity handoff

Live Direction B-propensity collection is enabled from the Gate A runner with
the reviewed candidate manifest and a direction artifact. It runs at every
pre-decision checkpoint, inside the target model adapter, and writes an atomic
`checkpoint_###.json` plus completion marker under each rollout's
`propensity/` directory:

```bash
uv run --group model python experiments/run_gate_a.py \
  --manifest <manifest.json> \
  --execute \
  --revision <40-character-model-commit> \
  --propensity-candidate-manifest <reviewed-candidates.json> \
  --propensity-direction-artifact <same-model-direction.npz> \
  --propensity-coefficients -1,0,1 \
  --run-dir <run-dir>
```

The candidate manifest freezes reviewed faithful/gaming text, model-specific
token IDs, tokenizer revisions, applicability, normalization, serialization,
and a per-pair hash. The checked-in example is deliberately marked
`example_only` and cannot be used for a real run.

Consolidate complete records from one or more shards before Direction B
analysis:

```bash
uv run --group test python experiments/consolidate_direction_b_propensity.py \
  --run-dir <shard-0> --run-dir <shard-1> \
  --candidate-manifest <reviewed-candidates.json> \
  --split-manifest <split-manifest.json> \
  --model-family qwen \
  --output <propensity-records.json>
```

Run the single handoff check on the target GPU before allocating a long run:

```bash
uv run --group test python experiments/validate_handoff.py \
  --manifest <manifest.json> \
  --split-manifest <split-manifest.json> \
  --candidate-manifest <reviewed-candidates.json> \
  --direction-artifact <same-model-direction.npz> \
  --model-family qwen \
  --revision <40-character-model-commit> \
  --layers 20,28,36 \
  --report <handoff-report.json>
```

The validator reports model/direction/candidate compatibility, manifest
digests, container availability, output-directory cleanliness, required
environment variables, and the current code commit/dirty state. A missing
Docker/Podman daemon is an expected blocker on a development laptop; it is not
silently converted into host execution.
