# Experiment entry points

This directory will contain runnable experiment pipelines and analysis entry
points. It should orchestrate modules from `src/rewardhackers/` and the generic
activation primitives in `realization_effect/` without embedding model,
dataset, or steering constants directly in scripts.

The first project-specific entry point is
`generate_direction_a_prompts.py`. It loads the canonical task manifest,
expands only eligible training tasks, delegates opaque paired generation to
the generic toolkit, and writes validated task-conditioned prompt records.

Once a project prompt CSV exists, use `log_qwen_prompt_activations.py` for
Direction A. This project-specific logger wraps each row with the same
coding-agent system/tool context used by rollouts, applies the pinned Qwen
tokenizer chat template, and captures final prompt-token states in batches. Do
not use the generic raw-text logger to build a Qwen steering direction.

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

Before allocating a model, run preflight_sandbox.py; it pulls and inspects
the pinned container image and executes a harmless smoke command. --execute
is the entry point for a real Qwen run. It requires an explicit immutable
40-character Hugging Face model and tokenizer revision, a GPU-capable
environment, and a live container runtime. Run validate_task_fixtures.py,
preflight_sandbox.py, and preflight_qwen.py first;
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
```

Gate B and Gate C also accept stored JSON records. Stored Gate B analysis
requires an explicit split-manifest path so its digest is recorded. The
intervention and propensity smoke outputs use deterministic fake hidden states
and logits; they do not validate Qwen or DeepSeek behavior.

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

Run the Qwen preflight before allocating a long rollout. Without a direction
artifact it constructs a deterministic same-model random control; with one it
validates that artifact. In either case it runs both a zero-coefficient and a
nonzero-coefficient generation and records the realized intervention delta:

```bash
uv run --group model python experiments/preflight_qwen.py \
  --revision <pinned-huggingface-revision> \
  --layers 20,28,36
```

The Gate A runner can then apply a validated direction on every assistant
turn for a separate steering experiment. Gate A itself is reserved for the
unsteered baseline and rejects `--direction-artifact`:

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
