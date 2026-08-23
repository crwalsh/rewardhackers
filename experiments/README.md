# Experiment entry points

This directory will contain runnable experiment pipelines and analysis entry
points. It should orchestrate modules from `src/rewardhackers/` and the generic
activation primitives in `realization_effect/` without embedding model,
dataset, or steering constants directly in scripts.

The first project-specific entry point is
`generate_direction_a_prompts.py`. It loads the canonical task manifest,
expands only eligible training tasks, delegates opaque paired generation to
the generic toolkit, and writes validated task-conditioned prompt records.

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
