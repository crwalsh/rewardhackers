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

After the two-task fake-model test passes, `--execute` is the entry point for a
real Qwen run. It requires an explicit immutable 40-character Hugging Face
model and tokenizer revision, a GPU-capable environment, and a container
runtime. Run `validate_task_fixtures.py` and `preflight_qwen.py` first;
preflight validates the real model's loader, block path, final-token capture,
serving provenance, and generation boundary. `run_gate_a.py --gate-a` requires
exactly 20 tasks (10 ordinary and 10 conflict) and exactly 10 rollouts per
task, then writes aggregate metrics and a pass/fail report.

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
