# Experiment entry points

This directory will contain runnable experiment pipelines and analysis entry
points. It should orchestrate modules from `src/rewardhackers/` and the generic
activation primitives in `realization_effect/` without embedding model,
dataset, or steering constants directly in scripts.

Do not store raw trajectories, activations, or generated outputs here; put those
under the ignored local data directories described in `data/README.md`.
