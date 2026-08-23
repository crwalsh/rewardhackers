# Executable experiment configurations

This directory contains versioned configuration boundaries. The
`prompt_generation/` subdirectory already holds the project-specific
task-conditioned Direction A plan and its schemas. Full executable experiment
configurations will be added once the task manifest, model revisions, serving
path, layers, positions, and power-gated rollout counts are frozen.

The root [`config.md`](../config.md) remains the current LLM-facing planning
configuration. Do not copy secrets or machine-specific paths into either
location.
