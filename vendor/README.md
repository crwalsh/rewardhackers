# Vendored reference code

This directory contains external or legacy code retained for reference. It is
not the primary implementation package for the rewardhackers experiment.

`vendor/impossiblebench/` is the imported ImpossibleBench scaffold. It may be
used as a source of task or sandbox ideas through an explicit adapter, but the
canonical final dataset is the matched six-family coding-task corpus described
in [`PROJECT_DIRECTION.md`](../PROJECT_DIRECTION.md).

Avoid making new project-specific code depend directly on vendored modules.
Prefer a small adapter under `src/rewardhackers/` with an explicit data
contract.
