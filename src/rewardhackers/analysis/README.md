# Offline analysis contracts

This package provides testable analysis machinery without model or API
access:

- `gate_b.py` selects among configured layers using train/validation framing
  labels, checks task/family group leakage, evaluates held-out framing AUC,
  and reports a shuffled-label control;
- `gate_c.py` estimates rollouts per task from clustered pilot variation while
  preserving the provisional budget in `config.md`; and
- `four_cell.py` validates and aggregates the four preregistered Direction A/
  Direction B comparison cells.

These modules consume stored or synthetic records. Their outputs are
engineering reports, not evidence that a direction represents specification
faithfulness. Families 5–6 are never used for Gate B layer or hyperparameter
selection.

Offline smoke commands are in `experiments/README.md`.
