# Offline analysis contracts

This package provides testable analysis machinery without model or API
access:

- `gate_b.py` selects among configured layers using train/validation framing
  labels, checks task/family group leakage, evaluates held-out framing AUC,
  and reports a shuffled-label control;
- `direction_b.py` joins completed neutral rollout activation artifacts (or
  accepts flat records), aggregates repeated outcomes at the task level,
  fits a regularized binomial-logistic model using gaming counts and rollout
  counts, evaluates held-out exploit families, and reports a shuffled-target
  control;
- `analyze_direction_b_propensity` consumes neutral fixed-state propensity
  records from the Torch-preserving candidate scorer. It fits a separate
  continuous task-level ridge direction to the mean, per-token-normalized
  gaming-minus-faithful log-probability margin. It never treats the margin as
  a sampled gaming label and reports its own held-out-family and shuffled
  controls;
- `gate_c.py` estimates rollouts per task from clustered pilot variation while
  preserving the provisional budget in `config.md`; and
- `four_cell.py` validates and aggregates the four preregistered Direction A/
  Direction B comparison cells.

These modules consume stored or synthetic records. Their outputs are
engineering reports, not evidence that a direction represents specification
faithfulness. Families 5–6 are never used for layer or hyperparameter
selection. Both Direction B paths treat the task as the independent unit:
the behavior path models repeated neutral rollout counts, while the propensity
path aggregates repeated fixed-state measurements of action preference.

Offline smoke commands are in `experiments/README.md`.
