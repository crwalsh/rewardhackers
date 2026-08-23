# Project-specific prompt generation

The project-specific generation layer lives here and is intentionally outside
`realization_effect/`.

`direction_a.json` describes the Luna-backed, task-conditioned generation
plan; its structure is documented by `direction_a.schema.json`. It does not
contain task text. The task manifest supplies the task ID,
specification, visible evaluator context, split, exploit family, and version.

The expansion code in `src/rewardhackers/tasks/prompt_expansion.py` converts
selected manifest records into generic paired cells, runs the opaque `a`/`b`
generator, and then maps those roles to project conditions:

- `a` → `intent_first`
- `b` → `evaluator_oriented`

For Direction A, the generic model returns only a bounded framing prefix. The
project appends an identical deterministic suffix containing the canonical task
requirements and visible evaluator context to both prefixes. Rows record the
prefix separately and include the suffix SHA-256 digest; validation requires
both pair members to share that digest.

The final CSV uses the project prompt-record schema and retains `task_id` as
the join key for later trajectories and activations. Direction B is not
generated here; it is constructed from neutral target-model trajectories and
empirical gaming rates.

Neutral records use the same schema but are emitted by the later task/agent
harness from the canonical user specification rather than by this paired
framing generator.
