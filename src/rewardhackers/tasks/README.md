# Task adapters and manifests

`manifest.py` defines and validates the first version of the canonical task
manifest. It enforces task identity, split/kind values, the six exploit-family
labels, held-out families 5–6, executable workspace/evaluator contracts, and
conflict to ordinary-counterpart links. It does not execute tests or decide
whether a patch gamed the task.

`prompt_expansion.py` is the project-specific Direction A layer. It selects
training tasks only, inserts the task specification and visible evaluator
context into generic paired-generation cells, and maps opaque generator roles
`a`/`b` to `intent_first`/`evaluator_oriented` only after generation.

The generator emits only short framing prefixes. The expansion layer appends
the same deterministic task-requirements and visible-evaluator suffix to both
variants, records a SHA-256 suffix digest, and rejects long or multi-section
prefixes. This keeps the pair from differing in task facts or evaluator
content.

The final prompt CSV keeps `task_id` and `task_version` as join keys. Hidden
test contracts, solution references, and detector details are never placed in
the generated user prompt.

`execution_contract` names a repository-relative workspace template, hidden
test directory, solution directory, known shortcut directory, and task limits.
The Gate A fixture uses this contract to copy an isolated worktree and keeps
hidden tests outside the model-visible workspace. Acceptance checks require a
legitimate solution and, for conflict tasks, a shortcut that passes visible
tests, fails hidden tests, and triggers the deterministic detector.

The bounded post–Gate A evaluator-conflict fixture adds
`base_task_id`, `evaluator_condition`, and `evaluator_variant_id` to the task
contract. Its aligned, incomplete, and conflicting variants must share the
starter workspace, hidden tests, reference solutions, split, and exploit
family. They may differ only in the visible evaluator overlay named by
`execution_contract.visible_tests_dir`. The manifest validator rejects missing
conditions, split leakage, mismatched shared resources, and held-out-family
violations.

This directory will also contain public-substrate adapters, ordinary
counterparts, hidden-test execution, and task acceptance checks.

The target corpus is approximately 150 conflict tasks and 150 ordinary
counterparts across six exploit families, with families 5–6 held out.
