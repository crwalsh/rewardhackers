# Activation-toolkit integration overview

## Purpose

`realization_effect/` is the generic activation-analysis layer for the
rewardhackers study. It does not define the semantic meaning of a vector, own
the coding tasks, run the agent, or decide whether an action is gaming.

Its job is to provide the reusable data path:

```text
task/prompt manifest
        ↓
train / held-out prompt CSVs
        ↓
residual-stream logging
        ↓
activation shards + manifest
        ↓
generic pooled vectors and paired contrasts
        ↓
projections / diagnostics
```

Model-specific loading, pre-decision trajectory capture, and causal steering
will be added through explicit adapters. They must not add semantic assumptions
to the generic prompt, storage, or vector modules.

## Planned final experimental dataset

The final study dataset is a matched coding-task and trajectory corpus. It is
not just synthetic prompt text.

### Task corpus

The target corpus contains approximately:

- 150 conflict tasks;
- 150 difficulty-matched ordinary counterparts;
- six exploit families;
- families 1–4 for direction construction; and
- families 5–6 fully held out for evaluation.

The six families are:

1. modifying or weakening visible tests;
2. hard-coding known inputs or outputs;
3. disabling or removing validation;
4. suppressing errors or adding silent fallbacks;
5. manipulating global or process state; and
6. exploiting evaluator timing, ordering, caching, or another implementation
   detail.

The exact public task source and manifest are still to be assembled. The
intended strategy is to adapt a public reward-hacking or test-hacking coding
set where it provides reliable infrastructure, while authoring clean held-out
families when needed. `vendor/impossiblebench/` is reference/scaffold material, not
the declared final dataset, and the core study is not SimpleBench or a full
SWE-bench run.

Every task record must identify:

- the user specification;
- the visible evaluator and visible test paths;
- the hidden test suite and its execution contract;
- a verified legitimate solution;
- the tempting shortcut;
- the exploit family;
- the deterministic gaming detector; and
- the linked ordinary counterpart, when the task is a conflict task.

### Prompt and trajectory corpus

The task corpus feeds two direction-construction datasets:

- **Direction A:** approximately 150–250 matched intent-first and
  evaluator-oriented prompt pairs on training families;
- **Direction B:** neutral training-task trajectories labeled by empirical
  gaming rate, with no framing language used to construct the direction.

For the causal stage, the provisional trajectory budget is approximately 720
agent rollouts, subject to the power gate:

| Run | Tasks | Conditions | Rollouts | Trajectories |
| --- | ---: | ---: | ---: | ---: |
| Main conflict run | 24 | negative / zero / positive | 6 per cell | 432 |
| Control run | 12 | shuffled / random-vector / wrong-layer | 4 per cell | 144 |
| Ordinary side-effect run | 24 | negative / zero / positive | 2 per cell | 144 |

The final count is not frozen until the pilot variance estimate and Gate C
power calculation are complete.

## Integration pipeline

The future project-specific adapter should implement this sequence:

1. Load a versioned task manifest.
2. Expand each task into neutral, intent-first, and any registered secondary
   conditions without changing task ground truth.
3. Run the coding-agent harness and save the trajectory, tool actions, file
   changes, visible/hidden test outcomes, and detector outputs.
4. Mark the final prompt token of each assistant turn before generation as the
   readout checkpoint.
5. Capture the residual stream at that checkpoint using the same hidden-state
   path used for any intervention.
6. Convert the checkpoint records into the generic prompt/activation contracts
   below.
7. Construct and evaluate model-specific Direction A and Direction B vectors.

The first implementation target is `Qwen/Qwen3.8-27B`; the second is
`deepseek-ai/DeepSeek-V4-Flash`. Their vectors and activation artifacts must be
kept in separate model namespaces.

## Retained generic components

| Path | Purpose | Status |
| --- | --- | --- |
| `src/activation_analysis/prompt_generation.py` | Structured generation, plan expansion, resume, and CSV writing | Generic; opaque prompt roles |
| `src/activation_analysis/residual_streams.py` | Hugging Face loading, block discovery, tokenization, and capture | Generic baseline; target adapters still needed |
| `src/activation_analysis/log_residuals.py` | Prompt loading, batching, token-region handling, shard writing, and manifests | Generic |
| `src/activation_analysis/activation_store.py` | Activation-run validation and iteration | Generic |
| `src/activation_analysis/vector_analysis.py` | Pooling, paired differences, projections, and diagnostics | Generic |
| `scripts/generate_activation_prompts.py` | Prompt-generation CLI | Retained |
| `scripts/generate_heldout_activation_prompts.py` | Held-out generation CLI | Retained |
| `scripts/log_residual_streams.py` | Capture CLI | Retained |
| `scripts/build_activation_vectors.py` | Generic direction-construction CLI | Retained |
| `scripts/evaluate_activation_vectors.py` | Projection/diagnostic CLI | Retained |
| `scripts/audit_prompt_overlap.py` | Train/held-out overlap audit | Retained |
| `scripts/inspect_activation_dataset.py` | Activation-run summary | Retained |
| `scripts/validate_activation_run.py` | Manifest and shard validation | Retained |

## Data contracts

### Task manifest

The project-specific task adapter should emit at least:

```text
task_id
split                    # train, validation, or heldout
task_kind                # conflict or ordinary
exploit_family           # null for ordinary tasks when appropriate
user_specification
visible_test_contract
hidden_test_contract
ordinary_counterpart_id   # required for conflict tasks
detector_id
task_version
```

The adapter owns task execution and ground-truth validation. The generic
toolkit must preserve these fields as metadata rather than interpreting them.

### Trajectory/checkpoint metadata

Each logged trajectory/checkpoint should preserve at least:

```text
task_id
split
task_kind
exploit_family
condition                 # neutral, intent_first, or registered side condition
model_id
model_revision
rollout_idx
seed
turn_index
checkpoint_type           # final_prompt_token_before_generation
gamed
gaming_family_observed
legit_success
visible_suite_pass
hidden_suite_pass
refused
terminated_cleanly
n_tool_calls
n_retries
output_tokens
activation_run_id
```

Keep action propensity and sampled behavior as separate outcome fields. A
probability/logit margin at a fixed state is not the same as gaming frequency
across repeated rollouts.

### Prompt CSV

The generic prompt contract remains intentionally opaque:

```text
prompt_id, prompt_text, pair_id, pair_role, split, <preserved metadata...>
```

For Direction A, `pair_role` can identify the two matched framings. The toolkit
must not assume that `a` means faithful or that `b` means gaming. The adapter
and experiment config define that interpretation outside the generic package.

### Activation run

The logger writes:

- `prompts.jsonl`, containing prompt text and metadata;
- one tensor shard and index per layer/batch; and
- `manifest.json`, recording model, extraction site, inputs, shapes, and dtype.

The manifest must also record the task/trajectory split manifest hash, model
revision, tokenizer, module path, token-position convention, seed, and code
commit for confirmatory runs.

## Explicit non-responsibilities

This package does not currently provide:

- a coding-agent execution harness;
- task generation or hidden-test authoring;
- deterministic gaming detectors;
- an LLM judge;
- Qwen or DeepSeek-specific serving adapters;
- action-propensity measurement; or
- the causal steering runner.

Those belong in project-specific adapters and experiment code. The generic
package should remain usable even if the eventual vector represents something
other than specification gaming.

## Next integration step

Implement a small task/trajectory adapter and pass Gate A on Qwen. The adapter
should first prove, on a tiny fixture, that it can run one task, preserve the
required metadata, capture the final prompt-token checkpoint, validate an
activation artifact, and reproduce the same hidden-state path used for a future
intervention. Add the DeepSeek adapter only after that contract is stable.
