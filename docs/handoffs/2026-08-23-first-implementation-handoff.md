# Handoff: first implementation slice

**Date:** 2026-08-23  
**Status:** historical handoff; superseded by the task-conditioned prompt
generation implementation added after this review. Changes are currently
uncommitted and have not been pushed  
**Reviewer:** next chat / collaborator

## What this pass was meant to do

The original pass implemented the first three engineering layers of the canonical
project direction:

1. make the synthetic prompt-generation plan use `gpt-5.6-luna` and express
   the user-intent versus evaluator-optimization contrast;
2. define a versioned task-manifest boundary with validation; and
3. add the first Qwen task/trajectory boundary for exact pre-generation
   residual capture and one-turn sampling.

It deliberately did **not** claim that the coding-agent experiment was ready
to run. Tool execution, hidden tests, gaming detectors, activation artifact
writing from trajectories, and steering remain separate work.

## Current scientific contract

The central contrast remains user intent versus evaluator/test-score
optimization. Audit or oversight awareness is secondary. The intended
evidential ladder is:

1. framing decodability;
2. neutral held-out transfer;
3. nuisance-controlled prediction; and
4. selective causal steering.

The target corpus remains approximately 150 conflict tasks plus 150 ordinary
counterparts. Families 1–4 are construction families; families 5–6 are held
out. The core study is not SimpleBench or a full SWE-bench run.

## What changed

### 1. Initial prompt-generation path (superseded)

Files:

- `realization_effect/configs/activation_analysis/synthetic_prompt_generation.json`
- `realization_effect/src/activation_analysis/prompt_generation.py`
- `realization_effect/scripts/generate_heldout_activation_prompts.py`

The initial version changed the generic toolkit plan to:

- uses provider `openai` and model `gpt-5.6-luna`;
- labels Direction A cells as `intent_first` versus
  `evaluator_oriented`;
- assigns training generation to exploit families 1–4 and the held-out cell
  to families 5–6; and
- writes to ignored `data/processed/prompt_sets/` paths by default.

The generic generator now dispatches to either the official OpenAI
Chat-Completions endpoint or the existing OpenRouter-compatible endpoint. The
OpenAI request uses `max_completion_tokens`, optional `reasoning_effort`, and
structured `response_format`. Generated rows include both the existing
`source_model` field and the `source_llm` alias expected by the overlap-audit
script.

That design was subsequently corrected. The generic plan is again opaque and
vector-agnostic, while the project-specific Luna plan now lives under
`configs/prompt_generation/direction_a.json`. The new expansion layer in
`src/rewardhackers/tasks/prompt_expansion.py` links generated rows to task IDs
and maps opaque roles to project conditions after generation. The OpenAI
request path now uses the declared completion-token and reasoning parameters;
a credentialed pilot request is still required.

### 2. Task-manifest contract

Files:

- `src/rewardhackers/tasks/manifest.py`
- `configs/task_manifest.schema.json`
- `configs/examples/task_manifest.example.json`
- `experiments/validate_task_manifest.py`
- `tests/test_task_manifest.py`

The Python validator now enforces:

- unique task IDs;
- split in `train`, `validation`, or `heldout`;
- task kind in `conflict` or `ordinary`;
- exploit family 1–6, with families 5–6 restricted to `heldout`;
- required user specification, visible/hidden evaluator contracts, detector,
  task version, legitimate solution contract, and tempting shortcut contract;
- `exploit_family=null` for ordinary tasks;
- a required existing ordinary counterpart for conflict tasks; and
- the counterpart being ordinary and in the same split.
- integer exploit-family labels without fractional truncation; and
- no reserved experimental labels inside arbitrary task metadata.

It accepts either a JSON object containing `tasks` or JSONL. It preserves
additional task-specific fields inside metadata so the runner can evolve
without destabilizing the core contract. It does not execute evaluator
commands, inspect patches, or judge gaming.

Try the checked-in fixture with:

```bash
PYTHONPATH=src python3 experiments/validate_task_manifest.py \
  configs/examples/task_manifest.example.json
```

### 3. Qwen pre-generation adapter

Files:

- `src/rewardhackers/models/qwen.py`
- `src/rewardhackers/agents/qwen_trajectory.py`
- `tests/test_qwen_adapter.py`

`QwenTrajectoryAdapter` currently:

- loads `Qwen/Qwen3.8-27B` through the retained generic
  `ResidualStreamLogger`;
- serializes messages with the target tokenizer's chat template;
- captures the final prompt token immediately before generation using
  `token_mode="final"`;
- returns one NumPy vector per requested layer in a
  `PreGenerationCheckpoint`;
- preserves task ID, trajectory ID, turn index, model revision, tokenizer ID,
  resolved block path, and condition metadata; and
- samples one assistant turn from the same serialized context.

`QwenTaskTrajectoryAdapter` adds canonical task metadata to that checkpoint,
rejects attempts to overwrite those labels through arbitrary metadata, and
requires an explicit seed when a seed is recorded.
It is a one-turn model boundary, not a tool runner. A future harness must pass
the updated message history after each tool action and call it again for later
turns.

Fallback message formatting is allowed only when explicitly enabled for
adapter tests. Confirmatory runs should use the real Qwen chat template.

## Verification completed

Passed:

- `python3 -m compileall -q src experiments tests realization_effect/src realization_effect/scripts`
- focused manifest and adapter smoke checks via `PYTHONPATH=src python3 - ...`;
- example manifest validation, including SHA-256 reporting;
- Luna-plan dry run: one job, 24 prompt rows, 3 estimated API requests;
- `git diff --check`.
- task-conditioned Direction A expansion with a fake request function;
- OpenAI request-shape smoke check; and
- generic-plan opacity check.

Not completed:

- `pytest` could not be run because the active environment does not have the
  `pytest` module;
- no Qwen checkpoint was loaded;
- no residual hook was exercised against a real model;
- no trajectory was executed in a sandbox;
- no hidden test or deterministic detector ran; and
- no API call was made to Luna.

## Review questions for the next chat

1. **Qwen model path:** Does the actual Qwen checkpoint load through
   `AutoModelForCausalLM` or require an `AutoProcessor`/custom model class?
   Verify the transformer block path and whether the final hooked output is
   truly the intended residual-stream site.
2. **Activation-site semantics:** The retained generic logger currently labels
   `resid_post` and `block_output`, but its hook implementation captures block
   output for both. Decide whether to fix that before Gate A.
3. **Luna API:** Run one credentialed structured-output request and verify the
   `max_completion_tokens`, `reasoning_effort`, temperature, and response
   schema combination. If the deployed model requires Responses API semantics,
   update the provider adapter before generating the corpus.
4. **Task substrate:** Decide which public coding-task source supplies the
   visible/hidden test infrastructure, then add a real manifest adapter rather
   than treating the example fixture as data.
5. **Prompt expansion:** The task-conditioned Direction A expansion is now in
   place. Review its training-family selection, task joins, and final CSV
   schema before using a real manifest; it is still prompt generation rather
   than the final trajectory dataset.

## Recommended next implementation order

1. Run the Qwen Gate A smoke test on one ordinary and one conflict fixture,
   including generation and a saved activation artifact.
2. Add task execution and hidden-test contracts around the manifest, with
   process isolation and deterministic detectors.
3. Add trajectory serialization and convert each pre-generation checkpoint to
   the generic activation-run contract.
4. Only then implement Direction A/B readouts, layer selection, and steering.

The main scientific risk at this point is not missing vector arithmetic. It is
whether the task/evaluator substrate and the model hook path faithfully encode
the intended pre-decision state without leakage or silent truncation.
