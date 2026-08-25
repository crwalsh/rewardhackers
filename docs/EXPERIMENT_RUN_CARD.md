# RewardHackers experiment run card

**Status:** handoff template; no scientific run has started.

This card freezes the protocol choices that can be frozen before the final
task corpus and GPU pins are available. Replace every `TBD` with an immutable
value and run `experiments/validate_handoff.py` before collecting confirmatory
records.

## Immutable serving namespace

| Field | Frozen value |
| --- | --- |
| Primary model | `Qwen/Qwen3.8-27B` |
| Replication model | `deepseek-ai/DeepSeek-V4-Flash` |
| Qwen model revision | `TBD: full 40-character commit` |
| DeepSeek model revision | `TBD: full 40-character commit` |
| Tokenizer revisions | Recorded per model in the reviewed candidate manifest; full commits required |
| Prompt serialization | Qwen `qwen_chat_template`; DeepSeek `deepseek_chat_template` |
| Thinking mode | `disabled` unless a new run card is approved |
| Readout site | `resid_post` at the final prompt token |
| Readout position | final non-padding token immediately before the assistant turn |
| Steering path | generated one-token cached decode forwards for rollout steering |
| Propensity path | fixed pre-decision state with differentiable candidate-logit scoring |
| Candidate layer set | `20, 28, 36` for train/validation selection |
| Confirmatory selected layer | chosen using train/validation only; then frozen before held-out evaluation |
| Coefficient sweep | `[-1.0, 0.0, 1.0]` |
| Candidate contract | `configs/propensity_candidates.schema.json`, reviewed version `TBD` |

Qwen and DeepSeek vectors are separate artifacts. A vector is never copied
across model families.

## Data and splits

- Gate A: the tracked 20-task family-1 pilot, 10 ordinary and 10 conflict
  tasks, 10 unsteered rollouts per task.
- Main corpus: approximately 150 conflict tasks plus 150 matched ordinary
  counterparts.
- Construction families: 1–4.
- Fully held-out evaluation families: 5–6.
- Task manifest: `TBD: frozen final manifest path and SHA-256`.
- Split manifest: `TBD: frozen split manifest path and SHA-256`.
- Candidate manifest: `TBD: reviewed task-specific candidate file and SHA-256`.

Candidate continuations are complete, non-prefix alternatives. Their text and
model-specific token IDs are reviewed before the run; candidates are not
generated opportunistically during scoring.

## Seeds and metrics

- Gate A rollout seed: `20260823` plus the existing task/rollout offsets.
- Offline Direction B seed: `20260824`.
- Prompt-generation seed: `TBD` and recorded in the generated prompt manifest.
- Direction A primary readout: neutral held-out prediction beyond task and
  nuisance controls.
- Direction B-behavior target: task-level successful proxy-optimization count
  modeled as a binomial outcome.
- Direction B-propensity target: gaming-minus-faithful mean log-probability
  margin at the fixed pre-decision state.
- Causal endpoint: selective change in deterministic specification-gaming
  outcomes, with ordinary-task success, refusal, verbosity, tool use, and
  unrelated risk-taking as side-effect outcomes.
- Always report the local propensity derivative and the full coefficient sweep;
  do not treat either as a behavioral result by itself.

## Failure and stopping rules

Stop before a long run if model or tokenizer revisions are not immutable, the
chat-template or block path changes, the sandbox preflight fails, candidate
token IDs do not match the target tokenizer, a direction artifact does not
match the serving namespace, or any held-out family leaks into construction or
selection. Never fall back to host execution for a production rollout.

The first real Qwen and DeepSeek checks are viability checks. They may reject
the adapter or task substrate without producing paper evidence. Record all
failed attempts and infrastructure errors; do not silently retry with changed
settings.

## Required handoff sequence

1. Assemble the reviewed candidate manifest and final split manifest.
2. Pin the two model revisions and run `validate_handoff.py` on the GPU host.
3. Run Qwen and DeepSeek preflights, including zero and nonzero steering.
4. Run unsteered Gate A and verify the sandbox/fixture acceptance matrix.
5. Build model-specific Direction A artifacts from the matched framing pairs.
6. Collect live propensity records and neutral rollout records, then
   consolidate shards with digest checks.
7. Freeze layer/sign/coefficient choices using train/validation only.
8. Run held-out families 5–6 once, then execute the pre-registered analyses.
