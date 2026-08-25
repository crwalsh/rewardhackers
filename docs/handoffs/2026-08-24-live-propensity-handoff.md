# Live propensity and handoff slice

**Date:** 2026-08-24
**Status:** implemented; real GPU/container checks remain pending.

## What changed

- Added `configs/propensity_candidates.schema.json` and a clearly non-
  experimental example manifest. The contract freezes candidate text, Qwen and
  DeepSeek token IDs, tokenizer revisions, task/family/split applicability,
  candidate hashes, review status, no-prefix validation, and mean-log-probability
  normalization.
- Added `rewardhackers.interventions.candidates` to resolve one reviewed pair
  for a task and model family.
- Added live Torch-preserving candidate scoring to the shared Qwen adapter.
  DeepSeek inherits the same machinery but supplies its own chat-template and
  model namespace. The adapter captures the final prompt state, injects it at
  the selected residual block, scores both continuations through the actual
  model, computes the directional derivative, and evaluates the coefficient
  sweep before serialization.
- Added optional live collection to `run_gate_a.py`. It can collect at every
  assistant-turn checkpoint without turning Gate A itself into a steered
  baseline. Per-checkpoint records are written atomically with digest markers
  under each rollout's `propensity/` directory.
- Added `analysis/propensity_store.py` and
  `experiments/consolidate_direction_b_propensity.py` for completion-marker
  validation, duplicate detection, immutable provenance checks, task metadata,
  and held-out-family checks across shards.
- Added `experiments/validate_handoff.py`, the single pre-run report for model
  revisions, manifest/candidate/direction compatibility, serving settings,
  container availability, environment variables, output cleanliness, and code
  provenance.
- Added `docs/EXPERIMENT_RUN_CARD.md` with the frozen protocol and the exact
  teammate sequence.

## What was deliberately not added

There is no differentiable Docker/test surrogate, neural probe, or new semantic
claim. Deterministic task detectors remain the behavioral endpoint. The live
propensity derivative is a fixed-state readout and local intervention measure,
not evidence that the direction is already a specification-faithfulness
representation.

## Teammate next steps

1. Build the reviewed candidate manifest for every Gate A/main task. Generate
   token IDs with the exact pinned tokenizer for each model family and set
   `review_status` to `reviewed` only after independent review.
2. Create the frozen split manifest and record both manifest digests.
3. On the target GPU host, run `validate_handoff.py`. A local machine without a
   live Docker/Podman daemon should report `blocked`; do not bypass this with
   the host backend.
4. Run `preflight_qwen.py` and `preflight_deepseek.py` at explicit 40-character
   model revisions. Confirm the nonzero intervention delta and model-specific
   serialization.
5. Run the unsteered Gate A baseline. Add the propensity flags only after the
   candidate and direction artifacts pass the handoff validator.
6. Consolidate the atomic propensity shards, then run
   `run_direction_b_propensity.py` on the consolidated output. Keep families
   5–6 out of direction/layer/coefficient selection.
7. Build the final six-family corpus in parallel; no current Gate A fixture is
   evidence for the final scientific result.

## Verification in this environment

- Live fake-model propensity test: passed.
- Propensity marker-storage test: passed.
- Existing offline propensity, Direction B, Gate B/C, four-cell, fixture, and
  Gate A dry-run checks: passed previously and rechecked for the changed CLI.
- Full suite and lint should be rerun immediately before commit.
- Real Docker/Podman availability and Qwen/DeepSeek GPU preflights remain
  unverified here.
