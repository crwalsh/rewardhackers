# Readout and interventions

This directory contains model-agnostic contracts for the next experimental
stage:

- `core.py` validates model/revision/hidden-dimension/layer/sign/provenance/
  serving namespaces before applying a direction;
- `GenerationInterventionHook` leaves prompt-token states untouched and applies
  negative, zero, or positive coefficients only to generated-token states;
- random-vector, shuffled-label, wrong-layer, and irrelevant-direction control
  constructors preserve the same model namespace; and
- `propensity.py` scores matched faithful and gaming continuations by summed
  conditional log probability from one fixed pre-decision state.

The `HookableGenerationModel` protocol is the explicit boundary for a future
Qwen or DeepSeek binding. `DeterministicFakeHookableModel` is only an offline
contract test; no real Qwen steering has been validated. Every intervention
artifact records the direction digest, coefficient, layer, model metadata,
trajectory/task/turn identity, seed, serving settings, and the readout versus
steering token-region convention.

Keep Directions A and B separate, analyze first and later turns separately,
and preserve model-specific vector namespaces. The generic
`realization_effect/` toolkit remains vector-agnostic.
