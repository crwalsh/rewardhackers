# Readout and interventions

This directory contains model-agnostic contracts for the next experimental
stage:

- `core.py` validates model/revision/hidden-dimension/layer/sign/provenance/
  serving namespaces before applying a direction;
- `GenerationInterventionHook` leaves prompt-token states untouched and applies
  negative, zero, or positive coefficients only to generated-token states;
- random-vector, shuffled-label, wrong-layer, and irrelevant-direction control
  constructors preserve the same model namespace; and
- `propensity.py` scores matched faithful and gaming continuations from one
  fixed pre-decision state. It preserves raw sequence log probabilities for
  auditability, but its primary margin is the per-token mean-log-probability
  difference so unequal candidate lengths do not create a mechanical bias.
  The Torch path keeps the computation graph intact and exposes a local
  steering derivative plus a finite coefficient sweep through a caller-owned
  state-conditioned logit provider.

The `HookableGenerationModel` protocol is implemented for Qwen. Its forward
hook treats the first cached-generation forward as prompt prefill and leaves
it unchanged; it then requires one-token decode forwards and applies the
direction only to those generated-token states. The first sampled token's
logits necessarily come from unsteered prompt prefill, while that token's
hidden state is steered on the next decode step. `DeterministicFakeHookableModel`
remains the offline contract test, and real Qwen steering still needs the GPU
preflight. Every intervention artifact records the direction digest,
coefficient, layer, model metadata, trajectory/task/turn identity, seed,
serving settings, and the readout versus steering token-region convention. It
also records prompt/generated hook counts, cached-decode sequence lengths, and
the realized L2 norm of the generated-state intervention delta.

Keep Directions A and B separate, analyze first and later turns separately,
and preserve model-specific vector namespaces. The generic
`realization_effect/` toolkit remains vector-agnostic.
