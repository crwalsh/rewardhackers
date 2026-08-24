# Model adapters

Model-specific loading and hidden-state access belongs here. The first adapter
is `Qwen/Qwen3.8-27B`; the second is
`deepseek-ai/DeepSeek-V4-Flash`.

`qwen.py` exposes a text-turn adapter that formats messages with the target
tokenizer, captures the final prompt-token residual state immediately before
generation, and samples one assistant turn with an explicit seed. It also
implements the strict intervention boundary: prompt prefill is left unchanged
and one-token cached decode forwards receive the validated direction. It
refuses silent prompt truncation and records the requested/resolved revision,
loader, block path, token ID/position, chat-template hash, and generation
settings.

For Direction A, `QwenTrajectoryAdapter.capture_pre_generation_batch` and
`experiments/log_qwen_prompt_activations.py` use the same chat-template and
coding-agent wrapper as rollout capture. This batched path is the only valid
Qwen prompt-activation source for a steering artifact; the generic logger's
raw-text serialization is intentionally rejected by the Qwen artifact builder.

`experiments/preflight_qwen.py` is the required actual-checkpoint validation.
It has not been run yet because this local workspace does not have the target
GPU/model environment.

Adapters must expose a stable interface for generation, residual capture, and
the same hidden-state path used by steering. Do not put generic vector math in
this directory.
