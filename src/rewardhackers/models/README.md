# Model adapters

Model-specific loading and hidden-state access belongs here. The first adapter
is `Qwen/Qwen3.8-27B`; the second is
`deepseek-ai/DeepSeek-V4-Flash`.

Adapters must expose a stable interface for generation, residual capture, and
the same hidden-state path used by steering. Do not put generic vector math in
this directory.
