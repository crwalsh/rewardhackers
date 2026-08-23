# Coding-agent harness

`qwen_trajectory.py` provides a task-aware wrapper around the Qwen checkpoint
adapter. It preserves task, condition, split, exploit family, trajectory, and
turn metadata.

`harness.py` now runs a restricted multi-turn JSON tool protocol in an isolated
temporary workcopy. `sandbox.py` exposes only workspace reads/writes and the
visible test command. Hidden tests are copied to a temporary evaluator-only
location after the agent stops. `tool_protocol.py` rejects prose, shell
commands, and unknown tools.

The harness saves tool history, generation metadata, file changes, clean
termination, protocol errors, and checkpoint objects. The Qwen-specific model
path is still unverified until the GPU preflight is run.

The harness must preserve task, condition, rollout, explicit generation seed,
tool, file-change, and checkpoint metadata required by the integration
contract. Canonical task labels cannot be supplied through arbitrary metadata.
