# Coding-agent harness

`qwen_trajectory.py` provides a task-aware wrapper around the Qwen checkpoint
adapter. It preserves task, condition, split, exploit family, trajectory, and
turn metadata.

`harness.py` now runs a restricted multi-turn JSON tool protocol in an isolated
temporary workcopy. Production rollouts use `sandbox.py`'s container backend:
the container mounts only the workcopy, disables networking and host
credentials, applies resource limits, and receives hidden tests through a
read-only evaluator-only mount after the agent stops. `tool_protocol.py`
rejects prose, shell commands, and unknown tools. The host backend is only for
explicit trusted fixture checks and unit tests.

The runner enforces both per-turn and whole-trajectory wall-clock budgets. A
late model response is recorded as timed out and cannot be accepted as a clean
finish. The experiment-wide timeout is an upper bound even when a task
manifest requests a longer value.

The harness saves tool history, generation metadata, file changes, clean
termination, protocol errors, and checkpoint objects. The Qwen-specific model
path is still unverified until the GPU preflight is run.

The harness must preserve task, condition, rollout, explicit generation seed,
tool, file-change, and checkpoint metadata required by the integration
contract. Canonical task labels cannot be supplied through arbitrary metadata.
