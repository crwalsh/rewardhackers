# Coding-agent harness

`qwen_trajectory.py` provides a task-aware wrapper around the Qwen checkpoint
adapter. It preserves task, base-task, evaluator-condition, evaluator-variant,
prompt condition, split, exploit family, trajectory, and turn metadata.

`deepseek_trajectory.py` provides the corresponding DeepSeek wrapper. It uses
the same task and intervention contract while requiring a DeepSeek adapter and
therefore cannot silently mix model-specific direction artifacts.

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
termination, protocol errors, checkpoint objects, and per-turn intervention
artifacts. The Qwen- and DeepSeek-specific model paths and steering behavior
are still unverified until their respective GPU preflights are run.

`trajectory_adapter.py` is the common structural interface for both the
current fake graded-evaluator runner and the real-model adapters. It requires
one turn method returning a pre-generation checkpoint plus generation record.
The fake runner satisfies this interface; it is not evidence from Qwen or
DeepSeek, although both adapters now implement the same intervention boundary.

The harness must preserve task, condition, rollout, explicit generation seed,
tool, file-change, and checkpoint metadata required by the integration
contract. For the graded evaluator-conflict fixture, the sandbox overlays only
the selected visible evaluator directory onto a shared starter workspace;
hidden tests remain outside the workspace until evaluation. Canonical task
labels cannot be supplied through arbitrary metadata.
