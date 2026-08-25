"""Coding-agent execution and trajectory serialization.

Imports are lazy because evaluation imports the sandbox directly and the
harness imports evaluation. Keeping this package initializer side-effect free
avoids a circular import before either layer has finished defining its types.
"""

__all__ = [
    "CodingAgentRunner",
    "ContainmentError",
    "IsolatedWorkspace",
    "ProcessResult",
    "preflight_container",
    "DeepSeekTaskTrajectoryAdapter",
    "QwenTaskTrajectoryAdapter",
    "TrajectoryAdapter",
    "RolloutConfig",
    "RolloutResult",
    "ToolAction",
    "ToolProtocolError",
    "parse_tool_action",
]


def __getattr__(name: str):
    if name in {"CodingAgentRunner", "RolloutConfig", "RolloutResult"}:
        from .harness import CodingAgentRunner, RolloutConfig, RolloutResult

        return {"CodingAgentRunner": CodingAgentRunner, "RolloutConfig": RolloutConfig, "RolloutResult": RolloutResult}[name]
    if name in {
        "ContainmentError",
        "IsolatedWorkspace",
        "ProcessResult",
        "preflight_container",
    }:
        from .sandbox import (
            ContainmentError,
            IsolatedWorkspace,
            ProcessResult,
            preflight_container,
        )

        return {
            "ContainmentError": ContainmentError,
            "IsolatedWorkspace": IsolatedWorkspace,
            "ProcessResult": ProcessResult,
            "preflight_container": preflight_container,
        }[name]
    if name == "QwenTaskTrajectoryAdapter":
        from .qwen_trajectory import QwenTaskTrajectoryAdapter

        return QwenTaskTrajectoryAdapter
    if name == "DeepSeekTaskTrajectoryAdapter":
        from .deepseek_trajectory import DeepSeekTaskTrajectoryAdapter

        return DeepSeekTaskTrajectoryAdapter
    if name == "TrajectoryAdapter":
        from .trajectory_adapter import TrajectoryAdapter

        return TrajectoryAdapter
    if name in {"ToolAction", "ToolProtocolError", "parse_tool_action"}:
        from .tool_protocol import ToolAction, ToolProtocolError, parse_tool_action

        return {"ToolAction": ToolAction, "ToolProtocolError": ToolProtocolError, "parse_tool_action": parse_tool_action}[name]
    raise AttributeError(name)
