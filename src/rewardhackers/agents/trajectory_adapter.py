"""Common injected trajectory-adapter boundary for fake and real models."""

from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence, runtime_checkable


@runtime_checkable
class TrajectoryAdapter(Protocol):
    """One model turn with pre-generation checkpoint capture.

    The return value is intentionally structural: the harness requires
    ``checkpoint`` and ``generation`` attributes, while Qwen and offline fake
    adapters may use their own concrete dataclasses.  A future model adapter
    must preserve the same readout-before-generation contract.
    """

    def run_turn(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        turn_index: int,
        layers: Sequence[int],
        **kwargs: Any,
    ) -> Any: ...


__all__ = ["TrajectoryAdapter"]
