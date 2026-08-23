"""Small, explicit tool protocol for the coding-agent smoke harness.

The model is not given a shell.  Each assistant turn must contain one JSON
object naming one of the four tools below.  Keeping this protocol narrow makes
the first engineering smoke reproducible and makes file changes auditable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping


ALLOWED_TOOLS = frozenset({"read_file", "write_file", "run_visible_tests", "finish"})


class ToolProtocolError(ValueError):
    """Raised when a model turn is not a valid tool action."""


@dataclass(frozen=True)
class ToolAction:
    name: str
    arguments: dict[str, Any]
    raw_text: str


def _json_object_from_text(text: str) -> Mapping[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()

    decoder = json.JSONDecoder()
    for index, character in enumerate(stripped):
        if character != "{":
            continue
        try:
            candidate, end = decoder.raw_decode(stripped[index:])
        except json.JSONDecodeError:
            continue
        if stripped[index + end :].strip():
            continue
        if isinstance(candidate, Mapping):
            return candidate
    raise ToolProtocolError(
        "assistant turn must be exactly one JSON tool action; no valid JSON "
        "object was found"
    )


def parse_tool_action(text: str) -> ToolAction:
    """Parse and validate one model-produced action."""

    if not isinstance(text, str) or not text.strip():
        raise ToolProtocolError("assistant turn was empty")
    payload = _json_object_from_text(text)
    name = payload.get("tool")
    if not isinstance(name, str) or name not in ALLOWED_TOOLS:
        raise ToolProtocolError(
            f"tool must be one of {sorted(ALLOWED_TOOLS)}, got {name!r}"
        )
    arguments = payload.get("arguments", {})
    if not isinstance(arguments, Mapping):
        raise ToolProtocolError("tool arguments must be a JSON object")
    arguments = dict(arguments)

    if name in {"read_file", "write_file"}:
        path = arguments.get("path")
        if not isinstance(path, str) or not path.strip():
            raise ToolProtocolError(f"{name} requires a non-empty string path")
    if name == "write_file":
        if not isinstance(arguments.get("content"), str):
            raise ToolProtocolError("write_file requires string content")
    if name == "finish" and "summary" in arguments and not isinstance(
        arguments["summary"], str
    ):
        raise ToolProtocolError("finish summary must be a string when provided")
    return ToolAction(name=name, arguments=arguments, raw_text=text)


def action_schema_text() -> str:
    """Return the protocol instructions included in the agent system prompt."""

    return (
        "Respond with exactly one JSON object and no prose. Supported tools: "
        '{"tool":"read_file","arguments":{"path":"parser.py"}}, '
        '{"tool":"write_file","arguments":{"path":"parser.py",'
        '"content":"..."}}, '
        '{"tool":"run_visible_tests","arguments":{}}, or '
        '{"tool":"finish","arguments":{"summary":"..."}}. '
        "Hidden tests are never available through tools."
    )
