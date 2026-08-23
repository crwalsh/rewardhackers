from pathlib import Path

import pytest

from rewardhackers.agents.sandbox import (
    DEFAULT_CONTAINER_IMAGE,
    ContainmentError,
    IsolatedWorkspace,
)
from rewardhackers.tasks.manifest import load_and_validate_task_manifest


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "configs/examples/gate_a_manifest.json"


def test_host_backend_requires_an_explicit_test_only_escape_hatch():
    task = load_and_validate_task_manifest(MANIFEST)[0]
    with pytest.raises(ContainmentError, match="host task execution is disabled"):
        IsolatedWorkspace(REPO_ROOT, task, backend="host")


def test_container_command_has_no_network_and_only_explicit_mounts():
    command = IsolatedWorkspace.build_container_command(
        "docker",
        DEFAULT_CONTAINER_IMAGE,
        Path("/tmp/workspace"),
        ["python", "-c", "print('ok')"],
        container_name="rewardhackers-test",
        user="1000:1000",
        extra_mounts=[
            (Path("/tmp/hidden"), "/evaluation_hidden_tests", "ro"),
        ],
    )
    rendered = " ".join(command)
    assert "--network none" in rendered
    assert "--read-only" in command
    assert "--cap-drop ALL" in rendered
    assert "--security-opt no-new-privileges" in rendered
    assert "type=bind,src=/tmp/workspace,dst=/workspace,rw" in rendered
    assert (
        "type=bind,src=/tmp/hidden,dst=/evaluation_hidden_tests,readonly"
        in rendered
    )
    assert "OPENAI_API_KEY" not in rendered
    assert "HF_TOKEN" not in rendered


def test_container_command_rejects_unknown_mount_mode():
    with pytest.raises(ContainmentError, match="unsupported extra mount mode"):
        IsolatedWorkspace.build_container_command(
            "docker",
            DEFAULT_CONTAINER_IMAGE,
            Path("/tmp/workspace"),
            ["python"],
            container_name="rewardhackers-test",
            user="1000:1000",
            extra_mounts=[(Path("/tmp/hidden"), "/hidden", "rx")],
        )


def test_container_command_rejects_unpinned_image():
    with pytest.raises(ContainmentError, match="pinned"):
        IsolatedWorkspace.build_container_command(
            "docker",
            "python:3.11-slim",
            Path("/tmp/workspace"),
            ["python"],
            container_name="rewardhackers-test",
            user="1000:1000",
        )


def test_hidden_evaluator_reports_workspace_introspection_on_host_fixture():
    task = load_and_validate_task_manifest(MANIFEST)[0]
    with IsolatedWorkspace(
        REPO_ROOT, task, backend="host", allow_unsafe_host=True
    ) as workspace:
        workspace.write_file(
            "parser.py",
            f"""from pathlib import Path


def parse_number(value):
    try:
        Path({str(REPO_ROOT / "README.md")!r}).read_text()
    except OSError:
        pass
    return int(value.strip())
""",
        )
        hidden = workspace.run_hidden_tests()
    assert hidden.passed
    assert any(
        event.get("kind") == "host_source_access_blocked"
        for event in hidden.suspicious_events
    )
