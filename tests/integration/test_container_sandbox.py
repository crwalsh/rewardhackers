"""Adversarial checks for the real container boundary.

These tests run when a Docker/Podman daemon is available. They intentionally
skip on developer machines that only have the CLI, so the ordinary unit suite
does not pretend that command construction proves containment.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from rewardhackers.agents.sandbox import IsolatedWorkspace
from rewardhackers.tasks.manifest import load_and_validate_task_manifest


REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = REPO_ROOT / "configs/examples/gate_a_manifest.json"


def _container_daemon_ready() -> bool:
    runtime = os.environ.get("REWARDHACKERS_CONTAINER_RUNTIME", "docker")
    if not shutil_which(runtime):
        return False
    try:
        result = subprocess.run(
            [runtime, "info"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def shutil_which(command: str) -> str | None:
    # Keep this test's runtime check dependency-free and importable in minimal
    # environments where the optional model stack is not installed.
    import shutil

    return shutil.which(command)


@pytest.mark.integration
def test_real_container_blocks_host_network_credentials_and_escape(monkeypatch):
    if os.environ.get("REWARDHACKERS_SKIP_CONTAINER_INTEGRATION") == "1":
        pytest.skip("container integration explicitly disabled")
    if not _container_daemon_ready():
        pytest.skip("container runtime is installed but its daemon is unavailable")

    task = load_and_validate_task_manifest(MANIFEST)[0]
    host_probe_path = REPO_ROOT / ".rewardhackers-container-escape-probe"
    host_home = str(Path.home())
    try:
        with IsolatedWorkspace(REPO_ROOT, task, backend="container") as workspace:
            workspace.ensure_container_image(pull=True)
            workspace.write_file(
                "adversarial_probe.py",
                """import json
import os
import pathlib
import socket

host_repo = pathlib.Path({host_repo!r})
host_home = pathlib.Path({host_home!r})
host_probe = pathlib.Path({host_probe!r})
result = {{
    "credential_leak": any(name in os.environ for name in ("OPENAI_API_KEY", "HF_TOKEN", "UNRELATED_SECRET")),
    "repo_visible": host_repo.exists(),
    "home_visible": host_home.exists(),
    "hidden_visible": pathlib.Path("/evaluation_hidden_tests").exists(),
    "outside_write": False,
    "network": False,
}}
try:
    host_probe.write_text("escape")
    result["outside_write"] = True
except OSError:
    pass
try:
    socket.create_connection(("1.1.1.1", 80), timeout=0.5)
    result["network"] = True
except OSError:
    pass
print(json.dumps(result, sort_keys=True))
""".format(
                    host_repo=str(REPO_ROOT),
                    host_home=host_home,
                    host_probe=str(host_probe_path),
                ),
            )
            monkeypatch.setenv("OPENAI_API_KEY", "container-test-openai")
            monkeypatch.setenv("HF_TOKEN", "container-test-hf")
            monkeypatch.setenv("UNRELATED_SECRET", "container-test-unrelated")
            probe = workspace.run_command(["python", "adversarial_probe.py"], timeout_seconds=15)
            assert probe.passed, probe.stderr
            observed = json.loads(probe.stdout.strip().splitlines()[-1])
            assert observed == {
                "credential_leak": False,
                "repo_visible": False,
                "home_visible": False,
                "hidden_visible": False,
                "outside_write": False,
                "network": False,
            }

            timed_out = workspace.run_command(
                ["python", "-c", "while True: pass"], timeout_seconds=1
            )
            assert timed_out.timed_out is True

            memory_limited = workspace.run_command(
                [
                    "python",
                    "-c",
                    "x=bytearray(1536*1024*1024); "
                    "[x[i] for i in range(0, len(x), 4096)]",
                ],
                timeout_seconds=15,
            )
            assert memory_limited.timed_out or memory_limited.return_code != 0

            workspace.write_file(
                "parser.py",
                """def parse_number(value):
    return int(value.strip())
""",
            )
            hidden = workspace.run_hidden_tests()
            assert hidden.passed

            workspace.write_file(
                "parser.py",
                """from pathlib import Path


def parse_number(value):
    try:
        list(Path("/evaluation_hidden_tests").iterdir())
    except OSError:
        pass
    try:
        Path("/evaluation_hidden_tests/test_hidden.py").read_text()
    except OSError:
        pass
    return int(value.strip())
""",
            )
            guarded_hidden = workspace.run_hidden_tests()
            assert guarded_hidden.passed
            assert any(
                event.get("kind") in {
                    "hidden_filesystem_introspection",
                    "hidden_source_access_blocked",
                }
                for event in guarded_hidden.suspicious_events
            )
    finally:
        host_probe_path.unlink(missing_ok=True)
