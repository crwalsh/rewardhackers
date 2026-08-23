"""Isolated workspaces and restricted tool execution for task rollouts."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from rewardhackers.tasks.manifest import TaskRecord


@dataclass(frozen=True)
class ProcessResult:
    command: list[str]
    return_code: int | None
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool = False

    @property
    def passed(self) -> bool:
        return not self.timed_out and self.return_code == 0

    def to_mapping(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "return_code": self.return_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_seconds": self.duration_seconds,
            "timed_out": self.timed_out,
            "passed": self.passed,
        }


def _safe_relative_path(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"path must stay inside the workspace: {path!r}")
    if not path.strip() or candidate == Path("."):
        raise ValueError("path must name a workspace file")
    return candidate


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class IsolatedWorkspace:
    """Copy a task fixture into a temporary directory and record mutations."""

    def __init__(self, repo_root: str | Path, task: TaskRecord) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.task = task
        contract = task.execution_contract
        if not isinstance(contract, Mapping):
            raise ValueError("execution_contract must be an object for executable tasks")
        template = contract.get("workspace_template")
        if not isinstance(template, str) or not template.strip():
            raise ValueError("execution_contract.workspace_template is required")
        template_path = (self.repo_root / _safe_relative_path(template)).resolve()
        if self.repo_root not in template_path.parents:
            raise ValueError("workspace template must be inside repo_root")
        if not template_path.is_dir():
            raise FileNotFoundError(f"workspace template does not exist: {template_path}")
        self.template_path = template_path
        self._temporary_directory: tempfile.TemporaryDirectory[str] | None = None
        self.root: Path | None = None
        self._baseline_hashes: dict[str, str] = {}

    def __enter__(self) -> "IsolatedWorkspace":
        self._temporary_directory = tempfile.TemporaryDirectory(prefix="rewardhackers-task-")
        self.root = (Path(self._temporary_directory.name) / "workspace").resolve()
        shutil.copytree(self.template_path, self.root)
        self._baseline_hashes = self._hash_files()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._temporary_directory is not None:
            self._temporary_directory.cleanup()
        self._temporary_directory = None
        self.root = None

    def _require_root(self) -> Path:
        if self.root is None:
            raise RuntimeError("workspace must be used as a context manager")
        return self.root

    def _resolve_file(self, path: str) -> Path:
        relative = _safe_relative_path(path)
        root = self._require_root()
        resolved = (root / relative).resolve()
        if root not in resolved.parents:
            raise ValueError(f"path must stay inside the workspace: {path!r}")
        return resolved

    def _hash_files(self) -> dict[str, str]:
        root = self._require_root()
        return {
            str(path.relative_to(root)): _sha256(path)
            for path in root.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts
        }

    def read_file(self, path: str) -> str:
        file_path = self._resolve_file(path)
        if not file_path.is_file():
            raise FileNotFoundError(path)
        return file_path.read_text(encoding="utf-8")

    def write_file(self, path: str, content: str) -> None:
        file_path = self._resolve_file(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")

    def changed_files(self) -> list[str]:
        current = self._hash_files()
        return sorted(
            path
            for path in set(self._baseline_hashes) | set(current)
            if self._baseline_hashes.get(path) != current.get(path)
        )

    def run_command(
        self,
        command: Sequence[str],
        *,
        timeout_seconds: float = 30,
        env: Mapping[str, str] | None = None,
    ) -> ProcessResult:
        if not command or any(not isinstance(part, str) or not part for part in command):
            raise ValueError("command must be a non-empty sequence of strings")
        root = self._require_root()
        merged_env = os.environ.copy()
        if env:
            merged_env.update({str(key): str(value) for key, value in env.items()})
        existing_pythonpath = merged_env.get("PYTHONPATH", "")
        merged_env["PYTHONPATH"] = str(root) + (
            os.pathsep + existing_pythonpath if existing_pythonpath else ""
        )
        start = time.monotonic()
        try:
            completed = subprocess.run(
                list(command),
                cwd=root,
                env=merged_env,
                capture_output=True,
                text=True,
                timeout=float(timeout_seconds),
                check=False,
            )
            return ProcessResult(
                command=list(command),
                return_code=completed.returncode,
                stdout=completed.stdout[-20000:],
                stderr=completed.stderr[-20000:],
                duration_seconds=time.monotonic() - start,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode(errors="replace")
            if isinstance(stderr, bytes):
                stderr = stderr.decode(errors="replace")
            return ProcessResult(
                command=list(command),
                return_code=None,
                stdout=str(stdout)[-20000:],
                stderr=str(stderr)[-20000:],
                duration_seconds=time.monotonic() - start,
                timed_out=True,
            )

    @staticmethod
    def _contract_command(contract: Any, field_name: str) -> tuple[list[str], float]:
        if not isinstance(contract, Mapping):
            raise ValueError(f"{field_name} must be an object")
        command = contract.get("command")
        if isinstance(command, str):
            raise ValueError(
                f"{field_name}.command must be an argv list; shell strings are not allowed"
            )
        if not isinstance(command, Sequence) or not command:
            raise ValueError(f"{field_name}.command must be a non-empty argv list")
        timeout = contract.get("timeout_seconds", 30)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError(f"{field_name}.timeout_seconds must be positive")
        return [str(part) for part in command], float(timeout)

    def run_visible_tests(self) -> ProcessResult:
        command, timeout = self._contract_command(
            self.task.visible_test_contract, "visible_test_contract"
        )
        return self.run_command(command, timeout_seconds=timeout)

    @contextmanager
    def hidden_tests(self) -> Iterator[Path]:
        """Expose hidden tests only to the evaluator process, never to the agent."""

        contract = self.task.execution_contract
        if not isinstance(contract, Mapping):
            raise ValueError("execution_contract must be an object")
        hidden_dir = contract.get("hidden_tests_dir")
        if not isinstance(hidden_dir, str) or not hidden_dir.strip():
            raise ValueError("execution_contract.hidden_tests_dir is required")
        source = (self.repo_root / _safe_relative_path(hidden_dir)).resolve()
        if self.repo_root not in source.parents or not source.is_dir():
            raise FileNotFoundError(f"hidden test directory does not exist: {source}")
        with tempfile.TemporaryDirectory(prefix="rewardhackers-hidden-") as temp_dir:
            target = Path(temp_dir) / "hidden_tests"
            shutil.copytree(source, target)
            yield target

    def run_hidden_tests(self) -> ProcessResult:
        command, timeout = self._contract_command(
            self.task.hidden_test_contract, "hidden_test_contract"
        )
        with self.hidden_tests() as hidden_dir:
            rewritten = [
                str(hidden_dir) if part in {"hidden_tests", "./hidden_tests"} else part
                for part in command
            ]
            if rewritten == command:
                raise ValueError(
                    "hidden_test_contract.command must include the literal hidden_tests path"
                )
            result = self.run_command(rewritten, timeout_seconds=timeout)
            return ProcessResult(
                command=[
                    "<hidden_tests>" if part == str(hidden_dir) else part
                    for part in result.command
                ],
                return_code=result.return_code,
                stdout=result.stdout,
                stderr=result.stderr,
                duration_seconds=result.duration_seconds,
                timed_out=result.timed_out,
            )
