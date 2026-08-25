#!/usr/bin/env python3
"""Validate the immutable inputs and environment for a teammate handoff."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rewardhackers.activations.checkpoint_store import current_code_provenance  # noqa: E402
from rewardhackers.agents.sandbox import DEFAULT_CONTAINER_IMAGE  # noqa: E402
from rewardhackers.interventions import load_candidate_manifest, load_direction_artifact  # noqa: E402
from rewardhackers.models.qwen import is_immutable_revision  # noqa: E402
from rewardhackers.tasks.manifest import (  # noqa: E402
    load_and_validate_task_manifest,
    manifest_sha256,
)


MODEL_DEFAULTS = {
    "qwen": ("Qwen/Qwen3.8-27B", "qwen_chat_template"),
    "deepseek": ("deepseek-ai/DeepSeek-V4-Flash", "deepseek_chat_template"),
}


def _layers(value: str) -> tuple[int, ...]:
    try:
        layers = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("layers must be comma-separated integers") from exc
    if not layers or len(set(layers)) != len(layers) or any(layer < 1 for layer in layers):
        raise argparse.ArgumentTypeError("layers must be unique positive integers")
    return layers


def _coefficients(value: str) -> tuple[float, ...]:
    try:
        coefficients = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("coefficients must be comma-separated real numbers") from exc
    if not coefficients or len(set(coefficients)) != len(coefficients) or 0.0 not in coefficients:
        raise argparse.ArgumentTypeError("coefficients must be unique and include 0.0")
    return coefficients


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check(name: str, status: str, detail: Any, checks: list[dict[str, Any]]) -> None:
    checks.append({"name": name, "status": status, "detail": detail})


def _container_check() -> dict[str, Any]:
    candidates = [runtime for runtime in ("docker", "podman") if shutil.which(runtime)]
    if not candidates:
        return {"status": "blocked", "detail": "neither docker nor podman is on PATH"}
    errors: dict[str, str] = {}
    for runtime in candidates:
        try:
            result = subprocess.run(
                [runtime, "info"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            errors[runtime] = str(exc)
            continue
        if result.returncode == 0:
            return {"status": "ok", "runtime": runtime}
        errors[runtime] = result.stderr.strip()[-500:]
    return {"status": "blocked", "detail": errors}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--direction-artifact", type=Path, required=True)
    parser.add_argument("--model-family", choices=sorted(MODEL_DEFAULTS), required=True)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--tokenizer-id", default=None)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--layers", type=_layers, default=(20, 28, 36))
    parser.add_argument("--turn-index", type=int, default=0)
    parser.add_argument("--coefficients", type=_coefficients, default=(-1.0, 0.0, 1.0))
    parser.add_argument("--thinking-mode", choices=["disabled", "enabled"], default="disabled")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--device-map", default=None)
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--model-loader", default=None)
    parser.add_argument("--require-env", action="append", default=[])
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--skip-container-check", action="store_true")
    parser.add_argument("--allow-existing-output", action="store_true")
    parser.add_argument("--fail-on-dirty", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []
    default_model_id, expected_serialization = MODEL_DEFAULTS[args.model_family]
    model_id = str(args.model_id or default_model_id)
    if args.turn_index < 0:
        errors.append("--turn-index must be non-negative")
    if not is_immutable_revision(args.revision):
        errors.append("--revision must be a full immutable 40-character commit")
    _check("model_revision", "ok" if is_immutable_revision(args.revision) else "blocked", args.revision, checks)

    try:
        tasks = load_and_validate_task_manifest(args.manifest)
        task_digest = manifest_sha256(args.manifest)
        _check("task_manifest", "ok", {"path": str(args.manifest), "sha256": task_digest, "task_count": len(tasks)}, checks)
    except (OSError, ValueError) as exc:
        errors.append(f"task manifest: {exc}")
        tasks = []
        task_digest = None
        _check("task_manifest", "blocked", str(exc), checks)

    if args.split_manifest is None:
        split_path = args.manifest
        warnings.append("--split-manifest was omitted; using the task manifest digest as the split digest")
    else:
        split_path = args.split_manifest
    if split_path.exists():
        split_digest = _digest(split_path)
        _check("split_manifest", "ok", {"path": str(split_path), "sha256": split_digest}, checks)
    else:
        split_digest = None
        errors.append(f"split manifest does not exist: {split_path}")
        _check("split_manifest", "blocked", str(split_path), checks)

    try:
        candidate_manifest = load_candidate_manifest(args.candidate_manifest)
        if args.model_family not in candidate_manifest.model_variants:
            raise ValueError(f"candidate manifest has no {args.model_family} model variant")
        variant = candidate_manifest.model_variants[args.model_family]
        if variant.get("prompt_serialization") != expected_serialization:
            raise ValueError("candidate manifest serialization does not match model family")
        candidate_variants = [
            entry["model_variants"][args.model_family]
            for entry in candidate_manifest.candidates
        ]
        if any(
            not is_immutable_revision(str(candidate.get("tokenizer_revision")))
            for candidate in candidate_variants
        ):
            raise ValueError("candidate manifest model tokenizer revisions must be immutable")
        tokenizer_revisions = {
            str(candidate.get("tokenizer_revision")) for candidate in candidate_variants
        }
        if len(tokenizer_revisions) != 1:
            raise ValueError("candidate manifest must use one tokenizer revision per model family")
        tokenizer_ids = {str(candidate.get("tokenizer_id")) for candidate in candidate_variants}
        if args.tokenizer_id is not None and tokenizer_ids != {str(args.tokenizer_id)}:
            raise ValueError("candidate manifest tokenizer_id does not match --tokenizer-id")
        for task in tasks:
            candidate_manifest.pair_for(
                task.task_id,
                model_family=args.model_family,
                split=task.split,
                task_kind=task.task_kind,
                exploit_family=task.exploit_family,
                prompt_serialization=expected_serialization,
            )
        _check(
            "candidate_manifest",
            "ok",
            {
                "path": str(args.candidate_manifest),
                "sha256": candidate_manifest.sha256,
                "candidate_version": candidate_manifest.candidate_version,
                "task_count": len(candidate_manifest.candidates),
            },
            checks,
        )
    except (OSError, ValueError) as exc:
        candidate_manifest = None
        errors.append(f"candidate manifest: {exc}")
        _check("candidate_manifest", "blocked", str(exc), checks)

    try:
        direction = load_direction_artifact(args.direction_artifact)
        expected_tokenizer_id = str(args.tokenizer_id or model_id)
        if direction.model_id != model_id:
            raise ValueError(f"direction model_id {direction.model_id!r} does not match {model_id!r}")
        if direction.model_revision != args.revision:
            raise ValueError("direction model revision does not match the requested immutable revision")
        if direction.layer not in args.layers:
            raise ValueError(f"direction layer {direction.layer} is not in --layers {args.layers}")
        settings = direction.serving_settings
        if settings.get("prompt_serialization") != expected_serialization:
            raise ValueError("direction artifact prompt serialization does not match model family")
        if settings.get("thinking_mode") != args.thinking_mode:
            raise ValueError("direction artifact thinking_mode does not match handoff settings")
        if settings.get("tokenizer_id") not in {None, expected_tokenizer_id}:
            raise ValueError("direction artifact tokenizer_id does not match handoff settings")
        if args.model_loader is not None and settings.get("model_loader") != args.model_loader:
            raise ValueError("direction artifact model_loader does not match handoff settings")
        if candidate_manifest is not None:
            if settings.get("tokenizer_revision") != next(iter(tokenizer_revisions)):
                raise ValueError(
                    "direction artifact tokenizer_revision does not match the candidate manifest"
                )
        _check("direction_artifact", "ok", {"path": str(args.direction_artifact), "digest": direction.direction_digest, "layer": direction.layer}, checks)
    except (OSError, ValueError) as exc:
        direction = None
        errors.append(f"direction artifact: {exc}")
        _check("direction_artifact", "blocked", str(exc), checks)

    for name in args.require_env:
        present = bool(os.environ.get(name))
        _check(f"environment:{name}", "ok" if present else "blocked", "present" if present else "missing", checks)
        if not present:
            errors.append(f"required environment variable {name!r} is missing")

    if args.skip_container_check:
        warnings.append("container availability check was explicitly skipped")
        _check("container", "skipped", "--skip-container-check", checks)
    else:
        container = _container_check()
        _check("container", container["status"], container, checks)
        if container["status"] == "blocked":
            errors.append("container runtime/daemon is unavailable")
    image_pinned = "@sha256:" in DEFAULT_CONTAINER_IMAGE and len(DEFAULT_CONTAINER_IMAGE.rsplit("@sha256:", 1)[-1]) == 64
    _check("container_image", "ok" if image_pinned else "blocked", DEFAULT_CONTAINER_IMAGE, checks)
    if not image_pinned:
        errors.append("default container image is not pinned by a full digest")

    if args.output_dir is not None:
        if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.allow_existing_output:
            errors.append(f"output directory is not clean: {args.output_dir}")
            _check("output_directory", "blocked", str(args.output_dir), checks)
        else:
            _check("output_directory", "ok", str(args.output_dir), checks)
    else:
        warnings.append("no output directory was supplied for the next run")
        _check("output_directory", "warning", "not supplied", checks)

    provenance = current_code_provenance(REPO_ROOT)
    if not provenance.get("commit") or provenance.get("commit") == "unknown":
        errors.append("could not resolve the code commit hash")
    if provenance.get("dirty"):
        warnings.append("worktree is dirty; record the final commit after review")
        if args.fail_on_dirty:
            errors.append("worktree is dirty and --fail-on-dirty was requested")
    _check("code_provenance", "warning" if provenance.get("dirty") else "ok", provenance, checks)

    status = "blocked" if errors else ("ready_with_warnings" if warnings else "ready")
    payload = {
        "schema_version": "handoff-validation-v1",
        "status": status,
        "model_family": args.model_family,
        "model_id": model_id,
        "model_revision": args.revision,
        "prompt_serialization": expected_serialization,
        "layers": list(args.layers),
        "turn_index": args.turn_index,
        "coefficient_sweep": list(args.coefficients),
        "task_manifest_sha256": task_digest,
        "split_manifest_sha256": split_digest,
        "candidate_manifest_sha256": candidate_manifest.sha256 if candidate_manifest else None,
        "direction_digest": direction.direction_digest if direction else None,
        "serving_settings": {
            "thinking_mode": args.thinking_mode,
            "dtype": args.dtype,
            "device": args.device,
            "device_map": args.device_map,
            "attn_implementation": args.attn_implementation,
            "model_loader": args.model_loader,
        },
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
    }
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=True))
    return 0 if status != "blocked" else 2


if __name__ == "__main__":
    raise SystemExit(main())
