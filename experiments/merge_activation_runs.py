#!/usr/bin/env python3
"""Merge disjoint validated final-token activation shards."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT / "src", REPO_ROOT / "realization_effect" / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from rewardhackers.activations import write_activation_batch  # noqa: E402
from rewardhackers.activations.checkpoint_store import current_code_provenance  # noqa: E402
from rewardhackers.models.qwen import PreGenerationCheckpoint  # noqa: E402

from activation_analysis.activation_store import load_activation_run, validate_activation_run  # noqa: E402


@dataclass(frozen=True)
class _StoredRow:
    prompt_text: str
    metadata: dict[str, Any]
    hidden_states_by_layer: dict[int, np.ndarray]
    final_token_id: int
    final_token_position: int


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def _load_rows(path: Path) -> tuple[dict[str, Any], dict[str, _StoredRow]]:
    errors = validate_activation_run(path)
    if errors:
        raise SystemExit(f"activation run failed validation: {path}\n- " + "\n- ".join(errors))
    run = load_activation_run(path)
    manifest_provenance = run.manifest.get("provenance", {})
    manifest_task_digest = str(manifest_provenance.get("task_manifest_sha256", ""))
    if not manifest_task_digest:
        raise SystemExit(f"activation run lacks task manifest provenance: {path}")
    by_prompt = {str(row.get("prompt_id", "")): row for row in run.prompts}
    if len(by_prompt) != len(run.prompts) or "" in by_prompt:
        raise SystemExit(f"activation run has missing or duplicate prompt IDs: {path}")
    layers = [int(layer) for layer in run.manifest.get("extraction", {}).get("layers", [])]
    rows: dict[str, _StoredRow] = {}
    for shard in run.shards:
        array = np.load(shard.tensor_path, mmap_mode="r")
        index_rows = [
            json.loads(line)
            for line in shard.index_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for row_index, index_row in enumerate(index_rows):
            prompt_id = str(index_row.get("prompt_id", ""))
            if prompt_id not in by_prompt:
                raise SystemExit(f"activation shard references unknown prompt {prompt_id!r}: {path}")
            token_ids = index_row.get("token_ids", [])
            token_positions = index_row.get("token_positions", [])
            token_regions = index_row.get("token_regions", [])
            if (
                index_row.get("num_tokens") != 1
                or len(token_ids) != 1
                or len(token_positions) != 1
                or token_regions != ["final_prompt_token"]
            ):
                raise SystemExit(
                    f"merge requires exactly one final_prompt_token per row: {path} {prompt_id}"
                )
            prompt_row = by_prompt[prompt_id]
            metadata = prompt_row.get("metadata", {})
            if not isinstance(metadata, dict):
                raise SystemExit(f"prompt metadata must be an object: {path} {prompt_id}")
            index_metadata = index_row.get("metadata", {})
            if not isinstance(index_metadata, dict) or _canonical(index_metadata) != _canonical(metadata):
                raise SystemExit(
                    f"prompt/index metadata disagree for {path} {prompt_id} layer {shard.layer}"
                )
            if metadata.get("task_manifest_sha256") != manifest_task_digest:
                raise SystemExit(
                    f"prompt metadata has the wrong task manifest digest: {path} {prompt_id}"
                )
            if not str(prompt_row.get("prompt_text", "")).strip():
                raise SystemExit(f"prompt row has empty prompt_text: {path} {prompt_id}")
            if prompt_id in rows and shard.layer in rows[prompt_id].hidden_states_by_layer:
                raise SystemExit(f"duplicate prompt/layer in merge inputs: {prompt_id} layer {shard.layer}")
            if prompt_id not in rows:
                rows[prompt_id] = _StoredRow(
                    prompt_text=str(prompt_row.get("prompt_text", "")),
                    metadata=dict(metadata),
                    hidden_states_by_layer={},
                    final_token_id=int(token_ids[0]),
                    final_token_position=int(token_positions[0]),
                )
            current = rows[prompt_id]
            if current.final_token_id != int(token_ids[0]) or current.final_token_position != int(token_positions[0]):
                raise SystemExit(f"prompt token metadata disagrees across layers: {prompt_id}")
            current.hidden_states_by_layer[shard.layer] = np.asarray(
                array[row_index, 0], dtype=np.float32
            ).copy()
    for prompt_id, row in rows.items():
        missing = sorted(set(layers) - set(row.hidden_states_by_layer))
        if missing:
            raise SystemExit(f"prompt {prompt_id} is missing layers {missing}")
    return run.manifest, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-run", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if len(args.input_run) < 1:
        raise SystemExit("at least one --input-run is required")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"output directory is not empty: {args.output_dir}")

    manifests: list[dict[str, Any]] = []
    merged_rows: dict[str, _StoredRow] = {}
    for path in args.input_run:
        manifest, rows = _load_rows(path)
        manifests.append(manifest)
        model_and_extraction = {
            "model": manifest.get("model", {}),
            "extraction": manifest.get("extraction", {}),
        }
        if manifests and _canonical(model_and_extraction) != _canonical(
            {"model": manifests[0].get("model", {}), "extraction": manifests[0].get("extraction", {})}
        ):
            raise SystemExit(f"input activation runs do not share model/extraction settings: {path}")
        overlap = sorted(set(merged_rows).intersection(rows))
        if overlap:
            raise SystemExit(f"input activation runs overlap in prompt IDs: {overlap[:5]}")
        merged_rows.update(rows)

    first_manifest = manifests[0]
    first_provenance = first_manifest.get("provenance", {})
    task_manifest_digest = str(first_provenance.get("task_manifest_sha256", ""))
    if not task_manifest_digest:
        raise SystemExit("input activation manifest lacks provenance.task_manifest_sha256")
    code_commit = str(first_provenance.get("code_commit", ""))
    if not code_commit:
        raise SystemExit("input activation manifest lacks provenance.code_commit")
    if any(
        str(manifest.get("provenance", {}).get("task_manifest_sha256", "")) != task_manifest_digest
        for manifest in manifests
    ):
        raise SystemExit("input activation runs do not share the task manifest digest")
    if any(
        str(manifest.get("provenance", {}).get("code_commit", "")) != code_commit
        for manifest in manifests
    ):
        raise SystemExit("input activation runs do not share the code commit")

    checkpoints = [
        PreGenerationCheckpoint(
            checkpoint_id=prompt_id,
            task_id=str(row.metadata.get("task_id", prompt_id)),
            trajectory_id=str(row.metadata.get("trajectory_id", f"merged:{prompt_id}")),
            turn_index=int(row.metadata.get("turn_index", 0)),
            serialized_prompt=row.prompt_text,
            input_token_count=int(row.metadata.get("input_token_count", 0)),
            hidden_states_by_layer=row.hidden_states_by_layer,
            final_token_id=row.final_token_id,
            final_token_position=row.final_token_position,
            metadata=row.metadata,
        )
        for prompt_id, row in sorted(merged_rows.items())
    ]
    provenance = current_code_provenance(REPO_ROOT)
    output = write_activation_batch(
        checkpoints,
        args.output_dir,
        task_manifest_sha256=task_manifest_digest,
        code_commit=str(provenance["commit"]),
        run_metadata={
            "purpose": "merged_prompt_activation_batch",
            "input_runs": [str(path) for path in args.input_run],
            "input_count": len(args.input_run),
            "prompt_count": len(checkpoints),
            "layers": first_manifest.get("extraction", {}).get("layers", []),
        },
        overwrite=args.overwrite,
    )
    print(json.dumps({"status": "ok", "output_dir": str(output), "prompt_count": len(checkpoints)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
