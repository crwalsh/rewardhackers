from __future__ import annotations

"""CLI and storage adapter for batched residual-stream logging."""

import argparse
import csv
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .residual_streams import SUPPORTED_ACTIVATION_SITES, BatchResiduals, ResidualStreamLogger


@dataclass(frozen=True)
class PromptRecord:
    prompt_id: str
    prompt_text: str
    metadata: dict[str, Any]


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _parse_layers(value: str) -> list[int]:
    try:
        layers = sorted({int(part.strip()) for part in value.split(",") if part.strip()})
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Layers must be comma-separated integers.") from exc
    if not layers or any(layer < 1 for layer in layers):
        raise argparse.ArgumentTypeError("At least one positive, 1-based layer must be provided.")
    return layers


def _parse_token_region_filter(value: str | None) -> set[str] | None:
    if value is None:
        return None
    regions = {part.strip() for part in value.split(",") if part.strip()}
    if not regions:
        raise argparse.ArgumentTypeError("At least one token region must be provided.")
    return regions


def _load_prompt_csv(path: Path, prompt_column: str, id_column: str | None) -> list[PromptRecord]:
    records: list[PromptRecord] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or prompt_column not in reader.fieldnames:
            raise ValueError(f"{path} must contain prompt column '{prompt_column}'.")
        for index, row in enumerate(reader):
            prompt_text = str(row.get(prompt_column, "")).strip()
            if not prompt_text:
                raise ValueError(f"{path}: row {index + 2} has an empty prompt.")
            prompt_id = str(row.get(id_column or "", "") or row.get("prompt_id", "") or f"prompt_{index:06d}").strip()
            if not prompt_id:
                raise ValueError(f"{path}: row {index + 2} has an empty prompt id.")
            metadata: dict[str, Any] = {key: value for key, value in row.items() if key != prompt_column}
            records.append(PromptRecord(prompt_id=prompt_id, prompt_text=prompt_text, metadata=metadata))
    if not records:
        raise ValueError(f"No prompt rows found in {path}.")
    ids = [record.prompt_id for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path} contains duplicate prompt ids.")
    return records


def _region(label: str, start: int, end: int) -> dict[str, Any]:
    return {"label": label, "start": int(start), "end": int(end)}


def _parse_prompt_regions(value: Any, prompt_text: str) -> list[dict[str, Any]]:
    if isinstance(value, str) and value.strip():
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = None
    if isinstance(value, list):
        regions = []
        for raw in value:
            if isinstance(raw, dict) and raw.get("label") is not None:
                regions.append(_region(str(raw["label"]), int(raw.get("start", 0)), int(raw.get("end", len(prompt_text)))))
        if regions:
            return regions
    return [_region("prompt", 0, len(prompt_text))]


def _with_token_regions(record: PromptRecord, strategy: str) -> PromptRecord:
    if strategy == "none":
        return record
    if strategy != "auto":
        raise ValueError("token region strategy must be one of: auto, none.")
    metadata = dict(record.metadata)
    metadata["prompt_regions"] = _parse_prompt_regions(metadata.get("prompt_regions"), record.prompt_text)
    return PromptRecord(prompt_id=record.prompt_id, prompt_text=record.prompt_text, metadata=metadata)


def _batched(records: list[PromptRecord], batch_size: int) -> Iterator[tuple[int, list[PromptRecord]]]:
    for start in range(0, len(records), batch_size):
        yield start // batch_size, records[start : start + batch_size]


def _numpy_storage_dtype(value: str) -> np.dtype:
    if value == "float16":
        return np.dtype(np.float16)
    if value == "float32":
        return np.dtype(np.float32)
    raise ValueError("storage_dtype must be one of: float16, float32.")


def _token_keep_indices(token_regions: list[list[str]], include_token_regions: set[str] | None) -> list[list[int]]:
    if include_token_regions is None:
        return [list(range(len(regions))) for regions in token_regions]
    return [[index for index, region in enumerate(regions) if region in include_token_regions] for regions in token_regions]


def _filter_activation_array(array: np.ndarray, keep_indices_by_row: list[list[int]]) -> np.ndarray:
    if array.shape[0] != len(keep_indices_by_row):
        raise ValueError("Token-region filter row count does not match activation batch size.")
    max_selected = max((len(indices) for indices in keep_indices_by_row), default=0)
    filtered = np.zeros((array.shape[0], max_selected, array.shape[2]), dtype=array.dtype)
    for batch_row, keep_indices in enumerate(keep_indices_by_row):
        if keep_indices:
            filtered[batch_row, : len(keep_indices), :] = array[batch_row, keep_indices, :]
    return filtered


def _write_batch(
    output_dir: Path,
    batch_index: int,
    records: list[PromptRecord],
    batch: BatchResiduals,
    layers: list[int],
    storage_dtype: str,
    include_token_regions: set[str] | None,
) -> list[dict[str, Any]]:
    shard_records: list[dict[str, Any]] = []
    np_storage_dtype = _numpy_storage_dtype(storage_dtype)
    token_keep_indices = _token_keep_indices(batch.token_regions, include_token_regions)
    for layer in layers:
        layer_dir = output_dir / "activations" / f"layer_{layer:02d}"
        layer_dir.mkdir(parents=True, exist_ok=True)
        tensor_path = layer_dir / f"batch_{batch_index:06d}.npy"
        index_path = layer_dir / f"batch_{batch_index:06d}.jsonl"
        array = _filter_activation_array(
            batch.hidden_states_by_layer[layer].numpy(),
            token_keep_indices,
        ).astype(np_storage_dtype, copy=False)
        np.save(tensor_path, array)
        with index_path.open("w", encoding="utf-8") as handle:
            for record, token_ids, token_positions, token_regions, keep_indices in zip(
                records,
                batch.token_ids,
                batch.token_positions,
                batch.token_regions,
                token_keep_indices,
                strict=True,
            ):
                row = {
                    "prompt_id": record.prompt_id,
                    "activation_site": batch.activation_site,
                    "token_mode": batch.token_mode,
                    "token_ids": [token_ids[index] for index in keep_indices],
                    "token_positions": [token_positions[index] for index in keep_indices],
                    "token_regions": [token_regions[index] for index in keep_indices],
                    "num_tokens": len(keep_indices),
                    "metadata": record.metadata,
                }
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")
        shard_records.append(
            {
                "layer": layer,
                "tensor_file": str(tensor_path.relative_to(output_dir)),
                "index_file": str(index_path.relative_to(output_dir)),
                "shape": list(array.shape),
                "dtype": str(array.dtype),
            }
        )
    return shard_records


def _sanitize(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "-", value.strip().replace("/", "-"))
    return re.sub(r"-+", "-", value).strip("-") or "unknown"


def _build_run_name(args: argparse.Namespace, records: list[PromptRecord]) -> str:
    payload = {
        "model_id": args.model_id,
        "tokenizer_id": args.tokenizer_id,
        "revision": args.revision,
        "layers": args.layers,
        "token_mode": args.token_mode,
        "activation_site": args.activation_site,
        "storage_dtype": args.storage_dtype,
        "include_token_regions": sorted(args.include_token_regions or []),
        "prompt_csv": str(args.prompt_csv),
        "prompt_ids": [record.prompt_id for record in records],
        "prompt_text_sha256": hashlib.sha256("\n".join(record.prompt_text for record in records).encode("utf-8")).hexdigest(),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()[:10]
    model_name = _sanitize(str(args.model_id).rstrip("/").split("/")[-1])
    prompt_name = _sanitize(Path(args.prompt_csv).stem)
    layers = "-".join(str(layer) for layer in args.layers)
    return f"{model_name}__prompts-{prompt_name}__layers-{layers}__site-{args.activation_site}__tokens-{args.token_mode}__{digest}"


def _write_manifest(output_dir: Path, args: argparse.Namespace, logger: ResidualStreamLogger, shards: list[dict[str, Any]], total_prompts: int) -> None:
    manifest = {
        "schema_version": "0.2.0",
        "created_at": _utc_now(),
        "model": {
            "model_id": logger.model_id,
            "tokenizer_id": logger.tokenizer_id,
            "requested_revision": logger.requested_revision,
            "resolved_model_commit": getattr(logger, "resolved_model_commit", None),
            "resolved_tokenizer_commit": getattr(logger, "resolved_tokenizer_commit", None),
            "model_loader": getattr(logger, "model_loader_name", "unknown"),
            "chat_template_sha256": hashlib.sha256(
                str(getattr(logger.tokenizer, "chat_template", "") or "").encode("utf-8")
            ).hexdigest(),
            "num_transformer_layers": logger.num_transformer_layers,
            "d_model": logger.d_model,
        },
        "extraction": {
            "run_name": args.run_name,
            "layers": args.layers,
            "max_length": args.max_length,
            "batch_size": args.batch_size,
            "activation_site": args.activation_site,
            "token_mode": args.token_mode,
            "token_region_strategy": args.token_region_strategy,
            "include_token_regions": sorted(args.include_token_regions) if args.include_token_regions else None,
            "storage_dtype": args.storage_dtype,
            "block_path": args.block_path,
            "resolved_block_path": logger.resolved_block_path,
            "local_files_only": args.local_files_only,
            "dtype": args.dtype,
            "requested_dtype": getattr(logger, "requested_dtype", args.dtype),
            "resolved_dtype": getattr(logger, "resolved_dtype", None),
            "thinking_mode": "disabled",
            "attn_implementation": getattr(logger, "attn_implementation", None),
            "device": args.device,
            "device_map": args.device_map,
            "resolved_device": getattr(logger, "resolved_device", logger.device),
            "serving_settings": {
                "block_path": logger.resolved_block_path,
                "activation_site": args.activation_site,
                "readout_token_mode": "final_prompt_token" if args.token_mode == "final" else args.token_mode,
                "steering_token_mode": "generated_decode_token",
                "prompt_serialization": "raw_prompt_text",
            },
        },
        "input": {
            "prompt_csv": str(args.prompt_csv),
            "prompt_column": args.prompt_column,
            "id_column": args.id_column,
            "limit": args.limit,
        },
        "stats": {"total_prompts": total_prompts, "total_shards": len(shards)},
        "shards": shards,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Log selected residual-stream layers for synthetic prompts.")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--tokenizer-id", default=None)
    parser.add_argument("--prompt-csv", type=Path, required=True)
    parser.add_argument("--prompt-column", default="prompt_text")
    parser.add_argument("--id-column", default="prompt_id")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--layers", type=_parse_layers, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--activation-site", default="resid_post", choices=sorted(SUPPORTED_ACTIVATION_SITES))
    parser.add_argument("--token-mode", default="nonpad", choices=["all", "nonpad", "final"])
    parser.add_argument("--storage-dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--token-region-strategy", default="auto", choices=["auto", "none"])
    parser.add_argument("--include-token-regions", type=_parse_token_region_filter, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--device-map", default=None)
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--block-path", default=None)
    parser.add_argument("--no-early-stop", action="store_true")
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1.")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be >= 1 when provided.")
    records = _load_prompt_csv(args.prompt_csv, args.prompt_column, args.id_column)
    if args.limit is not None:
        records = records[: args.limit]
    records = [_with_token_regions(record, args.token_region_strategy) for record in records]
    if not records:
        raise ValueError("No prompts selected for extraction.")

    args.run_name = args.run_name or _build_run_name(args, records)
    output_dir = args.output_dir or Path("results/activation_analysis/residual_streams") / args.run_name
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is not empty: {output_dir}. Pass --overwrite or choose another path.")
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = ResidualStreamLogger(
        args.model_id,
        tokenizer_id=args.tokenizer_id,
        revision=args.revision,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
        device=args.device,
        dtype=args.dtype,
        device_map=args.device_map,
        attn_implementation=args.attn_implementation,
        block_path=args.block_path,
        stop_after_last_requested_layer=not args.no_early_stop,
    )
    with (output_dir / "prompts.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record), ensure_ascii=True) + "\n")

    shards: list[dict[str, Any]] = []
    for batch_index, batch_records in _batched(records, args.batch_size):
        batch = logger.extract_batch(
            [record.prompt_text for record in batch_records],
            [record.prompt_id for record in batch_records],
            args.layers,
            max_length=args.max_length,
            token_mode=args.token_mode,
            activation_site=args.activation_site,
            token_region_spans=[record.metadata.get("prompt_regions", []) for record in batch_records],
        )
        shards.extend(_write_batch(output_dir, batch_index, batch_records, batch, args.layers, args.storage_dtype, args.include_token_regions))
        print(f"wrote batch {batch_index + 1} ({len(batch_records)} prompts)", flush=True)
    _write_manifest(output_dir, args, logger, shards, total_prompts=len(records))
    print(f"wrote manifest: {output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
