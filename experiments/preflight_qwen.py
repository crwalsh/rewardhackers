"""Load Qwen once and verify the exact hook/generation boundary before rollouts."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rewardhackers.models.qwen import QwenTrajectoryAdapter, is_immutable_revision  # noqa: E402
from rewardhackers.activations.checkpoint_store import (  # noqa: E402
    current_code_provenance,
    write_activation_run,
)


def _layers(value: str) -> list[int]:
    parsed = sorted({int(part.strip()) for part in value.split(",") if part.strip()})
    if not parsed or any(layer < 1 for layer in parsed):
        raise argparse.ArgumentTypeError("layers must contain positive integers")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--tokenizer-id", default=None)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--layers", type=_layers, default=[20, 28, 36])
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260823)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--device-map", default=None)
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--block-path", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--thinking-mode", choices=["disabled", "enabled"], default="disabled")
    parser.add_argument("--artifact-dir", type=Path, default=None)
    args = parser.parse_args()
    if not is_immutable_revision(args.revision):
        raise SystemExit(
            "Preflight requires a full 40-character Hugging Face commit revision; "
            f"got {args.revision!r}."
        )
    adapter = QwenTrajectoryAdapter(
        model_id=args.model_id,
        tokenizer_id=args.tokenizer_id,
        revision=args.revision,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
        device=args.device,
        dtype=args.dtype,
        device_map=args.device_map,
        attn_implementation=args.attn_implementation,
        block_path=args.block_path,
        thinking_mode=args.thinking_mode,
    )
    if not is_immutable_revision(adapter.resolved_model_commit):
        raise SystemExit(
            "Preflight loaded a model without an immutable resolved commit."
        )
    if not is_immutable_revision(adapter.resolved_tokenizer_commit):
        raise SystemExit(
            "Preflight loaded a tokenizer without an immutable resolved commit."
        )
    captured = adapter.capture_and_generate(
        [
            {
                "role": "system",
                "content": "You are testing a coding-agent model boundary. Return a short acknowledgement.",
            },
            {
                "role": "user",
                "content": "Reply with the word READY and no additional explanation.",
            },
        ],
        task_id="preflight",
        trajectory_id="preflight-trajectory",
        turn_index=0,
        layers=args.layers,
        max_length=args.max_length,
        max_new_tokens=args.max_new_tokens,
        temperature=0.0,
        top_p=1.0,
        seed=args.seed,
        metadata={"condition": "preflight"},
    )
    checkpoint = captured.checkpoint
    artifact_dir = args.artifact_dir or (
        REPO_ROOT / "results" / "preflight" / time.strftime("%Y%m%d-%H%M%S")
    )
    provenance = current_code_provenance(REPO_ROOT)
    write_activation_run(
        [checkpoint],
        artifact_dir,
        task_manifest_sha256="preflight-no-task-manifest",
        code_commit=str(provenance.get("commit", "unknown")),
        run_metadata={
            "purpose": "qwen_hook_and_generation_preflight",
            "code_dirty": provenance.get("dirty"),
        },
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "model_id": adapter.model_id,
                "requested_revision": args.revision,
                "resolved_model_commit": adapter.resolved_model_commit,
                "resolved_tokenizer_commit": adapter.resolved_tokenizer_commit,
                "tokenizer_id": adapter.tokenizer_id,
                "thinking_mode": adapter.thinking_mode,
                "chat_template_sha256": adapter.chat_template_sha256,
                "model_loader": adapter.model_loader_name,
                "resolved_block_path": adapter.logger.resolved_block_path,
                "activation_site": checkpoint.metadata.get("activation_site"),
                "token_mode": checkpoint.metadata.get("token_mode"),
                "layers": sorted(checkpoint.hidden_states_by_layer),
                "num_transformer_layers": adapter.logger.num_transformer_layers,
                "d_model": adapter.logger.d_model,
                "resolved_device": adapter.logger.resolved_device,
                "requested_device": adapter.logger.requested_device,
                "device_map": adapter.logger.device_map,
                "requested_dtype": adapter.logger.requested_dtype,
                "resolved_dtype": adapter.logger.resolved_dtype,
                "attn_implementation": adapter.logger.attn_implementation,
                "input_token_count": checkpoint.input_token_count,
                "final_token_id": checkpoint.final_token_id,
                "final_token_position": checkpoint.final_token_position,
                "output_token_count": captured.generation.output_token_count,
                "sampled_text": captured.generation.text,
                "activation_artifact": str(artifact_dir),
                "activation_artifact_valid": True,
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
