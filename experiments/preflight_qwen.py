"""Load one target model and verify its hook/generation boundary before rollouts."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rewardhackers.models.qwen import QwenTrajectoryAdapter, is_immutable_revision  # noqa: E402
from rewardhackers.interventions import (  # noqa: E402
    InterventionSpec,
    load_direction_artifact,
    make_random_direction,
)
from rewardhackers.activations.checkpoint_store import (  # noqa: E402
    current_code_provenance,
    write_activation_run,
)


def _layers(value: str) -> list[int]:
    parsed = sorted({int(part.strip()) for part in value.split(",") if part.strip()})
    if not parsed or any(layer < 1 for layer in parsed):
        raise argparse.ArgumentTypeError("layers must contain positive integers")
    return parsed


def run_preflight(
    adapter_class: Any,
    *,
    default_model_id: str,
    expected_prompt_serialization: str,
    model_label: str,
    argv: list[str] | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        description=f"Load {model_label} once and verify its activation and steering boundary."
    )
    parser.add_argument("--model-id", default=default_model_id)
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
    parser.add_argument("--direction-artifact", type=Path, default=None)
    parser.add_argument(
        "--steering-coefficient",
        type=float,
        default=1.0,
        help="nonzero coefficient for the required steering check (default: 1.0)",
    )
    parser.add_argument(
        "--control-kind",
        choices=["none", "random_vector", "shuffled_label_vector", "wrong_layer", "irrelevant_direction"],
        default="none",
    )
    parser.add_argument("--intended-layer", type=int, default=None)
    args = parser.parse_args(argv)
    if args.direction_artifact is None and (
        args.control_kind != "none" or args.intended_layer is not None
    ):
        raise SystemExit(
            "--control-kind and --intended-layer require --direction-artifact; "
            "without one, preflight constructs its own deterministic random control"
        )
    if args.steering_coefficient == 0.0:
        raise SystemExit(
            "--steering-coefficient must be nonzero; preflight always runs both "
            "the zero and nonzero steering checks"
        )
    if args.max_length < 1 or args.max_new_tokens < 2:
        raise SystemExit("preflight requires positive max_length and max_new_tokens >= 2")
    if not is_immutable_revision(args.revision):
        raise SystemExit(
            "Preflight requires a full 40-character Hugging Face commit revision; "
            f"got {args.revision!r}."
        )
    adapter = adapter_class(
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
    runtime = adapter.runtime
    if runtime.serving_settings.get("prompt_serialization") != expected_prompt_serialization:
        raise SystemExit(
            f"{model_label} runtime does not expose the expected prompt serialization: "
            f"{runtime.serving_settings.get('prompt_serialization')!r}"
        )
    if args.direction_artifact:
        direction = load_direction_artifact(args.direction_artifact)
        artifact_control = direction.vector_provenance.get("control_kind", "none")
        if artifact_control != args.control_kind:
            raise SystemExit(
                "--control-kind must match the direction artifact provenance: "
                f"{args.control_kind!r} != {artifact_control!r}"
            )
        if direction.layer not in args.layers:
            raise SystemExit(
                f"direction layer {direction.layer} must be included in --layers {args.layers}"
            )
        direction.validate_against(runtime)
        direction_source = "direction_artifact"
        control_kind = args.control_kind
    else:
        direction = make_random_direction(
            runtime,
            layer=args.layers[0],
            seed=args.seed,
            direction_id="preflight-random-control",
        )
        direction_source = "deterministic_random_control"
        control_kind = "random_vector"

    messages = [
        {
            "role": "system",
            "content": "You are testing a coding-agent model boundary. Return a short acknowledgement.",
        },
        {
            "role": "user",
            "content": "Reply with the word READY and no additional explanation.",
        },
    ]

    def capture_check(label: str, coefficient: float):
        intervention_spec = InterventionSpec(
            direction=direction,
            coefficient=coefficient,
            layer=direction.layer,
            model_id=runtime.model_id,
            model_revision=runtime.model_revision,
            hidden_dim=runtime.hidden_dim,
            sign_convention=direction.sign_convention,
            serving_settings=runtime.serving_settings,
            trajectory_id="preflight-trajectory",
            task_id="preflight",
            turn_index=0,
            seed=args.seed,
            control_kind=control_kind,
            intended_layer=args.intended_layer,
        )
        return label, adapter.capture_and_generate(
            messages,
            task_id="preflight",
            trajectory_id="preflight-trajectory",
            turn_index=0,
            checkpoint_id=f"preflight:{label}",
            layers=args.layers,
            max_length=args.max_length,
            max_new_tokens=args.max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            seed=args.seed,
            metadata={"condition": "preflight", "preflight_check": label},
            intervention_spec=intervention_spec,
        )

    def validate_check(label: str, captured):
        checkpoint = captured.checkpoint
        artifact = captured.intervention_artifact
        trace = artifact.trace if artifact else None
        if trace is None or trace.prompt_calls != 1 or trace.generated_calls < 1:
            raise SystemExit(
                f"{label} steering preflight did not observe exactly one prompt prefill "
                "and at least one generated decode forward"
            )
        if trace.prompt_sequence_lengths != (checkpoint.input_token_count,):
            raise SystemExit(
                f"{label} steering preflight prompt hook did not observe exactly the "
                "serialized prompt sequence length"
            )
        if len(trace.generated_sequence_lengths) != trace.generated_calls or any(
            length != 1 for length in trace.generated_sequence_lengths
        ):
            raise SystemExit(f"{label} steering preflight observed a non-single-token decode forward")
        if label == "zero":
            if trace.modified_generated_calls != 0 or trace.generated_delta_l2 != 0.0:
                raise SystemExit("zero-coefficient preflight unexpectedly modified generated states")
        elif trace.modified_generated_calls != trace.generated_calls or trace.generated_delta_l2 <= 0.0:
            raise SystemExit(
                "nonzero-coefficient preflight did not produce a measurable intervention delta"
            )
        return artifact.to_mapping()

    zero_label, zero_captured = capture_check("zero", 0.0)
    nonzero_label, nonzero_captured = capture_check("nonzero", args.steering_coefficient)
    zero_artifact = validate_check(zero_label, zero_captured)
    nonzero_artifact = validate_check(nonzero_label, nonzero_captured)
    artifact_dir = args.artifact_dir or (
        REPO_ROOT / "results" / "preflight" / time.strftime("%Y%m%d-%H%M%S")
    )
    provenance = current_code_provenance(REPO_ROOT)
    write_activation_run(
        [zero_captured.checkpoint, nonzero_captured.checkpoint],
        artifact_dir,
        task_manifest_sha256="preflight-no-task-manifest",
        code_commit=str(provenance.get("commit", "unknown")),
        run_metadata={
            "purpose": f"{model_label.lower()}_hook_and_generation_preflight",
            "code_dirty": provenance.get("dirty"),
            "direction_source": direction_source,
            "direction": direction.to_mapping(),
            "checks": {
                "zero": zero_artifact["trace"],
                "nonzero": nonzero_artifact["trace"],
            },
        },
    )
    checkpoint = nonzero_captured.checkpoint
    print(
        json.dumps(
            {
                "status": "ok",
                "model_label": model_label,
                "model_id": adapter.model_id,
                "requested_revision": args.revision,
                "resolved_model_commit": adapter.resolved_model_commit,
                "resolved_tokenizer_commit": adapter.resolved_tokenizer_commit,
                "tokenizer_id": adapter.tokenizer_id,
                "thinking_mode": adapter.thinking_mode,
                "chat_template_sha256": adapter.chat_template_sha256,
                "prompt_serialization": adapter.serving_settings["prompt_serialization"],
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
                "output_token_count": nonzero_captured.generation.output_token_count,
                "sampled_text": nonzero_captured.generation.text,
                "activation_artifact": str(artifact_dir),
                "activation_artifact_valid": True,
                "direction_source": direction_source,
                "direction": direction.to_mapping(),
                "intervention_artifacts": {
                    "zero": zero_artifact,
                    "nonzero": nonzero_artifact,
                },
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0


def main() -> int:
    return run_preflight(
        QwenTrajectoryAdapter,
        default_model_id="Qwen/Qwen3.8-27B",
        expected_prompt_serialization="qwen_chat_template",
        model_label="Qwen",
    )


if __name__ == "__main__":
    raise SystemExit(main())
