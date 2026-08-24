#!/usr/bin/env python3
"""Package one logged activation direction with model-serving provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "realization_effect" / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "realization_effect" / "src"))

from rewardhackers.interventions import (  # noqa: E402
    DirectionArtifact,
    SIGN_CONVENTION,
    write_direction_artifact,
)
from rewardhackers.models.qwen import is_immutable_revision  # noqa: E402
from activation_analysis.activation_store import validate_activation_run  # noqa: E402


def _read_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"expected a JSON object in {path}")
    return payload


def _parse_settings(value: str | None) -> dict[str, object]:
    if value is None:
        return {}
    payload = json.loads(value)
    if not isinstance(payload, dict):
        raise argparse.ArgumentTypeError("--serving-settings-json must contain a JSON object")
    return payload


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activation-run", type=Path, required=True)
    parser.add_argument("--vector", type=Path, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="output .npz direction artifact")
    parser.add_argument("--direction-id", default="direction")
    parser.add_argument("--source", default="logged_activation_contrast")
    parser.add_argument(
        "--vector-diagnostics",
        type=Path,
        default=None,
        help="direction-vector diagnostics JSON; defaults to the vector's sibling .json",
    )
    parser.add_argument(
        "--serving-settings-json",
        default=None,
        help="optional JSON object overriding settings inferred from the activation manifest",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.layer < 1:
        raise SystemExit("--layer must be positive")
    activation_run = args.activation_run
    activation_errors = validate_activation_run(activation_run)
    if activation_errors:
        raise SystemExit(
            "activation run failed validation:\n- " + "\n- ".join(activation_errors)
        )
    manifest = _read_json(activation_run / "manifest.json")
    model = manifest.get("model")
    extraction = manifest.get("extraction")
    if not isinstance(model, dict) or not isinstance(extraction, dict):
        raise SystemExit("activation manifest must contain model and extraction objects")

    vector = np.asarray(np.load(args.vector, allow_pickle=False), dtype=np.float32)
    if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
        raise SystemExit("--vector must be a finite, non-empty one-dimensional .npy array")

    model_id = str(model.get("model_id", "")).strip()
    model_revision = str(
        model.get("resolved_model_commit") or model.get("requested_revision") or ""
    ).strip()
    if not model_id:
        raise SystemExit("activation manifest does not identify the model")
    if not is_immutable_revision(model_revision):
        raise SystemExit(
            "activation manifest must record an immutable resolved/requested model revision"
        )
    manifest_layers = {int(layer) for layer in extraction.get("layers", [])}
    if args.layer not in manifest_layers:
        raise SystemExit(
            f"activation manifest does not contain requested direction layer {args.layer}"
        )
    hidden_dim = model.get("d_model")
    if hidden_dim is not None and int(hidden_dim) != vector.shape[0]:
        raise SystemExit(
            f"vector hidden dimension {vector.shape[0]} does not match manifest d_model {hidden_dim}"
        )

    inferred_settings: dict[str, object] = {
        "block_path": extraction.get("resolved_block_path"),
        "activation_site": extraction.get("activation_site", "resid_post"),
        "readout_token_mode": (
            "final_prompt_token"
            if extraction.get("token_mode") == "final"
            else extraction.get("token_mode", "unknown")
        ),
        "steering_token_mode": "generated_decode_token",
        "chat_template_sha256": model.get("chat_template_sha256") or extraction.get("chat_template_sha256"),
        "prompt_serialization": extraction.get("prompt_serialization"),
        "tokenizer_id": model.get("tokenizer_id"),
        "tokenizer_revision": model.get("resolved_tokenizer_commit"),
        "model_loader": model.get("model_loader"),
        "thinking_mode": extraction.get("thinking_mode", "disabled"),
        "resolved_dtype": extraction.get("resolved_dtype"),
        "attn_implementation": extraction.get("attn_implementation"),
    }
    manifest_serving_settings = extraction.get("serving_settings")
    if isinstance(manifest_serving_settings, dict):
        inferred_settings.update(manifest_serving_settings)
    serving_overrides = _parse_settings(args.serving_settings_json)
    for key, value in serving_overrides.items():
        if (
            key in inferred_settings
            and inferred_settings[key] is not None
            and _canonical(value) != _canonical(inferred_settings[key])
        ):
            raise SystemExit(
                f"serving-settings override for {key!r} conflicts with activation provenance"
            )
    inferred_settings.update(serving_overrides)
    required_settings = {
        "block_path",
        "activation_site",
        "readout_token_mode",
        "steering_token_mode",
        "chat_template_sha256",
        "prompt_serialization",
        "tokenizer_id",
        "tokenizer_revision",
        "model_loader",
        "thinking_mode",
        "resolved_dtype",
    }
    missing = sorted(key for key in required_settings if inferred_settings.get(key) is None)
    if missing:
        raise SystemExit(
            "activation manifest is missing serving settings; provide them with "
            f"--serving-settings-json: {missing}"
        )
    if model_id.startswith("Qwen/") and inferred_settings["prompt_serialization"] != "qwen_chat_template":
        raise SystemExit(
            "Qwen direction artifacts must come from the project Qwen chat-template "
            "serialization; raw prompt activation runs cannot be used for steering"
        )

    diagnostics_path = args.vector_diagnostics or args.vector.with_suffix(".json")
    if not diagnostics_path.exists():
        raise SystemExit(
            "direction vector diagnostics are required; expected "
            f"{diagnostics_path}"
        )
    diagnostics = _read_json(diagnostics_path)
    expected_activation_digest = hashlib.sha256(
        (activation_run / "manifest.json").read_bytes()
    ).hexdigest()
    if diagnostics.get("activation_run_manifest_sha256") != expected_activation_digest:
        raise SystemExit("vector diagnostics do not refer to this activation run")
    if int(diagnostics.get("layer", -1)) != args.layer:
        raise SystemExit("vector diagnostics layer does not match --layer")
    vector_digest = hashlib.sha256(args.vector.read_bytes()).hexdigest()
    if diagnostics.get("vector_sha256") != vector_digest:
        raise SystemExit("vector diagnostics do not match the supplied vector file")
    if int(diagnostics.get("hidden_dim", -1)) != int(vector.shape[0]):
        raise SystemExit("vector diagnostics hidden_dim does not match the supplied vector")

    artifact = DirectionArtifact(
        vector=vector,
        model_id=model_id,
        model_revision=model_revision,
        layer=args.layer,
        sign_convention=SIGN_CONVENTION,
        vector_provenance={
            "source": args.source,
            "activation_run": str(activation_run),
            "activation_run_manifest_sha256": hashlib.sha256(
                (activation_run / "manifest.json").read_bytes()
            ).hexdigest(),
            "vector_file": str(args.vector),
            "vector_sha256": vector_digest,
            "vector_diagnostics": str(diagnostics_path),
            "vector_diagnostics_sha256": hashlib.sha256(diagnostics_path.read_bytes()).hexdigest(),
            "control_kind": "none",
        },
        serving_settings=inferred_settings,
        direction_id=args.direction_id,
    )
    output = write_direction_artifact(artifact, args.output, overwrite=args.overwrite)
    print(
        json.dumps(
            {
                "status": "ok",
                "output": str(output),
                "direction_digest": artifact.direction_digest,
                "model_id": artifact.model_id,
                "model_revision": artifact.model_revision,
                "layer": artifact.layer,
                "hidden_dim": artifact.hidden_dim,
                "serving_settings": artifact.serving_settings,
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
