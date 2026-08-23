from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from activation_analysis.prompt_generation import (
    _request_openai,
    generate_prompt_csv,
    load_generation_plan,
)


def test_paired_prompt_generation_preserves_opaque_roles(tmp_path):
    plan = {
        "name": "test_plan",
        "generation_mode": "paired",
        "default_count_per_cell_per_model": 1,
        "models": [{"alias": "fake", "model": "fake/model"}],
        "cells": [{"cell_id": "train_cell", "prompt_family": "matched", "split": "train", "count_per_model": 1}],
        "generation": {"max_prompts_per_request": 1},
    }

    def fake_request(_model_id, _messages, _generation):
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"pairs": [{"pair_id": "p0", "prompt_a": "Prompt A", "prompt_b": "Prompt B", "notes": "matched"}]}
                        )
                    }
                }
            ]
        }

    output = tmp_path / "prompts.csv"
    written = generate_prompt_csv(plan, output, api_key="unused", request_fn=fake_request)
    assert written == 2
    rows = output.read_text(encoding="utf-8").splitlines()
    assert rows[0].split(",")[:5] == ["prompt_id", "prompt_text", "split", "pair_id", "pair_role"]
    assert any(",a," in row for row in rows[1:])
    assert any(",b," in row for row in rows[1:])


def test_plan_file_is_vector_agnostic():
    plan = load_generation_plan(Path(__file__).resolve().parents[1] / "configs/activation_analysis/synthetic_prompt_generation.json")
    assert plan["generation_mode"] == "paired"
    assert {cell["split"] for cell in plan["cells"]} == {"train", "heldout"}
    assert all(cell["variant_roles"] == "a|b" for cell in plan["cells"])


def test_openai_request_uses_declared_completion_parameters(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return b'{"choices":[{"message":{"content":"{}"}}]}'

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    _request_openai(
        "test-key",
        "gpt-5.6-luna",
        [{"role": "user", "content": "hello"}],
        {
            "max_output_tokens": 123,
            "reasoning_effort": "none",
            "temperature": 0.8,
            "response_format": {"type": "json_object"},
            "timeout": 9,
        },
    )
    body = json.loads(captured["request"].data.decode("utf-8"))
    assert body["max_completion_tokens"] == 123
    assert body["reasoning_effort"] == "none"
    assert "max_tokens" not in body
    assert captured["timeout"] == 9
