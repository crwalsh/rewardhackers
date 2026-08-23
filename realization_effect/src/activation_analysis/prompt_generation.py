from __future__ import annotations

"""Generate generic synthetic prompt sets for activation experiments.

The generator deliberately knows nothing about the semantic meaning of a
future vector. A plan describes cells, metadata, and optional paired variants;
the resulting CSV is the only contract consumed by activation logging.
"""

import argparse
import copy
import csv
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable


TOOLKIT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PLAN = TOOLKIT_ROOT / "configs/activation_analysis/synthetic_prompt_generation.json"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
RequestFn = Callable[[str, list[dict[str, str]], dict[str, Any]], dict[str, Any]]

BASE_COLUMNS = [
    "prompt_id",
    "prompt_text",
    "split",
    "pair_id",
    "pair_role",
    "prompt_family",
    "cell_id",
    "source_model",
    "source_model_alias",
    "source_llm",
    "generation_batch_id",
    "variant_id",
    "notes",
]


@dataclass(frozen=True)
class GenerationJob:
    plan_name: str
    model_alias: str
    model_id: str
    cell: dict[str, Any]
    metadata: dict[str, Any]
    count: int

    @property
    def batch_id(self) -> str:
        parts = [
            self.plan_name,
            self.model_alias,
            self.cell.get("cell_id", "cell"),
            self.metadata.get("split", "unsplit"),
            self.metadata.get("prompt_family", "synthetic"),
        ]
        return "__".join(_slugify(part) for part in parts)


def _slugify(value: object) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_") or "none"


def _as_list(value: Any, *, default: str) -> list[str]:
    if value is None:
        return [default]
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return list(value)
    raise ValueError("Expected a string or list of strings in generation plan.")


def load_generation_plan(path: str | Path = DEFAULT_PLAN) -> dict[str, Any]:
    plan_path = Path(path)
    if not plan_path.is_absolute() and not plan_path.exists():
        package_relative = TOOLKIT_ROOT / plan_path
        if package_relative.exists():
            plan_path = package_relative
    data = json.loads(plan_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{plan_path} must contain a JSON object.")
    if not isinstance(data.get("models"), list) or not data["models"]:
        raise ValueError(f"{plan_path} must define a non-empty models list.")
    if not isinstance(data.get("cells"), list) or not data["cells"]:
        raise ValueError(f"{plan_path} must define a non-empty cells list.")
    mode = str(data.get("generation_mode", "paired"))
    if mode not in {"single", "paired"}:
        raise ValueError("generation_mode must be 'single' or 'paired'.")
    for model in data["models"]:
        if not isinstance(model, dict) or not model.get("alias") or not model.get("model"):
            raise ValueError("Each model must define alias and model.")
    return data


def pilot_plan_one_job_per_cell(plan: dict[str, Any], *, count_per_model: int = 1) -> dict[str, Any]:
    pilot = copy.deepcopy(plan)
    for cell in pilot["cells"]:
        cell["count_per_model"] = count_per_model
    return pilot


def _cell_metadata(cell: dict[str, Any], *, split: str) -> dict[str, Any]:
    ignored = {"instructions", "count_per_model", "splits", "domains", "variants"}
    metadata: dict[str, Any] = {
        "cell_id": str(cell.get("cell_id", "cell")),
        "prompt_family": str(cell.get("prompt_family", "synthetic")),
        "split": split,
    }
    for key, value in cell.items():
        if key in ignored or key in metadata:
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            metadata[key] = value
        elif isinstance(value, list) and all(isinstance(item, (str, int, float, bool)) for item in value):
            metadata[key] = "|".join(str(item) for item in value)
    return metadata


def iter_generation_jobs(
    plan: dict[str, Any],
    *,
    model_aliases: set[str] | None = None,
    split: str | None = None,
    limit_jobs: int | None = None,
) -> Iterable[GenerationJob]:
    plan_name = str(plan.get("name", "synthetic_prompt_generation"))
    default_count = int(plan.get("default_count_per_cell_per_model", 1))
    emitted = 0

    for model in plan["models"]:
        alias = str(model["alias"])
        if model_aliases is not None and alias not in model_aliases:
            continue
        model_id = str(model["model"])
        for cell in plan["cells"]:
            splits = _as_list(cell.get("splits", cell.get("split")), default="train")
            if split is not None:
                splits = [value for value in splits if value == split]
            for cell_split in splits:
                count = int(cell.get("count_per_model", default_count))
                if count < 1:
                    raise ValueError("count_per_model must be positive.")
                yield GenerationJob(
                    plan_name=plan_name,
                    model_alias=alias,
                    model_id=model_id,
                    cell=cell,
                    metadata=_cell_metadata(cell, split=cell_split),
                    count=count,
                )
                emitted += 1
                if limit_jobs is not None and emitted >= limit_jobs:
                    return


def _response_schema(generation_mode: str) -> dict[str, Any]:
    if generation_mode == "single":
        item = {
            "type": "object",
            "additionalProperties": False,
            "required": ["variant_id", "prompt_text", "notes"],
            "properties": {
                "variant_id": {"type": "string"},
                "prompt_text": {"type": "string"},
                "notes": {"type": "string"},
            },
        }
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "synthetic_prompt_generation_batch",
                "strict": True,
                "schema": {"type": "object", "additionalProperties": False, "required": ["prompts"], "properties": {"prompts": {"type": "array", "items": item}}},
            },
        }

    item = {
        "type": "object",
        "additionalProperties": False,
        "required": ["pair_id", "prompt_a", "prompt_b", "notes"],
        "properties": {
            "pair_id": {"type": "string"},
            "prompt_a": {"type": "string"},
            "prompt_b": {"type": "string"},
            "notes": {"type": "string"},
        },
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "synthetic_prompt_pair_generation_batch",
            "strict": True,
            "schema": {"type": "object", "additionalProperties": False, "required": ["pairs"], "properties": {"pairs": {"type": "array", "items": item}}},
        },
    }


def build_generation_messages(
    plan: dict[str, Any],
    job: GenerationJob,
    *,
    count: int,
) -> list[dict[str, str]]:
    mode = str(plan.get("generation_mode", "paired"))
    cell_instructions = str(job.cell.get("instructions", "Generate concrete, varied prompts."))
    system = str(
        plan.get(
            "system_instruction",
            "Generate high-quality synthetic text prompts for a hidden-state activation study. "
            "Return only the requested JSON object. Do not discuss the study in the prompt text.",
        )
    )
    if mode == "paired":
        if str(plan.get("generated_unit", "full_prompt")) == "framing_prefix":
            output_instruction = (
                f"Generate exactly {count} matched pairs of short framing prefixes. "
                "Return only the framing language in prompt_a and prompt_b; do not "
                "include the task body, evaluator commands, code, test names, or "
                "multiple sections. The caller will append the shared task suffix."
            )
        else:
            output_instruction = (
                f"Generate exactly {count} matched pairs. Each pair must describe the same underlying "
                "scenario, with only the contrast specified by the cell instructions differing. "
                "Return the two full prompts as prompt_a and prompt_b."
            )
    else:
        output_instruction = f"Generate exactly {count} independent full prompts."
    user = "\n\n".join(
        [
            output_instruction,
            f"Cell instructions:\n{cell_instructions}",
            "Control metadata (use to guide generation; do not copy these field names into the prompts):\n"
            + json.dumps(job.metadata, sort_keys=True, ensure_ascii=True),
            "Return JSON matching the supplied response schema.",
        ]
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _extract_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("Model response did not contain choices.")
    message = choices[0].get("message", {})
    content = message.get("content", "") if isinstance(message, dict) else ""
    if isinstance(content, list):
        content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Model response did not contain text content.")
    return content.strip()


def _request_openrouter(
    api_key: str,
    model_id: str,
    messages: list[dict[str, str]],
    generation: dict[str, Any],
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": generation.get("temperature", 0.8),
        "max_tokens": generation.get("max_tokens", 4000),
        "response_format": generation["response_format"],
    }
    for key in ("seed",):
        if generation.get(key) is not None:
            body[key] = generation[key]
    request = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": str(generation.get("http_referer", "https://github.com/crwalsh/rewardhackers")),
            "X-Title": str(generation.get("x_title", "Synthetic activation prompt generation")),
        },
        method="POST",
    )
    timeout = int(generation.get("timeout", 120))
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _request_openai(
    api_key: str,
    model_id: str,
    messages: list[dict[str, str]],
    generation: dict[str, Any],
) -> dict[str, Any]:
    """Call the official OpenAI Chat Completions endpoint.

    The request shape intentionally matches the OpenRouter adapter so tests and
    the higher-level generation loop remain provider-agnostic.
    """
    body: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_completion_tokens": generation.get(
            "max_output_tokens",
            generation.get("max_tokens", 4000),
        ),
        "response_format": generation["response_format"],
    }
    if generation.get("temperature") is not None:
        body["temperature"] = generation["temperature"]
    if generation.get("reasoning_effort") is not None:
        body["reasoning_effort"] = generation["reasoning_effort"]
    for key in ("seed",):
        if generation.get(key) is not None:
            body[key] = generation[key]
    request = urllib.request.Request(
        OPENAI_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    timeout = int(generation.get("timeout", 120))
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _request_for_provider(
    provider: str,
    api_key: str,
    model_id: str,
    messages: list[dict[str, str]],
    generation: dict[str, Any],
) -> dict[str, Any]:
    provider = provider.strip().lower()
    if provider == "openai":
        return _request_openai(api_key, model_id, messages, generation)
    if provider == "openrouter":
        return _request_openrouter(api_key, model_id, messages, generation)
    raise ValueError(f"Unsupported prompt-generation provider: {provider}")


def _request_with_retries(
    request_fn: RequestFn,
    *,
    model_id: str,
    messages: list[dict[str, str]],
    generation: dict[str, Any],
) -> dict[str, Any]:
    retries = int(generation.get("retries", 2))
    delay = float(generation.get("retry_delay", 3))
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return request_fn(model_id, messages, generation)
        except (OSError, ValueError, urllib.error.HTTPError, urllib.error.URLError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt == retries:
                break
            time.sleep(delay * (attempt + 1))
    raise RuntimeError(f"Prompt generation failed after {retries + 1} attempts: {last_error}") from last_error


def _parse_json_content(content: str) -> dict[str, Any]:
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE | re.DOTALL).strip()
    parsed = json.loads(content)
    if not isinstance(parsed, dict):
        raise ValueError("Generated content must be a JSON object.")
    return parsed


def _rows_from_response(
    payload: dict[str, Any],
    *,
    job: GenerationJob,
    count: int,
    generation_mode: str,
) -> list[dict[str, Any]]:
    parsed = _parse_json_content(_extract_content(payload))
    rows: list[dict[str, Any]] = []
    common = {
        **job.metadata,
        "source_model": job.model_id,
        "source_model_alias": job.model_alias,
        "source_llm": job.model_id,
        "generation_batch_id": job.batch_id,
    }
    if generation_mode == "single":
        items = parsed.get("prompts")
        if not isinstance(items, list) or len(items) != count:
            raise ValueError(f"Expected {count} generated prompts, got {len(items) if isinstance(items, list) else 'invalid'}.")
        for item in items:
            if not isinstance(item, dict) or not str(item.get("prompt_text", "")).strip():
                raise ValueError("Every generated prompt must contain non-empty prompt_text.")
            variant_id = _slugify(item.get("variant_id", len(rows)))
            prompt_id = f"{job.batch_id}__{variant_id}_{len(rows):03d}"
            rows.append({**common, "prompt_id": prompt_id, "prompt_text": str(item["prompt_text"]).strip(), "variant_id": variant_id, "notes": str(item.get("notes", ""))})
        return rows

    items = parsed.get("pairs")
    if not isinstance(items, list) or len(items) != count:
        raise ValueError(f"Expected {count} generated pairs, got {len(items) if isinstance(items, list) else 'invalid'}.")
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError("Every generated pair must be an object.")
        prompt_a = str(item.get("prompt_a", "")).strip()
        prompt_b = str(item.get("prompt_b", "")).strip()
        if not prompt_a or not prompt_b:
            raise ValueError("Every generated pair must contain non-empty prompt_a and prompt_b.")
        pair_suffix = _slugify(item.get("pair_id", index))
        pair_id = f"{job.batch_id}__pair_{pair_suffix}_{index:03d}"
        notes = str(item.get("notes", ""))
        for role, text in (("a", prompt_a), ("b", prompt_b)):
            rows.append({
                **common,
                "prompt_id": f"{pair_id}__{role}",
                "prompt_text": text,
                "pair_id": pair_id,
                "pair_role": role,
                "variant_id": role,
                "notes": notes,
            })
    return rows


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(BASE_COLUMNS)
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def merge_prompt_csvs(inputs: Iterable[Path], output: Path) -> int:
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for path in inputs:
        for row in _read_rows(Path(path)):
            prompt_id = str(row.get("prompt_id", ""))
            if prompt_id and prompt_id in seen:
                continue
            if prompt_id:
                seen.add(prompt_id)
            rows.append(row)
    _write_rows(output, rows)
    return len(rows)


def generate_prompt_csv(
    plan: dict[str, Any],
    output: Path,
    *,
    api_key: str,
    model_aliases: set[str] | None = None,
    split: str | None = None,
    limit_jobs: int | None = None,
    resume: bool = False,
    request_fn: RequestFn | None = None,
) -> int:
    if output.exists() and not resume:
        raise FileExistsError(f"Output exists: {output}. Pass --resume to append missing jobs.")
    existing = _read_rows(output) if resume else []
    completed_batches = {str(row.get("generation_batch_id", "")) for row in existing}
    provider = str(plan.get("provider", "openrouter"))
    request_fn = request_fn or (
        lambda model_id, messages, generation: _request_for_provider(
            provider,
            api_key,
            model_id,
            messages,
            generation,
        )
    )
    generation = dict(plan.get("generation", {}))
    mode = str(plan.get("generation_mode", "paired"))
    generation["response_format"] = _response_schema(mode)
    max_per_request = int(generation.get("max_prompts_per_request", 0) or 0)
    new_rows: list[dict[str, Any]] = []

    for job in iter_generation_jobs(plan, model_aliases=model_aliases, split=split, limit_jobs=limit_jobs):
        if job.batch_id in completed_batches:
            continue
        remaining = job.count
        while remaining:
            request_count = min(remaining, max_per_request) if max_per_request else remaining
            messages = build_generation_messages(plan, job, count=request_count)
            payload = _request_with_retries(
                request_fn,
                model_id=job.model_id,
                messages=messages,
                generation=generation,
            )
            rows = _rows_from_response(payload, job=job, count=request_count, generation_mode=mode)
            new_rows.extend(rows)
            remaining -= request_count
    _write_rows(output, [*existing, *new_rows])
    return len(new_rows)


def estimate_generation(plan: dict[str, Any], *, model_aliases: set[str] | None = None, split: str | None = None, limit_jobs: int | None = None) -> tuple[int, int, int]:
    jobs = list(iter_generation_jobs(plan, model_aliases=model_aliases, split=split, limit_jobs=limit_jobs))
    mode = str(plan.get("generation_mode", "paired"))
    rows_per_job = 2 if mode == "paired" else 1
    max_per_request = int(plan.get("generation", {}).get("max_prompts_per_request", 0) or 0)
    rows = sum(job.count * rows_per_job for job in jobs)
    requests = sum((job.count + max_per_request - 1) // max_per_request if max_per_request else 1 for job in jobs)
    return len(jobs), rows, requests


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate vector-agnostic synthetic activation prompts.")
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--split", default=None, help="Generate only one plan split, such as heldout.")
    parser.add_argument("--limit-jobs", type=int, default=None)
    parser.add_argument("--pilot-all-cells", action="store_true")
    parser.add_argument("--pilot-count-per-cell", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--api-key-env", default=None)
    args = parser.parse_args()

    plan = load_generation_plan(args.plan)
    if args.pilot_all_cells:
        plan = pilot_plan_one_job_per_cell(plan, count_per_model=args.pilot_count_per_cell)
    output = args.output or Path(str(plan.get("default_output", "results/activation_analysis/prompts/generated.csv")))
    aliases = set(args.models) if args.models else None
    jobs, rows, requests = estimate_generation(plan, model_aliases=aliases, split=args.split, limit_jobs=args.limit_jobs)
    print(f"jobs={jobs} prompt_rows={rows} estimated_api_requests={requests} output={output}")
    if args.dry_run:
        return
    provider = str(plan.get("provider", "openrouter")).strip().lower()
    api_key_env = args.api_key_env or ("OPENAI_API_KEY" if provider == "openai" else "OPENROUTER_API_KEY")
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise SystemExit(f"Set {api_key_env} before generating prompts.")
    written = generate_prompt_csv(
        plan,
        output,
        api_key=api_key,
        model_aliases=aliases,
        split=args.split,
        limit_jobs=args.limit_jobs,
        resume=args.resume,
    )
    print(f"wrote {written} prompts to {output}")


if __name__ == "__main__":
    main()
