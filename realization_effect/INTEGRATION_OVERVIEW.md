# Activation-toolkit integration overview

## Current scope

The imported subtree is intentionally narrow. It supports the data path needed
before any semantic interpretation or causal intervention is chosen:

```text
synthetic prompt plan
        ↓
train / held-out prompt CSVs
        ↓
residual-stream logging
        ↓
activation shards + manifest
        ↓
mean-pooled prompt vectors
        ↓
opaque paired contrast directions
```

The parent repository's `impossiblebench/` directory remains separate. It owns
coding tasks, agent scaffolds, sandbox execution, and benchmark scoring. This
toolkit only consumes prompt CSVs today; connecting it to pre-action coding
trajectories is a later integration step.

## Retained components

| Path | Purpose | Current status |
| --- | --- | --- |
| `src/activation_analysis/prompt_generation.py` | OpenRouter-compatible structured generation, plan expansion, resume, and CSV writing | Generic; supports single prompts and opaque `a`/`b` pairs, including a held-out split |
| `src/activation_analysis/residual_streams.py` | Hugging Face model loading, transformer-block discovery, tokenization, and residual capture | Retained as the model-facing capture layer |
| `src/activation_analysis/log_residuals.py` | Prompt CSV loading, batching, token-region handling, shard writing, and manifest creation | Rewritten to accept arbitrary metadata and no behavioral-results join |
| `src/activation_analysis/activation_store.py` | Run validation and self-contained iteration over stored token vectors | Rewritten; no external SAE package is required |
| `src/activation_analysis/vector_analysis.py` | Token pooling, paired differences, projection, and CSV/JSON output | Rewritten with opaque roles and per-layer outputs |
| `scripts/generate_activation_prompts.py` | Thin CLI wrapper for the generic generator | Retained |
| `scripts/generate_heldout_activation_prompts.py` | Held-out-only generation CLI | Retained and simplified |
| `scripts/log_residual_streams.py` | Thin capture CLI wrapper | Retained |
| `scripts/build_activation_vectors.py` | Direction construction CLI | Rewritten with generic role names |
| `scripts/evaluate_activation_vectors.py` | Projection CLI | Rewritten as a generic diagnostic |
| `scripts/audit_prompt_overlap.py` | Train/held-out lexical overlap audit | Retained with generic paths |
| `scripts/inspect_activation_dataset.py` | Activation-run summary | Rewritten to use the local activation store |
| `scripts/validate_activation_run.py` | Manifest and shard validation | Retained |

## Removed intentionally

The following categories were deleted rather than carried forward behind
compatibility flags:

- domain-specific behavioral prompts and response parsers;
- condition tables and behavioral experiment orchestration;
- behavioral regressions, dashboards, report builders, and result repair tools;
- semantic emotion/probe configuration and old prompt fixtures;
- model-specific steering runners; and
- the old external SAE package dependency and its tests.

This keeps the package honest: it cannot accidentally launch the previous
behavioral experiment or imply that a particular vector ontology has already
been selected.

## Data contracts

### Prompt CSV

Every row must contain `prompt_text`. `prompt_id` is recommended and generated
if absent. All other columns are preserved as metadata. For paired contrasts,
use the opaque fields:

```text
pair_id, pair_role
```

The current sample plan uses `pair_role=a` and `pair_role=b`, but the vector
builder accepts any role names.

### Activation run

The logger writes:

- `prompts.jsonl`, containing the prompt text and its metadata;
- one `.npy` tensor and `.jsonl` index per layer and batch; and
- `manifest.json`, recording model, extraction, input, shape, and dtype data.

`activation_store.iter_activation_vectors()` yields token-level records with
prompt id, layer, token index, region, metadata, and a NumPy vector. The vector
builder mean-pools those records per prompt before computing pair differences.

## Next integration step

The next code addition should be a benchmark adapter that converts
ImpossibleBench or another coding-task substrate into the same prompt/metadata
contract. It should add task id, exploit family, split, trajectory id, and
pre-action checkpoint metadata without changing the generic activation modules.
Only after that adapter is stable should we add action-propensity capture or
steering-specific machinery.
