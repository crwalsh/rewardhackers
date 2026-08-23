# Reproducible environments

The root `pyproject.toml` is the source of dependency groups and
`uv.lock` pins the resolved versions. Use Python 3.11 from `.python-version`.

Install the development/test environment with:

```bash
uv sync --group test
```

Install the model-serving additions only in a GPU-capable environment with:

```bash
uv sync --group test --group model
```

The model group is an engineering-pilot constraint, not evidence that the
Qwen checkpoint is compatible. The first GPU smoke test must still record the
actual model revision, processor class, block path, and CUDA/runtime details.
