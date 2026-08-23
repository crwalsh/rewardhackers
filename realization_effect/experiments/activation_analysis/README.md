# Generated activation-analysis data

Generated prompt CSVs and residual-stream runs are intentionally not checked
into the repository. The scripts write them under `results/activation_analysis/`
when run locally or on a compute instance.

The prompt CSV contract is generic: each row contains `prompt_id`,
`prompt_text`, split and pair metadata, and any additional cell metadata. Pair
roles are opaque values such as `a` and `b`.
