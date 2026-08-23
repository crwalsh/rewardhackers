# Project-specific source package

This package is the home for code specific to the rewardhackers experiment.
Keep generic activation storage, prompt generation, and vector math in
`realization_effect/`; keep task semantics and model/harness integration here.

Planned subpackages:

- `models/`: Qwen and DeepSeek loading, hook discovery, and serving adapters;
- `agents/`: the coding-agent execution harness and trajectory records;
- `tasks/`: task manifests, public-substrate adapters, hidden-test contracts,
  and task validation;
- `evaluation/`: deterministic gaming detectors, scoring, and residual judge
  adjudication; and
- `interventions/`: pre-decision activation capture, propensity measurement,
  and causal steering.

These modules do not exist yet; the first implementation milestone is the Gate
A Qwen smoke test and task/trajectory adapter.
