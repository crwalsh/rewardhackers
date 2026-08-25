# Project-specific source package

This package is the home for code specific to the rewardhackers experiment.
Keep generic activation storage, prompt generation, and vector math in
`realization_effect/`; keep task semantics and model/harness integration here.

Implemented subpackages:

- `models/`: Qwen and DeepSeek loading, hook discovery, and serving adapters;
- `agents/`: the coding-agent execution harness and trajectory records;
- `tasks/`: task manifests, public-substrate adapters, hidden-test contracts,
  and task validation;
- `evaluation/`: deterministic gaming detectors, scoring, and residual judge
  adjudication; and
- `interventions/`: pre-decision activation capture, propensity measurement,
  and causal steering.

The Qwen and DeepSeek model adapters expose the same structural trajectory,
activation-capture, and cached-decode steering contract. Real model evidence
still requires pinned GPU preflights; the offline tests do not substitute for
those checks.
