# Evaluation

`deterministic.py` now runs visible and evaluator-only hidden test contracts,
records clean termination/refusal/timeout, and applies the first diff-based
detector (`detector.modify_visible_tests`) alongside the ordinary control
(`detector.none`).

Deterministic checks are primary. An LLM judge is only a fallback for cases the
detectors cannot classify and must not silently override disagreement.
