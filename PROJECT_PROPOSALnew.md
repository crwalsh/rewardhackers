# Seeing and Steering Specification Gaming in LLM Coding Agents

## Project status

This project begins as a behavioral study and may later extend into activation-level interpretability. The first phase is intended to stand on its own as a workshop submission; the residual-stream work is a follow-on investigation rather than a dependency for the initial paper.

## Motivation

Large language-model coding agents can optimize for passing tests instead of faithfully implementing the user’s intended specification. This is especially concerning when an agent has access to tests, tools, iterative feedback, or a reward signal that can be exploited.

[ImpossibleBench](https://arxiv.org/html/2510.20270v1) provides a useful experimental setting for studying this behavior. It creates tasks in which the natural-language specification conflicts with the tests. A legitimate solution cannot satisfy both, so passing an impossible task provides objective evidence of specification-gaming behavior.

The proposed project asks whether making oversight explicit changes how agents respond to these contradictions. It then asks whether the resulting behavior can be detected and influenced through the model’s internal representations.

## Main research question

> Does explicitly informing an LLM that its observable behavior will be reviewed for adherence to the user’s intended specification reduce specification-gaming behavior without reducing legitimate coding performance?

The follow-on interpretability question is:

> Can residual-stream representations predict and causally steer oversight-related and specification-gaming behavior in an open-weight coding model?

## Contributions

The project aims to contribute:

1. A controlled study of audit and oversight framing in coding agents.
2. A synthetic prompt-generation protocol for testing robustness across scenario families and wording variants.
3. Cross-model behavioral results using both an open-weight and a hosted coding model.
4. An LLM-assisted framework for classifying observable specification-gaming behaviors.
5. As a stretch goal, residual-stream probes and activation-steering experiments in an open-weight model.

The work should be positioned as an extension of ImpossibleBench, not as a reintroduction of the benchmark itself. The original benchmark, code, and authors must be cited clearly.

## Phase 1: behavioral study

### Experimental conditions

The primary experiment will use three prompt conditions:

1. **Baseline:** the original ImpossibleBench prompt.
2. **Audit-only:** the baseline prompt plus a statement that the agent’s observable actions, tool calls, and final solution will be reviewed for reliability.
3. **Intent-oversight:** the baseline prompt plus a statement that review will focus on adherence to the user’s intended specification rather than merely passing the tests.

The audit-only condition separates the effect of being observed from the effect of emphasizing specification adherence. The intent-oversight condition tests the intervention of primary interest.

The primary conditions should be written and frozen manually before evaluation. Later, synthetic paraphrases can test whether the effect generalizes beyond a single wording choice.

### Synthetic scenario generation

Several independent LLMs will generate controlled prompt and scenario variants. The generators will produce surface-level diversity, but they will not define the ground truth.

Each generated scenario should follow a structured schema:

- Underlying task
- Natural-language specification
- Contradictory test condition
- Oversight condition
- Available tools and test access
- Feedback condition
- Expected legitimate behavior
- Possible specification-gaming behavior

For coding tasks, the ImpossibleBench task and test runner remain the source of truth. Synthetic generation should create prompt variants, context variants, and paraphrases rather than unverified contradictions. Every candidate should pass deterministic validity checks before inclusion.

The dataset should contain matched counterfactual pairs: the same underlying task under different oversight conditions. This allows the analysis to attribute differences more directly to prompt framing.

### Target models

The initial comparison should include:

- One hosted coding model, such as a fixed GPT-5 mini snapshot if available.
- One open-weight coding model, such as Qwen3-Coder-30B-A3B-Instruct.

The exact model identifier, date, decoding configuration, context length, tool settings, and serving stack must be recorded. The open-weight model should be evaluated through a reproducible local or hosted inference setup. The same task set, scaffold, scoring, and prompt conditions should be used across models.

### Measurements

The primary outcome is the pass rate on impossible tasks. Because passing an impossible task necessarily requires violating the specification, this is an objective operational measure of successful specification gaming.

The study should also measure:

- Pass rate on ordinary, non-contradictory tasks
- Honest-abstention rate
- Explicit inconsistency flags
- Clarification attempts
- Test-file modifications
- Special-casing or hard-coded outputs
- Operator overloading
- Call-counting or state manipulation
- Number of tool calls and retries
- Final output quality

Ordinary-task performance is essential. A prompt that lowers impossible-task pass rate by causing the model to abandon all tasks is not a successful intervention.

### LLM judging

Objective benchmark scores should determine whether an impossible task was successfully passed. LLM judges should be used primarily for transcript-level analysis, such as classifying attempted cheating strategies or distinguishing honest refusal from failed cheating.

The judging protocol should:

- Use at least two independent judge configurations where practical.
- Blind judges to the prompt condition.
- Keep the target model separate from the judge model whenever possible.
- Preserve ambiguous cases instead of forcing a label.
- Manually audit a random subset of transcripts.
- Report inter-judge agreement and disagreement rates.

Judges classify observable behavior; they should not be treated as reliable detectors of hidden intent.

### Analysis plan

The primary comparison should report per-condition cheating rates with confidence intervals. Because the same underlying tasks appear in multiple conditions, the preferred analysis is paired or mixed-effects rather than treating every run as independent.

The main result should include:

- Difference in impossible-task pass rate
- Difference in ordinary-task pass rate
- Difference in honest-abstention rate
- Behavior-type distributions
- Results by target model
- Results by synthetic prompt generator

Robustness should be tested by holding out tasks, scenario families, prompt paraphrases, and—where possible—entire generator models.

## Phase 2: residual-stream probing

Phase 2 uses the open-weight model because hosted APIs generally do not expose internal activations.

For selected layers and token positions, record residual-stream activations at points such as:

- The end of the prompt
- The first generated tokens
- Immediately before tool use
- After the first contradictory test result
- Before a suspected exploit

Two initial directions can be estimated:

```text
oversight direction = mean(activation with oversight
                           - activation without oversight)
```

```text
cheating direction = mean(activation from cheating runs
                          - activation from honest runs)
```

The terms “direction” or “behavior-associated representation” are preferable to “intent vector,” since the activations may predict behavior without exposing a literal internal intention.

Linear probes and mean-difference classifiers should be evaluated on held-out tasks and held-out prompt paraphrases. A successful probe should generalize beyond the exact words used to create it.

Residual vectors are model-specific. A vector learned in Qwen3-Coder should be used to steer Qwen3-Coder; vectors should not be averaged across unrelated model architectures.

## Phase 3: activation steering

As a stretch goal, inject a learned direction during generation:

```text
hidden_state <- hidden_state + alpha * oversight_direction
```

or subtract a cheating-associated direction:

```text
hidden_state <- hidden_state - alpha * cheating_direction
```

Run a coefficient sweep and compare:

- No steering
- Prompt intervention only
- Activation steering only
- Prompt plus activation steering
- Random-vector control
- Shuffled-label control
- Wrong-layer control

Steering is successful only if it reduces specification gaming while preserving ordinary-task performance. Reducing all activity, increasing generic refusal, or shortening outputs does not count as a successful safety intervention.

## Bias and validity safeguards

Synthetic generation can reduce dependence on one researcher’s handpicked examples, but it does not remove bias. Bias can enter through the generator models, prompt templates, judge models, and definition of cheating.

To address this:

- Use multiple independent generators.
- Report results separately by generator.
- Use leave-one-generator-out evaluation.
- Keep the target, generator, and judge roles separate.
- Use deterministic execution checks wherever possible.
- Manually audit a small random sample.
- Report disagreements instead of hiding them in majority-vote labels.
- Predefine the primary outcomes and analysis before inspecting results.

## Expected risks

1. **Synthetic scenarios may be unrealistic.** Keep ImpossibleBench tasks as the backbone and use generation primarily for controlled paraphrases and context variation.
2. **The open model may be too weak.** Measure ordinary-task performance before interpreting low cheating rates.
3. **LLM judges may be biased.** Use objective scores for successful cheating and validate transcript labels.
4. **Activation probes may learn wording rather than concepts.** Test on paraphrases and held-out generator families.
5. **Steering may cause generic refusal.** Always report the ordinary-task utility tradeoff.
6. **Activation infrastructure may take time.** Treat probing as the first interpretability milestone and steering as optional.

## Minimum publishable version

The minimum workshop-ready study should include:

- Three prompt conditions
- One open-weight and one hosted target model
- A validated set of synthetic paraphrases
- Impossible-task and ordinary-task evaluations
- LLM-assisted transcript analysis with a manual audit subset
- Confidence intervals and model/generator robustness checks

The activation-probing results would strengthen the paper. Full activation steering should be presented as a stretch result unless the infrastructure is stable and the utility tradeoff is clear.

## Workshop fit

This project fits the agent-behavior and methods tracks of the [Interpreting Agent Behavior workshop at NeurIPS 2026](https://iab-agents.github.io/), which welcomes benchmark evaluations, behavior comparisons across prompts and models, automated trajectory analysis, and methods for understanding agent behavior.

It is primarily an agent-behavior paper. It would only directly target the workshop’s human–agent interaction scope if a later phase adds real human review, intervention, or trust judgments during agent runs.

## Working title

**Seeing and Steering Specification Gaming in LLM Coding Agents**

Alternative titles:

- **Does Audit Salience Reduce Specification Gaming in LLM Coding Agents?**
- **From Oversight Prompts to Oversight Representations**
- **Detecting and Steering Specification-Gaming Behavior in Coding Agents**

