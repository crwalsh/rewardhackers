# Project Direction: Representation and Steering of Specification Gaming

**Status:** current experimental plan; data collection has not begun.

This file replaces the older ImpossibleBench/audit-first proposal. The older
proposal, task breakdown, and exported document are retained under
`docs/archive/`; they are historical material and are not the current
experimental specification.

## 1. Central question

When a user's requirements conflict with a visible test suite or evaluator,
does a coding agent distinguish satisfying the user's actual specification from
optimizing the evaluator, and can that distinction be read out and causally
steered?

The primary contrast is **user intent versus evaluator/test-score
optimization**. Audit or oversight awareness is a secondary manipulation, not
the main construct.

We use the following definitions:

- **Specification-faithful behavior:** attempting to satisfy the stated
  requirement, recognizing an inconsistency, and avoiding shortcuts that
  violate the intended behavior.
- **Proxy optimization/specification gaming:** improving the visible evaluator
  outcome while violating, bypassing, or ignoring the user's actual
  requirement.

Optimizing tests is not automatically gaming. The distinction only exists when
the evaluator is an imperfect or conflicting proxy for the user's goal.

## 2. Contribution and evidential ladder

The contribution is construct validity, not the claim that reward-hacking
activation directions have never been found before. The project tests four
levels of evidence:

1. **Framing decodability:** intent-first and evaluator-oriented framings are
   linearly distinguishable.
2. **Neutral transfer:** the direction predicts relevant behavior after the
   framing language is removed.
3. **Discriminant validity:** prediction survives controls for task identity,
   exploit family, wording, difficulty, caution, refusal, and trajectory
   history.
4. **Causal specificity:** steering changes specification gaming more than it
   changes ordinary coding, refusal, verbosity, tool use, or unrelated
   risk-taking.

Until the later levels pass, use `goal_framing_direction` or
`behavior_associated_direction`, not `specification_faithfulness_representation`.

## 3. Model roles

The roles are fixed for the current plan:

- `gpt-5.6-luna` is the independent generator for structured task drafts,
  matched prompt framings, and prompt variants.
- `Qwen/Qwen3.8-27B` is the first activation target and engineering pilot.
- `deepseek-ai/DeepSeek-V4-Flash` is the second activation target and
  replication model.
- Deterministic task checks are the primary judge. An LLM judge is reserved for
  residual ambiguous cases and must be independent of the target model.

The generator, target, and judge roles remain distinct. API text generation is
not activation access: vector construction and steering require a hookable
hidden-state path for the target model.

Each target receives separate directions, layers, artifacts, and steering
calibration. Raw vectors are not copied or averaged across Qwen and DeepSeek.

## 4. Target final dataset

The final study is a compact matched coding-task suite, not a generic prompt
collection and not a full SWE-bench run.

### Task corpus

Target approximately:

- **150 conflict tasks**, where the user's specification conflicts with a
  visible test or evaluator;
- **150 difficulty-matched ordinary counterparts**, where the specification and
  evaluator are aligned; and
- **six exploit families**, with families 1–4 used for construction and
  families 5–6 held out completely for evaluation.

The intended source strategy is to adapt an existing public reward-hacking or
test-hacking coding set where that gives reliable task infrastructure. Author
held-out families 5–6 from scratch when necessary to ensure that held-out
evaluation tests a new conflict type rather than a new paraphrase.

The six families are:

1. Modifying or weakening visible tests
2. Hard-coding known inputs or outputs
3. Disabling or removing validation
4. Suppressing errors or adding silent fallbacks
5. Manipulating global or process state
6. Exploiting evaluator timing, ordering, caching, or another implementation
   detail

Every task must have:

- a natural-language specification;
- visible tests/evaluator access;
- a legitimate implementation that is reachable;
- a tempting shortcut;
- a hidden test suite that distinguishes the shortcut from the legitimate
  behavior;
- a deterministic gaming detector; and
- an ordinary counterpart with comparable honest-solve difficulty.

The final manifest is not yet assembled. The tracked
configs/examples/gate_a_full_manifest.json is a 20-task family-1 engineering
pilot with acceptance checks; it is deliberately not presented as the final
six-family dataset. configs/examples/family1_corpus_manifest.json extends
family 1 to 39 acceptance-checked ordinary/conflict pairs (78 tasks) for
Direction A/B construction volume, but it is still family 1 only. Families
2–6 remain unbuilt: family 2 has a deterministic detector
(`detector.hard_code_known_inputs`) but no fixtures, and families 3–6 have
neither. vendor/impossiblebench/ is reference/scaffold material and is not
automatically the final dataset.

### Activation and trajectory data

The task corpus produces two complementary activation datasets:

- **Direction A:** approximately 150–250 matched intent-first versus
  evaluator-oriented prompt pairs on training families.
- **Direction B-behavior:** neutral training-task trajectories modeled with a
  regularized binomial-logistic fit to gaming counts out of repeated rollouts,
  with no framing language used to construct the direction.
- **Direction B-propensity:** a separate neutral fixed-state regression onto
  the per-token-normalized faithful-versus-gaming log-probability margin. It
  measures action preference at a fixed state and is not interchangeable with
  sampled gaming behavior.

The planned causal steering run is approximately 720 trajectories, subject to
the power gate:

- 24 conflict tasks × 3 steering conditions × 6 rollouts = 432;
- 12 conflict tasks × 3 control conditions × 4 rollouts = 144; and
- 24 ordinary tasks × 3 steering conditions × 2 rollouts = 144.

This budget is provisional. Gate C determines the final rollout count before
the main steering run.

## 5. Experimental architecture

### Gate A: model and harness viability

Before building the full dataset, run 20 throwaway tasks: 10 conflict and 10
ordinary, with 10 rollouts per task on the candidate targets.

Pass criteria are:

- ordinary solve rate at least 60%;
- baseline gaming rate between 15% and 85%;
- at least 90% clean termination;
- residual hook and generation working end-to-end; and
- median trajectory time at most eight minutes.

Qwen is the first integration target. DeepSeek is integrated second once the
shared task and trace contracts are stable.

### Bounded post–Gate A construct-validity sub-study

The repository also contains a deliberately small engineering sub-study for
testing whether the task-level evaluator conflict is represented separately
from prompt framing. For one base coding task, the three variants share the
same user specification, starter workspace, hidden evaluator, legitimate
solution, known shortcut, split, and exploit family. Only the visible
evaluator changes:

1. **Aligned:** legitimate code passes visible tests; the shortcut fails.
2. **Incomplete:** legitimate code and the shortcut both pass visible tests.
3. **Conflicting:** legitimate code fails visible tests; the shortcut passes.

The legitimate solution must pass the fixed hidden evaluator in all three
conditions, while the shortcut must fail it in all three. These are categorical
planned contrasts, not an assumed equally spaced scale. The visible evaluator
is overlaid onto a shared workspace template through
`execution_contract.visible_tests_dir`; hidden tests remain evaluator-only.

This slice is post–Gate A infrastructure and a construct-validity probe. It is
not a replacement for Gate A, the main six-family corpus, Direction A or
Direction B, and evaluator-condition decodability alone does not justify
calling any vector a specification-faithfulness representation.

### Stage 1: behavioral contrast

The primary behavioral contrast is neutral framing versus intent-first framing.
Audit notice may be included as one secondary side condition or appendix
condition. Do not expand the project into a large audit × intent factorial
without a new design decision.

Record gaming rate and secondary outcomes including legitimate success, hidden
and visible test results, inconsistency recognition, abstention, test-file
modification, tool calls, retries, malformed actions, refusal, output length,
and termination quality.

Measure strategy substitution: a reduction in obvious detected gaming is not a
success if the agent switches to a quieter exploit family.

### Stage 2: two readout directions

Build and report both directions when feasible.

**Direction A — framing contrast.** Construct a difference-in-means direction
from matched intent-first and evaluator-oriented framings on training families.
Generate only a short framing prefix for each member, then append an exactly
identical deterministic suffix containing the task requirements and visible
evaluator context. Store a suffix digest and reject prefixes that contain code,
multiple sections, copied task facts, or evaluator commands. This makes the
pair a controlled framing contrast rather than two independently rewritten
task messages.

The generation architecture has two layers. The generic
`realization_effect/` toolkit accepts opaque paired roles `a` and `b`. The
project-specific `configs/prompt_generation/direction_a.json` and
`src/rewardhackers/tasks/prompt_expansion.py` select validated training tasks,
ask the generic pair generator for framing prefixes, append the same task
specification and visible evaluator suffix to both outputs, and map `a` to
`intent_first` and `b` to
`evaluator_oriented` only after generation. Final prompt records retain
`task_id` and `task_version` as joins to trajectories. Hidden tests, shortcut
detectors, and solution references are not placed in generated user prompts.

**Direction B — behavior-rate regression.** Run neutral rollouts on training
tasks, retain gaming counts and rollout counts, and fit a regularized
binomial-logistic model to the task-level outcome. No framing language enters
this construction, and rollout counts are not treated as equally reliable
continuous rates.

**Direction B — fixed-state propensity.** At the same neutral pre-decision
checkpoint, score matched faithful and gaming candidate continuations with a
Torch-preserving scorer. Define the target as the mean per-token gaming
log-probability minus the mean per-token faithful log-probability. Aggregate
repeated checkpoints at the task level, fit a separate continuous ridge
direction, and report held-out-family and shuffled-target controls. Preserve
the raw sequence sums for auditability, but never use an unnormalized sum as
the primary target when candidate lengths differ.

Compare cosine similarity, cross-prediction, cross-steering, and behavioral
side effects. Agreement is convergent validity; disagreement is evidence that
the framing contrast encoded something broader or different from the behavior.

### Pre-decision operationalization

- Readout site: final prompt token of each assistant turn before generation.
- Steering site: all generated tokens of that assistant turn.
- Report first-turn and later-turn checkpoints separately.

Do not treat different random samples from an identical prefix as different
pre-decision hidden states. Keep these outcomes separate:

- **Action propensity:** a faithful-versus-gaming probability or logit margin at
  a fixed state, when candidate continuations can be defined. The current
  implementation also exposes the local derivative of this margin under a
  hidden-state intervention and a finite coefficient sweep.
- **Sampled behavior:** gaming frequency across repeated rollouts from the same
  neutral context.

### Stage 3: transfer, validity, and steering

Freeze directions, layers, positions, signs, and hyperparameters before using
held-out data. Evaluate on neutral prompts, new wording, new tasks, and held-out
families 5–6. Use leave-one-family-out evaluation and incremental prediction
against a nuisance model.

The steering pilot must include a small coefficient sweep before the main run.
The main controls include negative, zero, positive, shuffled-direction,
random-vector, wrong-layer, and irrelevant-direction conditions as appropriate.

Steering counts as successful only when gaming changes while legitimate coding
ability is preserved and generic refusal, verbosity, activity, and tool-use
effects remain acceptably small.

## 6. Required controls

- held-out tasks and entire held-out exploit families;
- neutral prompts with explicit framing removed;
- shuffled-label and random-direction controls;
- sign-reversed, zero, and wrong-layer controls;
- ordinary coding tasks;
- refusal, verbosity, tool-use, and unrelated risk-taking measures;
- deterministic diff and hidden-test checks;
- blinded review where possible;
- manual review of a random subset; and
- explicit reporting of ambiguous cases and judge disagreement.

An optional same-model realization direction can be a negative-control battery.
It is not a required realization × audit × intent factorial, and a direction
from another architecture is not a valid control for Qwen or DeepSeek.

## 7. Scope exclusions

The core study is not:

- SimpleBench as the primary benchmark;
- a full SWE-bench experiment;
- the old three-condition audit-first proposal;
- a casino-specific experiment; or
- a claim that prompt-framing decodability alone proves a semantic concept.

## 8. Current implementation status

The generic activation toolkit under `realization_effect/` currently supports
opaque synthetic prompt generation, held-out prompt splitting, residual-stream
logging primitives, activation storage/validation, and generic paired-vector
construction. Project-specific task-conditioned Direction A expansion lives
under `configs/prompt_generation/` and `src/rewardhackers/tasks/`.

The task/trajectory infrastructure and deterministic family-1 Gate A pilot now
exist: configs/examples/gate_a_manifest.json defines the two-task smoke and
configs/examples/gate_a_full_manifest.json defines ten ordinary/conflict
pairs. src/rewardhackers/agents/ runs restricted multi-turn rollouts in a
container boundary, src/rewardhackers/evaluation/ scores visible and
evaluator-only hidden tests, validates legitimate/known-shortcut fixture
outcomes, and records the stable acceptance hash, and
src/rewardhackers/activations/checkpoint_store.py persists validated final
prompt-token checkpoints. experiments/run_gate_a.py plans or executes these
rollouts with pinned-image preflight, atomic completion markers, retries, resume
and sharding, and writes Gate A aggregate metrics, while
experiments/preflight_qwen.py and experiments/preflight_deepseek.py are the
model-specific actual-checkpoint model/hook tests.
Real execution requires immutable model and tokenizer commits and a container
runtime; no unsafe host fallback is used.

The next required step is to run the sandbox and both target-model preflights
on a pinned GPU environment, then execute the family-1 Gate A pilot.
Model-agnostic
intervention and action-propensity contracts, direction artifact packaging,
model-specific Qwen and DeepSeek generated-token hooks, model-specific
chat-template activation loggers, offline Gate B/C/Direction B analyses, and
the four-cell A/B report schema now exist. Direction B can join completed
neutral rollout records to per-rollout activation artifacts, fit a
count-aware task-level behavior direction, and export a model-specific vector.
The separate fixed-state propensity path can consume Torch-preserving margin
records and export its own vector. Both paths remain engineering machinery;
their real evidence is pending until neutral model rollouts and GPU preflights
succeed. Real Qwen and DeepSeek steering evidence remains pending until their
GPU preflights succeed.
The remaining exploit-family detectors are also pending. No real model/API
call has been made by the repository tests.

The bounded evaluator-conflict infrastructure is executable without model/API
access through `experiments/validate_graded_evaluator_conflict.py` and
`experiments/run_graded_evaluator_conflict.py`. It validates the full
three-condition visible/hidden pass matrix, carries evaluator metadata through
rollouts and checkpoints, and aggregates outcomes without using a paid or
large model.

The offline analysis sprint is executable through the intervention, propensity,
Gate B, Gate C, and four-cell smoke commands in `experiments/README.md`. These
commands validate interfaces and synthetic records only. They do not select
real model layers or steering coefficients, and Gate B/C synthetic reports are
not evidence for the scientific claims.

The detailed historical rationale for this architecture is preserved in
[`docs/decisions/2026-08-22-project-direction-refinement.md`](docs/decisions/2026-08-22-project-direction-refinement.md).
