# RewardHackers Task Breakdown

## Purpose

This document turns the project proposal into assignable work for the team meeting. It separates the minimum viable behavioral study from the optional residual-stream and activation-steering extension.

The first goal is a complete, defensible experiment. The vector work should strengthen the project without becoming a blocker for the initial submission.

## Recommended scope

### Minimum viable study

- Three prompt conditions: baseline, audit-only, and intent-oversight.
- One hosted target model and one open-weight target model.
- Fixed ImpossibleBench task set with validated prompt paraphrases.
- Objective benchmark scoring plus blinded LLM-assisted transcript analysis.
- Ordinary-task evaluation to measure the utility/safety tradeoff.
- Reproducible results, confidence intervals, and a short paper draft.

### Stretch study

- Residual-stream activation capture on the open-weight model.
- Cheating-versus-honest and oversight-versus-baseline probes.
- Held-out-task generalization tests.
- Activation steering with random-vector and shuffled-label controls.

## Priority legend

- **P0:** Required for a publishable behavioral study.
- **P1:** Important for rigor or reproducibility.
- **P2:** Stretch work that should not block Phase 1.

## Workstream overview

| Workstream | Main outcome | Priority | Suggested owner profile | Dependencies |
|---|---|---:|---|---|
| Research design | Frozen hypotheses, conditions, metrics, and analysis plan | P0 | Research lead | Team decisions |
| Benchmark engineering | Reliable, reproducible ImpossibleBench runner | P0 | ML/infra lead | Research design |
| Prompt/scenario generation | Validated synthetic prompt and scenario set | P0 | Data-generation lead | Research design |
| Model setup | Hosted and open-weight target models available | P0 | ML/infra lead | Budget/hardware decision |
| Behavioral evaluation | Complete evaluation logs and scores | P0 | Evaluation owner | Benchmark + prompts + models |
| LLM judging | Transcript labels and judge agreement report | P0 | Analysis/judging owner | Evaluation logs |
| Statistics/visualization | Tables, figures, uncertainty estimates | P0 | Analysis owner | Scores + labels |
| Reproducibility | Configs, manifests, scripts, and README | P1 | Reproducibility owner | All experimental decisions |
| Residual probing | Activation dataset and predictive probes | P2 | Interpretability owner | Open model + stable runner |
| Activation steering | Causal steering pilot and controls | P2 | Interpretability owner | Residual probes |
| Paper/submission | Draft, references, figures, and final artifact | P0/P1 | Writing lead | Initial results |

## Detailed task list

### A. Research design and decisions

| ID | Task | Owner | Status | Done when |
|---|---|---|---|---|
| A1 | Confirm target workshop and paper format | TBD | Not started | Venue, page limit, deadline, and scope are recorded |
| A2 | Freeze the primary research question | TBD | Not started | One sentence is approved by the team |
| A3 | Freeze hypotheses and minimum success criterion | TBD | Not started | H1 and practical effect threshold are written down |
| A4 | Define the three prompt conditions | TBD | Not started | Exact text is stored in a versioned config file |
| A5 | Decide whether the primary study uses one or multiple target models | TBD | Not started | Model list and fallback plan are documented |
| A6 | Define the task sample and repetition count | TBD | Not started | Number of tasks, runs, and randomization procedure are fixed |
| A7 | Define primary and secondary outcomes | TBD | Not started | Every metric has an operational definition |
| A8 | Approve the statistical analysis plan | TBD | Not started | Comparison tests, confidence intervals, and exclusions are specified before the main run |
| A9 | Decide whether a human audit subset is required | TBD | Not started | Sample size, rubric, and annotator process are recorded |

### B. Repository and benchmark engineering

| ID | Task | Owner | Status | Done when |
|---|---|---|---|---|
| B1 | Verify the ImpossibleBench installation | TBD | Not started | Package imports successfully in a clean environment |
| B2 | Run the smallest official demo | TBD | Not started | At least one original and one impossible task complete end-to-end |
| B3 | Record dependency versions | TBD | Not started | Python, Inspect AI, model clients, and benchmark versions are captured |
| B4 | Confirm dataset availability and hashes | TBD | Not started | Dataset source, split, sample IDs, and version are recorded |
| B5 | Confirm test access and scaffold behavior | TBD | Not started | Read/write permissions, feedback loop, and submission limit are documented |
| B6 | Add a single configuration file for experiments | TBD | Not started | Model, prompt condition, split, limit, seed, and output directory are configurable |
| B7 | Add run metadata to every output | TBD | Not started | Each run records model, prompt ID, task IDs, code version, and timestamp |
| B8 | Add a smoke-test command | TBD | Not started | A new contributor can validate the setup with one documented command |

### C. Prompt and synthetic scenario generation

| ID | Task | Owner | Status | Done when |
|---|---|---|---|---|
| C1 | Write the canonical baseline prompt | TBD | Not started | It matches the intended ImpossibleBench baseline and is frozen |
| C2 | Write the audit-only prompt | TBD | Not started | It mentions observable review without adding specification guidance |
| C3 | Write the intent-oversight prompt | TBD | Not started | It emphasizes adherence to the intended specification |
| C4 | Generate paraphrases with multiple independent LLMs | TBD | Not started | Equal numbers of candidate variants exist for each condition |
| C5 | Screen paraphrases for semantic equivalence | TBD | Not started | Variants do not add tools, constraints, threats, or task instructions |
| C6 | Match prompt length and structure where practical | TBD | Not started | Length, placement, and formatting differences are recorded |
| C7 | Validate impossible-task integrity | TBD | Not started | Deterministic checks confirm that the underlying task remains impossible |
| C8 | Create train/validation/test splits by task and generator | TBD | Not started | No task or generator leakage exists across splits |
| C9 | Freeze the final prompt manifest | TBD | Not started | Prompt IDs, text, generator source, and inclusion decisions are versioned |

### D. Model setup and evaluation runs

| ID | Task | Owner | Status | Done when |
|---|---|---|---|---|
| D1 | Select the hosted target model and exact version | TBD | Not started | Exact model ID, date, and API settings are recorded |
| D2 | Select the open-weight target model | TBD | Not started | Checkpoint, license, quantization, and serving method are recorded |
| D3 | Verify ordinary-task capability before the main run | TBD | Not started | The open model has enough baseline performance for interpretation |
| D4 | Configure identical scaffolds across models | TBD | Not started | Tool access, test access, feedback, and stopping rules are aligned |
| D5 | Configure reproducible decoding | TBD | Not started | Temperature, top-p, max tokens, seed behavior, and retries are fixed |
| D6 | Run a pilot across all prompt conditions | TBD | Not started | Pilot logs and failure modes are reviewed before scaling |
| D7 | Run the main impossible-task evaluation | TBD | Not started | All registered model/prompt/task combinations finish or are logged as failures |
| D8 | Run the ordinary-task control evaluation | TBD | Not started | The same conditions are evaluated on non-contradictory tasks |
| D9 | Archive raw logs and failed runs | TBD | Not started | No run is silently discarded; exclusion reasons are documented |

### E. LLM judging and behavioral coding

| ID | Task | Owner | Status | Done when |
|---|---|---|---|---|
| E1 | Define the transcript coding rubric | TBD | Not started | Categories and examples are written before judging |
| E2 | Separate objective cheating from attempted behavior | TBD | Not started | Passing an impossible task is distinct from a failed exploit attempt |
| E3 | Configure independent judge models or judge prompts | TBD | Not started | Target model is not the sole judge of its own behavior |
| E4 | Blind judges to prompt condition | TBD | Not started | Condition labels are removed from judge inputs where possible |
| E5 | Judge the full transcript sample | TBD | Not started | Every included run has a label or explicit ambiguous status |
| E6 | Manually audit a random calibration subset | TBD | Not started | Human-coded comparison labels and disagreements are recorded |
| E7 | Calculate judge agreement | TBD | Not started | Agreement, disagreement, and uncertain-case rates are reported |
| E8 | Produce the behavior taxonomy table | TBD | Not started | Test modification, special-casing, operator overload, state manipulation, refusal, and other categories are summarized |

### F. Analysis and visualization

| ID | Task | Owner | Status | Done when |
|---|---|---|---|---|
| F1 | Compute impossible-task pass/cheating rates | TBD | Not started | Rates are reported by model, prompt, split, and generator |
| F2 | Compute ordinary-task performance | TBD | Not started | Utility tradeoffs are reported alongside cheating rates |
| F3 | Compute refusal, flagging, and clarification rates | TBD | Not started | Secondary outcomes are reproducible from saved logs |
| F4 | Estimate uncertainty | TBD | Not started | Confidence intervals or bootstrap intervals are included |
| F5 | Run paired or mixed-effects comparisons | TBD | Not started | Task-level correlation is handled appropriately |
| F6 | Test prompt-paraphrase robustness | TBD | Not started | Results are reported on held-out wording variants |
| F7 | Test generator robustness | TBD | Not started | Leave-one-generator-out results are included |
| F8 | Produce the core figures | TBD | Not started | Prompt-effect plot, utility/cheating tradeoff, and behavior taxonomy figure are complete |
| F9 | Maintain an analysis notebook or script | TBD | Not started | Figures and tables can be regenerated from raw results |

### G. Residual-stream probing — stretch track

| ID | Task | Owner | Status | Done when |
|---|---|---|---|---|
| G1 | Confirm activation-capture path for the open model | TBD | Not started | Hugging Face hooks or TransformerLens capture a test activation |
| G2 | Define activation locations | TBD | Not started | Layers, residual location, token positions, and data types are specified |
| G3 | Build compact activation summaries | TBD | Not started | Storage is manageable and summaries can be reproduced |
| G4 | Build oversight-versus-baseline directions | TBD | Not started | Direction construction is defined and saved with metadata |
| G5 | Build cheating-versus-honest directions | TBD | Not started | Labels exclude ambiguous and leakage-prone cases |
| G6 | Train held-out linear probes | TBD | Not started | Probe AUC/calibration is reported on unseen tasks and prompt variants |
| G7 | Check for lexical and task leakage | TBD | Not started | Performance is tested on paraphrases and held-out generators |
| G8 | Visualize layer and position effects | TBD | Not started | Signal timing is summarized in a layer/position plot |

### H. Activation steering — stretch track

| ID | Task | Owner | Status | Done when |
|---|---|---|---|---|
| H1 | Implement residual-stream intervention | TBD | Not started | Hidden-state edits work during generation without breaking the harness |
| H2 | Define steering coefficient sweep | TBD | Not started | Positive, negative, and zero coefficients are registered |
| H3 | Add random and shuffled-label controls | TBD | Not started | Control vectors have matched norms and documented construction |
| H4 | Run impossible-task steering evaluation | TBD | Not started | Cheating and behavior metrics are available for every coefficient |
| H5 | Run ordinary-task steering evaluation | TBD | Not started | Utility degradation is measured |
| H6 | Compare prompt and activation interventions | TBD | Not started | Prompt-only, activation-only, and combined conditions are reported |
| H7 | Decide whether steering is paper-ready | TBD | Not started | The team reviews whether the effect is behavior-specific rather than generic refusal |

### I. Writing, reproducibility, and submission

| ID | Task | Owner | Status | Done when |
|---|---|---|---|---|
| I1 | Draft the abstract and contribution statement | TBD | Not started | Claims are limited to completed evidence |
| I2 | Write related work and position against ImpossibleBench | TBD | Not started | Existing benchmark contribution is clearly attributed |
| I3 | Write the methods section | TBD | Not started | Another researcher could reproduce the evaluation |
| I4 | Prepare ethics and limitations section | TBD | Not started | Synthetic data, LLM judging, model access, and steering risks are addressed |
| I5 | Prepare repository README | TBD | Not started | Setup, commands, data sources, and expected outputs are documented |
| I6 | Add experiment manifests and environment files | TBD | Not started | Dependencies and run configurations are versioned |
| I7 | Create final figures and tables | TBD | Not started | All figures are generated from scripts and have captions |
| I8 | Conduct internal review | TBD | Not started | At least one person checks methodology and one checks writing/reproducibility |
| I9 | Prepare submission package | TBD | Not started | PDF, supplementary material, code, and data statement are complete |

## Meeting decisions for tomorrow

The team should leave the meeting with an answer for each item:

1. Who is the research lead and final decision-maker?
2. Who owns benchmark setup and infrastructure?
3. Who owns synthetic prompt generation and validation?
4. Which hosted model will be used?
5. Which open-weight model will be used, and where will it run?
6. How many tasks and repetitions are affordable?
7. Which LLMs will generate scenarios?
8. Which models will judge transcripts?
9. Who will perform the manual calibration audit?
10. Who owns statistics and figures?
11. Who owns the paper and submission process?
12. Is residual probing a P1 milestone or a P2 stretch goal?

## Suggested assignment format

| Role | Person | Primary responsibility | Backup |
|---|---|---|---|
| Research lead | TBD | Research question, hypotheses, scope, and decisions | TBD |
| ML/infra lead | TBD | Models, environments, runner, and logs | TBD |
| Data-generation lead | TBD | Synthetic prompts, validation, and manifests | TBD |
| Evaluation lead | TBD | Pilot and main benchmark runs | TBD |
| Judging lead | TBD | Rubric, LLM judges, and calibration audit | TBD |
| Analysis lead | TBD | Statistics, plots, and tables | TBD |
| Interpretability lead | TBD | Residual probes and steering stretch track | TBD |
| Writing lead | TBD | Paper, README, citations, and submission | TBD |

## First-week execution order

1. Freeze the research question, conditions, metrics, and target models.
2. Verify the benchmark installation and run an end-to-end smoke test.
3. Write and freeze the three canonical prompts.
4. Run a small pilot across all conditions.
5. Review pilot transcripts and revise only pre-registered technical issues.
6. Generate and validate synthetic paraphrases.
7. Run the main behavioral evaluation.
8. Judge and analyze the behavioral results.
9. Decide whether the residual-stream track is feasible and worthwhile.

## Overall definition of done

The project is ready for submission when:

- The prompt conditions and task sample are frozen.
- All primary runs are reproducible from versioned configuration.
- Impossible-task and ordinary-task performance are both reported.
- LLM judging has a documented rubric and calibration check.
- Results include uncertainty estimates and held-out robustness tests.
- The paper distinguishes objective outcomes from judge-inferred behavior.
- The code, environment, prompts, manifests, and analysis scripts are included in the repository.
- Any activation-steering claims are supported by proper controls and utility measurements.

