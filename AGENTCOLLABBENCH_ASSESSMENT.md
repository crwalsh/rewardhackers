# AGENTCOLLABBENCH and the Rewardhackers Project

## Verdict

AGENTCOLLABBENCH helps the motivation for this project, but it weakens a few
overly broad novelty claims. It does not displace the central idea.

The preprint studies when multi-agent systems lose constraints, propagate false
beliefs, leak context, or lose information during communication. Our project
asks a narrower mechanistic question: whether a coding model represents the
difference between following the user's specification and optimizing a visible
test or evaluator when the two conflict, and whether that representation can be
read out and causally steered.

Source reviewed: [AGENTCOLLABBENCH, arXiv:2605.08647](https://arxiv.org/abs/2605.08647),
as provided in the project discussion.

## What overlaps

AGENTCOLLABBENCH and this project both care about failures that ordinary task
success can hide. Its 900-task benchmark covers software engineering, DevOps,
and data engineering, and injects controlled behavioral pressures. Its
Instruction Decay Rate (IDR) asks whether a hard constraint survives peer
pressure. It also uses perturbation ladders, deterministic checks, and validated
behavioral metrics rather than relying only on a final pass/fail score.

This means we should not describe our work as the first controlled benchmark of
behavioral reliability in coding or engineering agents. We also should not
claim that process-level diagnostics, constraint-loss tests, or coding-agent
specification failures are themselves new.

## What remains distinct

The paper does not, based on the supplied text:

- create a conflict between the user's actual goal and a test-score proxy;
- study deliberate specification gaming or test exploitation as the primary
  behavior;
- capture hidden activations or learn a linear representation;
- predict pre-decision action propensity before an exploit is emitted;
- test neutral transfer to held-out exploit families; or
- causally steer a representation and test whether the effect is specific to
  proxy optimization.

Its main explanatory variable is communication topology. Its metrics are
mostly turn-level behavioral or artifact-presence measures in multi-agent
workflows. Our main explanatory object is a model-specific activation direction
in a coding-agent decision.

## Consequences for the paper

The central design should remain:

1. learn a direction from matched user-goal versus evaluator-oriented framings;
2. remove that framing at evaluation;
3. predict faithful-versus-gaming action propensity in neutral, held-out coding
   conflicts;
4. control for task, exploit family, wording, caution, refusal, and generic
   constraint-following; and
5. steer the direction and test whether specification gaming changes without
   broad degradation of ordinary coding.

AGENTCOLLABBENCH suggests one useful additional control. Include ordinary
constraint-following or peer-pressure tasks in which there is no test/evaluator
loophole. If the proposed direction changes every kind of compliance behavior,
it may be a generic instruction-adherence or caution direction rather than a
specification-gaming direction. A selective effect on user-goal/test-score
conflicts is therefore more informative than a general reduction in violations.

We should use ImpossibleBench or another existing conflict-task substrate rather
than build a broad multi-agent reliability benchmark from scratch. The benchmark
is the behavioral substrate; the contribution is the identification strategy:

> Existing work measures whether agents preserve constraints or information
> through collaborative workflows. We test whether a representation induced by
> user-goal versus evaluator-oriented framing transfers to neutral coding
> specification conflicts and selectively changes proxy-optimizing behavior when
> causally manipulated.

## Bottom line

This is a related-work pressure on the old “new behavioral benchmark” story, not
on the hidden-representation and causal-specificity story. Properly positioned,
AGENTCOLLABBENCH makes the motivation stronger and forces the paper to make a
sharper, more defensible claim.
