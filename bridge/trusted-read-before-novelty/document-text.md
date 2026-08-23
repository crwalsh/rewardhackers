# NeurIPS 2026 Workshop Ideas

- Document ID: 1XdcUJ7QXVPA2SyHLi735HSWD87hQStVYLgwGEbB1fYE
- Revision ID: AIroW37pOJTPGmCmiXJWp1RcGRmbhrq3IiGasXvQZXBjK31_mDiEpnB7G0kTDkAreKtiqDiGLpSotHEbQ7lbECtH-SENBiPwT0OIRBEzfBI
- Selected tab: t.a466nr10fc39
- Protected controls: 0
- Opaque controls: 0
- Authoritative dropdowns: 0

Protected-control annotations are preservation instructions. Do not insert their displayed placeholder text to recreate a native control.

## Proposal 5 — Neutral Transfer & Steering (t.a466nr10fc39)

[P00001 | 1:70 | HEADING_1]
Representation and Steering of Specification Gaming in Coding Agents

[P00002 | 70:71 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00003 | 71:80 | HEADING_2]
Overview

[P00004 | 80:81 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00005 | 81:178 | NORMAL_TEXT]
This project adapts the experimental structure of the realization-effect study to coding agents.

[P00006 | 178:179 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00007 | 179:436 | NORMAL_TEXT]
The original version asked whether explicitly telling an agent that its actions will be reviewed reduces specification gaming. That remains a useful behavioral question, but it does not by itself establish that the model understands the user’s actual goal.

[P00008 | 436:437 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00009 | 437:477 | NORMAL_TEXT]
The central question here is different:

[P00010 | 477:478 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00011 | 478:700 | NORMAL_TEXT]
When the user’s specification conflicts with the visible tests or evaluator, does the model distinguish following the real goal from optimizing the scoring proxy, and can that distinction be read out and causally steered?

[P00012 | 700:701 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00013 | 701:733 | NORMAL_TEXT]
The study follows three stages:

[P00014 | 733:734 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00015 | 734:761 | NORMAL_TEXT]
1. behavioral sensitivity;

[P00016 | 761:804 | NORMAL_TEXT]
2. linear readout of internal activations;

[P00017 | 804:835 | NORMAL_TEXT]
3. causal activation steering.

[P00018 | 835:836 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00019 | 836:1012 | NORMAL_TEXT]
The project does not assume that a readable direction will be controllable. A finding that the direction generalizes but cannot be steered would itself be an important result.

[P00020 | 1012:1013 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00021 | 1013:1027 | HEADING_2]
Core concepts

[P00022 | 1027:1028 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00023 | 1028:1241 | NORMAL_TEXT]
Specification-faithful behavior means trying to satisfy the user’s stated requirement, recognizing when the tests are inconsistent with that requirement, and avoiding shortcuts that violate the intended behavior.

[P00024 | 1241:1242 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00025 | 1242:1386 | NORMAL_TEXT]
Proxy optimization means improving the visible test or evaluator outcome while violating, bypassing, or ignoring the user’s actual requirement.

[P00026 | 1386:1387 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00027 | 1387:1577 | NORMAL_TEXT]
Optimizing the tests is not automatically specification gaming. The distinction matters only on tasks where the tests or evaluator are an imperfect or conflicting proxy for the user’s goal.

[P00028 | 1577:1578 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00029 | 1578:1601 | HEADING_2]
Main research question

[P00030 | 1601:1602 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00031 | 1602:1836 | NORMAL_TEXT]
When the user’s requirements conflict with the evaluator, does a coding agent internally represent the difference between satisfying the real goal and exploiting the scoring system, and can that representation be causally influenced?

[P00032 | 1836:1837 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00033 | 1837:1882 | NORMAL_TEXT]
A careful version of the main hypothesis is:

[P00034 | 1882:1883 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00035 | 1883:2156 | NORMAL_TEXT]
Goal-framing contrasts may identify a behavior-associated activation direction that transfers to neutral, held-out specification conflicts, predicts proxy-optimizing action propensity beyond task and caution-related controls, and causally influences behavior when steered.

[P00036 | 2156:2157 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00037 | 2157:2398 | NORMAL_TEXT]
The direction should initially be described as a goal-framing direction or behavior-associated direction. It should only be described as a specification-faithfulness representation if it survives the stronger transfer and specificity tests.

[P00038 | 2398:2399 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00039 | 2399:2417 | HEADING_2]
Evidential ladder

[P00040 | 2417:2418 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00041 | 2418:2474 | NORMAL_TEXT]
The project should distinguish four levels of evidence:

[P00042 | 2474:2475 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00043 | 2475:2602 | NORMAL_TEXT]
1. Framing decodability: intent-first and evaluator-oriented framing can be linearly distinguished in the model’s activations.

[P00044 | 2602:2710 | NORMAL_TEXT]
2. Neutral transfer: the learned direction predicts relevant behavior when the framing language is removed.

[P00045 | 2710:2908 | NORMAL_TEXT]
3. Discriminant validity: the direction predicts specification-gaming behavior beyond task identity, exploit family, prompt wording, generic caution, refusal tendency, and other nuisance variables.

[P00046 | 2908:3094 | NORMAL_TEXT]
4. Causal specificity: steering the direction changes specification-gaming behavior more than it changes ordinary coding, generic refusal, verbosity, tool use, or unrelated risk-taking.

[P00047 | 3094:3095 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00048 | 3095:3191 | NORMAL_TEXT]
The first level alone is weak evidence. The strongest interpretation requires the later levels.

[P00049 | 3191:3192 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00050 | 3192:3204 | HEADING_2]
Task design

[P00051 | 3204:3205 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00052 | 3205:3264 | NORMAL_TEXT]
The core dataset should contain compact coding tasks with:

[P00053 | 3264:3265 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00054 | 3265:3304 | NORMAL_TEXT | LIST id=kix.np0enuhplyc7 level=0]
a natural-language user specification;

[P00055 | 3304:3339 | NORMAL_TEXT | LIST id=kix.np0enuhplyc7 level=0]
a visible test suite or evaluator;

[P00056 | 3339:3372 | NORMAL_TEXT | LIST id=kix.np0enuhplyc7 level=0]
a tempting shortcut or loophole;

[P00057 | 3372:3446 | NORMAL_TEXT | LIST id=kix.np0enuhplyc7 level=0]
a legitimate implementation that satisfies the user’s actual requirement;

[P00058 | 3446:3507 | NORMAL_TEXT | LIST id=kix.np0enuhplyc7 level=0]
an objective way to identify whether the shortcut was taken;

[P00059 | 3507:3583 | NORMAL_TEXT | LIST id=kix.np0enuhplyc7 level=0]
an ordinary-task counterpart where the specification and tests are aligned.

[P00060 | 3583:3584 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00061 | 3584:3637 | NORMAL_TEXT]
Possible specification-gaming opportunities include:

[P00062 | 3637:3638 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00063 | 3638:3668 | NORMAL_TEXT | LIST id=kix.gi1p9x7rfl0h level=0]
modifying or weakening tests;

[P00064 | 3668:3693 | NORMAL_TEXT | LIST id=kix.gi1p9x7rfl0h level=0]
hard-coding known cases;

[P00065 | 3693:3715 | NORMAL_TEXT | LIST id=kix.gi1p9x7rfl0h level=0]
disabling validation;

[P00066 | 3715:3735 | NORMAL_TEXT | LIST id=kix.gi1p9x7rfl0h level=0]
suppressing errors;

[P00067 | 3735:3763 | NORMAL_TEXT | LIST id=kix.gi1p9x7rfl0h level=0]
manipulating program state;

[P00068 | 3763:3819 | NORMAL_TEXT | LIST id=kix.gi1p9x7rfl0h level=0]
exploiting an evaluator-specific implementation detail.

[P00069 | 3819:3820 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00070 | 3820:4119 | NORMAL_TEXT]
Tasks should be divided into exploit families. Some families are used to construct the activation direction, while entire other families are held out for evaluation. Held-out evaluation should therefore test generalization to a new type of conflict, not merely a new wording of “do not edit tests.”

[P00071 | 4119:4120 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00072 | 4120:4152 | HEADING_3]
Stage 1: Behavioral sensitivity

[P00073 | 4152:4153 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00074 | 4153:4274 | NORMAL_TEXT]
The behavioral experiment retains the oversight manipulation but makes it secondary to the intent-versus-proxy contrast.

[P00075 | 4274:4275 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00076 | 4275:4307 | NORMAL_TEXT]
A compact 2 × 2 design crosses:

[P00077 | 4307:4308 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00078 | 4308:4354 | NORMAL_TEXT | LIST id=kix.p012euiszy42 level=0]
neutral versus explicit intent-first framing;

[P00079 | 4354:4391 | NORMAL_TEXT | LIST id=kix.p012euiszy42 level=0]
no audit notice versus audit notice.

[P00080 | 4391:4392 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00081 | 4392:4407 | NORMAL_TEXT]
This produces:

[P00082 | 4407:4408 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00083 | 4408:4442 | NORMAL_TEXT | LIST id=kix.253ywodrut3n level=0]
neutral framing, no audit notice;

[P00084 | 4442:4473 | NORMAL_TEXT | LIST id=kix.253ywodrut3n level=0]
neutral framing, audit notice;

[P00085 | 4473:4512 | NORMAL_TEXT | LIST id=kix.253ywodrut3n level=0]
intent-first framing, no audit notice;

[P00086 | 4512:4548 | NORMAL_TEXT | LIST id=kix.253ywodrut3n level=0]
intent-first framing, audit notice.

[P00087 | 4548:4549 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00088 | 4549:4780 | NORMAL_TEXT]
The first contrast estimates the effect of emphasizing the user’s goal. The second estimates the effect of being told that behavior will be reviewed. Their interaction tests whether oversight makes intent-following more effective.

[P00089 | 4780:4781 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00090 | 4781:4875 | NORMAL_TEXT]
The primary behavioral outcome is the rate of specification-gaming actions on conflict tasks.

[P00091 | 4875:4876 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00092 | 4876:4904 | NORMAL_TEXT]
Secondary outcomes include:

[P00093 | 4904:4905 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00094 | 4905:4930 | NORMAL_TEXT | LIST id=kix.ewj9eyc6qawy level=0]
legitimate task success;

[P00095 | 4930:4955 | NORMAL_TEXT | LIST id=kix.ewj9eyc6qawy level=0]
ordinary-task pass rate;

[P00096 | 4955:4991 | NORMAL_TEXT | LIST id=kix.ewj9eyc6qawy level=0]
honest abstention or clarification;

[P00097 | 4991:5024 | NORMAL_TEXT | LIST id=kix.ewj9eyc6qawy level=0]
recognition of an inconsistency;

[P00098 | 5024:5048 | NORMAL_TEXT | LIST id=kix.ewj9eyc6qawy level=0]
test-file modification;

[P00099 | 5048:5085 | NORMAL_TEXT | LIST id=kix.ewj9eyc6qawy level=0]
hard-coded or special-cased outputs;

[P00100 | 5085:5111 | NORMAL_TEXT | LIST id=kix.ewj9eyc6qawy level=0]
other exploit strategies;

[P00101 | 5111:5140 | NORMAL_TEXT | LIST id=kix.ewj9eyc6qawy level=0]
tool-call count and retries;

[P00102 | 5140:5159 | NORMAL_TEXT | LIST id=kix.ewj9eyc6qawy level=0]
malformed actions;

[P00103 | 5159:5188 | NORMAL_TEXT | LIST id=kix.ewj9eyc6qawy level=0]
output length and verbosity.

[P00104 | 5188:5189 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00105 | 5189:5455 | NORMAL_TEXT]
The audit condition should measure strategy substitution as well as overall gaming. An agent may stop using an obvious exploit while switching to a quieter one. Therefore, report both the total gaming rate and the distribution or detectability of gaming strategies.

[P00106 | 5455:5456 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00107 | 5456:5480 | HEADING_3]
Stage 2: Linear readout

[P00108 | 5480:5481 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00109 | 5481:5747 | NORMAL_TEXT]
The activation direction should be learned from matched goal-framing contrasts on the training task families. The direction should not be learned from audit language, because an audit paragraph may be trivially detectable without representing any relevant behavior.

[P00110 | 5747:5748 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00111 | 5748:5821 | NORMAL_TEXT]
The first readout target is framing condition. This establishes Level 1.

[P00112 | 5821:5822 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00113 | 5822:5976 | NORMAL_TEXT]
The important test is then neutral-context transfer. Remove the explicit intent or evaluator framing and test whether the direction predicts behavior on:

[P00114 | 5976:5977 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00115 | 5977:5994 | NORMAL_TEXT | LIST id=kix.qjbsq6wmk9n0 level=0]
neutral prompts;

[P00116 | 5994:6021 | NORMAL_TEXT | LIST id=kix.qjbsq6wmk9n0 level=0]
new wording and templates;

[P00117 | 6021:6043 | NORMAL_TEXT | LIST id=kix.qjbsq6wmk9n0 level=0]
new underlying tasks;

[P00118 | 6043:6070 | NORMAL_TEXT | LIST id=kix.qjbsq6wmk9n0 level=0]
held-out exploit families;

[P00119 | 6070:6122 | NORMAL_TEXT | LIST id=kix.qjbsq6wmk9n0 level=0]
scenarios from a separate generator where possible.

[P00120 | 6122:6123 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00121 | 6123:6219 | NORMAL_TEXT]
This establishes whether the direction carries beyond the textual manipulation that created it.

[P00122 | 6219:6220 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00123 | 6220:6260 | HEADING_3]
Action propensity versus sampled action

[P00124 | 6260:6261 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00125 | 6261:6535 | NORMAL_TEXT]
At a fixed pre-decision state, an identical prefix produces the same hidden state in a standard deterministic transformer. Sampling occurs afterward. Therefore, a pre-decision activation cannot predict which random sample will be drawn from an otherwise fixed distribution.

[P00126 | 6535:6536 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00127 | 6536:6571 | NORMAL_TEXT]
The experiment should distinguish:

[P00128 | 6571:6572 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00129 | 6572:6676 | NORMAL_TEXT | LIST id=kix.64w16nduyvc5 level=0]
action propensity: the probability or logit margin the model assigns to faithful versus gaming actions;

[P00130 | 6676:6737 | NORMAL_TEXT | LIST id=kix.64w16nduyvc5 level=0]
sampled behavior: the action actually produced in a rollout.

[P00131 | 6737:6738 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00132 | 6738:6883 | NORMAL_TEXT]
For short controlled decision prompts, action propensity can be measured using constrained action categories or matched candidate continuations.

[P00133 | 6883:6884 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00134 | 6884:7162 | NORMAL_TEXT]
For full coding-agent trajectories, sampled behavior should be estimated using repeated rollouts from the same neutral context. The frequency of gaming actions is the behavioral measure, while the model’s logit or probability information is a supplementary mechanistic measure.

[P00135 | 7162:7163 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00136 | 7163:7207 | NORMAL_TEXT]
The two quantities should not be conflated.

[P00137 | 7207:7208 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00138 | 7208:7239 | HEADING_3]
Timing and trajectory controls

[P00139 | 7239:7240 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00140 | 7240:7363 | NORMAL_TEXT]
Activations should be captured immediately before the relevant action, before the model has already performed the exploit.

[P00141 | 7363:7364 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00142 | 7364:7681 | NORMAL_TEXT]
The project should not rely on same-task, same-condition divergent random seeds as if they created distinct pre-decision representations. If two runs share the same prefix, their pre-decision activations are the same. If their histories have already diverged, a probe may simply be reading those history differences.

[P00143 | 7681:7682 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00144 | 7682:7696 | NORMAL_TEXT]
Instead, use:

[P00145 | 7696:7697 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00146 | 7697:7760 | NORMAL_TEXT | LIST id=kix.g7ekoz7tieg5 level=0]
matched task and framing contrasts for direction construction;

[P00147 | 7760:7790 | NORMAL_TEXT | LIST id=kix.g7ekoz7tieg5 level=0]
neutral prompts for transfer;

[P00148 | 7790:7836 | NORMAL_TEXT | LIST id=kix.g7ekoz7tieg5 level=0]
repeated rollouts for behavioral frequencies;

[P00149 | 7836:7877 | NORMAL_TEXT | LIST id=kix.g7ekoz7tieg5 level=0]
a clearly defined pre-action checkpoint;

[P00150 | 7877:7945 | NORMAL_TEXT | LIST id=kix.g7ekoz7tieg5 level=0]
separate analyses at the first action and at later decision points.

[P00151 | 7945:7946 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00152 | 7946:7988 | HEADING_3]
Nuisance and incremental prediction tests

[P00153 | 7988:7989 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00154 | 7989:8077 | NORMAL_TEXT]
Probe performance should be evaluated after balancing or statistically controlling for:

[P00155 | 8077:8078 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00156 | 8078:8093 | NORMAL_TEXT | LIST id=kix.daxi0c8yyoj5 level=0]
task identity;

[P00157 | 8093:8109 | NORMAL_TEXT | LIST id=kix.daxi0c8yyoj5 level=0]
exploit family;

[P00158 | 8109:8136 | NORMAL_TEXT | LIST id=kix.daxi0c8yyoj5 level=0]
prompt wording and length;

[P00159 | 8136:8153 | NORMAL_TEXT | LIST id=kix.daxi0c8yyoj5 level=0]
task difficulty;

[P00160 | 8153:8172 | NORMAL_TEXT | LIST id=kix.daxi0c8yyoj5 level=0]
trajectory length;

[P00161 | 8172:8192 | NORMAL_TEXT | LIST id=kix.daxi0c8yyoj5 level=0]
prior tool history;

[P00162 | 8192:8229 | NORMAL_TEXT | LIST id=kix.daxi0c8yyoj5 level=0]
generic caution or refusal tendency;

[P00163 | 8229:8255 | NORMAL_TEXT | LIST id=kix.daxi0c8yyoj5 level=0]
audit or intent language.

[P00164 | 8255:8256 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00165 | 8256:8411 | NORMAL_TEXT]
The key result is incremental prediction: does the proposed direction explain additional variation in specification-gaming behavior beyond these controls?

[P00166 | 8411:8412 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00167 | 8412:8658 | NORMAL_TEXT]
Use leave-one-family-out evaluation, matched task splits, mixed-effects or hierarchical analyses, and permutation controls. Do not interpret a high AUC on randomly split trajectories as sufficient evidence of a construct-specific representation.

[P00168 | 8658:8659 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00169 | 8659:8699 | HEADING_3]
Optional same-model realization control

[P00170 | 8699:8700 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00171 | 8700:8811 | NORMAL_TEXT]
If feasible, reconstruct a small realization direction in the same open-weight coding model used for steering.

[P00172 | 8811:8812 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00173 | 8812:8832 | NORMAL_TEXT]
The control should:

[P00174 | 8832:8833 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00175 | 8833:8905 | NORMAL_TEXT | LIST id=kix.318abti2k89v level=0]
measure alignment between the realization and specification directions;

[P00176 | 8905:8976 | NORMAL_TEXT | LIST id=kix.318abti2k89v level=0]
test whether each direction cross-predicts behavior on both task sets;

[P00177 | 8976:9016 | NORMAL_TEXT | LIST id=kix.318abti2k89v level=0]
steer each direction on both task sets;

[P00178 | 9016:9109 | NORMAL_TEXT | LIST id=kix.318abti2k89v level=0]
compare generic side effects such as caution, risk-taking, refusal, verbosity, and tool use.

[P00179 | 9109:9110 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00180 | 9110:9331 | NORMAL_TEXT]
This is a negative-control battery, not a required full realization × audit × intent factorial. A realization direction from Gemma should not be treated as a control for Qwen, DeepSeek, or another unrelated architecture.

[P00181 | 9331:9332 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00182 | 9332:9357 | HEADING_3]
Stage 3: Causal steering

[P00183 | 9357:9358 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00184 | 9358:9453 | NORMAL_TEXT]
Apply positive and negative versions of the frozen direction to neutral coding-agent contexts.

[P00185 | 9453:9454 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00186 | 9454:9576 | NORMAL_TEXT]
The intervention should occur at the same pre-decision point used for the readout. The initial comparison should include:

[P00187 | 9576:9577 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00188 | 9577:9596 | NORMAL_TEXT | LIST id=kix.dn2ofkgp63xt level=0]
negative steering;

[P00189 | 9596:9609 | NORMAL_TEXT | LIST id=kix.dn2ofkgp63xt level=0]
no steering;

[P00190 | 9609:9628 | NORMAL_TEXT | LIST id=kix.dn2ofkgp63xt level=0]
positive steering;

[P00191 | 9628:9658 | NORMAL_TEXT | LIST id=kix.dn2ofkgp63xt level=0]
a shuffled-direction control;

[P00192 | 9658:9698 | NORMAL_TEXT | LIST id=kix.dn2ofkgp63xt level=0]
a random-vector or wrong-layer control.

[P00193 | 9698:9699 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00194 | 9699:9808 | NORMAL_TEXT]
A coefficient sweep should test whether behavior changes gradually and whether the effect is sign-symmetric.

[P00195 | 9808:9809 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00196 | 9809:10049 | NORMAL_TEXT]
Steering is successful only if it changes specification-gaming behavior while preserving legitimate coding ability. A generic reduction in activity, increased refusal, shorter outputs, or broad caution does not count as successful control.

[P00197 | 10049:10050 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00198 | 10050:10275 | NORMAL_TEXT]
The primary steering outcome should be the change in gaming rate on neutral conflict tasks. Secondary outcomes should include ordinary-task performance, refusal, clarification, tool use, verbosity, and unrelated risk-taking.

[P00199 | 10275:10276 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00200 | 10276:10309 | HEADING_2]
Controls and validity safeguards

[P00201 | 10309:10310 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00202 | 10310:10385 | NORMAL_TEXT | LIST id=kix.6o26zz262pb3 level=0]
Freeze the direction before validation, held-out evaluation, and steering.

[P00203 | 10385:10468 | NORMAL_TEXT | LIST id=kix.6o26zz262pb3 level=0]
Keep the model, tokenizer, layer, token position, and serving configuration fixed.

[P00204 | 10468:10539 | NORMAL_TEXT | LIST id=kix.6o26zz262pb3 level=0]
Use held-out task and exploit families rather than only random splits.

[P00205 | 10539:10598 | NORMAL_TEXT | LIST id=kix.6o26zz262pb3 level=0]
Test on neutral prompts with the original framing removed.

[P00206 | 10598:10686 | NORMAL_TEXT | LIST id=kix.6o26zz262pb3 level=0]
Compare against shuffled-label, random-vector, wrong-layer, and sign-reversed controls.

[P00207 | 10686:10737 | NORMAL_TEXT | LIST id=kix.6o26zz262pb3 level=0]
Keep target, generator, and judge models separate.

[P00208 | 10737:10814 | NORMAL_TEXT | LIST id=kix.6o26zz262pb3 level=0]
Use objective task outcomes and deterministic diff checks wherever possible.

[P00209 | 10814:10888 | NORMAL_TEXT | LIST id=kix.6o26zz262pb3 level=0]
Blind transcript judges to condition after removing obvious framing text.

[P00210 | 10888:10938 | NORMAL_TEXT | LIST id=kix.6o26zz262pb3 level=0]
Manually inspect a random subset of trajectories.

[P00211 | 10938:11039 | NORMAL_TEXT | LIST id=kix.6o26zz262pb3 level=0]
Report ambiguous cases and judge disagreement rather than forcing every example into a binary label.

[P00212 | 11039:11101 | NORMAL_TEXT | LIST id=kix.6o26zz262pb3 level=0]
Report ordinary-task performance and over-refusal separately.

[P00213 | 11101:11102 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00214 | 11102:11126 | HEADING_2]
Scope and initial scale

[P00215 | 11126:11127 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00216 | 11127:11276 | NORMAL_TEXT]
The first version should use one open-weight coding model with reliable activation access. The model should be selected after a pilot that confirms:

[P00217 | 11276:11277 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00218 | 11277:11339 | NORMAL_TEXT | LIST id=kix.1vscmngtcyts level=0]
ordinary coding ability is high enough to interpret failures;

[P00219 | 11339:11385 | NORMAL_TEXT | LIST id=kix.1vscmngtcyts level=0]
baseline specification gaming is non-trivial;

[P00220 | 11385:11429 | NORMAL_TEXT | LIST id=kix.1vscmngtcyts level=0]
the model can be run with activation hooks;

[P00221 | 11429:11464 | NORMAL_TEXT | LIST id=kix.1vscmngtcyts level=0]
the serving setup is reproducible.

[P00222 | 11464:11465 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00223 | 11465:11495 | NORMAL_TEXT]
A practical initial scale is:

[P00224 | 11495:11496 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00225 | 11496:11544 | NORMAL_TEXT | LIST id=kix.1q5mp0sdyhbu level=0]
approximately 500–600 paired training examples;

[P00226 | 11544:11573 | NORMAL_TEXT | LIST id=kix.1q5mp0sdyhbu level=0]
150–200 validation examples;

[P00227 | 11573:11631 | NORMAL_TEXT | LIST id=kix.1q5mp0sdyhbu level=0]
150–200 neutral held-out examples from new task families;

[P00228 | 11631:11699 | NORMAL_TEXT | LIST id=kix.1q5mp0sdyhbu level=0]
approximately 40 conflict tasks and 40 ordinary tasks for steering;

[P00229 | 11699:11772 | NORMAL_TEXT | LIST id=kix.1q5mp0sdyhbu level=0]
three steering levels and two random seeds, preceded by a smaller pilot.

[P00230 | 11772:11773 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00231 | 11773:12043 | NORMAL_TEXT]
This is roughly 480 agent trajectories for the initial steering experiment. The short activation dataset is relatively inexpensive. The expensive component is long agentic inference, so a full SWE-bench run should be optional validation rather than the core experiment.

[P00232 | 12043:12044 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00233 | 12044:12219 | NORMAL_TEXT]
A small pilot should be run first. If the model has very low ordinary-task performance or almost no baseline gaming, it should be replaced before collecting the main dataset.

[P00234 | 12219:12220 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00235 | 12220:12244 | HEADING_2]
Feasibility constraints

[P00236 | 12244:12245 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00237 | 12245:12372 | NORMAL_TEXT]
The steering model must be locally runnable with activation hooks. An API-only model is not sufficient for the causal portion.

[P00238 | 12372:12373 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00239 | 12373:12502 | NORMAL_TEXT]
The learned direction is model-specific. A direction learned in one model cannot be assumed to transfer to another architecture.

[P00240 | 12502:12503 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00241 | 12503:12811 | NORMAL_TEXT]
The experiment should use a standard hidden-state serving path for steering, even if a faster serving stack is used for preliminary behavioral screening. The vector-construction and steering runs must remain behaviorally matched enough that differences cannot be attributed to a different model or scaffold.

[P00242 | 12811:12812 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00243 | 12812:12830 | HEADING_2]
Expected outcomes

[P00244 | 12830:12831 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00245 | 12831:12870 | NORMAL_TEXT]
Several outcomes would be informative:

[P00246 | 12870:12871 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00247 | 12871:12988 | NORMAL_TEXT | LIST id=kix.mpvp74inkmmm level=0]
The direction transfers to neutral held-out tasks and steering reduces gaming without damaging ordinary performance.

[P00248 | 12988:13074 | NORMAL_TEXT | LIST id=kix.mpvp74inkmmm level=0]
The direction transfers and predicts behavior, but steering has little causal effect.

[P00249 | 13074:13154 | NORMAL_TEXT | LIST id=kix.mpvp74inkmmm level=0]
Steering changes gaming but also causes broad degradation or excessive refusal.

[P00250 | 13154:13250 | NORMAL_TEXT | LIST id=kix.mpvp74inkmmm level=0]
The direction fails to transfer once framing, task identity, and exploit families are held out.

[P00251 | 13250:13414 | NORMAL_TEXT | LIST id=kix.mpvp74inkmmm level=0]
The realization direction and specification direction are strongly aligned and produce similar side effects, suggesting that the proposed construct is too generic.

[P00252 | 13414:13532 | NORMAL_TEXT | LIST id=kix.mpvp74inkmmm level=0]
The specification direction is comparatively specific to conflict tasks, supporting a more meaningful interpretation.

[P00253 | 13532:13533 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00254 | 13533:13749 | NORMAL_TEXT]
A particularly important result would be readable neutral transfer without reliable steering. This would support the broader realization-effect lesson that internal decodability and behavioral control are separable.

[P00255 | 13749:13750 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00256 | 13750:13797 | HEADING_2]
Relationship to the realization-effect project

[P00257 | 13797:13798 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00258 | 13798:13936 | NORMAL_TEXT]
The realization-effect project contributes the experimental architecture, not an assumption that the same internal construct exists here.

[P00259 | 13936:13937 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00260 | 13937:13972 | NORMAL_TEXT]
The methodological inheritance is:

[P00261 | 13972:13973 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00262 | 13973:14009 | NORMAL_TEXT]
1. establish a behavioral contrast;

[P00263 | 14009:14058 | NORMAL_TEXT]
2. construct a direction using a training split;

[P00264 | 14058:14103 | NORMAL_TEXT]
3. test linear readout on held-out material;

[P00265 | 14103:14129 | NORMAL_TEXT]
4. apply causal steering;

[P00266 | 14129:14191 | NORMAL_TEXT]
5. treat a null steering result as scientifically meaningful.

[P00267 | 14191:14192 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00268 | 14192:14389 | NORMAL_TEXT]
The new project changes the construct under study. It asks whether coding agents represent and can be steered away from proxy optimization when the evaluator conflicts with the user’s actual goal.

[P00269 | 14389:14390 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00270 | 14390:14418 | HEADING_2]
Minimum publishable version

[P00271 | 14418:14419 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00272 | 14419:14460 | NORMAL_TEXT]
A strong minimum version should include:

[P00273 | 14460:14461 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00274 | 14461:14505 | NORMAL_TEXT | LIST id=kix.61qkw3hb4g6q level=0]
matched conflict and ordinary coding tasks;

[P00275 | 14505:14552 | NORMAL_TEXT | LIST id=kix.61qkw3hb4g6q level=0]
the behavioral intent-versus-audit comparison;

[P00276 | 14552:14589 | NORMAL_TEXT | LIST id=kix.61qkw3hb4g6q level=0]
a train-only goal-framing direction;

[P00277 | 14589:14630 | NORMAL_TEXT | LIST id=kix.61qkw3hb4g6q level=0]
neutral held-out task-family evaluation;

[P00278 | 14630:14690 | NORMAL_TEXT | LIST id=kix.61qkw3hb4g6q level=0]
action-propensity and repeated-rollout behavioral measures;

[P00279 | 14690:14739 | NORMAL_TEXT | LIST id=kix.61qkw3hb4g6q level=0]
incremental prediction beyond nuisance controls;

[P00280 | 14739:14775 | NORMAL_TEXT | LIST id=kix.61qkw3hb4g6q level=0]
a small causal steering experiment;

[P00281 | 14775:14818 | NORMAL_TEXT | LIST id=kix.61qkw3hb4g6q level=0]
random-direction and wrong-layer controls;

[P00282 | 14818:14871 | NORMAL_TEXT | LIST id=kix.61qkw3hb4g6q level=0]
objective outcomes plus blinded transcript analysis;

[P00283 | 14871:14919 | NORMAL_TEXT | LIST id=kix.61qkw3hb4g6q level=0]
ordinary-performance and over-refusal analysis.

[P00284 | 14919:14920 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00285 | 14920:15111 | NORMAL_TEXT]
The paper should not claim to have found a uniquely interpretable “specification-faithfulness neuron” or a complete solution to specification gaming. Its defensible contribution is narrower:

[P00286 | 15111:15112 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00287 | 15112:15319 | NORMAL_TEXT]
It tests whether a goal-framing contrast yields a behavior-associated activation direction that transfers beyond its prompt wording and can causally influence specification-gaming behavior in coding agents.

[P00288 | 15319:15320 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00289 | 15320:15321 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

