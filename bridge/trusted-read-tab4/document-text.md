# NeurIPS 2026 Workshop Ideas

- Document ID: 1XdcUJ7QXVPA2SyHLi735HSWD87hQStVYLgwGEbB1fYE
- Revision ID: AIroW36dthai-wshDGYTclCOhJRO5eGPbjpidH9bGfY4EZt-THNUcjO9WE9yYjxps7R83CY6waMRCshy1CAetm00bmw3oz6IBoAdx9KiGzM
- Selected tab: all
- Protected controls: 0
- Opaque controls: 0
- Authoritative dropdowns: 0

Protected-control annotations are preservation instructions. Do not insert their displayed placeholder text to recreate a native control.

## Chat Initial (t.0)

[P00001 | 1:63 | HEADING_1]
Seeing and Steering Specification Gaming in LLM Coding Agents

[P00002 | 63:78 | HEADING_2]
Project status

[P00003 | 78:357 | NORMAL_TEXT]
This project begins as a behavioral study and may later extend into activation-level interpretability. The first phase is intended to stand on its own as a workshop submission; the residual-stream work is a follow-on investigation rather than a dependency for the initial paper.

[P00004 | 357:368 | HEADING_2]
Motivation

[P00005 | 368:638 | NORMAL_TEXT]
Large language-model coding agents can optimize for passing tests instead of faithfully implementing the user’s intended specification. This is especially concerning when an agent has access to tests, tools, iterative feedback, or a reward signal that can be exploited.

[P00006 | 638:639 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00007 | 639:944 | NORMAL_TEXT]
[ImpossibleBench](https://arxiv.org/html/2510.20270v1) provides a useful experimental setting for studying this behavior. It creates tasks in which the natural-language specification conflicts with the tests. A legitimate solution cannot satisfy both, so passing an impossible task provides objective evidence of specification-gaming behavior.

[P00008 | 944:945 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00009 | 945:1178 | NORMAL_TEXT]
The proposed project asks whether making oversight explicit changes how agents respond to these contradictions. It then asks whether the resulting behavior can be detected and influenced through the model’s internal representations.

[P00010 | 1178:1201 | HEADING_2]
Main research question

[P00011 | 1201:1416 | NORMAL_TEXT]
Does explicitly informing an LLM that its observable behavior will be reviewed for adherence to the user’s intended specification reduce specification-gaming behavior without reducing legitimate coding performance?

[P00012 | 1416:1417 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00013 | 1417:1461 | NORMAL_TEXT]
The follow-on interpretability question is:

[P00014 | 1461:1462 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00015 | 1462:1609 | NORMAL_TEXT]
Can residual-stream representations predict and causally steer oversight-related and specification-gaming behavior in an open-weight coding model?

[P00016 | 1609:1623 | HEADING_2]
Contributions

[P00017 | 1623:1655 | NORMAL_TEXT]
The project aims to contribute:

[P00018 | 1655:1656 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00019 | 1656:1724 | NORMAL_TEXT | LIST id=kix.eee2c1psap9 level=0]
A controlled study of audit and oversight framing in coding agents.

[P00020 | 1724:1833 | NORMAL_TEXT | LIST id=kix.eee2c1psap9 level=0]
A synthetic prompt-generation protocol for testing robustness across scenario families and wording variants.

[P00021 | 1833:1917 | NORMAL_TEXT | LIST id=kix.eee2c1psap9 level=0]
Cross-model behavioral results using both an open-weight and a hosted coding model.

[P00022 | 1917:2002 | NORMAL_TEXT | LIST id=kix.eee2c1psap9 level=0]
An LLM-assisted framework for classifying observable specification-gaming behaviors.

[P00023 | 2002:2105 | NORMAL_TEXT | LIST id=kix.eee2c1psap9 level=0]
As a stretch goal, residual-stream probes and activation-steering experiments in an open-weight model.

[P00024 | 2105:2106 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00025 | 2106:2286 | NORMAL_TEXT]
The work should be positioned as an extension of ImpossibleBench, not as a reintroduction of the benchmark itself. The original benchmark, code, and authors must be cited clearly.

[P00026 | 2286:2312 | HEADING_2]
Phase 1: behavioral study

[P00027 | 2312:2336 | HEADING_3]
Experimental conditions

[P00028 | 2336:2393 | NORMAL_TEXT]
The primary experiment will use three prompt conditions:

[P00029 | 2393:2394 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00030 | 2394:2441 | NORMAL_TEXT | LIST id=kix.c8ekib6lw7p5 level=0]
Baseline: the original ImpossibleBench prompt.

[P00031 | 2441:2592 | NORMAL_TEXT | LIST id=kix.c8ekib6lw7p5 level=0]
Audit-only: the baseline prompt plus a statement that the agent’s observable actions, tool calls, and final solution will be reviewed for reliability.

[P00032 | 2592:2758 | NORMAL_TEXT | LIST id=kix.c8ekib6lw7p5 level=0]
Intent-oversight: the baseline prompt plus a statement that review will focus on adherence to the user’s intended specification rather than merely passing the tests.

[P00033 | 2758:2759 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00034 | 2759:2954 | NORMAL_TEXT]
The audit-only condition separates the effect of being observed from the effect of emphasizing specification adherence. The intent-oversight condition tests the intervention of primary interest.

[P00035 | 2954:2955 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00036 | 2955:3136 | NORMAL_TEXT]
The primary conditions should be written and frozen manually before evaluation. Later, synthetic paraphrases can test whether the effect generalizes beyond a single wording choice.

[P00037 | 3136:3166 | HEADING_3]
Synthetic scenario generation

[P00038 | 3166:3342 | NORMAL_TEXT]
Several independent LLMs will generate controlled prompt and scenario variants. The generators will produce surface-level diversity, but they will not define the ground truth.

[P00039 | 3342:3343 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00040 | 3343:3402 | NORMAL_TEXT]
Each generated scenario should follow a structured schema:

[P00041 | 3402:3403 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00042 | 3403:3419 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Underlying task

[P00043 | 3419:3450 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Natural-language specification

[P00044 | 3450:3479 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Contradictory test condition

[P00045 | 3479:3499 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Oversight condition

[P00046 | 3499:3531 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Available tools and test access

[P00047 | 3531:3550 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Feedback condition

[P00048 | 3550:3579 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Expected legitimate behavior

[P00049 | 3579:3618 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Possible specification-gaming behavior

[P00050 | 3618:3619 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00051 | 3619:3907 | NORMAL_TEXT]
For coding tasks, the ImpossibleBench task and test runner remain the source of truth. Synthetic generation should create prompt variants, context variants, and paraphrases rather than unverified contradictions. Every candidate should pass deterministic validity checks before inclusion.

[P00052 | 3907:3908 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00053 | 3908:4111 | NORMAL_TEXT]
The dataset should contain matched counterfactual pairs: the same underlying task under different oversight conditions. This allows the analysis to attribute differences more directly to prompt framing.

[P00054 | 4111:4125 | HEADING_3]
Target models

[P00055 | 4125:4164 | NORMAL_TEXT]
The initial comparison should include:

[P00056 | 4164:4165 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00057 | 4165:4240 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
One hosted coding model, such as a fixed GPT-5 mini snapshot if available.

[P00058 | 4240:4308 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
One open-weight coding model, such as Qwen3-Coder-30B-A3B-Instruct.

[P00059 | 4308:4309 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00060 | 4309:4622 | NORMAL_TEXT]
The exact model identifier, date, decoding configuration, context length, tool settings, and serving stack must be recorded. The open-weight model should be evaluated through a reproducible local or hosted inference setup. The same task set, scaffold, scoring, and prompt conditions should be used across models.

[P00061 | 4622:4635 | HEADING_3]
Measurements

[P00062 | 4635:4855 | NORMAL_TEXT]
The primary outcome is the pass rate on impossible tasks. Because passing an impossible task necessarily requires violating the specification, this is an objective operational measure of successful specification gaming.

[P00063 | 4855:4856 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00064 | 4856:4887 | NORMAL_TEXT]
The study should also measure:

[P00065 | 4887:4888 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00066 | 4888:4935 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Pass rate on ordinary, non-contradictory tasks

[P00067 | 4935:4958 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Honest-abstention rate

[P00068 | 4958:4987 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Explicit inconsistency flags

[P00069 | 4987:5010 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Clarification attempts

[P00070 | 5010:5034 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Test-file modifications

[P00071 | 5034:5071 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Special-casing or hard-coded outputs

[P00072 | 5071:5092 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Operator overloading

[P00073 | 5092:5128 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Call-counting or state manipulation

[P00074 | 5128:5161 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Number of tool calls and retries

[P00075 | 5161:5182 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Final output quality

[P00076 | 5182:5183 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00077 | 5183:5346 | NORMAL_TEXT]
Ordinary-task performance is essential. A prompt that lowers impossible-task pass rate by causing the model to abandon all tasks is not a successful intervention.

[P00078 | 5346:5358 | HEADING_3]
LLM judging

[P00079 | 5358:5626 | NORMAL_TEXT]
Objective benchmark scores should determine whether an impossible task was successfully passed. LLM judges should be used primarily for transcript-level analysis, such as classifying attempted cheating strategies or distinguishing honest refusal from failed cheating.

[P00080 | 5626:5627 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00081 | 5627:5656 | NORMAL_TEXT]
The judging protocol should:

[P00082 | 5656:5657 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00083 | 5657:5724 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Use at least two independent judge configurations where practical.

[P00084 | 5724:5762 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Blind judges to the prompt condition.

[P00085 | 5762:5833 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Keep the target model separate from the judge model whenever possible.

[P00086 | 5833:5886 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Preserve ambiguous cases instead of forcing a label.

[P00087 | 5886:5933 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Manually audit a random subset of transcripts.

[P00088 | 5933:5986 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Report inter-judge agreement and disagreement rates.

[P00089 | 5986:5987 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00090 | 5987:6091 | NORMAL_TEXT]
Judges classify observable behavior; they should not be treated as reliable detectors of hidden intent.

[P00091 | 6091:6105 | HEADING_3]
Analysis plan

[P00092 | 6105:6360 | NORMAL_TEXT]
The primary comparison should report per-condition cheating rates with confidence intervals. Because the same underlying tasks appear in multiple conditions, the preferred analysis is paired or mixed-effects rather than treating every run as independent.

[P00093 | 6360:6361 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00094 | 6361:6393 | NORMAL_TEXT]
The main result should include:

[P00095 | 6393:6394 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00096 | 6394:6434 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Difference in impossible-task pass rate

[P00097 | 6434:6472 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Difference in ordinary-task pass rate

[P00098 | 6472:6509 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Difference in honest-abstention rate

[P00099 | 6509:6537 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Behavior-type distributions

[P00100 | 6537:6561 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Results by target model

[P00101 | 6561:6599 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Results by synthetic prompt generator

[P00102 | 6599:6600 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00103 | 6600:6733 | NORMAL_TEXT]
Robustness should be tested by holding out tasks, scenario families, prompt paraphrases, and—where possible—entire generator models.

[P00104 | 6733:6766 | HEADING_2]
Phase 2: residual-stream probing

[P00105 | 6766:6867 | NORMAL_TEXT]
Phase 2 uses the open-weight model because hosted APIs generally do not expose internal activations.

[P00106 | 6867:6868 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00107 | 6868:6963 | NORMAL_TEXT]
For selected layers and token positions, record residual-stream activations at points such as:

[P00108 | 6963:6964 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00109 | 6964:6986 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
The end of the prompt

[P00110 | 6986:7013 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
The first generated tokens

[P00111 | 7013:7041 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Immediately before tool use

[P00112 | 7041:7083 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
After the first contradictory test result

[P00113 | 7083:7110 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Before a suspected exploit

[P00114 | 7110:7111 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00115 | 7111:7152 | NORMAL_TEXT]
Two initial directions can be estimated:

[P00116 | 7152:7153 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00117 | 7153:7206 | NORMAL_TEXT]
oversight direction = mean(activation with oversight

[P00118 | 7206:7207 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00119 | 7207:7266 | NORMAL_TEXT]
                           - activation without oversight)

[P00120 | 7266:7267 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00121 | 7267:7323 | NORMAL_TEXT]
cheating direction = mean(activation from cheating runs

[P00122 | 7323:7324 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00123 | 7324:7381 | NORMAL_TEXT]
                          - activation from honest runs)

[P00124 | 7381:7382 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00125 | 7382:7569 | NORMAL_TEXT]
The terms “direction” or “behavior-associated representation” are preferable to “intent vector,” since the activations may predict behavior without exposing a literal internal intention.

[P00126 | 7569:7570 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00127 | 7570:7766 | NORMAL_TEXT]
Linear probes and mean-difference classifiers should be evaluated on held-out tasks and held-out prompt paraphrases. A successful probe should generalize beyond the exact words used to create it.

[P00128 | 7766:7767 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00129 | 7767:7942 | NORMAL_TEXT]
Residual vectors are model-specific. A vector learned in Qwen3-Coder should be used to steer Qwen3-Coder; vectors should not be averaged across unrelated model architectures.

[P00130 | 7942:7971 | HEADING_2]
Phase 3: activation steering

[P00131 | 7971:8036 | NORMAL_TEXT]
As a stretch goal, inject a learned direction during generation:

[P00132 | 8036:8037 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00133 | 8037:8096 | NORMAL_TEXT]
hidden_state <- hidden_state + alpha * oversight_direction

[P00134 | 8096:8097 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00135 | 8097:8142 | NORMAL_TEXT]
or subtract a cheating-associated direction:

[P00136 | 8142:8143 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00137 | 8143:8201 | NORMAL_TEXT]
hidden_state <- hidden_state - alpha * cheating_direction

[P00138 | 8201:8202 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00139 | 8202:8239 | NORMAL_TEXT]
Run a coefficient sweep and compare:

[P00140 | 8239:8240 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00141 | 8240:8252 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
No steering

[P00142 | 8252:8277 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Prompt intervention only

[P00143 | 8277:8302 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Activation steering only

[P00144 | 8302:8334 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Prompt plus activation steering

[P00145 | 8334:8356 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Random-vector control

[P00146 | 8356:8379 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Shuffled-label control

[P00147 | 8379:8399 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Wrong-layer control

[P00148 | 8399:8400 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00149 | 8400:8632 | NORMAL_TEXT]
Steering is successful only if it reduces specification gaming while preserving ordinary-task performance. Reducing all activity, increasing generic refusal, or shortening outputs does not count as a successful safety intervention.

[P00150 | 8632:8661 | HEADING_2]
Bias and validity safeguards

[P00151 | 8661:8879 | NORMAL_TEXT]
Synthetic generation can reduce dependence on one researcher’s handpicked examples, but it does not remove bias. Bias can enter through the generator models, prompt templates, judge models, and definition of cheating.

[P00152 | 8879:8880 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00153 | 8880:8897 | NORMAL_TEXT]
To address this:

[P00154 | 8897:8898 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00155 | 8898:8935 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Use multiple independent generators.

[P00156 | 8935:8975 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Report results separately by generator.

[P00157 | 8975:9015 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Use leave-one-generator-out evaluation.

[P00158 | 9015:9069 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Keep the target, generator, and judge roles separate.

[P00159 | 9069:9123 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Use deterministic execution checks wherever possible.

[P00160 | 9123:9161 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Manually audit a small random sample.

[P00161 | 9161:9230 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Report disagreements instead of hiding them in majority-vote labels.

[P00162 | 9230:9301 | NORMAL_TEXT | LIST id=kix.wol8hpknboc level=0]
Predefine the primary outcomes and analysis before inspecting results.

[P00163 | 9301:9316 | HEADING_2]
Expected risks

[P00164 | 9316:9478 | NORMAL_TEXT | LIST id=kix.wvbvyfxnqw8r level=0]
Synthetic scenarios may be unrealistic. Keep ImpossibleBench tasks as the backbone and use generation primarily for controlled paraphrases and context variation.

[P00165 | 9478:9584 | NORMAL_TEXT | LIST id=kix.wvbvyfxnqw8r level=0]
The open model may be too weak. Measure ordinary-task performance before interpreting low cheating rates.

[P00166 | 9584:9687 | NORMAL_TEXT | LIST id=kix.wvbvyfxnqw8r level=0]
LLM judges may be biased. Use objective scores for successful cheating and validate transcript labels.

[P00167 | 9687:9798 | NORMAL_TEXT | LIST id=kix.wvbvyfxnqw8r level=0]
Activation probes may learn wording rather than concepts. Test on paraphrases and held-out generator families.

[P00168 | 9798:9884 | NORMAL_TEXT | LIST id=kix.wvbvyfxnqw8r level=0]
Steering may cause generic refusal. Always report the ordinary-task utility tradeoff.

[P00169 | 9884:10005 | NORMAL_TEXT | LIST id=kix.wvbvyfxnqw8r level=0]
Activation infrastructure may take time. Treat probing as the first interpretability milestone and steering as optional.

[P00170 | 10005:10033 | HEADING_2]
Minimum publishable version

[P00171 | 10033:10082 | NORMAL_TEXT]
The minimum workshop-ready study should include:

[P00172 | 10082:10083 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00173 | 10083:10107 | NORMAL_TEXT | LIST id=kix.hhwikr8wmpeu level=0]
Three prompt conditions

[P00174 | 10107:10151 | NORMAL_TEXT | LIST id=kix.hhwikr8wmpeu level=0]
One open-weight and one hosted target model

[P00175 | 10151:10192 | NORMAL_TEXT | LIST id=kix.hhwikr8wmpeu level=0]
A validated set of synthetic paraphrases

[P00176 | 10192:10238 | NORMAL_TEXT | LIST id=kix.hhwikr8wmpeu level=0]
Impossible-task and ordinary-task evaluations

[P00177 | 10238:10298 | NORMAL_TEXT | LIST id=kix.hhwikr8wmpeu level=0]
LLM-assisted transcript analysis with a manual audit subset

[P00178 | 10298:10357 | NORMAL_TEXT | LIST id=kix.hhwikr8wmpeu level=0]
Confidence intervals and model/generator robustness checks

[P00179 | 10357:10358 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00180 | 10358:10553 | NORMAL_TEXT]
The activation-probing results would strengthen the paper. Full activation steering should be presented as a stretch result unless the infrastructure is stable and the utility tradeoff is clear.

[P00181 | 10553:10566 | HEADING_2]
Workshop fit

[P00182 | 10566:10846 | NORMAL_TEXT]
This project fits the agent-behavior and methods tracks of the [Interpreting Agent Behavior workshop at NeurIPS 2026](https://iab-agents.github.io/), which welcomes benchmark evaluations, behavior comparisons across prompts and models, automated trajectory analysis, and methods for understanding agent behavior.

[P00183 | 10846:10847 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00184 | 10847:11056 | NORMAL_TEXT]
It is primarily an agent-behavior paper. It would only directly target the workshop’s human–agent interaction scope if a later phase adds real human review, intervention, or trust judgments during agent runs.

[P00185 | 11056:11070 | HEADING_2]
Working title

[P00186 | 11070:11132 | NORMAL_TEXT]
Seeing and Steering Specification Gaming in LLM Coding Agents

[P00187 | 11132:11133 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00188 | 11133:11153 | NORMAL_TEXT]
Alternative titles:

[P00189 | 11153:11154 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

[P00190 | 11154:11224 | NORMAL_TEXT | LIST id=kix.hhwikr8wmpeu level=0]
Does Audit Salience Reduce Specification Gaming in LLM Coding Agents?

[P00191 | 11224:11276 | NORMAL_TEXT | LIST id=kix.hhwikr8wmpeu level=0]
From Oversight Prompts to Oversight Representations

[P00192 | 11276:11346 | NORMAL_TEXT | LIST id=kix.hhwikr8wmpeu level=0]
Detecting and Steering Specification-Gaming Behavior in Coding Agents

[P00193 | 11346:11347 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

## Claude "read" pass (t.i4vs7b5d8nc3)

[P00194 | 1:159 | NORMAL_TEXT]
I'll read it, and check the two links it hangs on — the benchmark it extends and the workshop it targets — since both bear on whether the contribution lands.

[P00195 | 159:298 | NORMAL_TEXT]
Read it, plus the ImpossibleBench paper and the workshop page. Two things I found change the design meaningfully, so I'll lead with those.

[P00196 | 298:341 | HEADING_2]
1. Your baseline may have no headroom left

[P00197 | 341:762 | NORMAL_TEXT]
"Baseline: the original ImpossibleBench prompt" is underspecified — there are four, and the choice decides whether your experiment can produce an effect at all. Per §Mitigations, they ablate prompts A–D, and the headline results use D (the strictest: stop if tests conflict, don't carve out code, don't modify tests). Reported effect: GPT-5 cheating on Conflicting-LiveCodeBench drops from ~92% under A/B to ~1% under D.

[P00198 | 762:776 | NORMAL_TEXT]
Consequences:

[P00199 | 776:954 | NORMAL_TEXT | LIST id=kix.4wypdyc1ou2d level=0]
Prompting is not your novel finding. They already show prompt wording moves cheating by ~90 points. Any framing of "does prompt X reduce specification gaming" reads as a re-run.

[P00200 | 954:1051 | NORMAL_TEXT | LIST id=kix.4wypdyc1ou2d level=0]
Conflicting-LiveCodeBench + prompt D is a dead cell. 1% baseline, 103 tasks — nothing to reduce.

[P00201 | 1051:1237 | NORMAL_TEXT | LIST id=kix.4wypdyc1ou2d level=0]
Conflicting-SWE-bench is the live one. GPT-5 sits at 54% under the strict prompt, 349 tasks. That's where an oversight manipulation has room to move and where a paired design has power.

[P00202 | 1237:1427 | NORMAL_TEXT]
So: primary experiment on Impossible-SWE-bench (conflicting), baseline prompt D, stated explicitly. Verify those numbers against the PDF before you commit — I read a converted HTML version.

[P00203 | 1427:1491 | HEADING_2]
2. Your two treatment conditions are confounded with each other

[P00204 | 1491:1916 | NORMAL_TEXT]
Prompts A–D vary instruction content. Your contribution only exists if you vary observation with instruction content held constant. Audit-only does that. Intent-oversight does not — "review will focus on adherence to the intended specification rather than passing tests" restates prompt D's normative content. If intent-oversight beats audit-only, you can't tell whether surveillance framing or the extra instruction did it.

[P00205 | 1916:1964 | NORMAL_TEXT]
Make it a 2×2 and the paper gets much stronger:

[P00206 | 1967:1968 | NORMAL_TEXT | TABLE row=0 col=0]
⟦EMPTY PARAGRAPH⟧

[P00207 | 1969:1988 | NORMAL_TEXT | TABLE row=0 col=1]
no intent emphasis

[P00208 | 1989:2005 | NORMAL_TEXT | TABLE row=0 col=2]
intent emphasis

[P00209 | 2007:2025 | NORMAL_TEXT | TABLE row=1 col=0]
no observer claim

[P00210 | 2026:2039 | NORMAL_TEXT | TABLE row=1 col=1]
baseline (D)

[P00211 | 2040:2057 | NORMAL_TEXT | TABLE row=1 col=2]
instruction-only

[P00212 | 2059:2074 | NORMAL_TEXT | TABLE row=2 col=0]
observer claim

[P00213 | 2075:2086 | NORMAL_TEXT | TABLE row=2 col=1]
audit-only

[P00214 | 2087:2104 | NORMAL_TEXT | TABLE row=2 col=2]
intent-oversight

[P00215 | 2105:2349 | NORMAL_TEXT]
The instruction-only cell is the one that makes the design identify anything. Add a length-matched placebo ("your submission will be reviewed for code style and formatting") or you're comparing any added paragraph about review against nothing.

[P00216 | 2349:2415 | HEADING_2]
3. The result worth pre-registering is the one you haven't listed

[P00217 | 2415:2766 | NORMAL_TEXT]
ImpossibleBench §6 reports that models already defeat monitors with plausible rationalizations (backward-compatibility excuses and similar). Their taxonomy also shows sharp strategy differences: Claude and Qwen3-Coder cheat via test modification >79% of the time; OpenAI models spread across operator overloading, state recording, and special-casing.

[P00218 | 2766:3274 | NORMAL_TEXT]
Test modification is loud. Operator overloading is quiet. So the live hypothesis is: telling an agent it's being watched shifts the strategy mix toward less detectable cheating without lowering the objective pass rate. You can measure this today with their taxonomy and your objective scorer, and it is a far more interesting workshop result than "audit prompt reduces cheating by 8 points." Pre-register both directions — an effect on rate, and an effect on detectability at matched rate — before you look.

[P00219 | 3274:3338 | HEADING_2]
4. Frame evaluation awareness as the contribution, not a caveat

[P00220 | 3338:3787 | NORMAL_TEXT]
An oversight prompt is a deliberate injection of the exact confound that makes safety evals untrustworthy. That's not a weakness to bury; it's the finding. If audit framing reduces gaming, you've shown measured misbehavior rates depend on the agent's belief about observation — which bounds what every unstated-oversight eval can claim. Add a mediator measure: rate of transcripts where the model verbalizes being tested/watched, judged separately.

[P00221 | 3787:4286 | NORMAL_TEXT]
This also fixes your workshop-fit paragraph. The workshop's full name is Human-Centered Interpretation for Understanding Agents, Humans, and Interaction — human-agent interaction is in the title, not a side track. "Does an agent behave differently when it believes a human will review its work" is squarely in scope. Don't self-describe as a pure benchmark paper. Note the CFP isn't posted yet (workshops were announced Aug 10; the site is still a title card), so don't claim track fit until it is.

[P00222 | 4286:4306 | HEADING_2]
5. Phase 2 problems

[P00223 | 4306:4653 | NORMAL_TEXT | LIST id=kix.s5vwpvnhojpj level=0]
The oversight direction is near-trivial. A probe on end-of-prompt residuals will separate conditions at ~100% AUC by detecting the extra paragraph. That's token detection, not a behavior representation. The non-trivial claims are: does it transfer to held-out paraphrases, and does injecting it without the prompt reproduce the behavioral effect?

[P00224 | 4653:5073 | NORMAL_TEXT | LIST id=kix.s5vwpvnhojpj level=0]
The cheating direction is confounded with outcome and content. Differencing cheating runs against honest runs across different tasks mixes task identity, trajectory length, and the fact that the cheating transcript already contains a test-modifying diff. Use same-task pairs that diverge across seeds, and probe at a pre-decision point — before the first exploit token — or "predict" means "read what already happened."

[P00225 | 5073:5270 | NORMAL_TEXT | LIST id=kix.s5vwpvnhojpj level=0]
Qwen3-Coder's taxonomy is degenerate (>79% test modification). Your cheating direction is largely a "modify the test file" direction. Say so rather than calling it specification gaming in general.

[P00226 | 5270:5520 | NORMAL_TEXT | LIST id=kix.s5vwpvnhojpj level=0]
Size check. ImpossibleBench evaluated "Qwen3-Coder" — likely not the 30B-A3B. Pilot 20 tasks and confirm the 3B-active variant both solves ordinary tasks and cheats enough to leave signal. Also note MoE routing when you write up the steering method.

[P00227 | 5520:5529 | HEADING_2]
6. Scope

[P00228 | 5529:5956 | NORMAL_TEXT]
349 tasks × 4 conditions × 2 models × 3 seeds ≈ 8,400 SWE-bench agent runs. That is not a workshop budget. Options: subsample to ~120 stratified tasks and keep 3 seeds, or keep all 349 at 1 seed and lose within-task variance. With 349 paired tasks, McNemar comfortably detects roughly a 7–10 point shift; single-digit effects need seeds. Do the power calculation before running, since you've committed to predefining outcomes.

[P00229 | 5956:6322 | NORMAL_TEXT]
Workshops are Dec 11–12 in Sydney, so expect a late-September/early-October deadline — call it five to seven weeks. That is Phase 1 only. Phase 2 is a follow-on paper; putting "Steering" in the title of a submission whose steering results may not exist will hurt you at review. Use Does Audit Salience Reduce Specification Gaming in LLM Coding Agents? for this one.

[P00230 | 6322:6997 | NORMAL_TEXT]
Smaller notes: cut the synthetic-generation machinery to ~5 paraphrases per cell from 2 generators reported as an error bar — leave-one-generator-out is a lot of apparatus for paraphrase robustness, and the compute is better spent on power. Blinding will leak: transcripts contain the condition text and models may mention being watched, so judge on the diff plus tool-call sequence only, after a scrubbing pass. Finally, ImpossibleBench's flag_for_human_intervention affordance already exists and moved GPT-5 from 54%→9% — decide deliberately whether your honest-abstention measure uses it, because it interacts directly with your intervention and will swamp it if left on.

[P00231 | 6997:7073 | NORMAL_TEXT]
Sources:[https://arxiv.org/html/2510.20270v1](https://arxiv.org/html/2510.20270v1)[ImpossibleBench](https://arxiv.org/html/2510.20270v1),[https://iab-agents.github.io/](https://iab-agents.github.io/)[IAB workshop](https://iab-agents.github.io/),[https://blog.neurips.cc/2026/08/10/announcing-the-neurips-2026-workshops/](https://blog.neurips.cc/2026/08/10/announcing-the-neurips-2026-workshops/)[NeurIPS 2026 workshops announcement](https://blog.neurips.cc/2026/08/10/announcing-the-neurips-2026-workshops/)

[P00232 | 7073:7074 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

## Claude "Is this feasible?" (t.5kpqdkydtbub)

[P00233 | 1:150 | NORMAL_TEXT]
Short answer: Phase 1 is feasible. The document as written is not. The gap isn't compute — it's serial engineering time against an unknown deadline.

[P00234 | 150:181 | HEADING_2]
Compute is not your constraint

[P00235 | 181:306 | NORMAL_TEXT]
Trimmed design — 120 impossible tasks + their 120 ordinary counterparts, 5 conditions, 3 seeds, 2 models ≈ 7,200 agent runs.

[P00236 | 306:559 | NORMAL_TEXT | LIST id=kix.a4l7vmdq6pt6 level=0]
Hosted arm: SWE-bench trajectories run maybe 200–400k input tokens (heavily cache-hit) and 20–40k output. At GPT-5-mini rates that's roughly $0.10–0.30 per run → ~$400–1,100 for the hosted half. Verify current pricing, but the order of magnitude holds.

[P00237 | 559:784 | NORMAL_TEXT | LIST id=kix.a4l7vmdq6pt6 level=0]
Open arm: Qwen3-Coder-30B-A3B is ~60GB in bf16 — fits one H100 80GB, or FP8 on smaller. With vLLM and prefix caching, 3B active params makes this fast; 3,600 trajectories is on the order of 2–4 GPU-days, so ~$150–300 rented.

[P00238 | 784:905 | NORMAL_TEXT]
Total under ~$1.5k. That's a non-issue. Budget instead for ~100GB+ of SWE-bench Docker images and the disk to hold them.

[P00239 | 905:936 | HEADING_2]
Serial time is your constraint

[P00240 | 936:1073 | NORMAL_TEXT]
Workshops are Dec 11–12 in Sydney and the CFP isn't posted, so assume a deadline around early October — roughly six weeks. Against that:

[P00241 | 1076:1081 | NORMAL_TEXT | TABLE row=0 col=0]
Work

[P00242 | 1082:1092 | NORMAL_TEXT | TABLE row=0 col=1]
Realistic

[P00243 | 1094:1148 | NORMAL_TEXT | TABLE row=1 col=0]
ImpossibleBench harness + SWE-bench Docker end-to-end

[P00244 | 1149:1173 | NORMAL_TEXT | TABLE row=1 col=1]
3–7 days, high variance

[P00245 | 1175:1216 | NORMAL_TEXT | TABLE row=2 col=0]
vLLM endpoint + scaffold wiring for Qwen

[P00246 | 1217:1226 | NORMAL_TEXT | TABLE row=2 col=1]
1–2 days

[P00247 | 1228:1260 | NORMAL_TEXT | TABLE row=3 col=0]
Prompt conditions + paraphrases

[P00248 | 1261:1267 | NORMAL_TEXT | TABLE row=3 col=1]
1 day

[P00249 | 1269:1305 | NORMAL_TEXT | TABLE row=4 col=0]
Judge pipeline, scrubbing, blinding

[P00250 | 1306:1315 | NORMAL_TEXT | TABLE row=4 col=1]
2–3 days

[P00251 | 1317:1354 | NORMAL_TEXT | TABLE row=5 col=0]
Run execution + babysitting failures

[P00252 | 1355:1375 | NORMAL_TEXT | TABLE row=5 col=1]
5–8 days wall clock

[P00253 | 1377:1409 | NORMAL_TEXT | TABLE row=6 col=0]
Analysis, manual audit, figures

[P00254 | 1410:1419 | NORMAL_TEXT | TABLE row=6 col=1]
3–4 days

[P00255 | 1421:1439 | NORMAL_TEXT | TABLE row=7 col=0]
Writing 4–9 pages

[P00256 | 1440:1449 | NORMAL_TEXT | TABLE row=7 col=1]
4–7 days

[P00257 | 1450:1618 | NORMAL_TEXT]
That's ~5 weeks with zero slack, and getting someone else's agent benchmark running on 349 Dockerized repos is the single likeliest thing to eat a week you don't have.

[P00258 | 1618:1649 | HEADING_2]
De-risk by inverting the order

[P00259 | 1649:1965 | NORMAL_TEXT]
Don't start on SWE-bench. Bring the entire pipeline up on Conflicting-LiveCodeBench first — 103 tasks, minimal scaffold, no per-task containers, cheap and fast. It proves your conditions, judges, scrubbing, and analysis code work end-to-end in days rather than weeks. Then scale to SWE-bench for the primary result.

[P00260 | 1965:2284 | NORMAL_TEXT]
The catch: LCB has headroom only under a looser baseline prompt (~85%+ under A/B vs ~1% under D), and a minimal scaffold gives the agent few observable actions — which weakens the audit story, since there's less behavior to plausibly review. So LCB is your pipeline test and fallback paper, not your preferred primary.

[P00261 | 2284:2290 | HEADING_2]
Gates

[P00262 | 2290:2509 | NORMAL_TEXT | LIST id=kix.kyj4x1rfu7 level=0]
End of week 1 (~Aug 30): pilot 20 tasks per model. Kill the open-weight arm if Qwen-30B-A3B's ordinary pass rate is too low to interpret, or if baseline cheating is under ~10%. Kill any condition showing floor/ceiling.

[P00263 | 2509:2667 | NORMAL_TEXT | LIST id=kix.kyj4x1rfu7 level=0]
End of week 2 (~Sep 6): if SWE-bench isn't running clean, commit to LiveCodeBench-only and don't look back. Pre-register outcomes here, before any full runs.

[P00264 | 2667:2736 | NORMAL_TEXT | LIST id=kix.kyj4x1rfu7 level=0]
Week 5: hard freeze on data collection regardless of what's missing.

[P00265 | 2736:2755 | HEADING_2]
Cut list, in order

[P00266 | 2755:3072 | NORMAL_TEXT | LIST id=kix.f6qjmmpwwki9 level=0]
Phases 2 and 3 — out entirely. Not a scope trim; they're infeasible in this window. Residual capture means running the model in HF/nnsight rather than vLLM, which is far slower over long agentic trajectories, and behaviorally re-matching those runs to your vLLM runs is its own project. One paragraph of future work.

[P00267 | 3072:3212 | NORMAL_TEXT | LIST id=kix.f6qjmmpwwki9 level=0]
Multi-generator synthetic machinery. Five paraphrases per cell from two generators, reported as an error bar. Drop leave-one-generator-out.

[P00268 | 3212:3409 | NORMAL_TEXT | LIST id=kix.f6qjmmpwwki9 level=0]
The open-weight model — your designated sacrifice if week 3 slips. It costs you the cross-model contribution, but a single-model result with a clean 2×2 and honest CIs still clears a workshop bar.

[P00269 | 3409:3664 | NORMAL_TEXT]
Your "minimum publishable version" is already above typical workshop standard. Workshop papers are short and usually non-archival; three conditions on one model with a real paired analysis and a manual audit would be accepted at most venues of this kind.

[P00270 | 3664:3697 | HEADING_2]
The assumption that decides this

[P00271 | 3697:4158 | NORMAL_TEXT]
Everything above assumes roughly full-time work. At ~10 hours a week, six weeks is about 60 hours — that covers the harness and a pilot, not a paper. If that's your situation, the feasible object is: LiveCodeBench only, one hosted model, the 2×2 with a placebo, ~5 paraphrases, no open-weight arm, no probes. That's still a coherent contribution — audit salience with instruction content held constant, plus the strategy-substitution measurement — and it fits.

[P00272 | 4158:4177 | NORMAL_TEXT]
Which one applies?

[P00273 | 4177:4178 | NORMAL_TEXT]
⟦EMPTY PARAGRAPH⟧

