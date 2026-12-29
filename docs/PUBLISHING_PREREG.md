# Pre-registration: publishing study (frontier models, mixed-lab teams, measurement tool)

Registered 18 November 2026, before any frontier-model session, reference sample or judge call.
Later changes are added as dated amendments at the end and never edit the text above them.

Working title of the paper: **MACS: Measuring Creative Exploration in Code Generation from Traces,
with Frontier and Multi-Agent Evidence.**

## 0. Relation to the university submission

The university submission (tag `dissertation-submission-v1.0`) is frozen and is not changed by this
study. This study runs on the `publishing` branch. It reuses the eight open-model results of the
submission unchanged (12,909 sessions) and adds new data from hosted frontier models.

**No human participants.** This study collects no data from people and uses none: the human rating
study of the submission is not part of it. All judgements other than the automatic measures come
from AI models.

## 1. Questions

- **P1 Measurement tool.** Does the trace-based instrument (solution families, model-relative
  novelty, correct-and-novel rate) give consistent conclusions on frontier models, and does a
  shared fixed reference rank models and conditions consistently with each model's own reference?
- **P2 Frontier replication.** On frontier models, does a studio explore more distinct and more
  correct-and-novel solutions than a tutor, and does the advantage survive the compute-matched (S)
  and prompt-matched (P) baselines?
- **P3 Facilitator.** Does the convergence-detecting Facilitator add solution families where ideas
  can converge (E versus E-minus) on frontier models?
- **P4 Mixed-lab teams.** Does a studio whose roles are played by models from different labs explore
  more than single-lab studios?
- **P5 Exploration economics.** What do tokens and US dollars buy in new correct solution families
  for sampling, one diversity prompt, single-lab studios, mixed-lab studios and thinking mode?
- **P6 AI judges.** How position-consistent are frontier AI judges when asked which of two correct
  solutions is more original or more creative, how far do they agree with each other, and how far
  with the automatic novelty measure?
- **P7 Diversity across size, generation and lab.** How do families and the correct-and-novel rate
  vary across the 12 models (Qwen3.5 9B, 27B, 122B; Gemma 3 versus Gemma 4; open versus frontier),
  as a check for diversity collapse?

## 2. Models

| Profile | Model | Lab | Price per 1M tokens (in / out, USD) |
|---|---|---|---|
| `fable52` | Claude Fable 5.2 | Anthropic | 8.00 / 40.00 |
| `gpt61_sol` | GPT-6.1 Sol | OpenAI | 2.00 / 10.00 |
| `gemini4_carbon` | Gemini 4 Carbon | Google | 2.00 / 10.00 (4 / 20 from 1 Dec 2026) |
| `deepseek_v4_pro` | DeepSeek V4-Pro (1.6T total, 49B active, open weights) | DeepSeek | 1.32 / 3.96 |

Prices are from public price lists on 18 November 2026 and are checked against each provider's page
before the first run. GPT-6 Astra ($10 / $50) is not used because the full design on it would exceed
the budget; GPT-6.1 Sol is OpenAI's current mid-tier flagship. Model ids are confirmed with
`scripts/check_providers.py`; the served model id returned by the API is recorded in every cache entry.

Settings, as for the open models: agent temperature 0.7, maximum 2,048 output tokens per call,
**thinking or reasoning off** for the main runs (no thinking parameter for Anthropic; the lowest
reasoning setting the OpenAI and Google endpoints accept, recorded in the profile). The orchestrator,
prompts, token ceiling (40,000), sandbox limits and analysis code are unchanged from the submission.

## 3. Design

### 3.1 Main frontier design (each of the four models)

Conditions, all with six simulated learners so that every comparison is like for like:

| Condition | Solver |
|---|---|
| C | tutor |
| D | studio with Facilitator, Innovator told to differ |
| E, E-minus | studio with a neutral Innovator, Facilitator on and off |
| S | tutor resampled to the studio's token budget (17,000 tokens) |
| P | one prompt for five different approaches |

Tasks: the same 27 tasks (24 main, 3 EvoEval contamination tasks). Seeds: 1, 2, 3.
6 conditions × 27 tasks × 3 seeds = **486 sessions per model**, 1,944 in total.

Conditions A, B, C4, D4 and D-minus are not run on frontier models: the learner factor made no
difference on any of the eight open models, and the Facilitator ablation in the told-to-differ studio
was idle on all eight.

**Run order.** Seed 1 for every task and condition, then seed 2, then seed 3, so that if a spending
cap is reached the completed data stay balanced across conditions. Gemini 4 Carbon runs first, before
its price change on 1 December 2026.

### 3.2 References

For every task and frontier model, 100 solutions from a plain tutor at temperature 0.7, with seeds
that never overlap session seeds, frozen before that model's sessions are analysed. Batch APIs are
used where the provider offers them (each sample is independent).

### 3.3 Mixed-lab studio

Condition D with roles assigned across labs: Innovator Claude Fable 5.2, Engineer GPT-6.1 Sol,
Critic Gemini 4 Carbon, simulated learners DeepSeek V4-Pro. The Verifier runs code and the Facilitator
uses UniXcoder, as before. 27 tasks × 3 seeds = 81 sessions. Novelty is scored against each of the
four single-model references and against the shared reference (3.6); the primary comparison uses
the shared reference.

### 3.4 Thinking subset

DeepSeek V4-Pro with thinking on, conditions C and D, 27 tasks × 3 seeds = 162 sessions, scored
against the DeepSeek V4-Pro reference (thinking off).

### 3.5 AI judges

Claude Fable 5.2, GPT-6.1 Sol and Gemini 4 Carbon answer the same 60 pairs of correct solutions used
in the submission (which takes the more original approach, which is the more creative solution),
each pair in both orders (A and B swapped), at temperature 0. A choice counts only when both orders
agree. The pairs are code only; no human answers are used or shown.

### 3.6 Shared fixed reference

For each task, the shared reference is the union of the eight open models' frozen reference sets
(up to 800 solutions per task), fixed on 18 November 2026 before any frontier output exists. Novelty
against the shared reference measures how unusual a solution is relative to ordinary output across
many models, alongside the model-relative novelty of the main analysis.

## 4. Outcomes

As in the submission: matched solution families (primary diversity outcome), mean novelty, the
correct-and-novel rate (primary creativity outcome), pass rate of proposals on held-out tests, and
tokens. New for this study:

- **Cost per session** in US dollars, from the recorded token counts and the prices in section 2.
- **Cost per new correct family**: session cost divided by the number of distinct solution families
  among the session's correct proposals (sessions with none are reported separately).
- **Judge measures**: share of position-consistent pairs per judge, Fleiss' kappa across the three
  judges on pairs all three answered consistently, Spearman rho between each judge's choices and the
  automatic novelty difference.
- **Reference agreement**: Spearman rho between model and condition rankings under the shared and the
  own reference.

## 5. Hypotheses and analysis

Per model, the same linear mixed-effects model and contrasts as the submission, on the 24 main tasks.
Primary contrasts, Holm-corrected as one family of seven per model:

| Contrast | Outcome | Hypothesis |
|---|---|---|
| D - C | matched families | H1: positive |
| D - C | correct-and-novel rate | H2: positive |
| D - S | matched families | H3: positive (not a compute effect) |
| D - S | correct-and-novel rate | H4: positive |
| D - P | matched families | H5: no difference expected (two-sided test, reported with its CI) |
| D - P | correct-and-novel rate | H6: no difference expected (two-sided) |
| E - E-minus | matched families | H7: positive |

Across models: DerSimonian and Laird random-effects meta-analysis, reported over the four frontier
models and over all twelve models, with I² and the number of models agreeing in direction. The
contamination tasks are analysed separately, as before.

Secondary, unadjusted: mixed-lab D minus the mean of the four single-lab D conditions on matched
families and the correct-and-novel rate (H8: positive), with each single-lab difference reported;
thinking on minus off for DeepSeek V4-Pro on C and D; cost per new correct family by condition and
model; judge measures (no hypothesis on their size; consistency and agreement are reported as
measured); reference agreement (H9: Spearman rho at least 0.7 between rankings under the shared and
own references); P7 is descriptive.

## 6. Measurement tool

The pipeline is released as a package interface that scores any set of solutions to a task, with or
without a trace: families, novelty against an own or shared reference, and the correct-and-novel
rate. It is demonstrated on the twelve models. Its use as a training-data filter or reward signal is
shown as an interface with an example only; no model is trained in this study.

## 7. Budget and stopping

Spending caps are enforced by the client before every paid call (`budget_usd` per profile and
overall, recorded in `data/costs/ledger.jsonl`): Claude Fable 5.2 $180 (about $120 from existing
API credit), GPT-6.1 Sol $50, Gemini 4 Carbon $50, DeepSeek V4-Pro $35, overall $320. Planned spend
is about $300. Every profile first passes `scripts/check_providers.py` and a 10-session test run
(seed 1, five tasks, conditions C and D) whose cost is used to check this estimate before the full
run. If a cap is reached, the run stops; the completed seeds are analysed and the shortfall is
reported. Sessions that end without a `completed` or `stopped` record are rerun and never analysed.

## 8. What would change the plan

A provider that rejects the shared settings (temperature, maximum tokens, thinking off) is run with
the nearest accepted setting, recorded as an amendment before its sessions are analysed. A model that
cannot produce scoreable code in a condition (as P on Granite 4.2 in the submission) is reported as a
format failure, not dropped silently.

## Amendments

- _2026-11-18_ (before any frontier call): **the same models may be reached through cloud
  platforms.** To use student and new-account credits, Claude Fable 5.2 may run on Amazon Bedrock and
  GPT-6.1 Sol on Azure OpenAI as well as through the labs' own APIs. The model, settings, prompts and
  analysis are unchanged; a model keeps one name in the results whichever platform served a session,
  and the platform is recorded in every trace header and cache entry (`provider`). If a platform
  serves a different model version from the lab's own API, that platform is not used for this study.
  Caps: Bedrock $100 (AWS credit, $200 once the AWS activities are done), Azure $95 (inside the $100
  student credit). Fable 5.2 references are built through the Anthropic batch API.
- _2026-11-18_ (before any frontier call): **the OpenAI model is GPT-6.2 Sol, and GPT-6.2 Astra is
  the OpenAI judge.** OpenAI released GPT-6.2 Sol and GPT-6.2 Astra on 17 November 2026. GPT-6.2 Sol
  replaces GPT-6.1 Sol in every part of the design (main design, references, mixed-lab Engineer) at
  the same price ($2 / $10 per million tokens). GPT-6.2 Astra ($8 / $40), OpenAI's highest model,
  replaces GPT-6.1 Sol as the OpenAI judge in section 3.5 only; its cost there is a few dollars. Azure
  OpenAI is not used: the student subscription has no quota for either model and both quota requests
  were declined. Both models run on OpenAI's own API with the organisation opted in to OpenAI's
  traffic-sharing programme, which gives a free daily token allowance; the prompts are benchmark
  tasks and model outputs only, with no personal data. Calls beyond the allowance use OpenAI's flex
  service tier (the same model at half price, slower). The service tier and the free allowance
  change the price, not the request, so they are not part of the cache key and do not change any
  sample. Cap for the OpenAI profiles: $55.
- _2026-11-18_ (provider check, before any study call): **GPT-6.2 settings the API rejects.** GPT-6.2
  Sol does not offer the flex service tier, so calls beyond the free daily allowance are paid at the
  normal price. GPT-6.2 Sol and GPT-6.2 Astra accept only their default temperature (1). As section 8
  provides, GPT-6.2 Sol runs every part of the design at temperature 1 instead of 0.7 (its references
  included, so its novelty is still measured against its own output at the same setting), and
  GPT-6.2 Astra judges at temperature 1 instead of 0. Judge choices still count only when both orders
  of a pair agree, so position consistency is measured exactly as for the other judges. Comparisons
  of GPT-6.2 Sol with other models report this difference in sampling temperature.
- _2026-11-18_ (provider check, before any study call): **Claude Fable 5.2 accepts no temperature
  setting** (the API answers that temperature is deprecated for this model). As section 8 provides,
  it runs at its default sampling (temperature 1), as GPT-6.2 Sol does, in every part of the design,
  its references included. Two of the four frontier models (Claude Fable 5.2 and GPT-6.2 Sol) therefore
  run at temperature 1, and Gemini 4 Carbon and DeepSeek V4-Pro at 0.7 unless their checks show
  otherwise. Every comparison across models reports the setting each model ran at.
- _2026-11-18_ (before any Gemini call): **Gemini 4 Carbon may run on Google Cloud Vertex AI.** The
  Gemini API in Google AI Studio accepts only its own prepaid credit, so Gemini 4 Carbon is also
  reached through Vertex AI (profile `gemini4_carbon_vertex`), where the Google Cloud credit applies.
  The model, settings, prompts and analysis are unchanged, the model keeps one name in the results,
  and the platform is recorded in every trace header and cache entry, as for the other platforms in
  the first amendment.
- _2026-11-18_ (provider check, before any study call): **Gemini 4 Carbon cannot switch thinking off.**
  As section 2 provides, it runs at the lowest thinking level its API accepts (Low). Its thinking
  tokens are billed as output, so they are counted in its token and cost figures and towards the
  session token ceiling. The share of thinking tokens is reported, so that a session that stops at
  the ceiling earlier because of them can be identified.
- _2026-11-18_ (after the 10-session test runs, before any analysis): **spending caps from the measured
  cost.** The Claude Fable 5.2 test run cost $0.20 per tutor session and $0.84 per studio session, so
  the full Fable design costs about $250 plus about $28 for its references, more than the $180
  planned. The Fable cap is raised to $270 and the overall cap to $480. The extra spend is covered by
  API and cloud credit (Anthropic credit arriving on 23 November and 23 December, Google Cloud credit
  for Gemini), so Fable sessions are run as each credit arrives, seed by seed as section 3.1 orders.
  No session data had been analysed when this was decided.
- _2026-11-21_ (before any Gemini session or reference): **the Google model is Gemini 4 Argon.** On
  Vertex AI, Gemini 4 Carbon is served only from the global endpoint, and for this account it refused
  nearly every request with "Resource exhausted" (no successful call in 42 minutes of a 4-worker test,
  1 of 4 single requests in a direct check). Through Google AI Studio it needs prepaid credit beyond
  the study budget. Gemini 4 Argon, Google's previous frontier model (generally available), answered
  every request in the same check and replaces Gemini 4 Carbon everywhere: main design, references,
  mixed-lab Critic and AI judge. Settings are unchanged (temperature 0.7, lowest thinking level, Low).
  It runs on the Google Cloud credit. The price change of 1 December 2026 applied to Carbon and no
  longer sets the run order.
- _2026-11-21_ (before any Gemini or DeepSeek call in the study): **three frontier labs, and the
  newest DeepSeek model.** Gemini is not part of the study. On Vertex AI the account got only brief
  bursts of capacity for Gemini 4 Carbon and Gemini 4 Argon: single requests passed, but every
  10-session test stopped at the first tutor call after up to 60 refused retries. Google AI Studio
  needs prepaid credit beyond the study budget. The frontier models are therefore Claude Fable 5.2
  (Anthropic, the main frontier model), GPT-6.2 Sol (OpenAI) and DeepSeek V4.1 Flash, update 1017
  (DeepSeek, API name deepseek-flash). V4.1 Flash replaces V4-Pro: it is DeepSeek's newest model
  (V4.1 Flash released 10 September 2026, update 17 October 2026, after V4-Pro's general
  availability on 13 August 2026) and the API's recommended default, at $0.30 / $1.20 per million
  tokens (peak). It plays every DeepSeek part of the design: main design, references, thinking
  subset, mixed-lab Critic and learners, and AI judge. The mixed-lab studio now spans three labs:
  Innovator Claude Fable 5.2, Engineer GPT-6.2 Sol, Critic and learners DeepSeek V4.1 Flash. The
  cross-model meta-analysis covers three frontier models and, with the open models, eleven models.
- _2026-11-22_ (before any Gemini 3.8 Flash session or reference): **Gemini returns as a fourth
  frontier lab, with Gemini 3.8 Flash.** A capacity check on Vertex AI (tutor-sized requests, no
  retries) gave Gemini 4 Carbon 0 of 8, Gemini 4 Argon 0 of 8, Gemini 4 Hydrogen 0 of 8 and Gemini 4
  Neon 6 of 8 then 0 of 12, while Gemini 3.8 Flash, a generally available model, answered 20 of 20.
  Gemini 3.8 Flash is added to the main design and gets its own references. Settings are the same as
  for the other hosted models: temperature 0.7, lowest thinking level (Low), 2,048-token ceiling. It
  runs on the Google Cloud credit ($0.75 / $3.75 per million tokens). It is reported as a released
  model a generation behind Google's newest, not as Google's frontier model. The mixed-lab studio and
  the AI judges are unchanged (three labs). The cross-model meta-analysis covers four hosted models
  and, with the open models, twelve models. If the full Gemini design cannot be completed, the
  sessions that were run are reported and Gemini is left out of the meta-analysis.
- _2026-11-28_ (before any mixed-lab session): **the mixed-lab Critic is Gemini 3.8 Flash.** With
  Gemini back as the Google model (amendment of 2026-11-22), the mixed-lab studio returns to one lab
  per role, as registered in section 3.3: Innovator Claude Fable 5.2 (Anthropic), Engineer GPT-6.2 Sol
  (OpenAI), Critic Gemini 3.8 Flash (Google), simulated learners DeepSeek V4.1 Flash (DeepSeek). The
  Critic runs with the same settings as in Gemini's main design. The comparison in section 5 is
  mixed-lab D minus the mean of the four single-lab D conditions, all four of which are in the
  design. The AI judges are unchanged.
- _2026-11-28_ (after the first DeepSeek run, before any DeepSeek analysis): **DeepSeek V4.1 Flash
  thinks by default, so the first run is the thinking subset and the main design is rerun with
  thinking off.** The DeepSeek API enables thinking (high effort) unless a request switches it off,
  and ignores temperature while thinking. The profile sent no thinking switch, so the references and
  all 486 main-design sessions run on 28 November used thinking on, against section 2 (thinking off
  for the main runs). This was found the same evening with a two-request check (reasoning tokens
  returned by default, none with `thinking: disabled`), before any DeepSeek session was scored or
  analysed. Correction: (i) the main design and its references are rerun with thinking switched off
  (profile `deepseek_v41_flash`, model name `deepseek-v4.1-flash-1017-nothink`), and these are the
  DeepSeek results for P2, P3 and the meta-analysis; (ii) the first run's C and D sessions (162,
  model name `deepseek-v4.1-flash-1017`, profile `deepseek_v41_flash_thinking`) are the thinking
  subset of section 3.4, scored against the thinking-off reference as registered; its other
  conditions (E, E-minus, S, P) and its own reference are reported as exploratory only. The
  mixed-lab learners and the DeepSeek judge use thinking off. Nothing else changes.
- _2026-11-30_ (after the registered thinking comparison was computed, before this run): **exploratory
  thinking run with a larger output limit.** In the registered thinking subset (section 3.4, 2,048
  output tokens per call, reasoning counted towards the limit) DeepSeek V4.1 Flash with thinking on
  often used the whole limit on reasoning: about one call in five stopped for length with no answer,
  13 of 81 tutor and 9 of 81 studio sessions produced no usable solution, and studio families fell
  from 5.30 to 3.41. The registered result stands and is reported first. To separate "thinking
  explores less" from "thinking is cut short", conditions C and D are run once more with thinking on
  and 8,192 output tokens per call (profile `deepseek_v41_flash_thinking_8k`, model name
  `deepseek-v4.1-flash-1017-think8k`), 27 tasks × 3 seeds = 162 sessions, same session ceiling
  (40,000 tokens), scored against the thinking-off reference. This run is exploratory and is labelled
  as such; it does not replace the registered comparison.
- _2026-12-23_ (after the registered Fable 5.2 results were computed, before this run): **exploratory
  one-prompt run for Claude Fable 5.2 with a larger output limit.** In the registered design (2,048
  output tokens per call, thinking counted towards the limit) Claude Fable 5.2 used the whole limit
  without writing an answer in 48 of 81 one-prompt (P) sessions, so its P result (0.89 families)
  measures the limit rather than the method. The registered result stands and is reported first. To
  give P a fair test on Fable, condition P is run once more with 8,192 output tokens per call (profile
  `fable52_p8k`, model name `claude-fable-5-2-p8k`), 27 tasks x 3 seeds = 81 sessions, same session
  ceiling (40,000 tokens), scored against the registered Fable 5.2 reference. Cap $35, inside the
  Fable budget. This run is exploratory and is labelled as such; it does not replace the registered
  comparison.
- _2026-12-25_ (before any mixed-lab session completed): **the mixed-lab Critic reaches Gemini 3.8 Flash
  through the Gemini API.** The Google Cloud trial that paid for Vertex AI ended, and reactivating the
  project needs a prepayment far above the Critic's expected cost (about $2). Under the 18 November
  amendment (the same model may be reached through another platform), the Critic uses Gemini 3.8 Flash
  through the Gemini API free tier (profile `gemini38_flash_studio`): same model, model name, prompts,
  temperature (0.7) and output limit (2,048 tokens), with thinking at its low level (`reasoning_effort:
  low`, the Gemini API's equivalent of `thinkingLevel: LOW`). The platform is recorded in every trace
  header. Free-tier prompts may be used by Google to improve its models; the prompts are benchmark tasks
  and model outputs only, with no personal data. The run is restarted automatically after rate limits
  (`scripts/run_until_done.py`). Nothing else changes.
- _2026-12-26_ (after a first judge attempt, before any judge result was analysed): **judges get room
  to answer.** The judge code kept the submission's 60-token output limit, written for a small local
  model. Claude Fable 5.2 spent it on reasoning and returned no letter in 100 of 120 answers, and
  GPT-6.2 Astra was refused by its API for the same reason. All judges therefore answer with 2,048
  output tokens per call, and the answer is read from the first non-empty line. The prompt, the 60
  pairs, both orders and the rule that a choice counts only when both orders agree are unchanged.
  Every judge, the DeepSeek judge included, is run again with the new limit, and only those runs are
  analysed.
- _2026-12-27_ (17 of 81 mixed-lab sessions done): **the Critic reaches Gemini 3.8 Flash through
  OpenRouter.** The Gemini API free tier allowed about seven sessions on one day and none on the next,
  so it cannot finish the run. The Critic (and the Gemini judge) now use Gemini 3.8 Flash through
  OpenRouter with prepaid credit (profile `gemini38_flash_openrouter`), routed only to Google's own
  servers (Vertex AI first, Google AI Studio if Vertex is unavailable), with the same model, model
  name, prompts, temperature, output limit and low thinking level (`reasoning.effort: low`). The 17
  sessions already done are kept: the platform is recorded in every trace header, and the model is
  the same. Cap $4.50. Nothing else changes.
- _2026-12-28_ (after all registered runs and analyses were complete, and after an internal
  referee-style review of the results): **three more tutor seeds on the four hosted models.** The
  matched family comparison uses m, the smallest number of solutions any condition has for a task. With
  three seeds the hosted tutor gives m = 3, so the comparison sits near its ceiling. Condition C is run
  again with seeds 4 to 6 on all 27 tasks for Claude Fable 5.2 (`fable52`), GPT-6.2 Sol
  (`gpt62_sol_free`), Gemini 3.8 Flash and DeepSeek V4.1 Flash with thinking off (`deepseek_v41_flash`),
  so that the hosted tutor has six seeds like the open models. Gemini 3.8 Flash is reached through
  OpenRouter (`gemini38_flash_openrouter`, Google servers only, low thinking level) because the Vertex
  AI project used for its first three seeds is closed; the model, model name, prompts, temperature and
  output limit are unchanged and the platform is recorded in every trace header. Expected cost about
  $15. The results are reported as an addition made after the data were seen, beside the registered
  three-seed results.
- _2026-12-28_ (same review, with the registered results already seen): **corrected measures,
  reported beside the registered ones.** The review found that (i) revisions were counted as new
  solutions, (ii) AST features were standardised within each session, so two programs differing in a
  few counts were split into separate families, (iii) the line count made longer code look different,
  and (iv) most reference sets are largely duplicates after normalisation, so the novelty percentile
  mostly marks answers that differ from the modal one. The corrected analysis
  (`scripts/reanalysis_v3.py`) counts one solution per proposal, drops the line count and log-transforms
  counts, fixes the scaling once per task, sweeps the clustering threshold (2, 3, 4, 6) with a null
  check on each model's ordinary output, scores novelty against the unique reference solutions, and
  adds correct families per 1,000 tokens as the test of the compute claim. Because these changes were
  made after the results were seen, the paper reports both the registered and the corrected measures.
- _2026-12-28_ (same review, results seen): **algorithm-family labels.** On a controlled benchmark of
  56 hand-written, tested implementations of 8 tasks (2 to 4 pre-registered families each) and three
  automatic meaning-preserving rewrites of each (`bench/solutions.py`, `scripts/rewrite_benchmark.py`),
  the registered AST family measure never kept a solution and its rewrite together and reached an
  adjusted Rand index of 0.28 against the known families; the corrected measure reached at most 0.42.
  The AST measure therefore counts structural variants, not algorithms. As an added outcome, every
  distinct solution (28,565 across all models and tasks) is assigned by an AI labeller to one of its
  task's pre-registered `known_families` (written before any model output) or to "none of these"
  (`scripts/label_algorithms.py`): DeepSeek V4.1 Flash with thinking off labels every item; Gemini
  3.8 Flash and GPT-6.2 Sol label the 224 benchmark items and a random sample of 1,500 for agreement.
  Each labeller's accuracy on the benchmark is reported, and the same model families are also
  subjects of the study, which is disclosed. Algorithm families per session and at matched m are then
  computed from these labels. Expected cost about $10.
