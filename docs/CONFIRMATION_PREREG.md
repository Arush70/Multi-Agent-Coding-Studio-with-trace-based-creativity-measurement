# Confirmation study: pre-registration

Registered 2026-12-29, before any model was run on the confirmation tasks. This document is committed
to the repository before the first confirmation session, and its commit time is the registration time.
It confirms the exploratory algorithm-family analysis of the main study (amendments of 2026-12-28) on
tasks that the main study never used.

## 1. Why

The algorithm-family outcome, its validation benchmark and its statistics were added after the
registered results of the main study were known (internal referee-style review, rounds 1 and 2). All
results on that outcome are therefore exploratory. This study fixes the outcome, the analysis and the
predictions in advance and tests them on new tasks.

## 2. Tasks

Ten new tasks in `tasks/tier4/` (task set `confirm`), written for this study on 2026-12-29: greatest
common divisor, maximum subarray sum, k-th largest element, count inversions, longest common prefix,
two sum (indices), integer square root, balanced brackets, majority element and anagram test. Each has
three or four algorithm families (`known_families`, with a one-line description), one or two public
tests and five to seven held-out tests. The families were written before any model output on these
tasks existed and will not be edited.

## 3. Design

Conditions C, D, D_minus, E, E_minus, S and P, all with six simulated learners, as in the main study,
plus two new controls that separate memory from the instruction to differ:

- E_hist: studio whose Innovator sees the strategies proposed so far but is not told to differ
  (prompt `innovator_history`), Facilitator off.
- P_same: one prompt asking for five approaches without asking them to differ (prompt
  `single_prompt_same`).

and three Facilitator controls in the neutral studio, to test whether detecting convergence matters or
only the extra instruction:

- E_rand: the Facilitator intervenes at random, at the main study's per-slot rate in the neutral studio
  (0.694 interventions per session over two slots, p = 0.347 per slot, seeded per session).
- E_fixed: it intervenes once, after the third proposal.
- E_always: it intervenes after every proposal from the third onward.

Twelve conditions on the 10 tasks with seeds 1 to 6 (720 sessions per model), with the main study's
prompts, settings and code (orchestrator 0.4.0 with the two conditions added). The confirmation tasks
have no reference sets, so the Facilitator uses the default threshold (tau_source
`default:no_reference`, recorded in every trace). S keeps the main study's fixed 17,000-token budget
and is called the fixed-budget baseline.

Models: Qwen3.5-27B and Gemma 3 12B (open weights, ISCA cluster, Ollama, pinned revisions), DeepSeek
V4.1 Flash with thinking off (DeepSeek API) and Gemini 3.8 Flash (OpenRouter, Google servers only, low
thinking level). If a model cannot be run, it is dropped and this is reported; no model is added.

## 4. Outcome

Every proposal in its last revised version is one solution. Distinct normalised solutions are labelled
by DeepSeek V4.1 Flash (primary) and Gemini 3.8 Flash (secondary) with `scripts/label_algorithms.py`
as of this commit, choosing one of the task's families or "none of these".

Primary outcome: algorithm families among correct solutions at a matched number of correct solutions
per task (rarefaction to the smallest number of correct solutions in any condition, mean over 200
draws), with "none of these" removed. A task enters a contrast only if both conditions have at least
two correct labelled solutions.

Secondary: the same with "none of these" counted as one family, families per session, coverage at a
matched number of solutions, correct families per 1,000 tokens, and every contrast under the
secondary labeller and under agreement of both labellers.

## 5. Predictions and test

Per model, task-level differences with 95% CIs from 2,000 bootstrap resamples of tasks; pooled over the
models with a Hartung-Knapp random-effects model. Six primary contrasts, Holm-corrected as one family
on the pooled estimates:

| Contrast | Prediction |
|---|---|
| D - C | positive |
| D - S | positive |
| D - P | negative (the single prompt finds more) |
| E - E_minus | positive (Facilitator in the neutral studio) |
| D_minus - E_hist | positive (instruction to differ, with memory held constant) |
| P - P_same | positive (instruction to differ inside one prompt) |

Secondary, unadjusted: E - E_rand, E - E_fixed and E - E_always (convergence detection against random,
fixed and constant intervention; detection is supported only if E beats E_rand), E_hist - E_minus (seeing earlier strategies, no instruction), P_same - C (asking for
several answers at once, no instruction), D_minus - E_minus (the main study's confounded contrast).

A prediction is confirmed if the Holm-adjusted pooled test is significant in the predicted direction.
Every contrast is reported with its interval whatever the outcome, and the number of models whose own
interval excludes zero is given.

## 6. What would change the plan

Only an operational failure (a model or provider unavailable, a spending cap reached). Any change is
recorded below with its date before the data it affects are analysed.

## Amendments

(none)
