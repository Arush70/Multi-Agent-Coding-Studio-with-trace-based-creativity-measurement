# MACS measurement tool

Scores how widely a set of code solutions explores a programming task. It works on any set of
solutions to one task: samples from a model, the proposals of an agent session, or a mixed pool.
No model is called and no GPU is needed. The main representation is the code's abstract syntax
tree, computed on a CPU in seconds.

## What it reports

| Measure | Meaning |
|---|---|
| `families` | distinct solution strategies among the solutions (renaming or reformatting is never a new family) |
| `families_among_correct` | distinct strategies among the solutions that pass the tests |
| `novelty_z` (per solution) | distance to the 5 nearest reference solutions, in standard deviations of the reference's own spread (0 = as typical as ordinary output) |
| `novel` (per solution) | rarer than 90% of the reference |
| `correct_and_novel_rate` | share of solutions that are both correct and novel: an unusual solution only counts if it works |

These are the measures of the MACS study, computed by the same code. On the study's data the tool
reproduces the study's per-session correct-and-novel rates exactly.

## References: what "ordinary" means

- `shared`: for each task in the MACS bank, the union of the frozen reference sets of eight open
  models (Qwen3.5 9B, 27B and 122B, gpt-oss-120b, Gemma 4 31B, Gemma 3 12B, Llama 3.1 8B,
  Granite 4.2 8B; up to 800 solutions per task). The same yardstick for every model and checkpoint,
  so results are comparable across them. Use this to compare models or to monitor training.
- `own:<model id>`: one model's own 100 ordinary solutions. Answers "is this output less repetitive
  than the model's own usual output?"
- your own reference: a JSONL file or folder of solutions, for tasks outside the MACS bank.

## Python

```python
from macs.measure import score_solutions

report = score_solutions(codes, task_id="t2_humaneval0_has_close_elements", reference="shared")
print(report.families, report.correct_and_novel_rate)
keep = report.selected()          # indices of solutions that are correct and novel
```

For tasks outside the bank, pass your own test verdicts and reference:

```python
report = score_solutions(codes, reference=my_reference_codes, correct=my_test_verdicts)
```

## Command line

```
macs-score --task t2_humaneval0_has_close_elements --solutions samples.jsonl --reference shared --out report.json
```

`samples.jsonl` holds one `{"code": "..."}` per line (or pass a folder of `.py` files).
`--correct verdicts.json` supplies your own test results as a JSON list of booleans.

## Uses during model development

1. **Checkpoint monitoring.** Draw n samples per task from each checkpoint and score them against
   the shared reference. A fall in families or in the correct-and-novel rate between checkpoints is
   diversity collapse (post-training is known to narrow output), visible before release and next to
   the usual pass@k.
2. **Training-data selection.** When building synthetic code data, keep the solutions that are
   correct and novel (`report.selected()`), so the data covers more strategies rather than more
   copies of one.
3. **A reward signal.** The per-solution `correct_and_novel` flag can serve as an extra reward in
   reinforcement learning, so working answers that are not the typical one are rewarded. (Shown as an
   interface in this release; no model is trained in the MACS study.)
4. **Evaluating agents and test-time compute.** Score the proposals of an agent session, or the
   samples of a sampling strategy, and divide its cost by `families_among_correct` to get the cost
   of each new correct strategy.

## Reproducibility

The family threshold (3.0 in standardised AST space), the 5 neighbours and the 90th-percentile
cut-off are fixed, as in the study's pre-registration. Held-out tests run in a subprocess with CPU
and time limits.
