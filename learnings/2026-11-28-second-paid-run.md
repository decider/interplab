---
id: second-paid-run
date: 2026-11-28
order: 2
study: surprisal_demo, length_demo, exp_demo
question: "After an audit changed code on the launch path, does the changed code still pass the kit's paid test, and does the built-in record operation run on a rented GPU?"
verdict: positive
tags: [pilot, pipeline, known-answer, replication, example]
cost_usd: 0.2317
links:
  - ../docs/second_paid_run/README.md
  - ../plans/second_paid_run.md
---
# second-paid-run: the code after the audit passed the paid test again

*Kept as a worked example of an entry. The plan note is [plans/second_paid_run.md](../plans/second_paid_run.md).*

- **Question:** the first paid run tested an earlier state of the code. Does the code after the audit still work from
  start to finish on a rented GPU?
- **What ran:** the first run's two studies, unchanged, and `exp_demo` (24 units of the built-in `record` operation)
  in one `chain` command on one `gpu_1x_rtx6000` at 0.69 USD an hour, on `Qwen/Qwen3-4B` at a pinned commit. The second
  and third studies attached to the first one's warm host.
- **Pre-registered bar:** the two known-answer studies meet their bars (0.9 each) and all eleven checks of the plan
  note pass. `exp_demo`'s own bar was kept out of the pass rule, because its answer on a real model was not known.
- **Result:** `auc_shuffled_higher` 0.9988 and `auc_detailed_longer` 1.0, the same as in the first run. Eleven of
  eleven checks passed. `exp_demo` gave `heldout_auc` 1.0 on 12 held-out texts. The machine ran 19.8 minutes and its
  termination was verified.
- **Verdict:** positive by the plan's rule. Two runs on one GPU type with small studies show that the paid path works
  twice. They do not show the kit is reliable.
- **Lesson:** when code on the paid path changes after a paid test, the test is stale: run it again before you say
  "tested". It cost 23 cents. And count what a judge scored: one of 45 judge replies hit its own 200-token limit, so
  47 of 48 answers have a score, and the report did not say so (it does now). That fix, and two to `smoke`, came after
  the run; all three are in code that runs on your own machine.
- **Cost:** 0.2317 of 5.34 reserved. Both runs together: 0.4541 of the 10 USD budget.
- **Links:** [the run's record](../docs/second_paid_run/README.md), [plan note](../plans/second_paid_run.md).
