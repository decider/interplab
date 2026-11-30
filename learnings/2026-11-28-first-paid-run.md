---
id: first-paid-run
date: 2026-11-28
study: surprisal_demo, length_demo
question: "Does a clean copy of the kit run two studies in a row on a rented GPU, return the known answers, stay inside its caps and leave no instance running?"
verdict: positive
tags: [pilot, pipeline, known-answer, example]
cost_usd: 0.2224
links:
  - ../docs/first_paid_run/README.md
  - ../plans/first_paid_run.md
---
# first-paid-run: the kit's own end-to-end test passed

*Kept as a worked example of an entry. The plan note is [plans/first_paid_run.md](../plans/first_paid_run.md).*

- **Question:** does the paid path work from start to finish for someone who starts from a clean copy?
- **What ran:** `surprisal_demo` (8 units) and `length_demo` (48 units, with an LLM judge) in one `chain` command on one
  `gpu_1x_rtx6000` at 0.69 USD an hour, on `Qwen/Qwen3-4B` at a pinned commit. The second study attached to the first
  one's warm host.
- **Pre-registered bar:** both studies meet their own bars (0.9 each) and all nine checks of the plan note pass.
- **Result:** `auc_shuffled_higher` 0.9988 and `auc_detailed_longer` 1.0, both against 0.9. Nine of nine checks passed.
  The machine ran 19.0 minutes and its termination was verified.
- **Verdict:** positive by the plan's rule. It is one run on one GPU type with known-answer studies, so it shows the
  path works once. It does not show the kit is reliable.
- **Lesson:** rehearse for free first, and settle the whole machine. The free rehearsal showed that a paid run would
  have reused a test run's results, and settling showed that 0.1554 of the 0.2185 USD machine bill was boot, idle and
  close time that no study's receipt held. For small studies the fixed time is most of the cost.
- **Cost:** 0.2224 of 4.05 reserved (cap 10).
- **Links:** [the run's record](../docs/first_paid_run/README.md), [plan note](../plans/first_paid_run.md).
