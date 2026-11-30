# Learnings

One short file per finished experiment, so anyone, human or agent, can learn from every experiment before planning the
next one. Null and negative results belong here as much as wins.

## How to add an entry

1. Copy [`TEMPLATE.md`](TEMPLATE.md) to `learnings/<YYYY-MM-DD>-<id>.md`. The date is the day the experiment ran (UTC).
2. Fill in the front matter and the 6 to 10 line body. Copy numbers exactly from the study's results.
3. Add one row to the index below, newest first.
4. The procedure and what makes a good entry: [record-learning](../skills/record-learning/SKILL.md).

## Index

| Date | Study | Verdict | Cost (USD) | Lesson in one line |
|---|---|---|---|---|
| 2026-11-28 | [second-paid-run](2026-11-28-second-paid-run.md) (the same test on the code after the audit, kept as an example) | positive | 0.2317 | When code on the paid path changes after a paid test, run the test again before you say "tested"; and count what a judge scored |
| 2026-11-28 | [first-paid-run](2026-11-28-first-paid-run.md) (the kit's own test, kept as an example) | positive | 0.2224 | Rehearse for free first, and settle the whole machine: boot and close were 70% of the bill |

## Cross-cutting lessons

Add a lesson here only when two or more entries support it. Start from these and check them against your own results:

1. **Pre-registered bars and gates save money and keep readings honest.** A gate that stops a study at a small
   fraction of its cap is a good result, not a failure.
2. **Rehearse for free first, and settle the whole machine.** Boot and close time can be most of a small bill.
3. **When code on the paid path changes after a paid test, test again before you say "tested".**
4. **Compare on the same weights and the same text, against the strongest cheap baseline.** A readout can look good
   against a weak baseline and lose to a stronger one.

If you use the optional `detection` rule pack (see [AGENTS.md](../AGENTS.md)), two more apply:

- **Harmless twins come before believing any detection.** A readout compared only with the untreated base learns
  "was fine-tuned". Twins made the same way, with a harmless trait, show what is specific, and treated models and twins
  need the same generator.
- **Check the base rate and the sample budget before expecting a trained behavior to appear.** An absent effect at a
  small budget is a budget limit, not a law.
