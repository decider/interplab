# Plans

Everything written down before money is spent, and the user's settings and approvals.

| File | What it is |
|---|---|
| `PROJECT_SETTINGS.md` | written in the first session from [PROJECT_SETTINGS_TEMPLATE.md](PROJECT_SETTINGS_TEMPLATE.md): the question, the budget ceiling, the most GPUs at once (also set `max_gpu_instances` in `settings.json`), which accounts are set up, approvals, live sessions and open questions. The agent keeps it current. |
| `<id>-card.md` | a design card for the user, from [DESIGN_CARD_TEMPLATE.md](DESIGN_CARD_TEMPLATE.md) |
| `<id>.md` | the plan for a study: question, design, bar, stop rule, cap, approval, then an amendment before launch |
| `<id>-note.md` | a plan note for a small pilot, from [PLAN_NOTE_TEMPLATE.md](PLAN_NOTE_TEMPLATE.md). Two filled-in examples, both records of the kit's own paid tests: [first_paid_run.md](first_paid_run.md), and [second_paid_run.md](second_paid_run.md) (the same test repeated after the code changed) |

## Rules

- A plan is written before any data exists. A bar, stop rule, cap, arm, seed or generation cap changes after that only
  with `--amend` and the user's words; the lock file `studies/<id>/lock.json` records it.
- Every plan names one primary measure. All others are exploratory.
- Record when and how the user approved spending, in the user's words. A relayed message is not approval.
- Reserve the worst case in the ledger under the study id before launch. `run` checks it as a rule you follow, not a wall.
- A plan gets an **amendment before launch** with the exact parameters, hardware, `max_minutes` and worst-case cost.
- Cost words: expected is what you plan to spend; worst case is `max_minutes / 60 x hourly price` plus every API cap.

Procedures: [design-card](../skills/design-card/SKILL.md), [run-experiment](../skills/run-experiment/SKILL.md).
