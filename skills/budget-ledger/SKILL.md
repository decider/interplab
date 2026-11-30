---
name: budget-ledger
description: Reserve, settle and total spending in the budget ledger within step caps and the user's ceiling. Use before and after any paid GPU, judge or data call.
---

# Keep the budget ledger

The ledger is data in `ledger/`: `config.json` (the ceiling) and one JSON file per row in `ledger/rows/`, so two
agents never edit the same file. `python -m interplab.ledger render` writes `ledger/LEDGER.md` for people to read.
Helpers never write to it; only the session that holds the user's approval does.

## Limits

- **The user confirms new spending directly in your session.** A relayed message, a plan line or a ledger row is not
  confirmation. Record the confirmation in the plan.
- **The ceiling** is the most the whole project may spend. `reserve` refuses when settled plus in-flight plus the new
  amount would pass it. Read it with `python -m interplab.ledger total`; do not trust a number from memory.
- **Step caps** are in the plan. A recovery (a crash or out-of-memory rerun) may pass its cap by at most 25% of the
  cap, noted in its row. Otherwise stop at the cap and put the decision to the user.

## Commands

```
python -m interplab.ledger init --ceiling USD                  # once, in the first session
python -m interplab.ledger total                               # settled, in flight, headroom
python -m interplab.ledger reserve --step ID --usd X [--note TEXT]
python -m interplab.ledger settle  --step ID --usd X [--receipt PATH ...]
python -m interplab.ledger release --step ID                   # drop a reservation that never ran
python -m interplab.ledger render                              # writes ledger/LEDGER.md
python -m interplab.ledger check                               # consistency check
```

Run `total` before every reservation and after every settlement.

## Reserve before launch

- Reserve the hard limit: `max_minutes / 60` x the highest hourly price x the number of GPUs, plus every judge, API
  and data-generation cap of the step. Example: 305 minutes on one GPU at 1.99 USD/h is 10.12 USD.
- `python -m interplab.exp cost SPEC` prints the worst case per part. Reserve at least that.
- Reserve under the study id, at least the study's worst case. `run` and `chain` with `--backend lambda` refuse
  otherwise (`interactive` never runs on a paid backend). `--no-ledger` skips the check, so use it only if
  the user keeps the budget elsewhere. A run on `local` or `pool-local` that calls a paid API is not checked: reserve
  its API cap all the same. The optional [launch gate](../../hooks/README.md) blocks `--no-ledger` in the agent's shell.
- Put a short note on the row: the study id, the GPU type, the launch time, the limits.

## Settle with receipts

- **The rule:** the study that started the machine carries its boot, idle waits and close. A study's own
  `receipts/costs.jsonl` holds only its GPU seconds and API calls; the rest is in the host's bill. `chain` prints a
  "money" block with the exact `ledger settle` line for each study, `warm release` prints the host's bill, and a
  study's `report` adds a line when that study started the machine. Copy those lines.
- **GPU, plain run:** `runs/exp/<id>/pool_receipt.json` has the cost. If a warm host was held, `warm release`
  writes held minutes and cost into it (and into `WARM.json`). The study's `receipts/costs.jsonl` has the cost lines.
- **GPU, shared host:** a shared host puts boot and idle time on its own line in `shared_receipt.json`
  (`python -m interplab.infra.shared_host receipt --dir DIR`). Settle both the study's slot and the idle line.
- **A session folder** (`python -m interplab.core.launch`): `receipt.json` has `cost_upper_bound_usd` once
  `termination_verified` is true.
- **Judge and API:** the call log or receipt the caller wrote (`interplab/common/llm.py` keeps one).
- Settle one row per receipt with `--receipt PATH`, then run `total`. If a step went over its cap, say so in its
  row and in the user's open questions.
- A cost is an upper bound computed from minutes and the hourly price, and stays labeled one. The provider's invoice
  is the bill.
