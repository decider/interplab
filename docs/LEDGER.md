# The budget ledger

The ledger answers one question: how much money may still be spent? It has one rule. **Reserve the worst case before a
paid run, settle from receipts after it, and never pass the ceiling.** The ceiling is the hard stop for the ledger: it
refuses a reservation that would pass it. Raising it is the user's decision (the person who approves spending). The
code does not check who runs the command.

**The ledger is advisory.** It is a rule your agent follows, not a wall at the provider. `run` and `chain`
with `--backend lambda` refuse to start unless the ledger holds a reservation for the step named like the study id, at
least as large as the study's worst case. The check runs only for
`--backend lambda`: a study with a model grader that runs on `local` or `pool-local` with a real key spends API money
that no ledger check sees, and only the study's API cap limits it. And `--no-ledger` skips the check, a reservation is a number someone typed,
and the ledger cannot see money spent outside the kit. The check runs once, when a run starts: one reservation lets the
same study run again, and releasing it mid-run does not stop the GPU. The optional
[launch gate](../hooks/README.md) blocks `--no-ledger` for agent tools that run hooks. The invoice from the provider is
the bill.

The ledger is data, not a hand-edited table. Each entry is one small JSON file, so two agents never edit the same file.
The code is `interplab/ledger/`; it uses only the Python standard library. The lock that stops two processes from
reserving at once uses `fcntl`, so the ledger needs Linux or macOS.

## Where it lives

The folder is `$INTERPLAB_LEDGER`, or `ledger/` in the kit root. Every command also takes `--root DIR`.

| Path | What it is |
|---|---|
| `config.json` | `{"ceiling_usd": "100.0000", "currency": "USD"}` |
| `rows/<id>.json` | One row. Never edited after it is written. File names sort by time. |
| `LEDGER.md` | A table written by `render`. Do not edit it. |

A row has `id`, `step`, `kind`, `usd`, `at` (UTC), `note`, `receipts` (file paths) and, for a receipt or release,
`replaces` (the reservation it closes). The kinds are:

- `reservation`: money held for a step before it runs.
- `receipt`: what the step really cost. It closes the step's reservation.
- `release`: closes an unused reservation at zero cost.
- `ceiling`: a trace of a raise of the hard stop (old and new value).

Amounts are stored as strings with four decimals, never floats. A command refuses an amount that is not a number,
has more than four decimals, or is above 1,000,000,000. A step id must be a non-empty string with no space at either end.
`ledger/.lock` is the lock file; the kit's `.gitignore` already lists it.

## Commands

Run them from the kit root.

```
python -m interplab.ledger init --ceiling 20          # once; writes config.json
python -m interplab.ledger reserve --step demo --usd 3.50 --note "worst case from cost"
python -m interplab.ledger settle --step demo --usd 2.44 --receipt runs/demo/receipt.json
python -m interplab.ledger release --step demo         # a reservation you did not use
python -m interplab.ledger total [--json]              # settled, in flight, ceiling, headroom
python -m interplab.ledger render                      # writes ledger/LEDGER.md
python -m interplab.ledger check                       # non-zero if something is wrong
python -m interplab.ledger init --raise-to 40          # the user's decision only; leaves a trace row
```

Rules the code enforces, for commands and calls that go through `interplab.ledger`:

- `reserve` refuses (and exits non-zero) if settled + in flight + the new amount would pass the ceiling.
- A step may have one open reservation. `reserve --add` raises it (the ceiling is still checked).
- `settle` with no open reservation still records the receipt and says so. A receipt above its reservation is
  recorded and reported as an overrun. A receipt is not refused for its size, because the money is already spent. If the
  total is then above the ceiling, the command also warns and exits 1. A ledger with a broken row or two open
  reservations for the step stops `settle` until it is fixed.
- `check` fails on a malformed row, two rows closing the same reservation, or settled + in flight above the ceiling.
- Reserving takes a lock, so two processes that reserve at the same moment cannot both squeeze under the ceiling.
- The ceiling moves only through `init --raise-to`, which must be above the old value and writes a trace row.

What the code cannot enforce: the ledger is ordinary files. A row written by hand, another `--root` or
`INTERPLAB_LEDGER`, or an edit of `config.json` skips these checks. A hand edit of the ceiling leaves no trace row, and
`check` does not notice it. The lock works between processes on one machine's disk.

## Worked example

```
$ python -m interplab.ledger init --ceiling 20
ceiling is now 20.0000 USD
$ python -m interplab.ledger reserve --step demo --usd 3.50
reserved 3.5000 USD for demo; headroom 16.5000 USD
$ python -m interplab.ledger settle --step demo --usd 2.44
settled 2.4400 USD for demo; headroom 17.5600 USD
$ python -m interplab.ledger total
settled   2.4400 USD
in flight 0.0000 USD
ceiling   20.0000 USD
headroom  17.5600 USD
```

The reservation of 3.50 sat in flight while the study ran. The receipt of 2.44 replaced it, so 1.06 came back to the
headroom.

## What the hard stop means

Settled + in flight must stay at or below the ceiling, always. If a reservation would break that, the agent stops and
asks the user. It does not shrink the study quietly, and it does not raise the ceiling itself. A step's own cap and a
recovery allowance (a rerun after a crash may pass a cap by a set share) are rules of the plan; the ledger's ceiling is
the one line nothing may cross. An overrun message from `settle` goes to the user.

## How it fits the run loop

1. Design the study and check it: `python -m interplab.exp validate studies/<id>/study.json`.
2. Get the worst case: `python -m interplab.exp cost studies/<id>/study.json`. Read `worst_case_usd`. It is the GPU
   limit (minutes x highest hourly price x GPUs) plus every API cap.
3. Get the user's yes for that amount.
4. `python -m interplab.ledger reserve --step <id> --usd <worst_case_usd>`. If it refuses, stop.
5. Run the study. A paid `run` checks that the reservation exists and covers the worst case.
6. Read the real cost from the receipts the run wrote, then `python -m interplab.ledger settle --step <id> --usd <cost>
   --receipt <file>`. After a paid run the command prints the `settle` line to use. If the run never started, `release`
   instead.
7. `python -m interplab.ledger check` and `render`.

**What to settle.** A study's own receipt (`studies/<id>/receipts/costs.jsonl`) holds its seconds on the GPU plus its API
calls. On a shared or warm host, the machine's boot, idle waits and close are in the host's bill and in no study's
receipt. The rule: the study that started the machine carries its boot, idle and close time. `chain` prints a "money"
block with the exact `ledger settle` line for each study. `warm release` prints the host's bill, and a study's `report`
adds a line when that study started the machine. In the kit's first paid test, 0.1554 of the 0.2185 USD machine bill was
boot, idle and close time, and no study's receipt held it
([docs/first_paid_run/LEDGER.md](first_paid_run/LEDGER.md)).

**A receipt is an upper bound.** A GPU receipt's `cost_upper_bound_usd` is computed from minutes (from the launch request
until the instance was seen gone) and the hourly price. The provider's invoice is the final word on cost. Settle from the
receipts, then compare with the invoice when it arrives.

Python callers can use `interplab.ledger.api`: `reserved_usd(step)`, `settled_usd()`, `in_flight_usd()`,
`headroom_usd()`, `reserve(...)` and `settle(...)`. Each takes an optional `root=`.
