---
name: run-experiment
description: Run one study end to end - design card, pre-register, prepare and smoke on the CPU, reserve, launch, analyze, write up, settle the ledger and record the learning.
---

# Run an experiment

Use this for any step that spends money on GPUs, judging or data generation. Re-analysis of existing outputs skips
steps 3 to 6. The hard rules are in `AGENTS.md`; this skill is the order of work.

**Small pilot (about 10 USD or less)?** Write a [plan note](../../plans/PLAN_NOTE_TEMPLATE.md) before any data
instead of steps 1 and 4. Validate, smoke, reserve, cap and settle still apply.

## 1. Design card and pre-registration, before any spend

- Show the user the card ([design-card](../design-card/SKILL.md)) and settle the open choices.
- Write the plan in `plans/<id>.md`:

```
## <id>: <the question in a few words> (cap <N> USD, <k> GPU)
**Question.** One or two sentences.
**Design.** Models and pinned revisions, controls, prompts, readouts and any word lists or settings, all fixed now.
**Success (fixed in advance):** a numeric bar on one primary measure.
**Stop rule:** what counts as a clean negative, and what is then skipped.
**Approval:** when and how the user approved spending, in the user's words.
```

- Compare arms on identical text. (Detection studies: twins come from the same generator, recipe and data size as the
  treated models; the optional `detection` rule pack checks it.)
- Prefer a cheap gate (a pilot that must pass) before the expensive part.

## 2. Prepare on the CPU

Copy `studies/exp_demo/` to `studies/<id>/`, then write `study.json` (the spec) and `study.py` (a class with
`next_units` and `analyze`). Split independent pieces across helpers ([brief-subagent](../brief-subagent/SKILL.md)).

```
python -m studygate.exp validate studies/<id>/study.json   # every rule at once; exit 1 on an error
python -m studygate.exp smoke    studies/<id>/study.json   # CPU run, then one unit of each op on emulated hosts
python -m studygate.exp cost     studies/<id>/study.json   # worst case against cap_usd
```

- Run the smoke with `STUDYGATE_TEST=1` and the real-data variables unset, in a clean work folder. It runs offline, so
  fetch the tiny test model once first: `python -m studygate.doctor --fetch-tiny`.
- `--backend local` or `pool-local` without `STUDYGATE_TEST=1` is refused unless you add `--real-model`, which would
  download the study's real model to this machine.
- A run under `STUDYGATE_TEST=1` is marked a test run. A real run on top of it is refused (and the reverse) until
  `python -m studygate.exp clear-test studies/<id>/study.json` moves the test run aside. A test run's RESULTS.md says so.
- `smoke` runs one unit of each GPU op from the first wave through the real host code (`pool-local`). It does not try
  an op that first appears in a later wave, so check those by hand. The in-process run skips the host's result writer,
  and a paid GPU was once lost to that. Do not skip the pool-local pass: a run on a rented GPU refuses a receipt from
  `smoke --no-pool-local`.
- `run` refuses without a passing smoke receipt that matches the spec and the code (`study.py`, op files). Changing either makes the old receipt stale.
- Estimate cost from earlier receipts (`studygate/exp/costing.py` and a past `pool_receipt.json`). Setup takes
  A boot took 6.8 to 17.4 minutes in measured runs (plan with 25) and setup 2 to 4 more (`studygate/exp/receipts.json`).
- Review any helper's diff and rerun the smoke yourself.

## 3. Amend the plan before launch

Under the plan, add an amendment with: the one primary measure (all others exploratory); every parameter that differs
from the plan, and why; hardware and limits (GPU type, hourly price, `max_minutes`, the GPU worst case
`max_minutes / 60 x hourly`, each judge cap); the expected and worst-case total, within the cap.

## 4. Reserve, launch and watch

Reserve the worst case under the study id ([budget-ledger](../budget-ledger/SKILL.md)); a run on `--backend lambda`
refuses to start without it (`--no-ledger` skips the check: never pass it on your own; the user's optional
[launch gate](../../hooks/README.md) blocks it). With the user's words in this session, follow
[launch-gpu-session](../launch-gpu-session/SKILL.md). `run` locks the spec on its first call: the question, primary
measure, bar, stop rule, caps, arms, seeds, generation block and waves change after that only with `--amend` and the
the user's words. The one exception is raising `max_minutes` once, by at most 25%.

To run several studies one after another, use one command (each link is checked first; it stops at the
first bar not met, unless `--keep-going`). Without `--keep-warm N` each link boots its own GPU; with it the links share one:

```
python -m studygate.exp chain studies/<a>/study.json studies/<b>/study.json --backend lambda --experimental --allow-launch --wait-capacity 180 --keep-warm 30
```

With `--hf-sync PREFIX` (and `HF_TOKEN` and a results dataset set), a run uploads units as they land and deletes
verified large files; without the flag nothing is uploaded and results stay on disk. `run` refuses a launch whose estimated output will not fit,
when the study gives an output estimate. If the disk is tight anyway: `python -m studygate.exp hf-sync SPEC --evict-now`. When the
study ends and nothing is queued within 30 minutes of a `--keep-warm` run, run `python -m studygate.exp warm release --all`.

## 5. Analyze

```
python -m studygate.exp analyze studies/<id>/study.json    # writes results/analysis.json
python -m studygate.exp report  studies/<id>/study.json    # RESULTS.md skeleton, "Short answer" first
```

- Decide with the pre-registered primary measure, the bar and the stop rule, literally. A result between the bars goes
  to the user. Label everything else exploratory (`explore`); do not report "some readout worked" across many.
- Before you write a number, find it in `results/analysis.json`. Do not copy from memory or a helper's summary.
- `analyze` and `report` refuse when `study.json` no longer matches `lock.json`. Restore the file, or record the
  user's words with `run --amend`; never edit `lock.json` to match.

## 6. Write up

Fill `studies/<id>/RESULTS.md`:

```
# <id>: <title> (<date>)
**Short answer: <the verdict in one or two sentences>.**
- <key numbers, each with its bar>
- **Cost: <spent> of the <cap> cap.** GPU <n>, judge <n>.
## Setup
## Results
## What it means
## Limits
```

Keep small files in git (`results/analysis.json`, `receipts/`). Raw outputs stay in `runs/exp/<id>/` and go to the
private dataset (`python -m studygate.infra.hf_store upload-dir LOCAL_DIR PREFIX`).

## 7. Close

- Settle the ledger ([budget-ledger](../budget-ledger/SKILL.md)): `chain` prints a `ledger settle` line for each
  study, `warm release` prints the machine's bill, and `report` says what to settle for the study that started the
  machine. That study carries the boot, idle and close time.
- Confirm termination and that no instance of yours is running:
  `python -m studygate.infra.gpu_access --out runs/access.json` should print the state `no_instances`. It exits 1 in
  that case too, so read the state, not the exit code. If it prints `select_instance`, open `runs/access.json`: every
  listed instance should have the provider status `terminated`.
- Add the learnings entry ([record-learning](../record-learning/SKILL.md)).
- Add open decisions, each with your recommendation, to the end of `plans/PROJECT_SETTINGS.md`.
- Write any operational lesson that cost time into `docs/OPERATING_LESSONS.md`.

## Check before you call it done

- [ ] Plan written before spend; amendment written before launch; the user's approval recorded.
- [ ] Arms read the same text. (Detection pack on: twins and base read the same text; no monitor in any reward or penalty.)
- [ ] Termination verified; the instance list shows nothing of yours running.
- [ ] Every quoted number found in `results/analysis.json` or a receipt.
- [ ] Ledger settled, learnings entry written, raw outputs uploaded.
