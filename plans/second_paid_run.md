# Plan note: the paid run repeated on the final code (pilot, under 10 USD)

*This is the historical record of the second of the kit's own two paid test runs, kept as an example of a plan note.*

*Written on 28 November 2026, before this run's data existed. The first run's note is
[first_paid_run.md](first_paid_run.md). What happened is in [docs/STATUS.md](../docs/STATUS.md#the-second-run). The
commands are the ones typed then: today every paid command also needs `--experimental`, a chain shares one warm
host only with `--keep-warm N`, and results upload to Hugging Face only with `--hf-sync PREFIX`.*

**Why a second run.** The first paid run tested an earlier state of the code. After it, an audit of the kit's money
and safety claims changed code on the launch path: the launchers' key check, the machine-type check, the upload
privacy check, the cost controller, the smoke-receipt rule and the number options. Those changes had CPU tests on
emulated hosts only.

**Question.** Does the final code still pass the first run's test, and does the built-in `record` operation run on a
rented GPU?

**Arms.** The first run's two studies, unchanged, and the demo study as a third link. All on `Qwen/Qwen3-4B` at commit
`1cfa9a72`:

| Study | Arms | Units | What it exercises |
|---|---|---|---|
| `surprisal_demo` | 40 sentences shuffled (treatment) and as written (control) | 8 | an operation of the study's own, shipped to the host |
| `length_demo` | 12 questions under "detailed" (treatment) and "brief" (control), 2 samples each | 48 | sampling with generation caps, a free grader, an LLM judge under a 0.50 USD cap |
| `exp_demo` | 12 lists of numbers (treatment) and 12 plain sentences (control) | 24 | the built-in `record` operation, in two waves, on the warm host |

**How it runs.** One command, from a clean export of the final commit with a fresh Python environment:
`python -m interplab.exp chain studies/surprisal_demo/study.json studies/length_demo/study.json
studies/exp_demo/study.json --backend lambda --allow-launch --wait-capacity 30 --keep-going`. `exp_demo` goes last, so
that nothing depends on it.

**Measure.** One yes or no: **`surprisal_demo` and `length_demo` meet their own bars** (0.9 each, locked in their
specs) **and every check below passes**. Each check has a file that proves it. Checks 2 to 9 are the first run's.

1. A paid run is refused before the ledger holds its worst case, without the approval flag, and with a smoke receipt
   that skipped the pass through the host code. It starts after all three are in order.
2. The launch waits for capacity and takes only a type at or under the costed price.
3. The host boots, loads the model the spec names, and answers the first order.
4. Every result arrives with a matching checksum; no unit is lost or run twice.
5. Results are uploaded to the private dataset as they land, and verified.
6. The second and third studies attach to the warm host instead of launching a new one.
7. The judge's calls stay under its cap, and the call log adds up to the cost the study reports.
8. After the chain closes the host, the provider lists no instance of ours, and the receipt says termination was
   verified.
9. The real cost is at or under the reservation, and the ledger settles to it.
10. `exp_demo` finishes all 24 units of the built-in `record` operation on the real model, and its analysis runs.
11. Before the launch, with the real token, the upload path's privacy check accepts the private dataset; and with the
    real keys set, the launch's key check does not refuse the real job folder.

**`exp_demo`'s own bar is not part of the pass rule.** On the tiny test model it is not met, by design (0.61 against
0.9). Its answer on a real model is not known in advance, so it cannot test the machinery. It is reported as it
falls. A bar that is not met makes the chain end with exit code 3; with `--keep-going` that is expected here.

**Decision rule.** Pass: both known-answer bars met and all eleven checks pass. Then the documents say that the final
code ran on real hardware. Anything else is a fail: the failed check is written up as a finding, fixed if it is ours,
and at most one recovery run is made inside the cap. A second failure stops the pilot and goes to the user.

**Stop rule.** As in the first run: cancel a study if its health check fires, if no result has arrived 20 minutes
after the host went live, or if the host is still booting 25 minutes after the launch landed. Never raise a bar or
change a spec's locked field after its first result.

**Cap.** The user's budget for testing the kit is 10 USD in all. The first run spent 0.2224 of it. Reserved worst case
for this run: 5.34 USD (`surprisal_demo` 2.58, `length_demo` 0.97 plus its 0.50 judge cap, `exp_demo` 1.29). Expected
spend: about 0.30 USD.

**Approval.** The user approved a 10 USD budget for an end-to-end test of the kit, in the session that runs it, on
28 November 2026. This run is that same test, repeated on the final code inside that budget.
