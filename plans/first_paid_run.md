# Plan note: the kit's first paid run (pilot, under 10 USD)

*This is the historical record of the first of the kit's own two paid test runs, kept as an example of a plan note.*

*Written on 28 November 2026, before any data existed. What happened is in
[docs/STATUS.md](../docs/STATUS.md#the-first-run). The commands are the ones typed then: today every paid command also
needs `--experimental`, a chain shares one warm host only with `--keep-warm N`, and results upload to Hugging Face only
with `--hf-sync PREFIX`.*

**Question.** Does the kit, copied out on its own with a fresh Python environment, run two studies in a row on a
rented GPU, return the answers we already know, stay inside its caps, and leave no instance running?

**Arms.** Two example studies, each with a known answer, on `Qwen/Qwen3-4B` at commit `1cfa9a72`:

| Study | Arms | Units | What it exercises |
|---|---|---|---|
| `surprisal_demo` | 40 sentences shuffled (treatment) and as written (control) | 8 | an operation of the study's own, shipped to the host |
| `length_demo` | 12 questions under "detailed" (treatment) and "brief" (control), 2 samples each | 48 | sampling with generation caps, a free grader, an LLM judge under a 0.50 USD cap |

The second study attaches to the GPU the first one leaves warm, so one machine serves both.

**How it runs.** One command, the pipeline of studies:
`python -m interplab.exp chain studies/surprisal_demo/study.json studies/length_demo/study.json --backend lambda
--allow-launch --wait-capacity 30 --keep-going`. `--keep-going` is set because this pilot is about the machinery: the
second study should run even if the first misses its bar, and each bar is still reported as it falls. A cancelled run,
a refusal or an error stops the chain all the same. `length_demo` caps a reply at 600 tokens. No pilot was run for that
cap: a paragraph of five sentences is about 100 to 200 tokens, and the cap is three times that. Results upload under
their own folder of the private dataset (the `hf_prefix` setting), apart from other work.

**Measure.** The pilot's one primary measure is a yes or no: **both studies meet their own bars** (each has one
primary measure with a bar of 0.9, locked in its spec) **and every check below passes**. Each check has a file that
proves it.

1. A paid run is refused before the ledger holds its worst case, and starts after.
2. The launch waits for capacity and takes only a type at or under the costed price.
3. The host boots, loads the model the spec names, and answers the first order.
4. Every result arrives with a matching checksum; no unit is lost or run twice.
5. Results are uploaded to the private dataset as they land, and verified.
6. The second study attaches to the warm host instead of launching a new one.
7. The judge's calls stay under its cap, and the call log adds up to the cost the study reports.
8. After `warm release --all` the provider lists no instance of ours, and the receipt says termination was verified.
9. The real cost is at or under the reservation, and the ledger settles to it.

**Decision rule.** Pass: both bars met and all nine checks pass. Then the kit is called tested on real hardware, and
the two studies' records are kept as the worked example. Anything else is a fail: the failed check is written up as a
finding (a fault in the kit, in the test, or in the provider), fixed if it is ours, and at most one recovery run is
made inside the 25% recovery allowance. A second failure stops the pilot and goes to the user.

**Stop rule.** Cancel a study if its health check fires, if no result has arrived 20 minutes after the host went
live, or if the host is still booting 25 minutes after the launch landed. Never raise a bar or change a spec's locked
field after its first result.

**Cap.** 10 USD in all, the user's budget for this test. Reserved worst case 4.05 USD: `surprisal_demo` 120 minutes
at up to 1.29 USD/h (2.58), `length_demo` 45 minutes (0.97) plus its 0.50 judge cap. Expected spend: under 1.50 USD
(one GPU for about 40 minutes, and a few cents of judge calls).

**Approval.** The user approved a 10 USD budget for an end-to-end test of the kit, in the session that runs it, on
28 November 2026.
