# The kit's first paid run

*This run used the kit's first name, `studykit` (later `studygate`). Its logs keep that name as recorded; today the package is `interplab`.*

*28 November 2026. The plan was written before any data: [plans/first_paid_run.md](../../plans/first_paid_run.md).
The files in this folder are the run's own records, with the instance id, the region and local paths removed. Captured output is kept as it was; messages in it may use older wording ("the owner" for the person who runs the kit).*

*Note added 29 November 2026: the commands below are the ones that were typed. Since then every paid command also needs `--experimental`, and keep-warm and the upload to Hugging Face are off unless you ask (`--keep-warm MINUTES`, `--hf-sync PREFIX`).*

## Short answer

It passed. A clean copy of the kit, with a fresh Python environment, ran two studies in a row on one rented GPU. Both
met their bars, all nine checks of the plan passed, the machine was closed and the provider confirmed it was gone, and the
whole test cost 0.2224 USD against 4.05 USD reserved. Nothing broke on the rented GPU. Settling the cost showed one gap,
now closed: a study's own receipt did not hold the machine's boot and close time.

This is one run, on one GPU type, with two small studies whose answers were known in advance. It shows that the
paid path works from start to finish once. It does not show that the kit is reliable.

**The code changed after this run, and the test was run again.** An audit of the kit's money and safety claims
changed code on the launch path: the launchers now check commands and uploads for keys, the key check knows more key
shapes, uploads ask whether the dataset is private, one variable can no longer replace a study's machine types, and the
cost controller no longer stops on a receipt without a price. The same test then ran on the changed code, with a third
study added: [docs/second_paid_run/](../second_paid_run/README.md).

## What ran

One command, from the kit root:

```
python -m studykit.exp chain studies/surprisal_demo/study.json studies/length_demo/study.json \
    --backend lambda --allow-launch --wait-capacity 30 --keep-going
```

| | `surprisal_demo` | `length_demo` |
|---|---|---|
| Question | Is a shuffled sentence more surprising than the sentence as written? | Does an instruction about length change how long the answers are? |
| What it tests | an operation of the study's own, shipped to the host | sampling with a reply cap, a free grader, an LLM judge under a cap |
| Model | Qwen/Qwen3-4B, pinned revision | the same model, kept loaded on the warm host |
| Units | 8 (40 sentences, as written and shuffled) | 48 (12 questions, 2 instructions, 2 samples) |
| Primary measure and bar | `auc_shuffled_higher` >= 0.9 | `auc_detailed_longer` >= 0.9 |
| Result | **0.9988**, bar met | **1.0**, bar met |
| Seconds on the GPU | 46 | 283 |
| Details | [RESULTS](surprisal_demo/RESULTS.md) | [RESULTS](length_demo/RESULTS.md) |

## What happened, in order

Times are UTC. The full log is [chain_log.txt](chain_log.txt).

1. **Refused without a reservation.** Before the ledger held the worst case, `run` and `chain` refused
   ([one study](01_refused_no_reservation_run.txt), [the chain](01_refused_no_reservation_chain.txt)). With the
   reservation but without `--allow-launch`, the launch was [refused again](02_refused_no_allow_launch.txt).
2. **13:47:57, launched.** The account had 0 instances of a limit of 2. Capacity was there on the first read, and the
   launch took the cheapest listed type, `gpu_1x_rtx6000` at 0.69 USD an hour (the study was costed at 1.29).
3. **By 13:54:22 the host had answered,** about six and a half minutes after the launch request (the host's own
   receipt, which is written a little later, says 6.8). It loaded the model the spec names.
4. **13:54:35 to 13:55:20, the first study.** 8 units in 46 seconds, model load included, uploaded and verified. The
   host stayed warm.
5. **13:55:22, the second study attached** to the warm host. No second machine was launched, and the model was
   already loaded. 48 units in 283 seconds. No answer hit the reply cap. The judge scored all 48 answers.
6. **14:00:39 to 14:06:55, the chain closed the host** and checked that the provider no longer listed it, 19.0 minutes
   after the launch request at 13:47:55 (times from the host's receipt, which is not in this folder).
7. **After:** the provider listed no instance. The ledger was settled from the receipts.

## The nine checks

The plan named nine checks, each with a file that proves it. [checks.json](checks.json) holds the numbers.

| # | Check | Result | Proof |
|---|---|---|---|
| 1 | A paid run is refused before the ledger holds its worst case, and starts after | pass | the three refusal files, the log |
| 2 | The launch waits for capacity and takes only a type at or under the costed price | pass, with a limit: capacity was there on the first read, so a long wait was not exercised | the log, the host receipt (0.69 of at most 1.29 USD an hour) |
| 3 | The host boots, loads the model the spec names, and answers the first order | pass | the host's index names `qwen3-4b@1cfa9a7` for both studies |
| 4 | Every result arrives with a matching checksum; no unit is lost or run twice | pass | 8 of 8 and 48 of 48 result files match a checksum in the host's index; each unit is marked done once; 0 failed, 0 left, 0 restarts |
| 5 | Results are uploaded to the private dataset as they land, and verified | pass | 8 and 48 files verified, 0 failures, in 1 and 5 batches |
| 6 | The second study attaches to the warm host instead of launching a new one | pass | one launch in the log, one host receipt |
| 7 | The judge's calls stay under its cap, and the call log adds up to the cost the study reports | pass | 45 paid calls (3 answers were repeats, answered from the reply cache), 0.0039 USD of a 0.50 USD cap; GPU 0.0543 + judge 0.0039 = the receipt's 0.0582 |
| 8 | After the release the provider lists no instance, and the receipt says termination was verified | pass | a read-only instance check after the run, the host receipt |
| 9 | The real cost is at or under the reservation, and the ledger settles to it | pass | 0.2224 USD of 4.05 reserved; [LEDGER.md](LEDGER.md) |

## What it cost

| Part | USD | From |
|---|---:|---|
| The machine, 19.0 minutes at 0.69 USD an hour | 0.2185 | the host's receipt, an upper bound |
| of which `surprisal_demo` used 46 s | 0.0088 | its own receipt |
| of which `length_demo` used 283 s | 0.0543 | its own receipt |
| of which boot, idle waits and the close took 810 s | 0.1554 | the host's bill; no study's receipt holds it |
| The judge, 45 calls | 0.0039 | the call log |
| **Total** | **0.2224** | |

Settled in the ledger: `surprisal_demo` 0.1642 (its 0.0088 plus the 0.1554 of the machine it started), `length_demo`
0.0582. The plan expected under 1.50 USD. The provider's invoice is the bill; these numbers come from minutes and
prices.

Seven of every ten cents (0.1554 of 0.2224 USD) went to time when no study was running: 6.7 minutes from the launch
request until the first study could start, 14 seconds between the two studies, and 6.6 minutes after the last unit to
stop the host, fetch the last files, end the instance and see it gone. For small studies this fixed time is most of
the cost.

## What the run found

Nothing failed on the rented GPU. The free checks before it found the problems, and each is fixed and tested:

- **A warm host refused a study's own operation file.** A host runs the code it was started with, so a study that
  attached later could not use its own operation. The file is now sent when the study attaches.
- **The judge's reply format was refused by the API.** One free call before the run showed it; the format was fixed.
- **A paid run could reuse a free test run's results.** A run only sends units that have no result yet. After a
  rehearsal with the tiny test model, the paid run would have counted those results as done, spent nothing, and
  reported test data as the study's answer. Test runs and real runs of a study are now kept apart, and
  `python -m studykit.exp clear-test` moves a test run aside.
- **A run on this machine could download the real model by mistake** and fill the disk. It now needs `--real-model`.
- **A study's receipt held only its own seconds on the GPU.** Found while settling this run: the boot and close time
  was in the host's receipt and in no study's. `chain`, `warm release` and `report` now print what to settle.

## What this run did not test

Say this to anyone who asks whether the kit "works":

- more than one GPU, or a second kind of GPU;
- a capacity wait longer than one read, a slow boot, or a host that never answers;
- a crash, a restart of the launching machine, or the watchdog ending a machine at its deadline;
- a health check cancelling a study on real hardware (it did so in the free rehearsal on an emulated host);
- the built-in `record`, `ablate`, `steer`, `score_text` and `agent_episode` operations on a rented GPU;
- large result files, and deleting them locally after a verified upload (these studies wrote none);
- models larger than 4 billion parameters, and anything that needs a serving stack;
- the shared GPU board, `interactive`, and a hold after a failure.
