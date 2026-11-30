# The paid run repeated on the code after the audit

*This run used the kit's first name, `studykit` (later `studygate`). Its logs keep that name as recorded; today the package is `interplab`.*

*28 November 2026. The plan was written before any data: [plans/second_paid_run.md](../../plans/second_paid_run.md).
The files in this folder are the run's own records, with the instance id, the region and local paths removed. Captured output is kept as it was; messages in it may use older wording ("the owner" for the person who runs the kit). The
first run is [docs/first_paid_run/](../first_paid_run/README.md).*

*Note added 29 November 2026: the commands below are the ones that were typed. Since then every paid command also needs `--experimental`, and keep-warm and the upload to Hugging Face are off unless you ask (`--keep-warm MINUTES`, `--hf-sync PREFIX`).*

## Short answer

It passed. A clean copy of the code as it stood after the audit, with a fresh Python environment, ran three studies in
a row on one rented GPU. All three met their bars (0.9988, 1.0 and 1.0), all eleven checks of the plan passed, the machine was closed and the
provider confirmed it was gone, and the run cost 0.2317 USD against 5.34 USD reserved.

Two things are new against the first run. The built-in `record` operation ran on a rented GPU for the first time, and
its arrays went the whole way: uploaded, checked, deleted from the local disk, and fetched back with a checksum for the
analysis. And one thing went less well: one of the 48 answers of the second study got no judge score, because the
judge's own reply was cut at its 200-token limit. The kit recorded that answer as unscored. The study's primary measure
does not use the judge.

This is one more run on the same GPU type with small studies. Two runs show that the paid path works twice. They do
not show that the kit is reliable.

## Why a second run

The first paid run tested an earlier state of the code. After it, an audit of the kit's money and safety claims
changed code on the launch path: both launchers now check commands and uploads for keys, the key check knows more key
shapes, one variable can no longer replace a study's machine types, uploads refuse a public dataset, the number
options of `run`, `chain`, the pool and the core launcher refuse NaN and infinity, a smoke run that skipped its pass
through the host code no longer opens a rented GPU, and the cost controller no longer stops on a receipt without a
price. Those changes had CPU tests on emulated hosts only. This
run put that code on real hardware.

After the run, three changes were made to code that runs on your own machine, before and after a launch. `smoke` now
starts from an empty folder every time: a second `smoke` used to count the first one's results as done, run nothing and
still write "passed". A smoke run that is killed or crashes now leaves a receipt that says "not passed"; it used to
leave the earlier pass in place. A `run` that is refused for such a receipt says that the smoke run did not finish;
the refusal itself is as before. And `report` now says how many units a grader left without a score. All three have
CPU tests. Nothing on the launch path changed after this run.

## What ran

One command, from the kit root:

```
python -m studykit.exp chain studies/surprisal_demo/study.json studies/length_demo/study.json \
    studies/exp_demo/study.json --backend lambda --allow-launch --wait-capacity 30 --keep-going
```

| | `surprisal_demo` | `length_demo` | `exp_demo` |
|---|---|---|---|
| Question | Is a shuffled sentence more surprising than the sentence as written? | Does an instruction about length change how long the answers are? | Do some layer-1 neurons fire differently on lists of numbers than on sentences, on texts they were not chosen on? |
| What it tests | an operation of the study's own, shipped to the host | sampling with a reply cap, a free grader, an LLM judge under a cap | the built-in `record` operation, in two waves, with arrays as results |
| Model | Qwen/Qwen3-4B, pinned revision | the same model, kept loaded on the warm host | the same model, kept loaded |
| Units | 8 | 48 | 24 |
| Primary measure and bar | `auc_shuffled_higher` >= 0.9 | `auc_detailed_longer` >= 0.9 | `heldout_auc` >= 0.9 (not part of this run's pass rule) |
| Result | **0.9988**, bar met | **1.0**, bar met | **1.0**, bar met |
| Seconds on the GPU | 46 | 281 | 46 |
| Details | [RESULTS](surprisal_demo/RESULTS.md) | [RESULTS](length_demo/RESULTS.md) | [RESULTS](exp_demo/RESULTS.md) |

`exp_demo` is the study the free quickstart runs. On the tiny test model its bar is not met, by design (0.61). Its
answer on a real model was not known in advance, so the plan kept its bar out of the pass rule. It came out at 1.0 on
12 held-out texts, which is a lead and not a result.

## What happened, in order

Times are UTC. The log is [chain_log.txt](chain_log.txt), with upload progress bars removed.

1. **Refused four ways before the launch.** Without a ledger reservation, `run` and `chain` refused
   ([one study](01_refused_no_reservation_run.txt), [the chain](01_refused_no_reservation_chain.txt)). With the
   reservation but without `--allow-launch`, the chain [refused before anything ran](02_refused_no_allow_launch.txt).
   With a smoke receipt made by `smoke --no-pool-local`, a run on a rented GPU was
   [refused by the smoke rule](03_refused_smoke_without_host_pass.txt); that check ran in a shell with no provider key.
   The upload path's privacy check [accepted the private dataset](04_privacy_check.txt).
2. **17:10:40, launch requested.** The account had 0 instances of a limit of 2. Capacity was there on the first read,
   and the launch took the cheapest listed type, `gpu_1x_rtx6000` at 0.69 USD an hour (the study was costed at 1.29).
   The launcher's key check ran with the real keys set and did not refuse.
3. **17:17:42, the host took its first order,** 7.0 minutes after the launch request (the host's own receipt, written
   a little later, says 7.2). It loaded the model the spec names.
4. **17:17:42 to 17:18:29, the first study.** 8 units in 46 seconds, model load included, uploaded and verified. The
   host stayed warm.
5. **17:18:37 to 17:23:17, the second study,** attached to the warm host with the model already loaded. 48 units in
   281 seconds. No answer hit the reply cap. The judge scored 47 of the 48 answers.
6. **17:23:23 to 17:24:09, the third study,** attached to the same host. 24 units of `record` in two waves, 46
   seconds. Each unit wrote one small array. The 24 arrays were uploaded, verified and deleted from the local disk,
   and the analysis fetched them back.
7. **17:24:46 to 17:30:28, the chain closed the host** and checked that the provider no longer listed it, 19.8 minutes
   after the launch request.
8. **After:** the provider listed no instance. The ledger was settled from the receipts.

## The eleven checks

The plan named eleven checks. [checks.json](checks.json) holds the numbers, computed from the run's own files.

| # | Check | Result | Proof |
|---|---|---|---|
| 1 | A paid run is refused before the ledger holds its worst case, without the approval flag, and with a smoke receipt that skipped the host-code pass; it starts after | pass | the four refusal files, the log |
| 2 | The launch waits for capacity and takes only a type at or under the costed price | pass, with the same limit as before: capacity was there on the first read, so a long wait was not exercised | the log, the host receipt (0.69 of at most 1.29 USD an hour) |
| 3 | The host boots, loads the model the spec names, and answers the first order | pass | the host's index names `qwen3-4b@1cfa9a7` for all three studies |
| 4 | Every result arrives with a matching checksum; no unit is lost or run twice | pass | 8 of 8, 48 of 48 and 24 of 24 local result files match a checksum in the host's index; the 24 uploaded arrays carry the host index's checksums; each unit is marked done once; 0 failed, 0 left, 0 restarts |
| 5 | Results are uploaded to the private dataset as they land, and verified | pass | 8, 48 and 48 files verified, 0 failures, in 1, 4 and 2 batches |
| 6 | The second and third studies attach to the warm host instead of launching a new one | pass | one launch in the log, one host receipt, three slots on it |
| 7 | The judge's calls stay under its cap, and the call log adds up to the cost the study reports | pass, with a note: one judge reply was cut at its own 200-token limit, so 47 of 48 answers have a judge score | 45 paid calls, 0.0040 USD of a 0.50 USD cap; GPU 0.0538 + judge 0.0040 = the receipt's 0.0578 |
| 8 | After the chain closes the host, the provider lists no instance, and the receipt says termination was verified | pass | a read-only instance check after the run, the host receipt |
| 9 | The real cost is at or under the reservation, and the ledger settles to it | pass | 0.2317 USD of 5.34 reserved; [LEDGER.md](LEDGER.md) |
| 10 | `exp_demo` finishes all 24 units of the built-in `record` operation on the real model, and its analysis runs | pass | 24 of 24 units done; the analysis read all 24 arrays after they were fetched back, each matching its checksum |
| 11 | Before the launch, the upload path's privacy check accepts the private dataset; with the real keys set, the launch's key check does not refuse the real job folder | pass | the privacy check file; the launch in the log |

## What it cost

| Part | USD | From |
|---|---:|---|
| The machine, 19.8 minutes at 0.69 USD an hour | 0.2277 | the host's receipt, an upper bound |
| of which `surprisal_demo` used 46 s | 0.0089 | its own receipt |
| of which `length_demo` used 281 s | 0.0538 | its own receipt |
| of which `exp_demo` used 46 s | 0.0087 | its own receipt |
| of which boot, idle waits and the close took 816 s | 0.1563 | the host's bill; no study's receipt holds it |
| The judge, 45 calls | 0.0040 | the call log |
| **Total** | **0.2317** | |

Settled in the ledger, as the chain printed it: `surprisal_demo` 0.1652 (its 0.0089 plus the 0.1563 of the machine it
started), `length_demo` 0.0578, `exp_demo` 0.0087. The plan expected about 0.30 USD. The provider's invoice is the
bill; these numbers come from minutes and prices. The two paid runs together cost 0.4541 USD of the 10 USD budget for
testing the kit.

Two of every three cents (0.1563 of 0.2317 USD) again went to time when no study was running: 7.0 minutes from the
launch request until the first study could start, 14 seconds between studies, and 6.3 minutes after the last unit to
stop the host, fetch the last files, end the instance and see it gone.

## The two runs side by side

| | First run | Second run |
|---|---|---|
| Code | an earlier state | the code after the audit (three fixes to local code came later) |
| Studies in the chain | 2 | 3 |
| GPU type and price | `gpu_1x_rtx6000`, 0.69 USD an hour | the same |
| Launch request to the host's first order | about 6.5 minutes | 7.0 minutes |
| Terminate request to seen gone | 6.3 minutes | 5.7 minutes |
| Machine minutes | 19.0 | 19.8 |
| `surprisal_demo` | 0.99875 | 0.99875 |
| `length_demo`: result; tokens, detailed and brief | 1.0; 135 to 207 and 18 to 39 | the same, to the token |
| Judge | 45 paid calls, 48 of 48 scored, 0.0039 USD | 45 paid calls, 47 of 48 scored, 0.0040 USD |
| Cost | 0.2224 USD | 0.2317 USD |

The sampled answers of `length_demo` have the same token counts in both runs: the sampling is seeded, and it
reproduced on the same GPU type. The judge is not seeded, and it differed by one reply.

## What the run found

Nothing failed on the rented GPU. Two things are worth knowing:

- **A judge reply that hits its own limit leaves an answer unscored.** The kit recorded the cut reply
  (`stop: max_tokens`) and gave that answer no score, which is the honest outcome. But the results page did not say
  how many answers the judge had scored. `report` now adds a line when a grader leaves units without a score. Give a
  judge's reply more room than 200 tokens.
- **A study that attaches to a warm host runs on that host's machine type.** `exp_demo` lists only `gpu_1x_a10`, and
  it ran on the `gpu_1x_rtx6000` that the first study had started. Its slot was capped at its own worst-case cost.
  This is how warm hosts work, and [docs/GPU.md](../GPU.md) now says so.

The free checks around the run found more than the run did. A clean install with the quickstart's test switch still
set failed two of the kit's own tests; a second read of the documents against the code found 60 sentences to
correct; several holes around the money checks were closed; and timing the tutorial afterwards showed that a second
`smoke` ran nothing (fixed, see above). The README's
["What a paid run costs"](../../README.md#what-a-paid-run-costs-and-how-it-is-bounded) section is the result.

## What the two runs did not test

Say this to anyone who asks whether the kit "works":

- more than one GPU, or a second kind of GPU;
- a capacity wait longer than one read, a slow boot, or a host that never answers;
- a crash, a restart of the launching machine, or the watchdog ending a machine at its deadline;
- a health check or a spend cap cancelling a study on real hardware;
- the built-in `ablate`, `steer`, `score_text` and `agent_episode` operations on a rented GPU (`record` and `generate`
  have now run there);
- result files large enough to matter (the arrays here were about 40 kB each);
- models above 4 billion parameters;
- the shared GPU board, `interactive`, and a hold after a failed health check;
- the optional launch gate inside a coding agent's tool;
- anyone outside the project this kit was cut from.
