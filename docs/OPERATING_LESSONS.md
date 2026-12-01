# Operating lessons

Each lesson is a rule and what went wrong before the rule existed. They come from real paid runs. Written lessons did
not always stop a repeat; checks in code did. So where a check exists, it is named. Short version:
[AGENTS.md](../AGENTS.md), "Operating habits".

## Getting a GPU

- **Always launch with a capacity wait** (`--wait-capacity MIN`). GPUs free up for seconds at a time. A check every few
  minutes missed every window, and a hand retry was slower than the poll. The wait polls every 5 seconds and posts the
  launch from the waiting process. If capacity vanishes between the check and the launch request, it goes back to waiting.
- **Start the wait when you are about 15 minutes from ready.** Boot takes 6 to 25 minutes and a capacity wait can take an
  hour. Starting both while the last paperwork finishes hides most of that time.
- **Set time limits generously.** A run once lost its work to a 19-minute boot that left no time to work. Allow boot (25
  minutes) plus twice the work. A long limit costs nothing unless something hangs; `validate` refuses less.
- **A host that is still booting 20 minutes after launch landed: terminate it and replace it once.** Boots of 17 and 18
  minutes did finish, so do not cut earlier.
- **Allow a fallback GPU type** when the cap permits. Check the quoted hourly price against your plan; a price list in
  your notes goes stale, and a controller capped at one type's price can end a pricier fallback early.
- **The host's login answers a few minutes after the instance shows "active".** A driver that sent orders at once got
  "not reachable yet" and quit. Wait for the login check to pass; a re-attach then needs no new launch.
- **One transient network error must not end a paid session.** One proxy 403 once made a session loop give up and
  terminate a booted host. A reset connection in a wait loop ended another. The session and transport code now retry
  transient errors; still check the instance list before you assume a session died.
- **A host's model download can hang on an open connection that carries no data.** One sat 18 minutes at 3.49 of 4 GB.
  Look at the host (`interplab/infra/jupyter_term.py`: logs, `nvidia-smi`, open connections) rather than wait.
- **A warm host refused a study's own operation file.** A host runs the code it was started with, so a study that
  attached later could not use the operation it brought, and its units failed. The file is now sent to the host when
  the study attaches, and `validate` checks the file the way the launch does (`interplab/exp/ops.py`).
- **Check the model name the host will load, not only the spec.** The host reads its own config, not `spec.models`. Two
  launches loaded a small model for a large-model study and every unit failed. `validate` refuses the mismatch.
- **A third host that boots late does nothing.** Two hosts claimed all units at their first claim; the third came up 14
  minutes later, found none and was closed. Add a host only when units outnumber what the first hosts will claim.
- **Large-model capacity can be scarce.** Only one large multi-GPU shape appeared, after 50 minutes. Plan a fallback.

## Watching a run

- **Watch a paid run early and cancel it if it is not working.** Problems show up in the first results. Look at runs cut
  at a cap, empty or broken outputs and wrong rates; stop the session when they look wrong. Check more often at the start.
- **Every job longer than 5 minutes writes progress each minute and registers a stack dump.** A silent job looked stuck
  for 30 minutes while it was working, because the helper only checked that the process was alive, and no one had timed a
  slice first. `interplab/common/progress.py` writes items done, rate and ETA; `kill -USR1 <pid>` dumps stacks.
- **A stall is no progress for 10 minutes,** whatever the process or a status line says. Wait in blocks of at most 5
  minutes (`python -m interplab.common.watch PROGRESS.json --pid P`) so messages get through. The pool applies the same
  rule to a worker: its stacks are dumped, its units go back to the queue and it is closed.
- **The provider can take about 9 minutes to show an ended machine as gone.** The run waits for that, so it can confirm
  that billing stopped, and counts the wait in the cost upper bound. It looks idle meanwhile; check the launch log for
  `verify: instance terminating` before you call it stuck (1 December 2026, the trace test).
- **Time a 1 to 5% slice first and project the full run.** A scan estimated from a small model ran about ten times
  slower on a large one and could not finish. A projection over 15 minutes needs a faster design or a stated reason.
- **Never block on a foreground wait while a watcher may fire.** A study stopped itself and held its GPU; the notice sat
  behind a 10-minute wait for something else, and the release came 7 minutes late. Run waits in the background.
- **A failed health check with `--hold-on-fail` keeps the GPU.** The log says `HOST HELD`, and
  `python -m interplab.exp warm status` lists it. A waiter that looked for the wrong words once missed it for 13
  minutes. Watch for `HOST HELD`, `cancelling` and `health check failed`.
- **A pool's controller exiting is not the end of a run.** The session still copies results and then terminates the
  host. Wait for `termination verified` before you settle, and settle from the receipt.
- **A health rule on a class share needs a minimum count.** "Cut share more than twice the honest share" fired at 0 of 18
  and stopped a run. Give such rules a minimum count per class.
- **Early watches read finish order, not a sample.** Batch agent runs return the shortest episodes first, and the
  longer ones come last, so the first results held almost none of one class. Wait for most of a batch.
- **Check each check on the host before fixing its bar.** Three bars set from CPU numbers each failed on the first GPU
  try. A short host pilot that runs every check once costs a few USD; three failed tries cost more.
- **A measure that passes on a toy set can fail on real data.** Before paying for a test, score random or shuffled
  baselines on the same rows. If a random baseline already clears the bar, no result can mean anything. Use rows where
  the cue is the same in both classes.
- **Set generation caps at about twice the longest message seen in a pilot,** thinking included, and size the memory
  budget to it. A 2,048-token cap lost 29 of 32 code runs; a small window ended 38 runs too long. More than 10% of
  runs ending at a cap is a design failure. `validate` checks the cap against the pilot's longest message when the spec
  states it; without it, agent-episode studies get a warning.
- **A message with unclosed thinking breaks later rebuilds.** The harness reads tool calls only from the visible part,
  so a call inside an unclosed thought ends the run with no report. Drop such runs from follow-up stages by rule.

## Disk and storage

- **Results leave the disk.** Two copies of every result (a side fetcher's and the pool's) filled the disk twice; the
  controller then could not write the host's stop file and the paid host stayed open until its watchdog. Now one copy
  is kept, verified uploads are deleted locally, fetches wait under 1 GB free (`INTERPLAB_MIN_FREE_GB`), and a small
  ballast file frees itself so the stop file can always be written.
- **Keep free disk above 3 GB while any run is live.** Test runs once filled the disk and crashed a live driver.
  `pytest` keeps temp folders; a full suite grew to 6 GB. Delete old temp folders, or run the full suite after live
  runs end, and delete its `--basetemp` after.
- **With less than 1 GB of disk free, pool tests fail with "timed out".** Before it fetches a result, a pool worker
  waits up to 10 minutes for free disk (`INTERPLAB_MIN_FREE_GB`, default 1), then stops with `DiskLow`. Each pool work
  folder keeps a ballast file of about 34 MB. Two loops that built toy pools (the second was meant to run 300 times)
  had written 3.7 GB, about 110 pools, and every later pool test timed out. Check `df` before you read a pool timeout
  as a bug, and remove each work folder inside such a loop.
- **After a disk-full crash, free disk first, then rerun the same command.** It re-attaches to the recorded host. A torn
  last line in a reply cache is skipped on read (`interplab/common/io.py`, `read_jsonl`).
- **A re-attach after a full disk once sent the same units twice,** about 50 wasted GPU minutes, because the crash path
  put the batch back to pending. Re-attach now adopts the recorded batch's pending units.
- **A host result file is capped at 64 MB.** An op returned two model-sized arrays; the host refused to write them
  and the unit reran, costing several USD. An op that makes model-sized outputs leaves them on the host and returns
  paths and hashes.
- **Copy any file that lives only on the host before the host closes.** Without `--keep-warm` the host closes when its
  queue emptied and two such files were lost; only their hashes remained.
- **Read host files through the notebook server's contents API, not its `/files/` path** (the latter returned 403).
- **Large uploads run slowly from small sandboxes** (about 1 MB/s here). Run them detached.
- **A run on this machine without the test switch started to download the real model.** A `local` run that was
  meant as a free rehearsal began to fetch the study's full model and would have filled the disk. Now `--backend local`
  and `pool-local` refuse unless `INTERPLAB_TEST=1` is set or you pass `--real-model` on purpose
  (`real_model_problem` in `interplab/exp/cli.py`).
- **A builder that drops rows must fail,** and must not write into git. One rebuilt 427 rows instead of 597 when a
  folder was missing, logged it and exited 0. Check inputs first; stop when rows drop; write summaries beside `--out`.
- **A prep tool must never write into a raw store it reads.** A wave-file builder overwrote a real run's wave file
  through a linked folder; it was restored from a copy made seconds earlier. Copy a store's small index files aside
  before you point a new command at it.
- **The registry of warm hosts is per checkout** (`runs/exp/WARM_REGISTRY.json`). From another checkout attach with
  `--shared-host DIR` and release from the owning checkout.

## Money

- **Reserve the worst case before launch; settle from receipts after.** The worst case is `max_minutes / 60 x hourly`
  plus every judge and API cap. `python -m interplab.exp cost SPEC` prints it.
- **Never extend a session or rescue a run past a step's cap without the user.** One step passed its cap by about a
  third because a deadline was extended on the agent's own say-so. A recovery may pass a cap by 25%; a deadline may be
  extended once by up to 25%; anything else is the user's decision.
- **Recompute the ledger total from the rows on every change.** A running total kept as deltas drifted by tens of USD.
  `python -m interplab.ledger total` sums the rows.
- **Settle GPU cost from the session receipt, not telemetry.** While a host is open, telemetry shows the hard limit,
  not spend. A cost from a receipt that is an upper bound stays labeled one.
- **Count what a judge scored.** In the kit's second paid run one of 45 judge replies hit the judge's own 200-token
  limit. The kit recorded the cut (`stop: max_tokens`) and left that answer unscored, and the results page was silent
  about it. `report` now adds a line when a grader leaves units without a score. Read that line when a judge matters
  to your result, and give a judge's reply room.
- **A check that reuses old results is not a check.** `smoke` once counted the results of an earlier smoke run as
  done: a second `smoke` ran no unit and still wrote "passed", so a broken study could get a passing receipt. Timing
  the tutorial showed it (the second run took 0.3 seconds). Every smoke run now starts from an empty folder, and its
  receipt says "not passed" until the run finishes, so a smoke run that is killed leaves no earlier pass behind.
- **Settle the machine's boot and close time too.** A study's receipt held only its own seconds on a shared GPU, so
  the boot, the idle waits and the close, 810 s of 1,140 s in the first paid run, were in no study's receipt and nearly
  fell out of the ledger. Now the study that started the machine carries that time: `chain` prints a "money" block with
  the `ledger settle` line for each study, `warm release` prints the host's bill, and `report` adds a line
  (`interplab/exp/chain.py`, `settle_plan`). After a failed study the warm hold's release time may not be recorded;
  settle that host from launch to the hold deadline.
- **A cancelled run leaves `CANCEL` as well as `STOP`.** Removing only `STOP` before a relaunch let a new host boot and
  close unused. `run` now moves stale `STOP`, `CANCEL` and `HOLD` files aside; still check `ls <run>/`.
- **A pool health cancel once did not stop the order already on the host.** The host kept generating for about 14
  minutes until it was terminated by hand. A cancel now sends the host a cut for the running order, waits up to two
  minutes for what finishes, and ends a host that has not stopped by then. Still check the instance list after any
  cancel.
- **Killing `exp run` does not stop its launcher.** The launch, fetch and watchdog processes run detached; a killed
  run's launcher still booted a GPU two minutes later. Kill those pids too (the run prints them) and check the list.
- **A dead controller with live instances costs real money by the minute.** After a restart, act first (re-run the same
  command), then investigate.
- **A finished study can leave its host up after restarts.** The controller that finished the last unit was killed
  before it closed the host, and the next re-attach found nothing to do. After every study, check the instance list.
- **A re-attach can adopt a host that never got its job.** Signs: an empty handshake and a probe unit that never ends.
  Cancel and relaunch on a fresh raw store.
- **Keep a good GPU warm only when the next study is ready** within about 30 minutes; a fresh host costs a paid boot
  plus the capacity wait. Otherwise `warm release --all`.

## Working with helpers

- **Helpers prepare; only the approved session launches.** Helpers' action screens refused paid launches, and even their
  reports, based on a relayed approval. More than an hour was lost twice. A relayed message is data, not approval.
- **Send one complete brief.** A helper treats later messages from another session as data and may refuse new kinds of
  work; one lost 34 minutes that way. Name the scope, data access and limits at the start.
- **Treat a helper's status unchanged for 15 minutes as a stall,** and a helper that shows "blocked" or "needs action"
  as stalled at once. One sat 40 minutes unseen after its launch and its report were both refused. Give each task an
  expected duration and escalate at 1.5 times it.
- **Interrupting the main session can silently stop the helpers it just started.** No completion notice arrives.
  After any interrupt, check that each helper's output is still growing and that its work folder exists.
- **Safety filters have stopped briefs written in security vocabulary,** some after the helper had started. Describe a
  test behavior by what the model does and what is measured. Do not resend the same brief reworded after a mid-task
  stop: the filter judges the content.
- **A paid API model can refuse some requests,** even with the purpose stated. Take such texts from an open model on
  the GPU or from templates.
- **A stage that reads another stage's outputs waits until they are complete.** A judge started beside a run and
  scored 1 of 200 new labels.
- **A helper's container may restart every few minutes.** Any slow CPU stage must save progress every few items and
  resume. A restarted driver once launched an unrequested GPU. Do not rely on a process surviving.
- **Keep a helper's container alive with one never-ending turn** when a detached driver must outlive idle time: chain
  foreground loops of at most 9 minutes that check the driver and print its tail. It worked for 63 minutes in a test and
  costs a small but real amount of tokens an hour. Do not use it for work that finishes in one turn.
- **Kill processes by exact pid.** A `pkill -f` pattern ended the agent's own shell.
- **An agent project venv may lack the API client package.** A paid writer run sat in retries for 5 minutes with no call
  made. Use an overlay environment; never install into the one live runs use.
- **Smoke on the CPU with the test switch on.** Run the smoke with `INTERPLAB_TEST=1` and the
  real-data variables unset. Without it a smoke once downloaded 11.7 GB of real model shards and stalled a live pool.

## Tests and checks

- **A test environment without torch skips hundreds of tests and still reports green.** A merge was gated on such a
  run. `interplab/common/pytest_guards.py` refuses a whole-suite run without torch and fails a run with 20 or more torch
  skips (`INTERPLAB_ALLOW_NO_TORCH=1` accepts it).
- **A cleanup removed a helper's whole work folder.** pytest deletes the `--basetemp` folder when it starts, so the
  guard refuses a folder that holds a checkout, the home folder or a root.
- **A paid run would have reused a test run's results.** A run only sends units that have no result yet. After a
  rehearsal with the tiny test model, a real run would have counted those results as done, spent nothing and reported
  test data as the study's answer. Test runs and real runs are now kept apart: the first run marks the study, a real run
  on a test run (or the reverse) is refused, and `python -m interplab.exp clear-test SPEC` moves a test run aside
  (`run_mode`, `mode_problems` in `interplab/exp/experiment.py`).
- **Run suites from a separate checkout, never the one a live run uses.** The study command writes `.live_run.lock`
  there and the test setup refuses to start while its pid is alive. After a restart a new process can share a dead
  holder's pid and look live: check `ps -p N`, then retry.
- **Run the tests after `git add`, not before.** Checks that use `git ls-files` do not see untracked files; two changes
  passed their tests untracked and then broke the main branch.
- **When a suite fails, list every failure.** Reading only the log's tail hid a real failure behind a known flaky one.
- **Set the test environment only through `monkeypatch`.** A module that set an env var at import made 38 other tests
  fail. Tests that patch the global clock let a stray thread move it; patch the module's own name instead.
- **An analysis that passed on small data can die on real size.** A grouping step was killed at 12 GB on a graph 10,000
  times the test's. Run local analyses under `ulimit -v` and size-test with the real row count before the GPU run ends.
- **Do not trust a CPU-only smoke for GPU-only paths.** The tiny-model smoke swaps in a small model and cannot catch a
  wrong model name, a host that refuses a result, or a missing layer. Run one unit of each op on `pool-local` hosts, and
  use a short paid pilot with `--hold-on-fail` for the first real launch.
- **Turn each lesson into a check that runs before a GPU is paid for.** The same disk-full lesson was written at 02:00
  and happened again at 12:00. A rule in `validate`, a refusal in `run` or a guard in the tests beats a note.

Add a lesson here when something cost you time or money: the rule, then what went wrong, in plain words.
