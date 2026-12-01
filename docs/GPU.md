# GPU guide: running, watching and rescuing a paid session

Read this when you must run a study on a rented GPU. Design and rules are in [ARCHITECTURE.md](ARCHITECTURE.md).
A paid run needs the user's words in your session, a ledger reservation and a passing smoke. One provider is
supported: Lambda Cloud. Money numbers below are bounds, not invoices.

## If your machine restarts

The watchdog, the cost-cap controller and the side fetcher are processes on the machine that launched the GPU. If that
machine restarts or loses power, they die. Nothing on the GPU host and nothing at the provider ends the instance, and
the host holds no credentials, so it cannot end itself. **The instance keeps billing until you end it.** Act first,
then look into why. Run these in order; each is safe to repeat:

1. `python -m interplab.exp warm status` lists the warm and held hosts this checkout knows about.
2. `python -m interplab.infra.gpu_access --out runs/access.json` lists every live instance on the account (read-only;
   it needs `LAMBDA_CLOUD_API`). This is the check that counts: the registry in step 1 can be empty after a lost disk.
3. If a run was going, give the same `exp run SPEC ...` command again. The pool re-attaches live workers, restarts
   their helpers and goes on. Done units are never redone. For a warm host without a run, use
   `python -m interplab.infra.shared_host reattach --dir runs/exp/<id>/warm_host`.
4. End what you do not need. `python -m interplab.exp warm release --all` closes only the hosts that a finished study
   left warm. It does not see the host of a run that was cut off (give the same `exp run` command again, step 3), or a
   host held after a failed health check (`python -m interplab.exp release SPEC`). A warm host can also be stopped with
   `python -m interplab.infra.shared_host stop --dir runs/exp/<id>/warm_host --now --wait`. As a last resort,
   terminate the instance in the provider's console.
5. If only an instance is left and no session folder: `python -m interplab.infra.lambda_session rebuild --state NEWDIR
   --instance-id ID --hourly-usd P --launch-requested-unix T0 --deadline-unix T1 [--fetch 'nm_*']`, then
   `python -m interplab.infra.attach_controller NEWDIR all_done --max-usd N` and
   `python -m interplab.infra.lambda_session watchdog --state NEWDIR`. **Write the instance id, price, launch time and
   deadline into `plans/` at launch**; this step needs them.
6. Settle from the receipts with `ledger settle` ([section 5](#5-money-safety-honestly)).

This path was tested piece by piece, never with a real restart of the launching machine
([section 8](#8-what-has-been-measured-and-what-has-not)). A timeout does not prove a launch failed: check the
instance list before you retry. Kill by exact process id.

## 1. What a paid run does, in order

```
python -m interplab.exp run SPEC --backend lambda --experimental --allow-launch --wait-capacity MIN
```

0. **The typed flag.** Paid GPU routes are experimental, so every command that can rent a GPU refuses unless you add
   `--experimental`. It is checked first, before the ledger or any network call, and the refusal points to
   [LIMITS.md](LIMITS.md) (the honesty page). It covers `exp run`, `exp chain`, `core.launch start`, `lambda_session launch`,
   `shared_host start`, `gpu_pool run` and `gpu_board take`. A slot on a shared host whose own record says it is a
   rented GPU needs `--experimental` and `--allow-launch` on any `--backend`, also `pool-local`; an emulated local
   host needs neither. An automatic take of an offered warm host happens only inside a `--backend lambda` run, which
   already passed `--experimental`. `exp interactive` skips the rules, the smoke test and the lock, so it
   refuses a paid backend outright. Under `INTERPLAB_TEST=1` every paid route refuses, flag or not: a rented GPU would
   only run the tiny test model.
1. **Gates.** The ledger should hold the worst case under the study id (`ledger reserve`). `run` refuses without it,
   but `--no-ledger` skips the check, so it is a rule the agent follows, not a wall. The
   design rules run in `run` mode: errors, a passing smoke for this exact spec, locked fields unchanged. When the
   study gives an output estimate, the disk check needs free space for it plus 2 GB (less when results are uploaded and
   evicted as they land). With no estimate the check is skipped, and the run only logs that.
   Stale `STOP`, `CANCEL` or `HOLD` files from an ended pool are moved aside; a pool that may still be live refuses the run.
2. **Lock.** `lock.json` is written, then units are sent. A study that already holds data but has no `lock.json`
   is refused (the message says how to recover: restore the file, `clear-test`, or copy only `study.json`, `study.py` and
   the op files to a new folder with a fresh study id). An analysis or report on a fresh study does not count as data. A lambda run
   that starts its own host needs `--allow-launch` and `--wait-capacity` above 0, or it refuses. A run that attaches
   to a paid warm host launches nothing and needs only `--experimental` and `--allow-launch`. The flag is typed by whoever runs the command, so it records the user's approval;
   it does not prove it.
3. **Pre-launch check** (on the exact job folder): no text shaped like a known key, and no value of a key variable
   that is set, in any file; no host file imports `interplab` or names a key variable; every repo the host reads is
   public, ungated and pinned to a commit; the boot bundle fits 900,000 bytes. The launcher runs the same key check on
   the commands it will run on the host and on any uploaded file. The names and shapes are `host.key_vars` and
   `host.key_patterns` in `interplab/config/host_config.json`. Then the live instance count (plus other sessions' claims, if the board is on) must be
   under `max_gpu_instances` in `settings.json` (`INTERPLAB_MAX_INSTANCES` wins over the file; default 2).
4. **Capacity wait.** `interplab.core.launch start` starts the **watchdog first** and waits until it says it is ready.
   It has no default instance type: `--types` is required, so a launch never takes a type, or a price, that nobody
   named. `exp run` passes the types from the study's `hardware.gpu_types`. It then reads the provider's capacity list every 5 seconds (a failed read doubles the pause up to 30 s). When a
   type shows capacity it posts the launch from the same process. A type quoted above the price the study was costed
   at (`hardware.gpu_types`, the highest price) is skipped; the wait goes on. Nothing is billed while waiting. The
   provider allows one launch request per 12 seconds.
5. **Launch and boot.** The session process adopts the instance and polls it. The boot script (cloud-init) unpacks the
   job, installs `uv`, builds a Python 3.12 venv, installs the pinned packages (`pins.host_packages`), downloads the
   pinned model with no token, then runs `nm_job.py serve` (or `nm_shared.py serve` on a warm host) and
   `runner.py finish`. Each phase stamps a clock line into `job.log`.
6. **Reaching the host: HTTPS to its Jupyter server only.** Agent sandboxes often allow outbound HTTPS and block SSH,
   so the kit never uses SSH. The instance listing carries a Jupyter URL and token; the kit builds its file channel
   from them. A network error or a proxy refusal is not a lost host: the loop rides out 15 minutes of outage.
7. **Orders and results.** The pool writes numbered orders files (`orders_NNNN.jsonl`, each line carries the config
   hash) as **new files only**. The host runs them and writes each result atomically as
   `nm_<kind>_<order>_<part>.<ext>` (at most 64 MB each), then `nm_index_NNNN.json` with the sha256 and size of every
   file. The pool fetches each unit's files as they appear and, when the index arrives, re-checks every file against it
   and refetches a mismatch. The **side fetcher** (`core.launch fetch`) copies result and progress files to `early/` every 60 seconds.
8. **Deadline and cap.** The **watchdog** ends the instance at the receipt's deadline (`launch request + max_minutes`).
   The **cost-cap controller** (`attach_controller`) stops it at the done phase, or 4 minutes before the earlier of the
   deadline and the moment `--max-usd` would be spent at the launched price. On a plain host, the job also stops
   taking orders 15 minutes before the deadline (`job.deadline_margin_minutes`) and ends after 30 idle minutes
   (`job.idle_minutes`). On a warm host, a study's slot ends after 15 idle minutes, and the host itself stops 5 minutes
   before its deadline.
9. **Close.** A stop file goes to the host; results are retrieved; the instance is terminated (up to 8 tries); then the
   listing is checked for up to 25 minutes. Only when the instance is seen gone is `termination_verified` written.
   The check runs in three places (session loop, watchdog, the pool's close wait), so one failure does not hide a leak.
   After the run, confirm yourself: `python -m interplab.infra.gpu_access --out runs/access.json`.

Keep-warm is off unless you pass `--keep-warm MINUTES`. Without it the host closes at the end of the run; with it, step 9 happens at the idle stop or at `warm release` (section 3).

### Files a session leaves

Under `runs/exp/<id>/sessions/<run id>/session/` (a warm host: `runs/exp/<id>/warm_host/sessions/...`):

| File | Holds |
|---|---|
| `receipt.json` | Instance id, type, region, hourly price, `launch_requested_unix`, `deadline_unix`, phase times, `terminate_accepted`, `termination_verified`, `terminated_observed_unix`, `cost_upper_bound_usd` (or `cost_unknown`) |
| `launch.log`, `launch_timing.jsonl` | The launch, capacity checks and API timing |
| `watchdog.log`, `watchdog_ready.json`, `controller.log`, `fetch.log`, `pids.json` | One log per helper and their process ids |
| `launch_args.json`, `fetch_extra.json` | How the session was started; extra fetch patterns |
| `early/`, `out/` | Shards fetched during the run; the final retrieval (including `job.log`, `status.json`) |

The cost on the receipt is an **upper bound**: `(first seen gone - launch request) / 3600 x hourly price`. If it cannot be
computed the run says "cost UNKNOWN" and budgets count the hard limit; settle by hand from the provider's bill.

## 2. The work pool

`interplab/infra/gpu_pool.py` is the one GPU path. `exp run` uses it; you rarely call it yourself.

- **Units and batches.** A unit is one JSON row with a `unit_id`. One local queue (`units.jsonl`, `queue.json`,
  `queue_events.jsonl`) holds them as pending, claimed, done or failed. Each GPU is a worker that claims about
  `--batch-minutes` (15) of estimated work, sends one order, fetches results, and claims again.
- **1 to N GPUs.** N is `--max-gpus`, and never more than the user's `max_gpu_instances`. The first GPU always
  launches when there is work. An extra one launches only if more than
  `--min-work-minutes` (20) is left after one batch for each GPU still booting. `max_gpus.json` is re-read every 5
  seconds: `python -m interplab.infra.gpu_pool set-max-gpus --work DIR N`. One GPU is enough to finish.
- **A host dies or stalls.** A claimed unit whose worker dies goes back to pending. A worker with no finished unit
  for 10 minutes (or 1.5 times its longest unit, if that is longer) gets its stacks dumped to `workers/<id>/stall_*.txt`, its units go back, and it is closed. A unit
  that fails twice on the host, or loses three workers, is marked failed and reported (the study sees an error
  result). A session found dead is moved to `lost` and a new one opens.
- **Stop and cancel.** `STOP` in the work dir: nothing new is claimed or launched; running batches finish.
  `CANCEL`: also cuts running orders; each worker fetches what finishes within 120 seconds, puts the rest back as
  pending at no cost, and closes its host. Commands: `gpu_pool stop --work DIR`, `gpu_pool cancel --work DIR`. A health
  or spend cancel in `exp run` does the same as `cancel`.
- **Hold on fail and resume.** `exp run --hold-on-fail MIN` cancels like the above but keeps the booted GPU idle (and
  paid) up to MIN minutes, never past `max_minutes`. It writes `HELD.json` and lists the host in `warm status`. Fix
  the code in a fresh checkout, then `exp resume SPEC --code-dir DIR` (changed files go to the host, handlers reload,
  pending units run) or `exp release SPEC` (close now).
- **Commands.** `python -m interplab.infra.gpu_pool status --work DIR [--json]` shows counts, workers, rate, ETA and
  USD. `set-max-usd --work DIR ADD_USD` raises the pool's cap (approved, reserved money only). For `exp run`,
  `DIR` is `runs/exp/<id>`. `gpu_pool run` takes an adapter and a units file; use it only for work outside the study
  framework.
- **Disk.** One local copy of each result. Results are evicted after a verified upload; the worker waits for
  eviction when under 1 GB is free, and keeps a ballast file so the stop file can always be written.
- **Pool files** in the work dir: `pool.log`, `pool_status.json` (rewritten at least each minute), `progress.json`,
  `pool_receipt.json` (total and per worker), `receipts/<worker>.json`, `workers/<id>/`.

## 3. Warm hosts and the shared host

A boot takes 6 to 19 minutes, so the next study should not pay it again.

- **Off unless you ask.** `exp run --keep-warm MINUTES` turns it on (one GPU; it needs `--max-gpus 1`). Without it the
  host closes at the end. `--no-keep-warm` is still accepted and changes nothing. Idle minutes cost money, so only
  turn it on when the next study is ready. `--keep-warm` and `--hold-on-fail` cannot be combined.
- **What the host is.** Keep-warm runs the study on a **shared host** (`infra/shared_host.py`) in
  `runs/exp/<id>/warm_host`: one GPU that runs several studies in turn, each in its own slot.
- **Kept or closed.** A normal end, a failed unit, a health cancel, an error in your study code or Ctrl-C keeps the
  host. A cost cap, a deadline, unfinished units, a host or pool failure, out of memory, or an unknown stop reason
  closes it at once. A host is never held in its last 2 minutes before the deadline.
- **Idle stop.** The host's supervisor stops its job after `MINUTES` with nothing queued. That stops the job, not the
  machine: **the controller or the watchdog on your machine then ends the instance.** Nothing on the host powers it off.
- **Attach.** A later `run` that also passes `--keep-warm` reads the registry (`runs/exp/WARM_REGISTRY.json`, or `$INTERPLAB_EXP_WARM_REGISTRY`) and
  attaches to a live host of the same kind that has at least `max_minutes` + 2 minutes left. The pick does not
  compare host files or package pins: if they differ, the attach is refused when the slot opens and the run fails, so
  release the host and relaunch after you change host code. A study that attaches runs on that host's machine type,
  whatever its own `hardware.gpu_types` lists; its slot is capped at its own worst-case cost. It logs which host it
  picked. `--shared-host DIR` (or a `study.json` whose run left a warm host)
  names one explicitly; an attach still needs `--experimental` and `--allow-launch`. Your own `max_minutes` and cap bound your slot.
- **Money.** A study's own receipt (`studies/<id>/receipts/costs.jsonl`) holds its seconds on the host at the host's
  price, model load included, plus its API calls. The machine's boot, idle waits and close are in the host's bill and
  in no study's receipt. The study that started the machine carries that part when you settle. `chain` prints a
  "money" block with the `ledger settle` line for each study, `warm release` prints the host's bill, and a study's
  `report` adds a line when that study started the machine. `python -m interplab.infra.shared_host receipt --dir DIR`
  splits the total so the parts add up exactly. `warm status` shows the idle cost so far and the worst case still to come.
- **A pipeline of studies.** `python -m interplab.exp chain SPEC SPEC ... --backend lambda --experimental
  --allow-launch --wait-capacity MIN [--keep-warm MINUTES]` checks every link first (design rules, smoke receipt, ledger reservation, the launch flags and
  that the provider key is set), then runs each as a normal `run` and `analyze`. The instance limit is checked when a
  link launches. With `--keep-warm`, each link attaches to the warm host of the one before, and the chain closes the host at
  the end (`--leave-warm` keeps it). It stops at the first link that did not pass; `--keep-going` goes on after a bar
  that was not met or not decided, never after a cancel, a refusal or an error. Exit code 0: every link passed; 1:
  refused before anything ran; 3: stopped or not every link passed. The record is `<raw root>/chains/chain_<time>.json`.
- **Commands.** `python -m interplab.exp warm status [--json]`; `warm release --all` or `warm release SPEC` (close,
  verify, record held minutes and USD in `WARM.json` and `pool_receipt.json`); `release SPEC` after a normal end does the
  same. **A finished study with nothing queued within 30 minutes: run `warm release --all`.**
  Under `shared_host` there are also `start`, `status`, `queue`, `reattach` and `stop [--now] [--wait]`.

### Several studies in a row

`python -m interplab.exp chain SPEC SPEC ... --backend lambda --experimental
--allow-launch --wait-capacity MIN` runs studies one after another. Every link is checked before anything runs (design
rules, smoke receipt, ledger reservation, the launch flags and that the provider key is set). A later link's inputs, its
judge key and the disk space are checked when its turn comes. Each link is a normal `run` then `analyze`, and the chain
stops at the first link that did not pass. `--keep-going` goes on after a bar that is not met or not decided, never
after a cancelled run, a refusal or an error. With `--keep-warm MINUTES`, the next link attaches to the warm host of the
one before, and the chain closes the host at the end (`--leave-warm` keeps it). Without it, each link boots its own
machine. Exit code 0 means every link passed, 1 means refused before anything ran, 3 means stopped or not every link
passed. The record is `runs/exp/chains/chain_<time>.json`, beside the raw folders.

## 4. The shared GPU board

For several agent sessions that share one cloud account. **Off by default.** It lets them count GPUs together and
pass an idle warm host on. It is data, never approval: a taker needs its own approval and ledger reservation.

- **Turn it on:** set `INTERPLAB_GPU_BOARD` to `origin` (this checkout's `origin` remote; the words `1`, `on`, `true`
  and `yes` mean the same) or to a git URL or path. Nothing needs to be set to keep it off. Off words (`off`, `0`,
  `false`, `no`, `none`) turn it off; `--no-board` does so for one `run`. Under `INTERPLAB_TEST=1` it stays off unless named.
- **What it writes:** an orphan git branch `gpu-board` on that remote (`INTERPLAB_GPU_BOARD_BRANCH` renames it), one file
  `board/<session>.json` per session so two sessions never write one file. The local clone is in `runs/gpu_board/`.
  Session name: `INTERPLAB_GPU_BOARD_SESSION`, else automatic. It never writes an IP address, Jupyter link or token.
- **Effects:** a launch claim counts toward the instance limit and is pushed in the same step as the count, so two
  sessions cannot both take the last slot; a finished warm host is offered until its hold ends; `exp run` takes a
  matching offer by itself (`--no-shared-take` opts out).
- **Commands:** `python -m interplab.infra.gpu_board status|claim|release|offer|take|serve|receipt` (`status --no-lambda`
  reads no provider data). In the project this kit came from, a hand-over was never tested on a real GPU.

## 5. Money safety, honestly

The checks below are code that runs on your own machine. They hold on `exp run` and `chain` and the pool they use.
`interactive` runs only on free backends (`local`, `pool-local`): it skips the design rules, the smoke test and the
lock, so it refuses `--backend lambda`. The checks stop slips and shortcuts, not
someone set on getting around them.

**Checked by code**

1. **Worst case under the cap.** The worst case (`max_minutes` x top price x `max_gpus` + the API caps you declared)
   must be at most `cap_usd`, or `validate` and `run` refuse. `ledger reserve` refuses a total over the ceiling.
2. **Type and price.** A launch takes only a type the study lists, and none above the study's costed price.
   `INTERPLAB_LAUNCH_TYPES` can narrow that list; a type the study does not list is refused.
3. **The pool's money bound.** The pool refuses a launch that would pass `--max-usd`; live workers count at their hard
   limit. `gpu_pool set-max-usd` raises the bound of a running pool. It does not look at the ledger: reserve first.
4. **The watchdog** ends the instance at the session's hard deadline. It has no cost cap.
5. **The cost controller** ends the instance at the done phase, or 4 minutes before the earlier of two times: the
   deadline, and the time at which the cap would be spent at the launch price. Cost here is wall-clock minutes times
   the hourly price, not a metered bill. `--allow-over-cap` removes the cost half. If only the controller dies, the
   deadline is still enforced and the cost cap is not.
6. **The spend cancel.** When a unit finishes and the spend so far has reached `cap_usd`, the run is cancelled and the
   machine closed. The check runs when a unit lands, so one long unit is not cut by it: the watchdog and the controller
   bound the time. A health check that fires cancels the run and keeps the machine warm only if you passed `--keep-warm`.
7. **The instance limit,** read from the provider before every launch through the normal commands, the pool, a
   shared host and `core.launch start`. If the list cannot be read, nothing launches.
8. **The job on the host** stops taking orders 15 minutes before its deadline by default
   (`job.deadline_margin_minutes`). It checks between orders, so one order that never returns is not stopped by it.

**Rules the agent follows (advisory)**

- **Reserving in the ledger and settling from receipts.** `run` and `chain` check the reservation, but `--no-ledger` skips the check, a reservation is a number someone
  typed, and one reservation lets the same study run more than once. The optional
  [launch gate hook](../hooks/README.md) narrows this gap.
- **The `--experimental` and `--allow-launch` flags.** The commands refuse without them, so they are checked. What
  `--allow-launch` stands for, the user's approval, is not.
- **Staying under the ledger ceiling** for money the kit does not see.
- **Using the normal commands.** `core.launch start`, `lambda_session launch`, `shared_host start` and `gpu_pool run`
  start a machine without the design rules, the smoke test or the ledger. Each needs `--experimental` and `--allow-launch`, and each runs
  the key check. The first three also need `--types`; `gpu_pool run` without `--gpu-types` takes the types of its
  config. `lambda_session launch` checks no instance limit and takes a price ceiling only if you pass
  `--max-hourly-usd`. `core.launch start` starts the watchdog and the side fetcher but not the cost controller: start
  `attach_controller` yourself, or only the deadline bounds the spend.

**What does not bound the spend**

- **The watchdog, controller and side fetcher run on the machine that launched.** If it restarts, they die. The job
  on the host stops taking orders before its deadline, but it holds no provider key, so it cannot end the instance: the
  instance keeps billing until someone ends it or restarts those helpers.
- The provider has no spend cap that this code uses. Billing after a missed termination is not bounded by the kit.
- A launch request that times out may still have created an instance. The kit looks it up by name and stops
  rather than post a second one; the watchdog keeps reconciling. Check the instance list.
- A cost shown on a cost line or a receipt is an upper bound (minutes times the hourly price). The provider's invoice
  is the bill. "Termination verified" means the provider's list no longer showed the instance.
- With the board off (the default), two machines that launch in the same seconds each read the instance list on
  their own, so both can pass the limit check.

**After a restart of your machine:** see [If your machine restarts](#if-your-machine-restarts). Then settle with
`ledger settle --step ID --usd X --receipt PATH` from the receipts: `chain` prints that line for each study, and
`warm release` prints the machine's bill.

## 6. Results storage

- **Off unless you pass `--hf-sync PREFIX`** (any backend; the prefix is the whole folder in your dataset, for example `studies/my_study`). It needs both `HF_TOKEN` (write access) and the
  dataset name (`hf_dataset` in `settings.json` or `INTERPLAB_HF_DATASET`, `user/name`). With either missing the run
  prints one warning, **uploads nothing**, and goes on: results stay on this disk. Create the private dataset once with
  `python -m interplab.infra.hf_store create`. The token stays on your machine; the pre-launch check refuses a job that holds one.
- **Upload.** One batch after each wave and every `--hf-sync-every` (20) units, in one commit. A file counts only when
  the repo lists it with the local size. `hf_sync.json` holds repo, prefix, and per file sha256, size, commit,
  `verified`, `evicted`.
- **Eviction.** Non-JSON files (arrays) are deleted locally only after verification and after the manifest is
  written. `--keep-local` keeps them. JSON is never evicted. `Study.load` fetches an evicted file back on demand, checks
  its sha256, and drops it again once a cache bound (512 MB; `--capture-mb`) is passed.
- **Commands.** `exp hf-sync SPEC [--hf-sync PREFIX] [--wait S]` uploads what a crash left; `--evict-now` frees disk
  from verified uploads with no network. `--no-hf-sync` is still accepted and changes nothing. Without a prefix, `exp hf-sync` uses `<hf_prefix>/<study id>` (`hf_prefix` in `settings.json` or `INTERPLAB_HF_PREFIX`, default `studies`).
- Keep free disk above 3 GB; `INTERPLAB_MIN_FREE_GB` changes the pool's disk-guard threshold.

## 7. Checks you can run for free

| Command | Shows |
|---|---|
| `python -m interplab.doctor` | Versions, tiny model, which account variables are set (names only), settings, ledger |
| `python -m interplab.infra.gpu_access --out FILE [--instance ID]` | Provider instances and Jupyter login. Read-only; needs `LAMBDA_CLOUD_API` |
| `python -m interplab.core.launch status --session DIR` | A session's receipt, phase, progress and fetched files |
| `python -m interplab.infra.gpu_pool status --work DIR` | Queue counts, workers, rate, ETA, USD |
| `python -m interplab.exp run SPEC --backend pool-local` | The real queue and host code on emulated hosts; no cost |
| `python -m interplab.infra.smoke_gpu_pool` | Pool smoke; prints `SMOKE OK` (about 15 s) |
| `python -m interplab.exp warm status` | Live warm and held hosts |

Use `INTERPLAB_TEST=1` and no keys for the emulated ones. Without it, `--backend local` and `pool-local` refuse
unless you pass `--real-model`, which downloads the study's real model to this machine. `smoke` already runs one unit
of each GPU op on `pool-local`.

## 8. What has been measured, and what has not

The numbers below come from the project this kit was cut from: 8 boots of one GPU type (an H100 PCIe) in one region, read
from receipts. `interplab/exp/receipts.json` holds the boot, close and fetch rows (its boot note quotes 17.4 min as the
slowest, which is the slowest time to a reachable Jupyter server; the slowest billed boot was 19.1 min). They are not measurements of this kit.

| Phase | Result |
|---|---|
| Launch posted to job answering (the billed boot) | 5.9 to 19.1 min, median 9.4 over 8 boots; slow case planned at 25 min |
| Launch posted to Jupyter reachable | 5.2 to 17.4 min, median 7.9 |
| Capacity wait before the post | 4 s to 21.6 min, median 4.7 (5 waits) |
| Worst total seen | 21.6 wait + 17.3 boot + 1.7 model load = 40.7 min |
| Terminate request to instance gone | 4.8 min expected, 6.3 slow (two measurements) |
| Final fetch plus close | 6.8 min planned, 10.3 slowest seen |
| Package install and model download | 2.4 min (one measurement; the slow value is a guess) |

Two of the 8 boots took about 17 minutes each, which may be a fixed provider delay; two samples cannot show it. Three hosts that
never came up were reported, second hand, as replaced after about 20 minutes. The session gives up waiting for Jupyter 15 minutes after
the instance is active (`lambda_session launch --endpoint-wait`, default 900 s); terminate and replace a host that is still booting after 20 minutes.

Not proven in the kit: a hand-over through the board; keep-warm with more than one GPU; the attached-filesystem
cache in the boot script (`--file-system` on `core.launch start`; one real attempt was cut short); the effect of a
container restart on every helper at once (each piece is tested alone).

**The kit's own first paid run** ([record](first_paid_run/README.md), 28 November 2026). A clean copy of the kit ran
`surprisal_demo` and `length_demo` in one `chain` command on one `gpu_1x_rtx6000` at 0.69 USD an hour. Both met their
bars (0.9988 and 1.0, bars 0.9). The host answered about 6.5 minutes after the launch request, the second study
attached to the warm host, and the instance was gone 6.3 minutes after the terminate request. The machine ran 19.0
minutes (0.2185 USD) and the judge made 45 paid calls (0.0039 USD): 0.2224 USD in all, against 4.05 USD reserved. After
the run the provider listed no instance.

**The second paid run** ([record](second_paid_run/README.md), the same day, on the code after the audit). The same
chain with `exp_demo` added as a third link, again on one `gpu_1x_rtx6000` at 0.69 USD an hour. All three studies met
their bars (0.9988, 1.0 and 1.0). The host took its first order 7.0 minutes after the launch request, both later
studies attached to the warm host, and the instance was gone 5.7 minutes after the terminate request. The built-in
`record` operation wrote 24 small arrays; they were uploaded, verified, deleted locally and fetched back with a
checksum for the analysis. The machine ran 19.8 minutes (0.2277 USD) and the judge made 45 paid calls (0.0040 USD):
0.2317 USD in all, against 5.34 USD reserved. One judge reply was cut at its own 200-token limit, so 47 of 48 answers
have a judge score.

These are two runs on one GPU type. They did not test more than one GPU, a long capacity wait, a restart of the
launching machine, the watchdog firing, a health check or a spend cap cancelling a study, the `ablate`, `steer`,
`score_text` and `agent_episode` operations, large result files, models over 4 billion parameters or the board.
`receipts.json` holds two rows from it: `boot_small_model` (6.8 minutes, one measurement) and the rate
`hf_generate_4b_one_at_a_time` (19.7 tokens a second inside the operation, 16.8 over the whole slot).

## 9. Limits

- **One provider** (Lambda Cloud): the API calls, instance names, receipt format and Jupyter transport are tied to it.
- **Your machine:** tested on Python 3.12 and Linux only. macOS should work and was not tested. Windows is not
  supported (the kit uses file locks through `fcntl`). The test jail is Linux only.
- **The host image** must be Ubuntu-like: the home is `/home/ubuntu`, the boot script runs as root, needs `nvidia-smi`,
  `curl` and internet access to download `uv`, Python 3.12, packages and the model from the public hub.
- Models are loaded ungated and pinned to a commit, with no token on the host.
- Capacity is the provider's: the kit waits, it cannot create it. The launcher has no default type. A study names its
  types and prices in `hardware.gpu_types`; the price rows in `receipts.json` (read on 28 November 2026) will go out of
  date, so read the provider's prices again before you cost a study.
- The job bundle (host files plus your op files) must stay under 900,000 bytes.
