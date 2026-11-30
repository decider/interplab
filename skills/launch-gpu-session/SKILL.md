---
name: launch-gpu-session
description: Launch, watch, recover and close a rented GPU session for a study - capacity wait, cost caps, restart-proof check-ins, warm hosts, termination check.
---

# Launch a GPU session

Commands run from the project root. The GPU provider's API key is `LAMBDA_CLOUD_API`; never print it. Nothing with
credentials goes to the host, so every model repository the job reads must be ungated and pinned. Examples use
`runs/x` for a session folder and `CAP` for the session's allowance in USD.

## Before launch

- The plan's amendment is written and **the user approved the spend in your session** (hard rule 2).
- Count instances on the account, every session included. The user's limit is `max_gpu_instances` in `settings.json`
  (default 2; `INTERPLAB_MAX_INSTANCES` wins): `python -m interplab.infra.gpu_access --out runs/access.json`
  (read-only; it prints a state such as `no_instances`, or `provider_api_error` without `LAMBDA_CLOUD_API`, and exits
  0 only when a host of yours answers). The pool runs at most the study's `max_gpus` single-GPU workers (or
  `--max-gpus`), and never more than that limit allows.
- Reserve the hard limit in the ledger first ([budget-ledger](../budget-ledger/SKILL.md)), under the study id:
  `max_minutes / 60 x hourly price`, plus every judge cap. `run`, `chain` and `interactive` check this for `lambda`,
  and refuse without it, but `--no-ledger` skips the check: never pass it on your own. The user can add the optional
  [launch gate](../../hooks/README.md), a hook that refuses a GPU launch typed in the agent's shell when the ledger
  does not cover it. It reads command text only and is not a wall.
- Smoke passed for the exact spec (`python -m interplab.exp smoke SPEC`), and `cost SPEC` is under the cap.
- A study that ran under `INTERPLAB_TEST=1` is a test run: `run` refuses until
  `python -m interplab.exp clear-test SPEC` moves it aside. Unset `INTERPLAB_TEST` in the launching shell too: every
  paid route refuses a test run.

## Launch a study

```
python -m interplab.exp run studies/<id>/study.json --backend lambda --experimental --allow-launch --wait-capacity 180 \
  [--max-gpus N] [--hold-on-fail 20] [--keep-warm M] [--hf-sync PREFIX]
```

- `--experimental` (paid routes are experimental; read docs/LIMITS.md), `--allow-launch` and `--wait-capacity` are all
  required to start a host on `lambda`; a run that attaches to a warm host needs only `--experimental` and `--allow-launch`. Whoever types `--allow-launch` records the user's approval; it does not
  prove it. Do not type it without the user's words and the ledger reservation.
- **Always add a capacity wait.** GPUs free up for seconds at a time, so a check every few minutes misses them. The
  wait polls every 5 seconds for up to `--wait-capacity` minutes and posts the launch the moment capacity shows.
  Nothing is billed while it waits. Start it when you are about 15 minutes from ready, so the wait and the boot overlap
  the last paperwork. Run it detached (below).
- The study's `hardware.gpu_types` names the types and prices it was costed at; a launch takes only those, at or
  under that price.
- `max_minutes` comes from the locked spec's `hardware`; `validate` refuses less than boot (25) plus twice the work.
  Cost the worst case from that limit, not a smaller one.
- **First launch of a new study: add `--hold-on-fail 20`.** A failed health check then keeps the booted GPU for 20
  minutes, so a quick fix needs `python -m interplab.exp resume SPEC --code-dir <fresh copy>` instead of a new capacity
  wait and boot. Close it at once with `python -m interplab.exp release SPEC` when the stop is the study's own rule.
  Watch the log for `HOST HELD`, `cancelling` and `health check failed`.
- **The GPU closes at the end unless you pass `--keep-warm M`** (one GPU, `--max-gpus 1`): after a normal end or a study
  failure the host then stays up idle for M minutes (`--no-keep-warm` is a harmless no-op; `--keep-warm` and
  `--hold-on-fail` cannot be combined). A later `run` attaches to it only if it
  also passes `--keep-warm`, and says so in one log line. A cost cap, a deadline, unfinished units or a host failure close it at once. A change
  to host code (`interplab/host/*.py`) is refused on a kept host: release and relaunch. **When the study is done and
  nothing is queued within 30 minutes, run `python -m interplab.exp warm release --all`**; it closes the host, checks
  termination and records held minutes and cost. `warm status` lists live hosts.
- **Results sync is off unless you pass `--hf-sync PREFIX`:** units then upload as they land and verified large files
  leave the disk (`--keep-local` keeps them). It needs `HF_TOKEN` and a private dataset
  (`hf_dataset` in `settings.json` or `INTERPLAB_HF_DATASET`; `python -m interplab.infra.hf_store create` makes it); without a token there is one warning and sync stays off. `run` refuses a launch whose estimated output will not fit the disk; with no estimate it skips the check and logs that.
- Several studies in a row on one GPU: `python -m interplab.exp chain SPEC SPEC ... --backend lambda --experimental
  --allow-launch --wait-capacity 180 [--keep-warm M] [--keep-going] [--leave-warm]`. Every link is checked first (rules,
  smoke, reservation). Each runs and is analyzed in turn; without `--keep-warm` each link boots its own GPU, with it the next attaches to the warm host. It stops at the first link that did not pass
  (`--keep-going` goes on after a bar not met or not decided, never after a cancel, refusal or error) and closes the
  host at the end. Exit 0: all passed; 1: refused before anything ran; 3: stopped. Record:
  `runs/exp/chains/chain_<time>.json`.
- `python -m interplab.exp interactive SPEC --max-usd U --max-minutes M [--backend pool-local] ...` runs ad-hoc units
  under its own cap on a free backend only. It skips the rules, the smoke test and the lock, so it refuses
  `--backend lambda`.
- Run the launch detached so stopping your shell does not kill it, and note the process id:
  `setsid nohup <command> > runs/x/run.log 2>&1 < /dev/null & disown`. Find the pid with `pgrep -f "interplab.exp run"`
  (`$!` inside an `&&` chain is a subshell).

For a job that is not a study, `python -m interplab.core.launch start --spec SPEC --session runs/x --types T1 T2
--max-minutes N --experimental --allow-launch --wait-capacity 180` runs one spec on one GPU. `--types` is required: there is no
default type, so a launch never takes a price nobody named. `--max-instances` defaults to the user's limit. It does
not check the ledger, the design rules or a smoke test, so reserve first. It refuses a command, a job file or an
upload that holds one of your key values, and a session folder that already holds a `receipt.json`. It starts the
watchdog and the side fetcher itself. It does **not** start the cost-cap controller: start
`python -m interplab.infra.attach_controller runs/x all_done --max-usd CAP` yourself (it terminates at the done phase
or 4 minutes before the deadline or the cap; `--allow-over-cap` only with the user's explicit approval), or only the
deadline bounds the spend. To restart a lost watchdog: `python -m interplab.infra.lambda_session watchdog --state runs/x`. Status: `python -m interplab.core.launch status --session runs/x`.

## Check-ins

- **Check early and often.** A stall found after 30 minutes wastes money. From launch, watch the log. Read progress
  within 10 minutes of each new phase (setup, model download, each pass) and compare it with your projection. Slower
  than projected: look at the host at once (`interplab/infra/jupyter_term.py`) and fix or stop it.
- `python -m interplab.exp watch SPEC` prints progress, health metrics and any cancel reason. For a job's own progress
  file: `python -m interplab.common.watch runs/x/progress.json --pid P` (waits at most 5 minutes, exit 0 finished,
  3 running, 4 stalled, 5 died, 6 no file). **A stall is no progress for 10 minutes**, whatever a status line says.
  On a stall, send `kill -USR1 <pid>` to dump stacks, then fix or restart.
- Cancel early if the run is not working: runs cut at a cap, empty outputs, wrong rates.
- Watch free disk (`df -h`); keep it above 3 GB while any run is live.
- A container restart kills background processes. Schedule check-ins with a tool that survives it, every 15 minutes in
  the first hour, then every 20 to 30. Write each message to stand alone: the study, the cap, the deadline, the
  commands. If you have no scheduler, write live sessions and restart commands into `plans/PROJECT_SETTINGS.md`.

## After the launching machine restarts

The watchdog, the controller and the side fetcher run on the machine that launched the GPU. If it restarts or loses
power, nothing on the host and nothing at the provider stops the instance, and it keeps billing. The host holds no
credentials, so it cannot end itself. Act at once.

1. `uptime`, then `python -m interplab.exp warm status`, then
   `python -m interplab.infra.gpu_access --out runs/access.json`. An instance of yours that is still listed is billing.
   `python -m interplab.exp warm release --all` closes only hosts that a finished study left warm. For any other
   instance go on to steps 2 and 3, or end it in the provider's console.
2. Check `pgrep -f "interplab.exp run"` for a live controller. Back up first: copy `runs/exp/<id>/queue.json` and
   `runs/exp/<id>/receipts/`.
3. Run the **same** `python -m interplab.exp run SPEC ...` command again, same environment. It prints
   "re-attaching worker" and "re-attached; going on with ... (N units unfinished)". Do not clear `STOP` or `CANCEL` unless you mean
   to resume a cancelled run: a burst of finished results arrives at re-attach and health checks run on all at once.
4. A stale `.live_run.lock` can block the retry if a new process shares the dead holder's pid: check `ps -p N`, then retry.
5. After a study ends, check the instance list again: a controller killed late can leave a finished host up. If an
   instance of yours is still active, terminate it (`interplab.infra.lambda_session` `Session(<dir>).terminate("<why>")`) and
   verify with `gpu_access`.
6. Session-folder runs: `python -m interplab.core.launch status --session runs/x`; if not terminated, restart
   `attach_controller` and `lambda_session watchdog` with their original arguments. Stale pids in `pids.json` are
   never a reason to signal a number.

## Changing a running job

- Over Jupyter you can add new files to the job folder and replace uploaded job files, but not replace or delete
  files the job wrote. Signal the host with a new file.
- **Extending a deadline:** one extension of up to 25% of `max_minutes` when the run would otherwise miss its deadline.
  More than that, or a rescue past the step's cap, is the user's decision. The deadline lives in two places (the
  launch process and the controller both hold it in memory), so kill both by exact pid (`kill -9`; a normal stop
  terminates the instance), add the minutes to `deadline_unix` in `runs/x/receipt.json` (write a temp file, then
  rename), record `deadline_extended` with the reason, and re-attach with `attach_controller ... --max-usd <new limit>`.
  Update the ledger row to the new limit.
- Killing `run` does not stop its detached launcher. Kill the launch, watchdog and fetch pids too, then check the
  instance list.
- `python -m interplab.infra.gpu_pool cancel --work DIR` cuts a pool; check the instance list after every cancel.
  `python -m interplab.infra.shared_host stop --dir DIR --now --wait` closes a stuck shared host.

## Close

1. The run's summary shows termination verified (or `warm release` printed it), and `gpu_access` shows nothing of
   yours active.
2. Stop any helper still running, by exact pid.
3. Settle the ledger ([budget-ledger](../budget-ledger/SKILL.md)). `chain` prints a `ledger settle` line for each
   study; `run` prints the command with the amount left open; `warm release` prints the machine's bill. A study's own
   receipt (`studies/<id>/receipts/costs.jsonl`) holds its GPU seconds and API calls. The machine's boot, idle wait and close are in the host's bill, so the study that started the machine
   carries them. Costs are upper bounds from minutes and the hourly price; the provider's invoice is the bill.
