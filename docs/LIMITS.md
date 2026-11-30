# Limits: what the checks stop, and what they do not

**Short answer.** The checks stop honest mistakes. They do not stop an agent, or a person, who sets out to get around
them. The checks run on the same machine the agent controls, as code and plain files it can read and change. This is not
a financial control. If you need a hard limit on spending, use a cap that the provider enforces, or a server that the
agent cannot change.

The kit is provided as is, with no promise of support (see [LICENSE](../LICENSE)). The paid GPU route is experimental.
Read this page before you add `--experimental`.

## What the kit is good for

- It catches slips: a study with no bar, a cap lower than the worst case, a launch with no reservation, a key pasted into a
  job folder, a code change that was never smoke tested.
- It leaves a record: the locked plan, the amendments, the receipts and the ledger rows are files you can read later.
- It makes a careless run harder than a careful one.

## What it is not

- **Not a financial control.** Every number the checks compare is typed by a person or an agent: the cap, the worst-case
  inputs, the reservation, the settlement. Nothing compares them with the provider's invoice. The invoice is the bill.
- **Not a sandbox.** Code in a study, a hook or a test can do whatever the user account can do.
- **Not a proof of approval.** `--allow-launch` and `--experimental` are ordinary flags. Whoever types the command types the
  flag, and the flag records a decision without proving who made it.
- **Not a guard against a determined agent.** An agent can edit the rules, the hook, the lock file, the ledger or the
  settings, or call a lower-level command. We list the ways we know of below. There are surely more.

## The paid route: a known gap you must plan for

- **Lambda has no provider-side spending limit that we could find, as of 29 November 2026.** Nothing at the provider stops a
  machine that keeps running. Check the provider's page yourself; this may change.
- **A dead laptop leaves the GPU billing.** The watchdog, the cost controller and the result fetcher run on the machine that
  launched the GPU. If that machine loses power or restarts, nothing ends the instance. The GPU host holds no key, so it
  cannot end itself. Find and end it yourself: `python -m studygate.infra.gpu_access --out runs/access.json`, then the
  provider's console.
- **The Lambda route drives each GPU through the Jupyter page that each Lambda machine offers.** Lambda can change that page
  without notice, and then launches, uploads or result fetches can fail. The kit has no second route.
- **Paid GPU routes are experimental.** Every command that can rent a paid GPU refuses unless you pass `--experimental`. The
  refusal is a prompt to read this page. It does not make a launch safe.

## Closed in stage 1

These were open before. Stage 1 of the release work closed them, with tests. The last four rows were closed after a
later fresh review (30 November 2026), and tightened after a check of that work the same day:

| Was open | Now |
|---|---|
| A paid launch needed only `--allow-launch`. | Every command that can rent a paid GPU (backend `lambda`) also needs `--experimental`. |
| A finished study kept its GPU warm for 30 minutes, and idle time cost money. | Keep-warm is off. `--keep-warm MINUTES` turns it on. |
| Finished units uploaded to Hugging Face whenever a token was set. | Upload is off. `--hf-sync PREFIX` turns it on. |
| `interactive` skipped every check and could start a paid run. | `interactive` cannot start a paid run. It still parses the old paid flags (`--allow-launch`, `--wait-capacity`, `--max-gpus`, `--no-ledger`) and ignores them. |
| `--shared-host` on a free backend could attach to a paid warm host, and `gpu_board take` could take another session's paid host, with no flag. | A shared host whose record is a rented GPU needs `--experimental` and `--allow-launch` on any backend, plus the ledger check. `gpu_board take` needs `--experimental`. Both refuse before any network call. |
| A study with data but no `lock.json` simply got a fresh lock. | A missing lock on a study that already has data (unit results, waves, cost receipts or a run marker; not an analysis file alone) means no run, on any backend. The refusal comes before any ledger read or warm-host attach. |
| The smoke receipt covered `study.json` only. | It also stores a `code_hash` over `study.py` and the operation files named in `op_files`. A receipt with no code hash, or a different one, is refused. A change to those files needs a new smoke. |
| The ledger check ran for some paid backends. | It runs for every backend except `local`, `pool-local` and `test`, including backends added later. |
| The key scan matched ten named variables and known key shapes. | It also catches the values of other variables whose names look like secrets. |
| Saved records had no version. | Every saved record the code writes (`lock.json`, the smoke receipt, run receipts, ledger rows) carries `"format_version": 1`. |
| `analyze` and `report` scored with today's `study.json` and never compared it with `lock.json`, so a bar edited after the data gave a verdict with no amendment shown. | Both refuse when the locked fields differ from `lock.json`, or when a study has data but no lock (`Experiment.analysis_problems` in `studygate/exp/experiment.py`). `report` checks this even when `results/analysis.json` exists, and scores again when that file came from another spec. |
| `STUDYGATE_TEST=1` with `--backend lambda` or a paid `--shared-host` rented a GPU that ran the tiny test model. | Every paid route refuses a test run first, flag or no flag, before any ledger read or network call (`paid.problem` in `studygate/common/paid.py`, used by `exp run`, `exp chain` and every launcher that calls `paid.require`). |
| `resume --code-dir` sent new host code to a live paid host with no key scan and no host-file check. | The resume runs the launch checks on the exact bytes it would send, read once into memory, so a file swapped on disk meanwhile cannot slip past (a key's value or shape, a `studygate` import, a named key variable). It sends nothing on a problem and returns the full list of findings (`resume_code_problems` in `studygate/infra/gpu_pool.py`). |
| The launch hook checked `--no-ledger` and ledger or settings redirects only with `--backend lambda`, and read `{--backend=lambda,}`, `--backend${IFS}lambda`, `bash -c $'...\x6cambda'` and `NAME+=` as harmless. | It also checks them for a run with `--shared-host` on any backend, and a redirect set on an outer `bash -c`, `sh -c`, `env ... sh -c` or `eval` (or exported before it) counts for the launch it wraps. It refuses any study or launcher command it cannot read (a `$`, a backtick, a brace list or a glob in an option, on any backend; ANSI-C quoting anywhere on a line that names the package), and treats as a redirect any word that names `STUDYGATE_LEDGER`, `STUDYGATE_SETTINGS` or `STUDYGATE_MAX_INSTANCES`, and `source`, `.`, `set -a`, `env $(...)` earlier on the line (`decide` in `hooks/launch_gate.py`). A plain local run with no `--shared-host` still passes, and `--amend "cost $5 more"` too. A last check also refuses, on a line that names a launch, a wrapper whose own words hold expansion (`bash -c "$(...)"`, `eval "$(...)"`), process substitution (`<(...)`, `>(...)`) and a shell function or alias defined on the line; a pipe into any command that names a shell or `xargs` (`| env -i bash`, `| busybox sh`); and `BASH_ENV=`, `ENV=`, `--rcfile` and `--init-file` as a redirect. |

A report of one of these as still open is a bug; see [SECURITY.md](../SECURITY.md).

## Still open: every way around the checks that we know of

### The design rules and the lock

1. **`--amend` accepts any text.** The words are stored in `lock.json` (field `words`, with the time and the locked
   hash before and after). `report` puts an "Amendments to the locked plan" block before "Short answer" in the RESULTS.md
   skeleton, one line per amendment and per deadline extension. Nothing checks that the words are the user's, and an
   agent can pass them itself. The block is written when `report` runs: an author can delete it from RESULTS.md, or write
   the results by hand. Read the lock file and the block before you trust a report.
2. **`lock.json` is a plain file.** Editing it, or deleting it from a study with no data yet, removes the lock. Git shows a
   diff, but nothing blocks the edit. `analyze` and `report` compare the spec with `lock.json`, so a lock edited to
   match a changed spec passes that check too.
3. **The lock is written when the first run starts**, not before. It only bites on a later run.
4. **Not everything is locked.** The model pin, the operations and their arguments, the graders and their caps, the
   hardware lists and prices, the measures other than the primary, the health checks, the claims and the controls can all
   change after data exists. The cap and the worst-case rule still apply. **The analysis code is not locked either.**
   `analyze()` in `study.py` (and the op files) can change after the data and flip the verdict. This is flagged, not
   refused: every `run` stores the hash of the study code it uses in `lock.json` (`run_code_hash`), and `report` puts a
   warning above "Short answer" when the code that scored the data differs from it. A new smoke does not move that
   hash. A lock written before this field existed falls back to the smoke receipt's code hash, which a new smoke does
   move. The hash is a plain field: an author can edit it or run again on the new code to make the warning go away,
   and it covers only what the code hash covers (item 9). Git history is the only full record of the code that ran.
5. **One free deadline extension.** `hardware.max_minutes` may rise once, by up to 25%, with no amendment words.
6. **Some rules apply only when the spec asks for them.** A rule about twins applies only if the spec claims a detection.
   A model loaded through an operation argument is not checked by the pin rule. The generation-cap rule needs a pilot
   figure that the author fills in. Several rules only warn, and a warning does not block. The time-limit rule reads the
   author's own work estimate.
7. **The rules check that a field exists, not that its number is true.** The author can set the cap, the price list and the
   estimates before the first run. Editing `rules.py` or the spec to fit is always possible.

### The smoke test

8. **A smoke receipt is a plain file** with two hashes in it (`spec_hash` and `code_hash`). Anyone can write one with
   the right hashes.
9. **The code hash covers less than the code that runs.** `Experiment.code_paths` is `study.py` plus the files in
   `op_files`, and nothing else. It does not cover a module that `study.py` or an op file imports from another place
   (a helper in the study folder or elsewhere), the host files the kit ships to the GPU, or the installed version of the
   kit and of the libraries. A change to any of those keeps the old receipt valid. A study with no `op_files` entry for
   an op file hashes `study.py` alone. The hash uses file names and bytes, so a rename of a covered file changes it.
10. **Smoke covers only the first wave,** and only the first few units of each arm. An operation that first appears in a later
   or adaptive wave is not exercised.
11. **The emulated host is this machine with a tiny test model.** It cannot show GPU memory use, a real model's behavior or a
    real host's boot.
12. **A smoke run with `--no-pool-local` writes a receipt** that a rented-GPU run refuses but a local run accepts.
13. **For a study that calls an API, the smoke test uses mock replies.** It does not test a real call.

### The ledger and the cost bound

14. **`--no-ledger` skips the ledger check** on `run` and `chain`.
15. **The low-level launchers skip the study checks.** `studygate.infra.gpu_pool run`, `studygate.core.launch start`,
    `studygate.infra.lambda_session launch` and `studygate.infra.shared_host start` run no design rule, no smoke check, no
    lock check and no ledger check. They need `--allow-launch` and `--experimental` (each refuses without both, and each refuses a test run) and they run the key scan, and nothing more.
    `lambda_session launch` also checks no instance limit. `shared_host start` and `gpu_board take` take the reserved
    amount as a typed number (`--reserved-usd`). Neither reads it from the ledger, so it can be any number
    (`studygate/infra/shared_host.py`, `studygate/infra/gpu_board.py`).
16. **Settlement is typed by hand.** `ledger settle --usd X` takes a number. The receipt path is stored, not read. An agent
    could settle low.
17. **The ledger is plain files.** Rows can be edited or deleted, the config can be changed, `STUDYGATE_LEDGER` can point to
    another ledger, and `ledger init --raise-to` raises the ceiling with no check that the user agreed (it leaves a trace row).
18. **A reservation is checked once, at launch.** Raising a running pool's limit (`gpu_pool set-max-usd`) or releasing the
    reservation later is not seen. One reservation can cover the same study run more than once.
19. **The worst-case formula is the spec's own.** It uses the author's time limit, price list and GPU count, plus the API
    caps the spec declares. It leaves out API calls that your own code makes elsewhere, and the idle time of a warm host
    and the boot (those are covered by separate warnings).
20. **Money the kit does not see is not counted:** anything started outside the kit, and any API call made by your own code.
21. **A run on `--backend local` that calls a paid API** stops at the declared API caps, but needs no reservation.
22. **`run --retry-errors` and `reopen` send errored units again with no new reservation.** The next `run` only asks
    that the first reservation still covers the worst case once (`Experiment.reopen_errors` in
    `studygate/exp/experiment.py`; see item 18).
23. **Idle time under `--hold-on-fail` has no line of its own in the worst case.** A failed health check keeps the GPU
    booted and billing for up to that many minutes while it does no work. The hold stays inside `--max-minutes` and the
    pool's dollar bound (the worst GPU cost), so the worst case still bounds it, but `cost` does not show it and the
    reservation is not raised for it (`Pool.hold_on_fail` in `studygate/infra/gpu_pool.py`).

### The instance limit

24. **`max_gpu_instances` is a check on this machine, not at the provider.** `STUDYGATE_MAX_INSTANCES` overrides
    `settings.json`, and `STUDYGATE_SETTINGS` can point to another settings file. Either way the value is capped at 16
    (`studygate/common/settings.py`). The launch slot lock lives in this machine's temp folder (or where
    `STUDYGATE_CAPACITY_CACHE` points). So two machines, or two sessions with different `TMPDIR` values, can both
    launch from the same account list unless the GPU board is on (`launch_slot` in `studygate/core/launch.py`). Only
    instances on the account of the API key in use are counted. `core.launch start` takes a slot; `lambda_session
    launch` run by hand takes none (see item 15).

### The approval rule and the hook

25. **"The user's own words" is a rule for the agent, not code.** An agent that ignores `AGENTS.md` can pass the flags.
26. **The launch hook is off by default, and it is a text check that cannot be complete.** It is a seatbelt against
    mistakes, not a wall against a script that sets out to get past it. No hook settings file ships. The hook was
    tested as a script and by hand, never inside a coding agent's own tool. When on, it reads only the text of one
    shell command. It refuses a launch line it cannot read and the redirect forms it knows
    ([hooks/README.md](../hooks/README.md)), but a determined script can still get past it:
    - a launch from a script, a Makefile (`make run`), a notebook or another tool, or from a file written and then run,
      on the same line or a later one (`echo ... > x.sh; bash x.sh`, `sh run.sh`, `python job.py`);
    - Python code that builds its own command line in a way the gate does not know (code in a file, names joined from
      pieces such as `'lam' + 'bda'` or `'studyg' + 'ate'`);
    - an alias or a shell function defined in an earlier command or a sourced file, or a variable set by an earlier
      command (an export on an earlier line points the launch at another ledger with no trace in the text);
    - another copy of the package: a copy or link made on the same line or earlier (`cp -r`, `ln -s`), a `PYTHONPATH`
      that points at another copy, or a run from inside `studygate/exp` (`cd studygate/exp && python cli.py run`). From
      inside the `studygate` folder only `python -m exp`, `python exp/` and `python exp/cli.py` are read, and a
      low-level launcher run from there is not recognised;
    - `env -C DIR`, which runs the launch in another folder, so the gate may check a different `study.json`; and a
      glob that matches a file named like an option or a study;
    - an agent that edits the hook or its settings.

    It also fails closed on some ordinary lines: a paid launch on the same line as `set -a; . ./.env` or
    `source .venv/bin/activate`, and a study path written with `$HOME` or another variable. Export the keys before
    starting the agent, call `.venv/bin/python` or `uv run`, and write paths out.

    It checks that a reservation exists and is large enough, not that the user approved.

### The key scan

27. **The scan has a lint list's limits.** It looks at the job folder, the boot and run command text and uploaded files. It
    finds the values of the listed variables (and, after stage 1, other secret-looking ones) when they are set in the
    launching process and at least 8 characters long, and common key shapes. A key in a `.env` file the scan does not read,
    in an odd shape, or shorter than 8 characters is not found. The lists live in a config file the user can edit.
28. **The key and host-file checks read text, not running code.** The key scan searches bytes for values and shapes;
    the host-file check reads Python source as a syntax tree for a `studygate` import or a key variable's name written
    as one string. Code that builds these at run time gets past both: a dynamic import (`importlib.import_module`,
    `__import__`), a variable name joined from parts (`"HF_" + "TOKEN"`), or a key value split into pieces, encoded or
    read from a file the scan does not see. This holds at launch and at `resume --code-dir` alike
    (`studygate/infra/gpu_session.py`).
29. **A person can still put a key on a host by hand** over the Jupyter page after launch. `lambda_session launch --adopt`
    skips the key scan, `--experimental` and `--allow-launch`, and `rebuild` skips the key scan. Both take over an
    instance that is already in the receipt and start nothing new; the launch that started it was checked. Anyone who
    writes such a receipt by hand skips those checks (`studygate/infra/lambda_session.py`).
30. **The `no_credentials` design rule reads only the spec JSON.** A key written into `study.py` or an op file is not
    found by `validate`. The launch key scan still reads the job folder that goes to the host (`studygate/exp/rules.py`).
31. **The host can shut itself down through the operating system,** and it still holds its own Jupyter token. The kit
    does not prevent that.

### The Jupyter route, the machine and the files

32. **The kit trusts the Jupyter page of each rented machine.** It sends the job and reads results through it. If that page
    changes, is slow, or is not what it should be, the kit cannot tell.
33. **The kit needs file locks and a Unix machine.** Linux is tested, macOS is not, and Windows is not supported.
34. **Not every saved record carries a version.** Only `lock.json`, the smoke receipt, `receipts/costs.jsonl` rows, ledger
    rows, `pool_receipt.json` and `shared_receipt.json` carry `format_version`. The session `receipt.json`,
    `results/analysis.json`, `hf_sync.json`, `WARM.json` and the chain record do not.
35. **Anything the user account can do, the agent can do:** change the code, the tests, the hook, the settings, the ledger
    and these checks.

## If you need a hard limit

Use something that does not run on the machine the agent controls:

- a spending or quota limit set by the provider, if the provider offers one;
- a prepaid balance that cannot go negative;
- a server you run that holds the provider key and launches only what you approve, with a cap the agent cannot change.

Then use this kit inside that limit, for what it does well: catching slips and keeping a record.

## Last checked

30 November 2026, against the code of this repository. If a way around the checks is missing here, please tell us
([CONTRIBUTING.md](../CONTRIBUTING.md)).
