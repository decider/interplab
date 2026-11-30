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

These were open before. Stage 1 of the release work closed them, with tests:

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

A report of one of these as still open is a bug; see [SECURITY.md](../SECURITY.md).

## Still open: every way around the checks that we know of

### The design rules and the lock

1. **`--amend` accepts any text.** The words are stored in `lock.json` (field `words`, with the time and the locked
   hash before and after). `report` puts an "Amendments to the locked plan" block before "Short answer" in the RESULTS.md
   skeleton, one line per amendment and per deadline extension. Nothing checks that the words are the user's, and an
   agent can pass them itself. The block is written when `report` runs: an author can delete it from RESULTS.md, or write
   the results by hand. Read the lock file and the block before you trust a report.
2. **`lock.json` is a plain file.** Editing it, or deleting it from a study with no data yet, removes the lock. Git shows a
   diff, but nothing blocks the edit.
3. **The lock is written when the first run starts**, not before. It only bites on a later run.
4. **Not everything is locked.** The model pin, the operations and their arguments, the graders and their caps, the
   hardware lists and prices, the measures other than the primary, the health checks, the claims and the controls can all
   change after data exists. The cap and the worst-case rule still apply.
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
    lock check and no ledger check. They need `--allow-launch` and `--experimental` (each refuses without both) and they run the key scan, and nothing more.
    `lambda_session launch` also checks no instance limit.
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

### The approval rule and the hook

22. **"The user's own words" is a rule for the agent, not code.** An agent that ignores `AGENTS.md` can pass the flags.
23. **The launch hook is off by default.** No hook settings file ships. The hook was tested as a script and by hand, never
    inside a coding agent's own tool. When on, it reads only the text of a shell command: a launch from a script, a
    Makefile, a notebook or another tool is not seen, and an agent can edit the hook or its settings. It checks that a
    reservation exists and is large enough, not that the user approved.

### The key scan

24. **The scan has a lint list's limits.** It looks at the job folder, the boot and run command text and uploaded files. It
    finds the values of the listed variables (and, after stage 1, other secret-looking ones) when they are set in the
    launching process and at least 8 characters long, and common key shapes. A key in a `.env` file the scan does not read,
    in an odd shape, or shorter than 8 characters is not found. The lists live in a config file the user can edit.
25. **A person can still put a key on a host by hand** over the Jupyter page after launch. The launch scan skips
    `--adopt` and `rebuild`, which were scanned at the start.
26. **The host can shut itself down through the operating system,** and it still holds its own Jupyter token. The kit
    does not prevent that.

### The Jupyter route, the machine and the files

27. **The kit trusts the Jupyter page of each rented machine.** It sends the job and reads results through it. If that page
    changes, is slow, or is not what it should be, the kit cannot tell.
28. **The kit needs file locks and a Unix machine.** Linux is tested, macOS is not, and Windows is not supported.
29. **Not every saved record carries a version.** Only `lock.json`, the smoke receipt, `receipts/costs.jsonl` rows, ledger
    rows, `pool_receipt.json` and `shared_receipt.json` carry `format_version`. The session `receipt.json`,
    `results/analysis.json`, `hf_sync.json`, `WARM.json` and the chain record do not.
30. **Anything the user account can do, the agent can do:** change the code, the tests, the hook, the settings, the ledger
    and these checks.

## If you need a hard limit

Use something that does not run on the machine the agent controls:

- a spending or quota limit set by the provider, if the provider offers one;
- a prepaid balance that cannot go negative;
- a server you run that holds the provider key and launches only what you approve, with a cap the agent cannot change.

Then use this kit inside that limit, for what it does well: catching slips and keeping a record.

## Last checked

29 November 2026, against the code of this repository. If a way around the checks is missing here, please tell us
([CONTRIBUTING.md](../CONTRIBUTING.md)).
