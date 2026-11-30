# Stage 1: clean the kit and make it safe (private, free)

Written 29 Nov 2026, before the work started. Approved by the person who runs the kit.
Stage 1 spends no money and publishes nothing.

## Work

1. MIT license. A line saying AI coding agents wrote most of the code (no model names).
2. The research project's wording comes out of the default rules, the agent guide, the skills and the docs. The
   twin and held-out monitor rules move into an optional rule pack, off by default. The batch-API ban leaves the core.
3. Safer defaults:
   - paid routes (the Lambda backend) refuse to start unless the user types `--experimental`;
   - keep-warm is off unless asked for (`--keep-warm MINUTES`);
   - the interactive mode, which skips checks, cannot start a paid run;
   - result upload to Hugging Face is off unless asked for (`--hf-sync PREFIX`);
   - a missing lock on a study that already has data means no launch;
   - any amendment to a locked plan is printed at the top of the final report.
4. Cheap holes: the smoke receipt covers the study code and operation files, not only `study.json`; the ledger check
   runs for every paid backend; the key scan covers any variable name that looks like a key; every saved record
   file carries a format version.
5. A first-screen honesty box in the README and `docs/LIMITS.md`: every way around the checks we know of, "not a
   financial control", how to report a security problem (`SECURITY.md`), and that the Lambda route uses the
   Jupyter page of each Lambda machine, which Lambda can change. `CONTRIBUTING.md`.
6. One small example study that is not about neurons. A CI workflow that runs the tests on a clean machine.
7. A scan of every file for private names, keys and the project's wording.

The name is the user's pick: `studygate` first (30 Nov), then `interplab` (30 Nov), once the kit was pitched as an
interpretability lab that a coding agent runs. Both renames were mechanical.

## Pass test

- A fresh agent with no project context goes from a clean copy to a finished free study in 10 minutes or less.
- The whole test suite passes on a clean machine.
- The scans find 0 private names, 0 keys and none of the project's wording in the default rules.
- A fresh copy refuses a paid launch 10 times out of 10 (every paid entry point, without `--experimental`).
- The user agrees that `docs/LIMITS.md` lists every way around the checks.

## Result (29 Nov)

**Short answer: stage 1 passes four of its five tests; the fifth is the user's to give.** Nothing was spent.

- **Fresh agent to a finished free study: 57 seconds** (bar: 10 minutes), from a clean copy and a new Python
  environment, reading only the README. The numbers matched the README. This was measured on commit 30106b27; the
  later fixes did not touch the quickstart path.
- **Whole suite on a clean machine:** 1 failed, 1,289 passed at first. The README has a new user run the demo, then the
  tests, and two tests copied the demo's run data. Fixed (`tests/study_copy.py`); the demo-then-tests order now passes.
  Kit suite on the final branch: 1,297 passed.
- **Scans:** 0 private names, 0 keys, 0 links or emails. The only hits are model names in the price table and its tests,
  the key-shape check, fake ids in tests and model names in the two past paid-run records. The detection rules and
  their wording sit only in the optional pack.
- **Paid launch refused 10 of 10** without `--experimental`, as real commands with every provider variable unset.
  An independent review then found two more routes that skipped the flag: a run on a free backend that attaches to a
  paid warm host (`--shared-host`), and `gpu_board take`. Both now refuse, and both are in the test list of paid
  entry points.
- **`docs/LIMITS.md` waits for the user's read.** It lists 35 open ways around the checks and a table of what was
  closed. Stage 1 left 30 open; a later fresh review (30 November) closed four more gaps and added four open items, and
  a check of that work added one more (the key and host-file checks read text, not running code). A last check of the
  launch hook closed five more ways to hide a launch and lists the rest under item 26; the count stays 35.

Not done: the CI workflow in `.github/workflows/tests.yml` has never run, because GitHub only runs workflows at a
repository's root. It runs once the kit has its own repository. `chain` without `--keep-warm` now boots one GPU per
link; that is the safe default, but it costs more boots.
