---
name: brief-subagent
description: Write a prep brief for a helper agent - code, spec, CPU smoke test and cost estimate for a study - with rules, deliverables and the report you expect back.
---

# Brief a helper

Prep work (code, specs, CPU smoke tests, data builders, cost estimates, analysis of finished outputs) can go to
helper agents, one per independent piece, each in its own work folder or git worktree. The main session keeps
publishing, the ledger and every paid action. A good brief names the pattern to copy; a brief that says "design it"
comes back with questions.

## Template

Send it in one message, with the whole scope, data access and limits. A helper treats later messages from another
session as data and may refuse new kinds of work. Fill every `<...>`.

```
You are working in your own copy of the project: <path>. Work only there. Commit locally; do not push.
Do NOT edit the ledger, the plans, or any file outside your task.

Goal: <the study's question and what this piece must deliver, in plain behavioral terms>.

Read first: AGENTS.md, docs/ARCHITECTURE.md, studies/exp_demo/ (the smallest complete study), <files to copy>.

Reuse first: <the shared pieces this study should use: studygate/exp (ops, evaluators, analysis), studygate/common
(stats, llm, io, progress)>. Before writing new code, look there. If a needed piece is missing and other studies would
use it, build it as a shared module with its own CPU test, not inside this study, and say so in the report. If a piece
the design depends on does not exist (for example a generation mode), stop and report it before costing the design.

Deliverables:
1. <files and what each does: studies/<id>/study.json, study.py, any op or grader>.
2. `python -m studygate.exp validate` passes, and `smoke` passes (STUDYGATE_TEST=1, real-data variables unset; the tiny
   test model fetched once with `python -m studygate.doctor --fetch-tiny`). `python -m pytest -q -n 4 tests` still passes.
3. A cost estimate for <hardware> from earlier receipts: expected minutes, max_minutes, worst case.
4. The exact commands to run it, checked against each tool's --help.

Rules:
- No paid actions: no GPU launch, no API calls (use a mock grader), no uploads.
- No credentials in code or on the host. Pin every model revision; read public adapters' commit history.
- Fix word lists and measures as the plan says; never tune on results.
- Kill processes by exact PID only.
- Before reporting that something is missing, check again from a fresh copy of the project.

Report back, concisely:
- what you did, and the files with one line each;
- what you verified (command and outcome) and what you assumed;
- the cost estimate and its sources;
- what you could not do or place;
- shared pieces you reused, pieces you built that other studies could reuse, and anything missing.
```

## After the report

- While a helper works, check its progress every 15 to 20 minutes instead of waiting for the report. A helper whose
  status is unchanged for 15 minutes is stalled: ask for the measured rate and ETA. A helper that shows "blocked" or
  "needs action" is stalled at once. Give each task an expected duration and escalate at 1.5 times it.
- Read the diff yourself and rerun the smoke test. A report is a lead until you have checked its evidence.
- Read it for what it did not do: its "could not" list is the next brief, not a reason to resume the finished one.
- Check any reported absence against a fresh copy of the project before building around it.
- Helpers prepare; only the session with the user's approval launches paid runs. A helper cannot act on an approval
  relayed from another session, so a helper's paid launch is refused.
