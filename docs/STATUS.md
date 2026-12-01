# Status: what has been tested, what is in the box, and the limits

The [README](../README.md) says what the kit does. This page says how far it has been tested and where it stops.
For every way around the checks that we know of, see [LIMITS.md](LIMITS.md).

## What has been tested

The kit's own paid test has run three times: twice on 28 November 2026 and once on 1 December 2026. The first two times a clean copy of the kit, with a fresh
Python environment, ran small studies in a row with one `chain` command on one rented `gpu_1x_rtx6000` at 0.69 USD an
hour, on `Qwen/Qwen3-4B` at a pinned commit. The later studies attached to the host the first one left warm, and the
machine was closed with its termination checked. The plan notes, written before any data, are
[plans/first_paid_run.md](../plans/first_paid_run.md) and [plans/second_paid_run.md](../plans/second_paid_run.md).
Since then, every paid command also needs `--experimental`, a chain shares one warm host only with `--keep-warm N`,
and results upload to Hugging Face only with `--hf-sync PREFIX`.

### The first run

- **What ran:** `surprisal_demo` (8 units: is a shuffled sentence more surprising than the sentence as written?) and
  `length_demo` (48 units: does an instruction about length change how long the answers are? It has an LLM judge
  under a 0.50 USD cap).
- **Result against each bar:** `auc_shuffled_higher` 0.9988 and `auc_detailed_longer` 1.0, each against a bar of 0.9.
  All nine checks in the plan passed. The judge scored 48 of 48 answers.
- **Cost:** 0.2224 USD against 4.05 USD reserved. The machine ran 19.0 minutes (0.2185 USD, an upper bound from
  minutes and price), and the judge made 45 paid calls (0.0039 USD).
- **Findings worth keeping:**
  - Boot, idle waits and the close took 810 of the machine's 1,140 seconds (0.1554 USD, seven of every ten cents),
    and no study's receipt held that time. Now the study that started the machine carries it, and `chain`,
    `warm release` and `report` print what to settle.
  - The host answered 6.8 minutes after the launch request, by its receipt, and the instance was gone 6.3 minutes after
    the terminate request. `interplab/exp/receipts.json` uses these numbers.
  - The free checks before the run found the problems, not the run. A paid run would have reused a free test run's
    results (test runs and real runs are now kept apart). A warm host refused a later study's own operation file (it is
    now sent when the study attaches). The API refused the judge's reply format (fixed after one free call).

### The second run

- **What ran:** the same two studies plus `exp_demo` (24 units of the built-in `record` operation, with arrays as
  results). It ran on the code after an audit of the kit's money and safety claims had changed the launch path.
- **Result against each bar:** `auc_shuffled_higher` 0.9988 and `auc_detailed_longer` 1.0, each against 0.9. All
  eleven checks in the plan passed. `exp_demo`'s bar was kept out of the pass rule, because its answer on a real model
  was not known. It gave `heldout_auc` 1.0 on 12 held-out texts: a lead, not a result.
- **Cost:** 0.2317 USD against 5.34 USD reserved. The machine ran 19.8 minutes (0.2277 USD), and the judge made 45 paid
  calls (0.0040 USD). The two runs together cost 0.4541 USD.
- **Findings worth keeping:**
  - **The judge scored only 47 of 48 answers.** One judge reply was cut at the judge's own 200-token limit. The kit
    recorded the cut and left that answer unscored, but the results page did not say so. `report` now adds a line
    when a grader leaves units without a score. Give a judge's reply more room than 200 tokens.
  - `record` ran on a rented GPU for the first time. Its 24 small arrays were uploaded, checked, deleted from the local
    disk and fetched back with a checksum for the analysis.
  - A study that attaches to a warm host runs on that host's machine type. `exp_demo` lists only `gpu_1x_a10`, and it
    ran on the `gpu_1x_rtx6000`. Its slot was capped at its own worst-case cost.
  - `length_demo`'s sampled answers had the same token counts in both runs: the sampling is seeded, and it repeated on
    the same GPU type. The judge is not seeded, and it differed by that one reply.
  - After this run the launch path gained refusals and safer defaults: `--experimental`, keep-warm and upload off, and
    the other checks in [LIMITS.md](LIMITS.md#checks-in-place). The third run used `--experimental` with keep-warm and
    upload off; the other refusals have CPU and emulated-host tests only. Three changes were also made to code that runs on your own machine: `smoke` now starts fresh
    every time, a smoke run that does not finish leaves no earlier pass behind (and a `run` refused for it says so), and
    `report` says how many units a grader left unscored.

### The third run: `trace` on a real model

- **What ran:** on 1 December 2026, a fresh clone of the public repository (commit 7c4760a, the first paid run after the
  GPU board came out) ran `studies/trace_demo` as committed: 8 units of the built-in `trace` operation, 4 requests the
  model tends to refuse and 4 it answers, on `Qwen/Qwen3-4B` at a pinned commit. One command:
  `run --backend lambda --experimental --allow-launch --wait-capacity 60`, with keep-warm and uploads off (the defaults).
- **Pass rule, written before any data:** all 8 units ok, 20 top neurons and finite `edit_check` values for every
  prompt, and the machine closed with its termination checked. All held.
- **Result:** a `gpu_1x_rtx6000` was free at the first check. The host was ready 7.9 minutes after the launch, and the
  8 units took about 1.5 minutes. The study's bar was met: `top_beats_random` 1.0 (4 of 4 refuse prompts) against 0.75.
  Zeroing each prompt's top 20 neurons moved log p("I") - log p("Sure") by 8.74 on average in size, against 0.17 for 20
  random neurons from the same layers. The refuse prompts leaned to "I" by 26.3 more than the comply prompts. This is a
  lead, not a result: four prompts, and random neurons are a weak control, since most single neurons barely matter.
  One refuse prompt (the fake review) leaned to "Sure", and on another the move was small (0.63) and the first-order
  guess (`predicted_top`) had the wrong sign.
- **Cost:** at most 0.20 USD against 1.00 USD reserved (17.4 minutes at 0.69 USD an hour).
- **Finding worth keeping:** after the kit asked to end the machine, the provider took 8.8 minutes to show it as gone.
  The run waits for that, so it can confirm that billing stopped, and counts the wait in the cost upper bound. About
  half of the 0.20 USD is that wait. The run looks idle meanwhile; it is not stuck.

### What the paid runs did not test

That is three runs, on one GPU type, with small studies. They did not test more than one GPU (the code the kit was cut from
did; see [Status and limits](#status-and-limits)), a long capacity wait, a
crash or restart of the launching machine, the watchdog ending a machine, a health check or a spend cap cancelling a
study on real hardware, the built-in `ablate`, `steer`, `score_text` and `agent_episode` operations on a rented GPU,
large result files, models above 4 billion parameters or `interactive`. Treat your own first paid run as a
test: reserve a small amount and watch it.

## What is in the box

```
README.md, AGENTS.md, CLAUDE.md   what this is; the rules an agent follows (the two files are identical)
interplab/exp/       the study framework: spec, rules, lock, compute, graders, records, costing, command line
interplab/infra/     the GPU work pool, cloud session, transport, warm hosts, storage
interplab/core/      launcher and host-side runner
interplab/common/    API caller, stats, files, progress, guards
interplab/host/      the files that run on the GPU machine (names keep the old nm_ prefix)
interplab/ledger/    the budget ledger as code
interplab/config/    the default host config
interplab/smoke/, interplab/fixtures/   emulated hosts and toy handlers for tests
studies/<id>/       one folder per study: study.json (the spec) and study.py (the class); the record lands beside them
                    (examples: exp_demo, answer_demo, length_demo, surprisal_demo, trace_demo)
skills/             step-by-step procedures for the agent
hooks/              the optional launch gate
docs/               architecture, GPU guide, accounts, comparison, first study, operating lessons, status
ledger/             your budget data (config and one file per row)
learnings/          one short entry per finished experiment
plans/              design cards and plan notes
tests/              CPU tests
tools/              maintainer tools (export_fresh: a fresh-history copy of the kit for a new repository)
runs/               raw outputs (ignored by git)
```

Docs:

- [docs/QUICKSTART.md](QUICKSTART.md): the free demo, step by step.
- [docs/STATUS.md](STATUS.md): this page, with the kit's own two paid tests.
- [docs/LIMITS.md](LIMITS.md): what the checks stop, and every way around them we know of.
- [docs/FIRST_STUDY.md](FIRST_STUDY.md): make your own study from the demo.
- [docs/ACCOUNTS.md](ACCOUNTS.md): create the accounts, with free checks.
- [docs/ARCHITECTURE.md](ARCHITECTURE.md): the study framework.
- [docs/GPU.md](GPU.md): the work pool and shared hosts.
- [docs/COSTS.md](COSTS.md): what a paid run costs, and exactly what the code checks.
- [docs/LEDGER.md](LEDGER.md): the budget ledger.
- [docs/OPERATING_LESSONS.md](OPERATING_LESSONS.md): what went wrong before, and the rule each failure produced.
- [docs/COMPARISON.md](COMPARISON.md): how this kit relates to public tools, and when to use them instead.
- [hooks/README.md](../hooks/README.md): the optional launch gate.

Skills for the agent: [design-card](../skills/design-card/SKILL.md), [run-experiment](../skills/run-experiment/SKILL.md),
[launch-gpu-session](../skills/launch-gpu-session/SKILL.md), [budget-ledger](../skills/budget-ledger/SKILL.md),
[record-learning](../skills/record-learning/SKILL.md), [brief-subagent](../skills/brief-subagent/SKILL.md).

## Status and limits

- **One provider.** Only Lambda Cloud is supported, reached through its Jupyter web API (no SSH login). The kit could be
  extended to another provider, or to one pool across several, but that needs new launch code. The provider-specific
  parts are mostly in `interplab/infra/lambda_session.py`, `interplab/infra/gpu_session.py`,
  `interplab/infra/gpu_access.py` and `interplab/infra/jupyter_term.py`.
- **What has run on real hardware.** The code this kit was cut from ran for about two weeks of daily use by one person
  with coding agents: roughly 85 logged pool runs on rented GPUs and 67 locked studies, mostly on one GPU type, with 38
  logged incidents, 12 of which became guards in code. The rules here come from those incidents. Several GPUs at once
  ran there too: one study split its work across three rented H100s in one queue, another across two, and up to four
  GPUs were live on the account at once for separate studies. The kit's pool is that same code, renamed. The kit itself, as cut,
  has had the two paid tests above, plus the free tests on emulated hosts and the tiny model.
- **Only on emulated hosts so far:** a persistent-filesystem boot. Keep-warm works
  with one GPU only; the code refuses it for more.
- **Emulation proves logic, not hardware.** The CPU tests cannot show that a real machine boots or that the network
  behaves. A real run can still fail for those reasons. In the code this kit was cut from, boots took about 8 to 9
  minutes at the median and 14 to 18 in about one boot in three; capacity waits ran from seconds to over 20 minutes.
  The kit's own two runs saw boots of about 6.5 and 7 minutes and no capacity wait.
- **Python 3.12, Linux.** macOS is expected to work and was not tested. Windows is not supported.
- **Not maintained as a product.** There is no support, no release schedule and no promise that a provider's API will
  not change under it. Expect to read the code.
- **Small audience.** This suits a few people who work this way. It is not a general tool, and nobody outside the
  project it was cut from has used it yet.
