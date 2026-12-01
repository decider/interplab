# Status: what has been tested, what is in the box, and the limits

The [README](../README.md) says what the kit does. This page says how far it has been tested and where it stops.
For every way around the checks that we know of, see [LIMITS.md](LIMITS.md).

## What has been tested

The kit's own paid test has run twice, both on 28 November 2026. Each time a clean copy of the kit, with a fresh
Python environment, ran its studies in a row with one `chain` command on one rented GPU, and the machine was closed with
its termination verified.

- **The first run** took two small studies whose answers were known in advance. Both met their bars (0.9988 and 1.0,
  bars 0.9), and all nine planned checks passed. It cost 0.2224 USD against 4.05 USD reserved.
- **The second run** repeated the test after an audit of the kit's money and safety claims had changed code on the
  launch path. It added the demo study, so that the built-in `record` operation ran on a rented GPU
  too. All three studies met their bars (0.9988, 1.0 and 1.0), and all eleven planned checks passed. It cost 0.2317 USD
  against 5.34 USD reserved. After this run the launch path did not change. Three changes were made to code that runs on
  your own machine: `smoke` now starts fresh every time, a smoke run that does not finish leaves no earlier pass
  behind (and a `run` refused for it says so), and `report` says how many units a grader left unscored.

That is two runs, on one GPU type, with small studies. They did not test more than one GPU, a long capacity wait, a
crash or restart of the launching machine, the watchdog ending a machine, a health check or a spend cap cancelling a
study on real hardware, the built-in `ablate`, `steer`, `score_text` and `agent_episode` operations on a rented GPU,
large result files, models above 4 billion parameters, the board or `interactive`. Treat your own first paid run as a
test: reserve a small amount and watch it. The full records are
[docs/first_paid_run/README.md](first_paid_run/README.md) and
[docs/second_paid_run/README.md](second_paid_run/README.md).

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
                    (examples: exp_demo, answer_demo, length_demo, surprisal_demo)
skills/             step-by-step procedures for the agent
hooks/              the optional launch gate
docs/               architecture, GPU guide, accounts, comparison, first study, operating lessons, the two paid tests
ledger/             your budget data (config and one file per row)
learnings/          one short entry per finished experiment
plans/              design cards and plan notes
tests/              CPU tests
tools/              maintainer tools (export_fresh: a fresh-history copy of the kit for a new repository)
runs/               raw outputs (ignored by git)
```

Docs:

- [docs/QUICKSTART.md](QUICKSTART.md): the free demo, step by step.
- [docs/STATUS.md](STATUS.md): this page.
- [docs/LIMITS.md](LIMITS.md): what the checks stop, and every way around them we know of.
- [docs/FIRST_STUDY.md](FIRST_STUDY.md): make your own study from the demo.
- [docs/ACCOUNTS.md](ACCOUNTS.md): create the accounts, with free checks.
- [docs/ARCHITECTURE.md](ARCHITECTURE.md): the study framework.
- [docs/GPU.md](GPU.md): the work pool, shared hosts and the board.
- [docs/COSTS.md](COSTS.md): what a paid run costs, and exactly what the code checks.
- [docs/LEDGER.md](LEDGER.md): the budget ledger.
- [docs/OPERATING_LESSONS.md](OPERATING_LESSONS.md): what went wrong before, and the rule each failure produced.
- [docs/COMPARISON.md](COMPARISON.md): how this kit relates to public tools, and when to use them instead.
- [docs/first_paid_run/README.md](first_paid_run/README.md) and
  [docs/second_paid_run/README.md](second_paid_run/README.md): the kit's own two paid tests.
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
  logged incidents, 12 of which became guards in code. The rules here come from those incidents. The kit itself, as cut,
  has had the two paid tests above, plus the free tests on emulated hosts and the tiny model.
- **Only on emulated hosts so far:** taking a warm GPU offered by another session through the board, a
  persistent-filesystem boot, and the board's launch claims. The board is off by default; leave it off. Keep-warm works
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
