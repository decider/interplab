# interplab

**Your coding agent runs interpretability experiments on open models.** It plans the study, runs it on a GPU within
your budget, and writes it up.

You ask a question, such as "which neurons make Qwen3 refuse this prompt?", and set a budget. Then your agent (Claude
Code or Codex):

1. writes a plan and locks it before any data exists, so the result cannot be tuned after the fact;
2. checks the plan, prices the worst case and waits for your yes before it spends anything;
3. rents a GPU, records, switches off or boosts the neurons in question, and stops at the cap;
4. writes up what it found, null results included.

**What is inside:** neuron tools for Qwen3 models (record, ablate, steer and attribution), the study loop and its
checks, a budget ledger, a GPU work queue on Lambda Cloud, and the rules and skills your agent follows. Try it free in
ten minutes on a CPU, with no accounts or GPU ([below](#try-it-in-ten-minutes-with-no-accounts)).

It is not a general interpretability library: [TransformerLens] and [nnsight] cover far more models and methods.
interplab adds the whole study loop, run by an agent. MIT license, see [LICENSE](LICENSE).

[TransformerLens]: https://pypi.org/project/transformer-lens/
[nnsight]: https://pypi.org/project/nnsight/

> **Before you rely on it.** The checks stop honest mistakes. The kit does **not** stop an agent set on getting around
> them, because they run on the machine the agent controls, and they are not a financial control.
> [docs/LIMITS.md](docs/LIMITS.md) lists every way around them that we know of. Paid GPU routes are experimental:
> they need `--experimental`. Provided as is, with no promise of support.

**If the machine that launched a GPU dies, the GPU keeps billing.** The watchdog and controller run on that machine,
and the GPU host holds no key of yours, so nothing ends the instance. Check and end it yourself:

```
python -m interplab.infra.gpu_access --out runs/access.json
python -m interplab.exp warm status
python -m interplab.exp warm release --all
```

The first command lists every live instance on the account; the other two know only hosts a finished study left warm.
If a run was going, give the same `run` command again: it re-attaches and finishes. End anything still up in the
provider's console. See [docs/GPU.md](docs/GPU.md) and [Status and limits](#status-and-limits).

**Who it is for.** One person who does research that fits on a rented GPU for hours, not weeks, and works with a coding
agent that reads `AGENTS.md` or `CLAUDE.md`. The kit ships eight operations: `echo`, `generate`, `agent_episode`,
`api_agent_episode`, `record`, `ablate`, `steer` and `score_text`. All model operations use the Hugging Face
`transformers` backend. A study can add its own operation. There is no fine-tuning operation and no large-model
serving stack. It has been tested on Python 3.12 on Linux. macOS is expected to work and was not tested. Windows is not
supported (the ledger uses file locks).

## Who it is not for

- Teams that need accounts, permissions or dashboards.
- Training runs that last days, or work that needs many GPUs in one job. The pool runs as many single-GPU workers as
  your own limit allows (`max_gpu_instances`, default 2, at most 16).
- People who rent from several clouds. The kit supports one provider, Lambda Cloud.
- Anyone who wants a hard spending limit enforced by the cloud. Part of the kit's money control is code and part is a
  rule your agent follows. See [What a paid run costs](docs/COSTS.md) and
  [docs/COMPARISON.md](docs/COMPARISON.md) for tools that do other things better.

## Try it in ten minutes, with no accounts

You need Python 3.12 and about 1 GB of disk. You need no account, no key and no GPU.

```
git clone <this repository> interplab && cd interplab
uv venv --python 3.12 && . .venv/bin/activate
uv pip install numpy==2.2.6
uv pip install torch==2.8.0 transformers==5.22.1 accelerate==1.10.1 --torch-backend cpu
export INTERPLAB_TEST=1
python -m interplab.doctor --fetch-tiny
```

Notes on the environment:

- The code imports only `numpy` at load time. The tiny test model needs `torch`, `transformers` and `accelerate`.
  `uv` is a fast Python installer (see its own page to install it). `--torch-backend cpu` picks the small CPU build of
  torch; a plain `pip install torch` pulls a much larger GPU build on Linux. Without `uv`, use
  `python3.12 -m venv .venv` and `pip`, and ask pip for the CPU build of torch from PyTorch's own page.
- `pyproject.toml` lists the same pins as extras (`pip install -e ".[cpu-model]"`). Installing the package is optional:
  the commands below run from the repository root.
- `INTERPLAB_TEST=1` means "tiny model, mock API replies, emulated hosts". Keep it set for every free command. Without it,
  `--backend local` is refused unless you pass `--real-model`, which downloads the study's real model to this machine.
  Unset it for a paid run: every paid route refuses a test run.
- `python -m interplab.doctor` prints what is set up and what is missing (names only, never values).
  `--fetch-tiny` downloads the tiny test model once (a few MB, no account). The smoke test runs offline, so fetch it
  first.
- If you turn on the optional launch gate ([hooks/README.md](hooks/README.md)), a paid launch must not share a line with
  `. .venv/bin/activate` or `set -a; . ./.env`: the gate refuses it, since it cannot see what a sourced file sets.
  Activate and export keys in your shell before you start the agent, or call `.venv/bin/python` or `uv run` directly.
  Write study paths out: in a `run` or `chain` command, a path with `$HOME` or another variable in it is refused.

The doctor ends with a list like this (trimmed):

```
What you can do now
  yes  free quickstart: validate, smoke and a local run of the demo study
  no   paid GPU runs (also needs the user's approval and a ledger reservation)
```

Then the demo study, in four steps. Each arm has twelve texts: lists of numbers against plain sentences. The study
asks a question that is easy to get wrong: pick the layer-1 neuron that best tells the two apart on the "fit" texts
(wave 0), then score that neuron on "held-out" texts it never saw (wave 1). It is about plumbing and method, not about
the world.

**1. Validate.** Checks the design against the rules. Takes a second.

```
python -m interplab.exp validate studies/exp_demo/study.json
```
```
studies/exp_demo/study.json: 0 error(s), 0 warning(s)
```

**2. Smoke.** Runs 4 units on the CPU, then one unit of each GPU operation that the first wave uses through the real
queue and host code on an emulated host. About half a minute.

```
python -m interplab.exp smoke studies/exp_demo/study.json
```
```
 "passed": true,
 "n_units": 4,
 "error": null,
 "pool_local": { "kinds": ["record"], "ok": true, "n_units": 1, "error": null },
```

**3. Run on this machine.** A few seconds. This step locks the spec: see [docs/FIRST_STUDY.md](docs/FIRST_STUDY.md).

```
python -m interplab.exp run studies/exp_demo/study.json --backend local
```
```
wave 0: 12 of 12 units to run
wave 1: 12 of 12 units to run
{ "cancelled": null, "summary": { "backend": "local", "done": 24, "usd": 0.0 }, "done": 24, ... }
```

**4. Analyze.**

```
python -m interplab.exp analyze studies/exp_demo/study.json
python -m interplab.exp report studies/exp_demo/study.json
```
```
 "measures": { "heldout_auc": 0.6111, "fit_auc_gap": 0.4722, "shuffle_p": 0.305, "n_neurons": 32.0 },
 "top_neuron": { "layer": 1, "neuron": 21, "fit_auc": 0.9722, "heldout_auc": 0.6111 },
 "primary": { "name": "heldout_auc", "value": 0.6111 },
 "bar": { "rule": ">=", "threshold": 0.9, "met": false },
```

**The bar is not met, and that is the lesson.** On the fit texts the chosen neuron looks almost perfect (0.97). On the
held-out texts it scores 0.611, and the shuffle p-value is 0.305, so it is not unusual against chance. A pick made on a
few texts looks perfect by luck, and the held-out number says so. By chance alone the bar would be met about 1 time in
100. The primary measure is `heldout_auc` with a bar of 0.9; `fit_auc_gap` and `shuffle_p` are exploratory.

`analyze` writes `studies/exp_demo/results/analysis.json`. `report` writes `studies/exp_demo/RESULTS.md` with a "Short
answer" first. It fills in the numbers and leaves three places marked `TODO` (what the result answers, what it means,
its limits) for you or your agent to write. Because this was a test run, the report says "This is a test run" and its
numbers check the plumbing, not the world. Raw outputs are in `runs/exp/exp_demo/` (ignored by git).

Test runs and real runs are kept apart. A real run on top of a test run is refused, because it would count the tiny
model's results as done. To start over, move the test run aside:

```
python -m interplab.exp clear-test studies/exp_demo/study.json
```

Also try the ledger, which is how money is held back. This copy lives in a new temporary folder, so it does not touch
your real ledger:

```
export INTERPLAB_LEDGER=$(mktemp -d)
python -m interplab.ledger init --ceiling 20
python -m interplab.ledger reserve --step demo --usd 0.86
python -m interplab.ledger reserve --step big --usd 30        # refused: it would pass the ceiling
python -m interplab.ledger total
unset INTERPLAB_LEDGER
```

When this works, your install is good. Next: [docs/FIRST_STUDY.md](docs/FIRST_STUDY.md) makes your own study from the demo.

To check the whole kit, install the test packages and run its tests from the kit root:

```
uv pip install pytest==8.4.2 pytest-xdist==3.8.0 scikit-learn==1.7.2 scipy==1.16.3 huggingface_hub==2.4.0
python -m pytest -q -n 4 tests
```

That is about 1,500 tests, with no GPU, no network and no key (they need the tiny model in the cache, which the
doctor fetched). It takes about 2 minutes on 4 cores. `python -m pytest -q -n 4 -m "not slow" tests` skips the
five slowest.

## How you work with the agent

Open this folder in your coding agent. It reads `AGENTS.md` (or the identical `CLAUDE.md`). The first time, it asks you
four things: your research question, the budget ceiling, the most GPUs at once, and which accounts you have set up.
Then the loop is:

1. **You bring** a question and a budget.
2. **The agent brings** a one-screen design card: question, arms and counts, one primary measure, the pass bar, the
   stop rule and a cost range ([design-card](skills/design-card/SKILL.md)).
3. **You approve** or change it. This is the time to settle the open choices.
4. **The agent checks and runs it:** writes the study, runs `validate`, `smoke` and `cost`, reserves the worst case in the
   ledger and, only with your own words in the session, launches. It watches early, cancels a bad run, analyzes with the
   bar you fixed, settles the ledger and writes the result and the lesson.

Three messages you might type:

> "My question: do a model's early-layer neurons separate formal from casual text? My total budget is 30 USD and at most
> 1 GPU at a time. I have no accounts yet. Start with the free demo, then show me a design card."

> "The design card looks right. Run the free checks. When they pass, show me the worst-case cost and ask me before you
> reserve anything."

> "Yes, launch it with a capacity wait of 30 minutes. Watch the first results and stop it if more than a tenth of the
> runs hit the length cap. Release the GPU when it is done and tell me what it cost."

Only you approve spending. A plan line, a ledger row or a message relayed from another session is not approval. The
rules the agent follows are in [AGENTS.md](AGENTS.md); the procedures are in [skills/](skills/README.md).

**Several studies in a row:** `python -m interplab.exp chain` runs them one after another and stops at the first one
that does not pass ([docs/GPU.md](docs/GPU.md#several-studies-in-a-row)).

## Accounts and environment variables

None is needed for the quickstart. Copy [.env.example](.env.example) to `.env` for the rest. The main ones are
`LAMBDA_CLOUD_API` (the GPU provider), `HF_TOKEN` with `INTERPLAB_HF_DATASET` (your private results store) and
`INTERPLAB_ANTHROPIC_KEY` (only for studies graded by a model; deliberately not your coding agent's key).
[docs/ACCOUNTS.md](docs/ACCOUNTS.md) has the setup steps, free checks and every variable.

Keys stay on your machine. The kit sends none to a GPU host: the host reads only public, pinned repositories. `validate`
refuses a spec that holds text shaped like a known key, and a launch refuses a job folder, a host command or an upload
that holds one of your key values (see [docs/ACCOUNTS.md](docs/ACCOUNTS.md)).

## What a paid run costs, and how it is bounded

The kit cannot tell you what a study costs, but it bounds the worst case. Before a launch, `python -m interplab.exp cost
SPEC` prints the longest the machine may run times the highest price you listed, plus your API caps; `run` refuses a
study over its cap, a launch without a matching ledger reservation, and a machine type or price you did not list. A run
is cancelled when its spend reaches the cap, and a watchdog ends the machine at its deadline. Some parts are rules your
agent follows rather than code: whether you approved, whether the ledger is true, and money spent outside the kit.
[docs/COSTS.md](docs/COSTS.md) lists exactly what code checks and what it does not.

With `--keep-warm MINUTES` the machine stays up after a study for the next one, and that idle time costs money: run
`python -m interplab.exp warm release --all` when nothing is queued. The provider's invoice is the bill.

## What has been tested

The kit's own paid test has run twice, both on 28 November 2026. Each time a clean copy of the kit, with a fresh
Python environment, ran its studies in a row with one `chain` command on one rented GPU, and the machine was closed with
its termination verified.

- **The first run** took two small studies whose answers were known in advance. Both met their bars (0.9988 and 1.0,
  bars 0.9), and all nine planned checks passed. It cost 0.2224 USD against 4.05 USD reserved.
- **The second run** repeated the test after an audit of the money and safety claims above had changed code on the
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
[docs/first_paid_run/README.md](docs/first_paid_run/README.md) and
[docs/second_paid_run/README.md](docs/second_paid_run/README.md).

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

- [docs/LIMITS.md](docs/LIMITS.md): what the checks stop, and every way around them we know of.
- [docs/FIRST_STUDY.md](docs/FIRST_STUDY.md): make your own study from the demo.
- [docs/ACCOUNTS.md](docs/ACCOUNTS.md): create the accounts, with free checks.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the study framework.
- [docs/GPU.md](docs/GPU.md): the work pool, shared hosts and the board.
- [docs/COSTS.md](docs/COSTS.md): what a paid run costs, and exactly what the code checks.
- [docs/LEDGER.md](docs/LEDGER.md): the budget ledger.
- [docs/OPERATING_LESSONS.md](docs/OPERATING_LESSONS.md): what went wrong before, and the rule each failure produced.
- [docs/COMPARISON.md](docs/COMPARISON.md): how this kit relates to public tools, and when to use them instead.
- [docs/first_paid_run/README.md](docs/first_paid_run/README.md) and
  [docs/second_paid_run/README.md](docs/second_paid_run/README.md): the kit's own two paid tests.
- [hooks/README.md](hooks/README.md): the optional launch gate.

Skills for the agent: [design-card](skills/design-card/SKILL.md), [run-experiment](skills/run-experiment/SKILL.md),
[launch-gpu-session](skills/launch-gpu-session/SKILL.md), [budget-ledger](skills/budget-ledger/SKILL.md),
[record-learning](skills/record-learning/SKILL.md), [brief-subagent](skills/brief-subagent/SKILL.md).

## Status and limits

- **One provider.** Only Lambda Cloud is supported, reached through its Jupyter web API (no SSH login). A second provider
  would need new launch code.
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

## License

MIT, see [LICENSE](LICENSE). Provided as is, with no warranty and no promise of support. To report a security problem,
see [SECURITY.md](SECURITY.md); to contribute, see [CONTRIBUTING.md](CONTRIBUTING.md).

AI coding agents wrote most of the code in this repository, and a person directed and reviewed the work.
