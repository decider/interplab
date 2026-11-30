> **Read this first.** interplab is a research kit for a person and a coding agent. It checks a study before money
> is spent, caps the run and keeps a record.
> It stops honest mistakes. It does **not** stop an agent set on getting around the checks, because they run on the same
> machine the agent controls, and it is not a financial control. [docs/LIMITS.md](docs/LIMITS.md) lists every way
> around them that we know of.
> Paid GPU routes are experimental: they need `--experimental`. Provided as is, with no promise of support.

# interplab: an interpretability lab that a coding agent runs for you

interplab lets an AI coding agent run mechanistic interpretability studies on open models, on rented GPUs. You bring a
question ("which neurons make the model do this?") and a budget. The agent designs the study, locks the plan before any
data exists, checks it, runs it under a spending cap and writes it up. Nothing spends money until you say so.

**What is in it.** GPU operations that `record`, `ablate` and `steer` single MLP neurons of Qwen3 models and score text
by neuron activation, plus a hook library with attribution (which neurons drive an output). Around them: a study spec
that is checked before any spend, a lock on the plan and the pass bar, a budget ledger, a GPU work queue, and rules and
step-by-step skills for the agent. It is not a general interpretability library: [TransformerLens] and [nnsight]
cover far more models and methods. What interplab adds is the whole study loop, run by an agent, with guardrails.

[TransformerLens]: https://pypi.org/project/transformer-lens/
[nnsight]: https://pypi.org/project/nnsight/

**Who it is for.** One person who does research that fits on a rented GPU for hours, not weeks, and works with a coding
agent that reads `AGENTS.md` or `CLAUDE.md`. The kit ships eight operations: `echo`, `generate`, `agent_episode`,
`api_agent_episode`, `record`, `ablate`, `steer` and `score_text`. All model operations use the Hugging Face
`transformers` backend. A study can add its own operation. There is no fine-tuning operation and no large-model
serving stack. It has been tested on Python 3.12 on Linux. macOS is expected to work and was not tested. Windows is not
supported (the ledger uses file locks).

**License.** MIT, see [LICENSE](LICENSE).

**If the machine that launched a GPU dies, the GPU keeps billing.** The watchdog, the controller and the result fetcher
run on the machine that launched the GPU. If that machine restarts or loses power, nothing on the GPU host and nothing at
the provider stops the instance. The host holds no key of yours, so it cannot end itself. Check and end it yourself:

```
python -m interplab.infra.gpu_access --out runs/access.json
python -m interplab.exp warm status
python -m interplab.exp warm release --all
```

The first command lists every live instance on the account. The other two know only the hosts that a finished study
left warm. If a run was going, give the same `run` command again: it re-attaches and finishes. End anything that is
still up in the provider's console. The provider's invoice is the bill. See [docs/GPU.md](docs/GPU.md).

It is a lab tool that has met real failures, not a hardened product. Read [Status and limits](#status-and-limits)
before you rely on it.

## Who it is not for

- Teams that need accounts, permissions or dashboards.
- Training runs that last days, or work that needs many GPUs in one job. The pool runs as many single-GPU workers as
  your own limit allows (`max_gpu_instances`, default 2, at most 16).
- People who rent from several clouds. The kit supports one provider, Lambda Cloud.
- Anyone who wants a hard spending limit enforced by the cloud. Part of the kit's money control is code and part is a
  rule your agent follows. See [What a paid run costs](#what-a-paid-run-costs-and-how-it-is-bounded) and
  [docs/COMPARISON.md](docs/COMPARISON.md) for tools that do other things better.

## Try it in ten minutes, with no accounts

In the private trial? Read [docs/TESTERS.md](docs/TESTERS.md) first.

You need Python 3.12 and about 1 GB of disk. You need no account, no key and no GPU.

```
git clone <this repository> research-kit && cd research-kit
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

That is about 1,300 tests, with no GPU, no network and no key (they need the tiny model in the cache, which the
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

**Several studies in a row.** `python -m interplab.exp chain SPEC SPEC ... --backend lambda --experimental
--allow-launch --wait-capacity MIN` runs studies one after another. Every link is checked before anything runs (design rules, smoke
receipt, ledger reservation, the launch flags and that the provider key is set). A later link's inputs, its judge key
and the disk space are checked when its turn comes. Each link is a normal `run` then `analyze`, and the chain stops at the first link that did
not pass. `--keep-going` goes on after a bar that is not met or not decided, never after a cancelled run, a refusal or
an error. With `--keep-warm MINUTES`, the next link attaches to the warm host of the one before, and the chain closes the host at the
end (`--leave-warm` keeps it). Without it, each link boots its own machine. Exit code 0 means every link passed, 1 means refused before anything ran, 3 means stopped or
not every link passed. The record is `runs/exp/chains/chain_<time>.json`, beside the raw folders.

## Accounts and environment variables

None is needed for the quickstart. Copy [.env.example](.env.example) to `.env` for the rest. Setup steps, permissions
and free checks for each account are in [docs/ACCOUNTS.md](docs/ACCOUNTS.md).

Accounts and settings you will normally set:

| Variable | What it is for | Who sets it |
|---|---|---|
| `LAMBDA_CLOUD_API` | API key of the GPU provider (Lambda Cloud); the account also needs an SSH key (see `INTERPLAB_LAMBDA_SSH_KEY`) | you, for paid GPU runs |
| `HF_TOKEN` | Hugging Face token with write access, to store results | you, for results storage |
| `INTERPLAB_HF_DATASET` | your own **private** dataset, `user/name` (or `hf_dataset` in `settings.json`) | you, with `HF_TOKEN` |
| `INTERPLAB_HF_PREFIX` | folder in that dataset, used by `exp hf-sync` when you give no prefix (default `studies`); `run --hf-sync PREFIX` names its own | you, optional |
| `INTERPLAB_ANTHROPIC_KEY` | API key for model-graded studies and API episodes; deliberately not `ANTHROPIC_API_KEY`, so your coding agent's key is never used for study calls | you, only if a study uses a model |
| `INTERPLAB_ANTHROPIC_BASE_URL` | another address for those API calls; the key is sent there, so use only an address you trust | you, optional |
| `INTERPLAB_LAMBDA_SSH_KEY` | name of the SSH key on the GPU account; empty means the account's only key | you, optional |
| `INTERPLAB_MAX_INSTANCES` | the most GPU instances on the account at once (default 2, at most 16); wins over `max_gpu_instances` in `settings.json` | you |
| `INTERPLAB_SETTINGS` | path of another settings file | you, optional |
| `INTERPLAB_TEST` | `1`: tiny model, mock API replies, emulated hosts. Set it for every free command; leave it unset for a real run | you |
| `INTERPLAB_GPU_BOARD` | the shared GPU board for several sessions on one account. Off unless it names a remote: `origin` (or `1`, `on`, `true`, `yes`) for this checkout's origin, or a URL or path. Leave it unset | you, rarely |
| `INTERPLAB_EXP_RAW`, `INTERPLAB_STUDIES`, `INTERPLAB_LEDGER` | where raw outputs, studies and the ledger live | you, optional |
| `INTERPLAB_MIN_FREE_GB`, `INTERPLAB_EXP_CAPTURE_MB` | disk limits (defaults 1 and 512) | you, optional |

Names the kit sets or reads for itself. You normally leave these alone:

| Variable | What it is for | Who sets it |
|---|---|---|
| `INTERPLAB_DEADLINE_UNIX` | the session's hard deadline, read by the job on the GPU host | the boot script |
| `INTERPLAB_LAUNCH_TYPES` | narrows a launch to some of the study's own machine types; a type the study does not list is refused | you, rarely |
| `INTERPLAB_CAPACITY_CACHE` | path of the shared capacity snapshot | optional |
| `INTERPLAB_EVENTS` | path of the event log | optional |
| `INTERPLAB_SESSION` | name recorded in events | optional |
| `INTERPLAB_EXP_WARM_REGISTRY`, `INTERPLAB_EXP_HELD_REGISTRY` | files that list warm and held GPU hosts | optional |
| `INTERPLAB_GPU_BOARD_BRANCH`, `INTERPLAB_GPU_BOARD_DIR`, `INTERPLAB_GPU_BOARD_SESSION`, `INTERPLAB_GPU_BOARD_STEP` | board branch, folder, session name and step name | optional, only with the board on |
| `INTERPLAB_ALLOW_NO_TORCH`, `INTERPLAB_ALLOW_TESTS_IN_LIVE_CHECKOUT` | override the two test-run guards | you, in tests only |

Keys stay on your machine. The kit sends none to a GPU host: the host reads only public, pinned repositories. `validate`
refuses a spec that holds text shaped like a known key, and a launch refuses a job folder, a host command or an upload
that holds one of your key values ([docs/ACCOUNTS.md](docs/ACCOUNTS.md) has the list of names and shapes).

## What a paid run costs, and how it is bounded

The kit cannot tell you what a study costs. It can bound the worst case. Part of that bound is checked by code, on the
normal commands: `python -m interplab.exp run` and `chain`, and the GPU pool they use. The rest is a rule your agent
follows. The checks are code and plain files on your own machine. They stop slips and shortcuts. They do not stop a
person or an agent who sets out to get around them.

`interactive` checks less: it runs no design rule, no smoke test and no lock. So it refuses a paid backend outright;
use it with `--backend local` or `pool-local`, and put paid work in a study that goes through `run`.

**Checked by code, on `run` and `chain`:**

1. **The worst case is computed before launch.** It is the longest the machine may run (`hardware.max_minutes`), times
   the highest hourly price you listed, times the number of GPUs, plus the API caps you declared (an evaluator's
   `cap_usd`, an op's `api_cap_usd`). `python -m interplab.exp cost SPEC` prints it. `validate` and `run` refuse a study
   whose worst case is over its `cap_usd`. API calls that your own code makes outside those caps are not counted.
2. **A launch takes only a machine type you listed, at or under the highest price you listed.** There is no default
   type: a study names its types and prices in `hardware.gpu_types`.
3. **The instance limit is checked against the provider's live list before each launch.** If the list cannot be read,
   nothing launches. The list is the account's: instances started by anyone with the same key count.
4. **A run on a rented GPU (`--backend lambda`) needs five things:** `--experimental` (paid routes are experimental;
   it is checked first, before any other check or network call), `--allow-launch`, `--wait-capacity MINUTES` when
   it starts a new machine, a passing smoke test for this exact `study.json` and this exact code, and a ledger reservation at least as large
   as the worst case. A smoke test that skipped its pass through the host code does not count, neither does
   one that did not finish, and neither does a receipt with no `code_hash` or one whose `code_hash` no longer
   matches `study.py` and the op files.
5. **The run is cancelled** when a unit finishes and the spend so far (GPU minutes times the price, plus API cost) has
   reached the cap, or when a health check fires. A cancel at the cap also closes the machine. A cancel by a health
   check stops the work and closes the machine, unless you passed `--keep-warm MINUTES` or `--hold-on-fail MINUTES`;
   then it keeps the machine so that you can fix the study and run again. Release it if you will not.
6. **A watchdog ends the machine at its deadline,** and a cost controller ends it sooner if minutes times the hourly
   price would pass the cap. The close step reads the provider's list until the instance is gone. All three run on the
   launching machine (see the warning at the top).
7. **The pass bar is locked when `run` starts,** with the question, the caps, the arms, the seeds and the generation
   limits. A later `run` with a different value is refused unless you pass `--amend` with the user's words. One
   exception: `hardware.max_minutes` may rise once, by up to 25%, and the lock records it.
8. **Results leave the disk as units land, only when you pass `--hf-sync PREFIX`,** and `HF_TOKEN` and a private
   dataset are set. Without the flag, nothing is uploaded. With the flag but either setting missing, the
   run prints one warning and every result stays on your disk. Finished units upload to your private dataset, and an
   upload to a public dataset is refused. A large file is deleted locally only after the dataset lists it at the same
   size. It is fetched back, with a checksum check, when something needs it.
9. **A launch refuses to carry a key.** The job folder, the commands run on the host and any uploaded file are checked
   for the value of each key variable that is set, and for text shaped like a known key.

**Not checked by code. These are rules the agent follows:**

1. **Whether the user approved.** Whoever types the command types `--allow-launch`, so the flag records an approval. It
   does not prove one. The same holds for the words after `--amend`: they are recorded, not checked.
2. **Whether the ledger is true.** A reservation is a number someone typed, and `--no-ledger` skips the check. One
   reservation lets the same study run more than once. Settling from receipts afterward is a habit, not a lock.
3. **Whether the files were left alone.** The ledger, `lock.json`, the smoke receipt and the marker that keeps test
   runs and real runs apart are ordinary files. Editing or deleting one removes its check.
4. **Money the kit does not see:** anything started outside the kit, and API calls made by your own code.
5. **API calls on your own machine.** A run on `--backend local` that calls a paid API stops at the API caps you
   declared, but it needs no ledger reservation and no `--allow-launch`.
6. **The lower-level commands.** `interplab.core.launch`, `interplab.infra.lambda_session`, `interplab.infra.shared_host`
   and `interplab.infra.gpu_pool` can each start a machine. They need `--experimental` and `--allow-launch`, and they run the key check. The
   first three need named machine types; `gpu_pool run` takes its config's type when you name none. They check no
   design rule, no smoke test and no ledger, and `lambda_session launch` checks no instance limit. The money and
   minutes options of `run`, `chain`, `gpu_pool` and `core.launch` refuse NaN, infinity and negatives where they are
   read; a price typed inside `gpu_pool run --gpu-types TYPE:PRICE` is the exception. Those of `lambda_session` and
   `shared_host start` are plain numbers, and only some are checked later. Launch a study with `run` or `chain`.
7. **Whether the smoke test ran all of today's code.** The smoke receipt stores the `spec_hash` of `study.json` and a
   `code_hash` over `study.py` and the study's op files (`op_files`). The `smoke_passed` rule refuses a receipt with no
   `code_hash` or a different one, so an edit to those files needs a new `smoke`. The hash does not cover a module
   that `study.py` imports from elsewhere, the host files, or the installed version of the kit. A study that changes
   only those still passes with its old receipt ([docs/LIMITS.md](docs/LIMITS.md)).

The optional launch gate narrows gaps 2 and 6. It is a hook that your agent's own tool runs before a shell
command. It blocks a command that would rent a GPU when the ledger does not cover it, when the command passes
`--no-ledger` or points the ledger somewhere else, or when it uses a lower-level launcher. It is opt-in; see
[hooks/README.md](hooks/README.md). It is a seatbelt against mistakes, not a wall against a script that sets out
to get past it. It reads the text of a command, so a launch started from inside a script is not seen. It does not
know whether you approved, and an agent that edits its own hook settings gets around it.

**What to settle.** A study's own receipt (`studies/<id>/receipts/costs.jsonl`) holds its seconds on the GPU plus its API
calls. On a shared or warm host, the machine's boot, idle waits and close are in the host's bill and in no study's
receipt. The study that started the machine carries that time. `chain` prints a "money" block with the exact
`ledger settle` line for each study. `warm release` prints the host's bill, and a study's `report` adds a line when that
study started the machine. A receipt's cost is an upper bound computed from minutes and the hourly price. The provider's
invoice is the bill. See [docs/LEDGER.md](docs/LEDGER.md).

Two more costs to know. With `--keep-warm MINUTES`, the machine stays up after a study so the next study can use it
(off unless you ask), and that idle time costs money: run `python -m interplab.exp warm release --all` when nothing is
queued. And
check the provider's page for prices and balance, and confirm after every run that no instance of yours is still
running.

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
studies/<id>/       one folder per study (examples: exp_demo, answer_demo, length_demo, surprisal_demo): study.json (the spec) and study.py (the class); the record lands beside them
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
- [docs/TESTERS.md](docs/TESTERS.md): the guide for people in the private trial: what to do, record and report.
- [docs/FIRST_STUDY.md](docs/FIRST_STUDY.md): make your own study from the demo.
- [docs/ACCOUNTS.md](docs/ACCOUNTS.md): create the accounts, with free checks.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the study framework.
- [docs/GPU.md](docs/GPU.md): the work pool, shared hosts and the board.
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
- **Only on emulated hosts so far:** taking a warm GPU offered by another session through the board, keep-warm with more
  than one GPU (the code refuses it), a persistent-filesystem boot, and the board's launch claims. The board is off by
  default; leave it off.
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
