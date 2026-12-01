# Quickstart: the free demo, step by step

This is the long form of the quickstart in the [README](../README.md). It needs no account, no key and no GPU.
Run every command from the kit root.

## The walkthrough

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
- If you turn on the optional launch gate ([hooks/README.md](../hooks/README.md)), a paid launch must not share a line with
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

**3. Run on this machine.** A few seconds. This step locks the spec: see [docs/FIRST_STUDY.md](FIRST_STUDY.md).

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

When this works, your install is good. Next: [docs/FIRST_STUDY.md](FIRST_STUDY.md) makes your own study from the demo.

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
   stop rule and a cost range ([design-card](../skills/design-card/SKILL.md)).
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
rules the agent follows are in [AGENTS.md](../AGENTS.md); the procedures are in [skills/](../skills/README.md).

**Several studies in a row:** `python -m interplab.exp chain` runs them one after another and stops at the first one
that does not pass ([docs/GPU.md](GPU.md#several-studies-in-a-row)).
