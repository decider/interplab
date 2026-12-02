# interplab

**Run interpretability studies on open models from a simple request.** Ask a question such as "which neurons make
Qwen3 refuse this prompt?", set a budget, and your coding agent (Claude Code or Codex) does the rest with this kit:

- **Plans the study.** It writes the design down and locks it before any data exists, so the answer cannot be tuned
  after the fact. It prices the worst case and waits for your yes before it spends anything.
- **Picks the model on Hugging Face,** pinned to an exact version, so the run can be repeated.
- **Rents the GPUs.** It watches the GPU provider for free machines (every 5 seconds), rents them the moment they show
  up, and shuts them down when the work is done or the time or money runs out.
- **Scales to as many GPUs as you allow.** Rented GPUs work as a pool: a study's work waits in a queue, and each free
  GPU takes the next piece. You set the limit, up to 64. The same pool code has run one study on three rented GPUs at
  once, and up to four GPUs on one account at once ([docs/STATUS.md](docs/STATUS.md)). Studies can line up too: `chain` runs them one after another, and with `--keep-warm` and one
  GPU the next study reuses the machine that is already up.
- **Writes up what it found,** null results included, and records what it cost.

The aim is to take the busywork out of interpretability research, so someone new to the field can run real studies on
their own.

**What is inside:** neuron tools for Qwen3 models (record, switch off, boost and trace which neurons matter), the study
loop and its checks, a budget ledger, the GPU pool on Lambda Cloud, and the rules and skills your agent follows. It is
not a general interpretability library: [TransformerLens] and [nnsight] cover far more models and methods. interplab
adds the whole study loop, run by an agent.

[TransformerLens]: https://pypi.org/project/transformer-lens/
[nnsight]: https://pypi.org/project/nnsight/

## Try it free in ten minutes

You need Python 3.12 and about 1 GB of disk. No account, no key and no GPU.

```
git clone <this repository> interplab && cd interplab
uv venv --python 3.12 && . .venv/bin/activate
uv pip install numpy==2.2.6
uv pip install torch==2.8.0 transformers==5.22.1 accelerate==1.10.1 --torch-backend cpu
export INTERPLAB_TEST=1
python -m interplab.doctor --fetch-tiny
python -m interplab.exp validate studies/exp_demo/study.json
python -m interplab.exp smoke studies/exp_demo/study.json
python -m interplab.exp run studies/exp_demo/study.json --backend local
python -m interplab.exp analyze studies/exp_demo/study.json
```

`INTERPLAB_TEST=1` uses a tiny test model on your CPU. The demo picks the neuron that best tells two kinds of text
apart, then checks it on texts it never saw. It fails its bar on purpose: a pick that looks perfect on a few texts
falls apart on new ones. [docs/QUICKSTART.md](docs/QUICKSTART.md) walks through each step, what it prints, the ledger
and the tests.

## What you need for real runs

Open this folder in your coding agent. It reads `AGENTS.md` (the same text as `CLAUDE.md`), asks you for your question,
your budget and the most GPUs at once, and runs `python -m interplab.doctor` to see what is set up.

The minimum, set in your shell (copy [.env.example](.env.example) to `.env`):

| Variable | What it is | Needed for |
|---|---|---|
| `LAMBDA_CLOUD_API` | API key from your Lambda Cloud account (the account also needs an SSH key) | renting GPUs |
| `HF_TOKEN` and `INTERPLAB_HF_DATASET` | a Hugging Face token with write access, and your own private dataset | [syncing and revisiting runs](docs/HF_HISTORY.md) (optional) |
| `INTERPLAB_ANTHROPIC_KEY` | an API key for studies where a model grades the output | only those studies |

Public, ungated models such as Qwen3 need no Hugging Face account. Keys stay on your machine and never go to a GPU
host. If a run needs a key that is not set, it refuses before anything is rented and names the key; a missing storage
token only warns, and results stay on your disk. The doctor lists what is set (names only, never values). Every other
setting, with its default, is in [docs/ACCOUNTS.md](docs/ACCOUNTS.md).

## Who it is for

- One person who does interpretability research on open models and works with a coding agent.
- Studies of any size that fit on single-GPU machines: the pool spreads the work over as many machines as you allow
  (`max_gpu_instances`, default 2, at most 64), so more GPUs finish sooner.

## Who it is not for

- Teams that need accounts, permissions or dashboards.
- Training runs that need many GPUs working on one job together. Each pool machine works on its own piece.
- People who need another GPU provider today. The kit uses Lambda Cloud. It could be extended to other providers, and
  to one pool across several of them, but that code does not exist yet.

## Good to know

- **Money.** Before a launch, `python -m interplab.exp cost SPEC` prints the worst case, and `run` refuses a study over
  its cap or without a matching ledger reservation. The checks catch honest mistakes; they do **not** stop an agent set
  on getting around them. See [docs/COSTS.md](docs/COSTS.md) and [docs/LIMITS.md](docs/LIMITS.md). Paid runs need
  `--experimental`.
- **If the machine that launched a GPU dies, the GPU keeps billing.** Check and end it yourself:

  ```
  python -m interplab.infra.gpu_access --out runs/access.json
  python -m interplab.exp warm status
  python -m interplab.exp warm release --all
  ```

  If a run was going, give the same `run` command again: it re-attaches and finishes. See [docs/GPU.md](docs/GPU.md).
- **Tested on** Python 3.12 on Linux, with three small paid runs on one GPU type. Windows is not supported.
  [docs/STATUS.md](docs/STATUS.md) says what has been tested and what has not.

## More

- [docs/QUICKSTART.md](docs/QUICKSTART.md): the free demo step by step, and how you work with the agent.
- [docs/FIRST_STUDY.md](docs/FIRST_STUDY.md): make your own study from the demo, and trace which neurons make Qwen3
  refuse a prompt (section 14).
- [docs/ACCOUNTS.md](docs/ACCOUNTS.md): set up the accounts, and every variable.
- [docs/GPU.md](docs/GPU.md): the GPU pool, warm machines and rescuing a session.
- [docs/COSTS.md](docs/COSTS.md) and [docs/LEDGER.md](docs/LEDGER.md): what a run costs and how the budget is held.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the study framework, for adding a study or an operation.
- [docs/STATUS.md](docs/STATUS.md) and [docs/LIMITS.md](docs/LIMITS.md): what has been tested, and the limits.
- [docs/COMPARISON.md](docs/COMPARISON.md): how this relates to public tools.
- [AGENTS.md](AGENTS.md) and [skills/](skills/README.md): the rules and procedures your agent follows.

## License

MIT, see [LICENSE](LICENSE). Provided as is, with no warranty and no promise of support. To report a security problem,
see [SECURITY.md](SECURITY.md); to contribute, see [CONTRIBUTING.md](CONTRIBUTING.md).

AI coding agents wrote most of the code in this repository, and a person directed and reviewed the work.
