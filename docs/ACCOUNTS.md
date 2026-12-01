# Accounts and environment variables

You need no account for the free quickstart in the [README](../README.md). You need accounts only when you rent a GPU,
store results, or grade with a model.

| Account | Variable(s) | Needed for | Where the code reads it |
|---|---|---|---|
| GPU provider | `LAMBDA_CLOUD_API` | paid GPU runs, the access check | `interplab/infra/lambda_session.py` |
| Hugging Face | `HF_TOKEN`, `INTERPLAB_HF_DATASET` | storing results, fetching them back | `interplab/infra/hf_store.py` |
| LLM provider | `INTERPLAB_ANTHROPIC_KEY` | studies that grade with a model | `interplab/common/llm.py` |

The user's settings can also live in `settings.json` at the kit root (`max_gpu_instances`, `hf_dataset`, `hf_prefix`,
`lambda_ssh_key`). An environment variable of the same meaning wins over the file, and `INTERPLAB_SETTINGS` points at
another file.
Put the variables in a file named `.env` (copy [.env.example](../.env.example); `.gitignore` already lists `.env`) and
load it into your shell before a paid step: `set -a; . ./.env; set +a`. If the optional launch gate is on
([hooks/README.md](../hooks/README.md)), do that before you start the agent (or in your shell profile), not on the
same line as the launch: the gate refuses a paid launch next to `. ./.env` or `source .venv/bin/activate`, since it
cannot see what a sourced file sets. Call `.venv/bin/python` or `uv run` instead of activating, and write study paths
out (in a `run` or `chain` command, a path with `$HOME` or another variable in it is refused).

**Three safety rules for all keys**

1. A key never goes into the repository. `validate` refuses a spec that holds text shaped like a known key. It reads
   `study.json` only, and it knows these shapes: Anthropic, OpenAI, Hugging Face, GitHub, AWS access key ids, Google API
   keys, Slack tokens, `secret_...` and private-key blocks. A key of another shape is not seen.
2. The kit sends no key to a GPU host. The host gets code and its job. It has no token, so it can read only public
   repositories. The kit checks that the model, the tokenizer and any repository listed in `host.repos` are public,
   ungated and pinned to a commit. It does not read what your own host code fetches.
   Before a launch the kit checks the job folder, the commands it will run on the host and any uploaded file. It refuses
   one that holds the value of a key variable that is set (the names are `host.key_vars` in
   `interplab/config/host_config.json`: the three above and seven more common ones) or text in one of the shapes above.
   A secret under another variable name, written in another shape, is not caught: keep it out of anything you send.
   Where a host needs a private file, upload it from your own machine, or give the host a time-limited download link to
   that one file.
3. Never print a key. `python -m interplab.doctor` shows which variable names are set and never their values.

## 1. The GPU provider (needed for `--backend lambda`)

The kit supports one provider: Lambda Cloud. Its API base is `https://cloud.lambda.ai/api/v1`
(`interplab/infra/lambda_session.py`, `API`).

**What to create**

1. An account with a payment method, and enough credit or billing room for your ledger ceiling. (Check the provider's
   page for how billing works. The code cannot see your balance. The kit's ledger is a rule your agent follows, not a
   limit at the provider. Check the provider's page for a spend limit you can set.)
2. An **API key**. Check the provider's page for where keys are made in its console. The kit sends it as a bearer
   token on every API call.
3. An **SSH key registered on the account.** The provider's launch call wants a key name. The kit does not log in over
   SSH: it reaches the host through the host's Jupyter web API, because SSH out of many sandboxes is blocked. The kit
   uses the key named by `INTERPLAB_LAMBDA_SSH_KEY` (or `lambda_ssh_key` in `settings.json`), else the account's only
   key. With no key, or several and none named, the launch stops with a message that says what to do
   (`interplab/infra/lambda_session.py`, `resolve_ssh_key`).

**Which variable**

```
LAMBDA_CLOUD_API=<your key>
INTERPLAB_LAMBDA_SSH_KEY=<name of the SSH key>      # optional if the account has exactly one key
```

**Permissions**

The key acts as you: it can list, launch and terminate instances. The kit does only those. We could not confirm from the
code whether the provider offers keys with narrower scope. Check the provider's page.

**Which machines and regions**

The launcher has no default instance type: `--types` is required, so a launch never takes a type, and a price, that
nobody named. A study names its types and the hourly price it budgets for in `hardware.gpu_types`. The launcher tries
every listed type and region that shows free capacity, in the order given, and takes only a type at or under the costed
price (`--max-hourly-usd` sets that bound for a direct launch). Your spec's price list is what `cost` and `validate` use
for the worst case, so keep it honest. The host boots from the provider's own image and runs a boot script that
installs the pinned packages with `uv`.

**Check that it works, without spending**

```
python -m interplab.infra.gpu_access --out runs/access.json
```

This lists your instances (a read-only call) and writes a small report. It never launches, terminates, uploads or runs
a command on a host. With a working key and no instances it prints `{"state": "no_instances", ...}`. With a bad or
missing key it prints `"state": "provider_api_error"`. Read the state, not the exit code: the command exits 0 only
when a host of yours answers, and 1 in every other case, "no instances" included. If you pass `--instance ID` (32 hex
characters, an instance you already have) it also does one authenticated read of that instance's Jupyter service.

What this check cannot tell you: whether the account has an SSH key, or whether capacity is free. Look at the
provider's page for the key. Capacity is read at launch time, and `--wait-capacity MIN` makes the launcher wait for it.

**How many instances at once**

The limit is yours: `max_gpu_instances` in `settings.json` (default 2, allowed 1 to 16), or `INTERPLAB_MAX_INSTANCES`, which wins.
The agent also records it in `plans/PROJECT_SETTINGS.md` in the first session. A spec's `hardware.max_gpus` must be at least
1 and at most that limit. The pool runs as many single-GPU workers as the spec's `hardware.max_gpus` says (`--max-gpus`
overrides it), never more than the limit.
The count is for the whole account, so a machine started by hand counts too. Before a launch through `exp run`, `chain`
or `core.launch start`, the kit reads the live instance list and refuses to pass the limit. `lambda_session launch` on
its own does not check it.

**Safety**

Keep `LAMBDA_CLOUD_API` in your shell or `.env` on your own machine. It is not copied to the host. A paid run also has a
watchdog that ends the machine at its deadline even if your agent session dies. The watchdog runs on the machine that
launched the GPU. If that machine restarts or loses power, nothing on the host and nothing at the provider stops the
instance, and it keeps billing. The host holds no credentials, so it cannot end itself. Then use the instance check
above, `python -m interplab.exp warm status` and `python -m interplab.exp warm release --all` (these two know only hosts
that a finished study left warm; for a run that was going, give the same `run` command again), and look at the
provider's page. After any paid run, check that page (or the instance list above) to confirm that nothing of
yours is still running.

## 2. The storage hub (needed to keep results off the container disk)

The kit stores results in a **private Hugging Face dataset** that you own. With `--hf-sync PREFIX`, finished units upload in batches (after each wave, and every 20 units by default); verified
large files are then deleted from the local disk and fetched back on demand
(`interplab/exp/hf_sync.py`, `interplab/infra/hf_store.py`).

**What to create**

1. A Hugging Face account.
2. A **token with write access** (a "write" or fine-grained token that can write to your own repositories). Check the
   provider's page for where tokens are made.
3. A **private dataset repository**, named `user/name`. The kit can create it for you (below).

**Which variables**

```
HF_TOKEN=<your token>
INTERPLAB_HF_DATASET=<user>/<name>
```

You can also write the dataset name into `settings.json` (`"hf_dataset": "<user>/<name>"`, committed with the project);
an environment variable wins over the file. With neither, there is no dataset: uploads are off and results stay on this
disk, and `hf_store create` stops with a message that says what to set.

**Create the repository (a free write to your own account)**

```
python -m interplab.infra.hf_store create
```

It creates the dataset as private if it does not exist, and prints its URL and `private=True`. If it prints
`private=False`, fix it on the provider's page. The kit's uploads ask the provider once per run whether the dataset is
private, and refuse to upload to a public one. That check runs at the first upload, not before the launch, so run
`create` first. A refused batch is tried again later, and the results stay on your disk. Everything in the kit stays
private until the user decides otherwise.

**Check that it works**

The `create` command above is also the check: it needs a valid token with write access, and it is safe to run again.
The kit has no separate read-only command for storage. A first real check is a short run with `--hf-sync PREFIX` on a
`local` or `pool-local` backend, which uploads to `PREFIX/` in your dataset. Only do this once the repository is
private.

**Behavior to know**

- Upload is off on every backend unless you pass `--hf-sync PREFIX` (the whole folder in your dataset, for example
  `studies/my_study`). `--no-hf-sync` is still accepted and changes nothing; `--keep-local` keeps the large files on disk.
- If you pass `--hf-sync` but `HF_TOKEN` or the dataset name is not set, the run warns that results are not uploaded and
  stay on this disk. A paid run that fills the disk can lose its results, so use `--hf-sync` and set the token before
  you launch.
- Free disk matters: the fetch loop waits when free space is under `INTERPLAB_MIN_FREE_GB` (default 1 GB).

**Safety**

The token stays on your machine. The GPU host never gets it. The host uses only public, pinned model files, and your
machine does all uploads.

## 3. The LLM provider (needed only for studies with a model grader)

A study can grade outputs with a language model (an evaluator of kind `llm_judge`), and the `api_agent_episode`
operation calls the API too. The kit calls the provider's API directly with a bounded pool, a spend cap and a reply
cache, so a restart repeats no paid call (`interplab/common/llm.py`, `Caller`). The kit makes
no batch-queue calls. Code of your own that builds its own client is not covered by the spend cap.

**What to create**

1. An account with the LLM provider whose official `anthropic` Python library the kit imports, and an **API key**.
   Check the provider's page for where keys are made and how to set a spend limit there. Set one.
2. Install the library: `uv pip install anthropic==2.14.0` (the `judge` extra in `pyproject.toml`, the version the kit's
   own paid test used).

**Which variable**

```
INTERPLAB_ANTHROPIC_KEY=<your key>
```

It is deliberately not `ANTHROPIC_API_KEY`. If you use a coding agent that has its own key under that name, the kit's
judge and its API episodes never spend the agent's key. They run on your machine, not on the GPU host. `INTERPLAB_ANTHROPIC_BASE_URL` sets another address for the API calls if you need one. The key is sent to that
address, so use only one you trust.

**Cost**

`interplab/common/llm.py` holds one price table (USD per million tokens, list price). Check it against the provider's
price page before you rely on it. Each study's `cap_usd` includes its API cap, and `cost` adds it to the worst case.

**Check that it works**

The kit has no read-only call for this account. The smoke tests use a mock client (`MockClient`), so they spend
nothing and prove nothing about your key. The only real check is one small paid call; keep it tiny and put it in a
ledger reservation like any other paid step. (The kit's first paid test ran a judge for 45 calls and 0.0039 USD.) The provider's console shows usage.

**Safety**

The key stays on your machine. Judge calls run from your machine, not from the GPU host. Never paste the key into a
chat with your agent; set it in your shell.

## Settings that are not accounts

| Variable | What it does | Default |
|---|---|---|
| `INTERPLAB_TEST` | `1` runs the tiny test model on emulated hosts with mock API replies; set it for every free command | unset |
| `INTERPLAB_LAMBDA_SSH_KEY` | name of the SSH key on the GPU account | `lambda_ssh_key` in `settings.json`, else the account's only key |
| `INTERPLAB_HF_PREFIX` | folder in your dataset; a study uploads under `<prefix>/<study id>` | `hf_prefix` in `settings.json`, else `studies` |
| `INTERPLAB_MAX_INSTANCES` | the most GPU instances on the account at once (wins over `settings.json`) | `max_gpu_instances` in `settings.json`, else 2; at most 16 |
| `INTERPLAB_SETTINGS` | path of another settings file | `settings.json` at the kit root |
| `INTERPLAB_ANTHROPIC_BASE_URL` | another address for the LLM provider's API | the provider's own |
| `INTERPLAB_EXP_RAW` | root folder for raw outputs; a study writes to `<root>/<study id>/` | `runs/exp` |
| `INTERPLAB_STUDIES` | where studies live | `studies/` |
| `INTERPLAB_LEDGER` | where the budget ledger lives | `ledger/` |
| `INTERPLAB_MIN_FREE_GB` | free disk to wait for before fetching results | 1 |
| `INTERPLAB_EXP_CAPTURE_MB` | size of the cache of results fetched back from storage | 512 |
| `INTERPLAB_GPU_BOARD` | the shared GPU board for several sessions on one account. Off unless it names a remote: `origin` (or `1`, `on`, `true`, `yes`) for this checkout's origin, or a URL or path. Leave it unset | off |

The kit sets a few more names itself (`INTERPLAB_DEADLINE_UNIX`, the registry, event and board details) or reads them
only in tests. `INTERPLAB_LAUNCH_TYPES` narrows one launch to some of the study's own machine types and can never add one. The README's table lists each with who sets it; you do not need to set them.

## Every environment variable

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

## A short order of work

1. Do the [quickstart](../README.md#try-it-in-ten-minutes-with-no-accounts) first. It needs no account.
2. Make the storage account and a private dataset. Run `python -m interplab.infra.hf_store create`.
3. Make the GPU account, the API key and an SSH key. Run `python -m interplab.infra.gpu_access --out runs/access.json`.
4. Only if a study grades with a model: make the LLM key.
5. Run `python -m interplab.doctor`. It lists what is set and what is missing.
