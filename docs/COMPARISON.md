# How this kit compares with public tools (as of November 2026)

**Short answer.** This kit is a thin, strict layer for one situation: one person, an AI coding agent, small studies on
whole rented GPUs bought by the hour, and a dollar budget. Part of its money control is code and part is a rule the
agent follows (the ledger is advisory). Many public tools do parts of this much better, especially renting machines on
many clouds, tracking runs, and running model evaluations. No tool we read checks a study's design before spending,
locks the pass bar and reserves the worst-case cost in a ledger, all together. That claim is limited to the pages we
read. It is not proof that no such tool exists. The kit itself has had two small paid runs
([the first](first_paid_run/README.md), [the second](second_paid_run/README.md)); that is not a reliability record.

How we know: a helper read each tool's own pages (docs, README, package pages) in November 2026, and a second helper
re-checked the claims. We ran none of these tools. "Not found" means "not in the pages read", not "does not exist".
Versions and dates below are from those pages and will age. Check the tool's own page before you decide.

## What the kit does that we did not find in the others

| Kit feature | What the others do instead |
|---|---|
| Design rules checked before any spend (`validate`: one primary measure, a bar on it, a stop rule, a cap, seeds, pinned model revisions, generous time limits) | Schema checks, dry runs and "frozen" stage flags exist. No design rules found. |
| The pass bar is locked when `run` starts; a change needs `--amend` and is recorded in `lock.json` (an ordinary file: it stops a slip, not a person who deletes it) | Hash-and-timestamp tools for pre-registration exist (see "when to use another tool"). None found that ties the lock to a run that spends money. |
| Worst-case cost is computed first and must fit the cap (`cost`; `validate` refuses a study that does not fit) | Per-request or per-sample cost limits exist. Price filters and balance stops exist. No study-level worst-case check found. |
| A ledger that reserves the worst case, then settles from receipts, and refuses to pass a ceiling. A paid `run` checks it, but `--no-ledger` skips the check, so it is advisory (an optional [hook](../hooks/README.md) blocks that for agent tools that run hooks) | Cost logs and telemetry exist. None found that reserves. |
| A smoke receipt bound to the exact hash of `study.json` and of `study.py` plus your op files; `run` refuses without it (it does not cover other imported modules, host files or the installed kit version) | Dry runs exist. No receipt found. |
| A unit queue on whole rented GPUs: per-unit results with checksums, re-queue when a worker dies, a stop and cancel path, health checks that cancel a bad run early | Job queues exist at the level of whole jobs, or of samples inside one evaluation. |
| A watchdog that ends the machine at its deadline even if your agent session dies, while the machine that launched it stays up | Idle-based auto-shutdown exists in several tools. |
| Hosts that are sent no key (a launch refuses a job, a command or an upload that holds the value of a listed key variable, or text shaped like a known key), and are reached only over HTTPS | SkyPilot probably copies the cloud key to the machine (its Lambda code lists a key file to copy; not confirmed by a run) and reaches machines over SSH. Whether dstack needs SSH from a sandbox was not settled. |
| Results leave the disk as units land (upload, check the size, delete locally, fetch back with a checksum on demand) | Generic upload libraries exist. The manifest, evict and fetch-back loop was not found. |
| Emulated hosts that run the real host code on your CPU (`pool-local`) | None found. |
| Rules for the agent (`AGENTS.md`, skills) built from failures | A few agent projects ship instruction files or skills. |

## What the others do that the kit does not

| Need | Tools that do it | The kit |
|---|---|---|
| Rent GPUs on many clouds, fail over between them | SkyPilot, dstack | One provider (Lambda Cloud) only |
| Spot machines, Kubernetes, Slurm, your own servers | SkyPilot, dstack, Ray, Kueue, submitit | None |
| Spending limits enforced by the provider | Modal (a monthly limit that stops work). Runpod has a provider-set default hourly limit; no user-set cap found | None. The ledger is a rule your agent follows (`--no-ledger` skips it); your key can still launch machines |
| Track many runs, compare them, charts and dashboards | MLflow, Weights & Biases, ClearML, Aim | Files and `watch`; no dashboard |
| Teams, accounts, permissions, hosted storage | W&B, ClearML, MLflow | One person, files on disk |
| Hyperparameter search | W&B sweeps, ClearML, Optuna-style samplers | Waves chosen by a study's own code |
| Pipelines with caching and "run B when A finishes" | Prefect, Dagster, Metaflow, Snakemake, DVC | `chain` runs studies in a fixed order on one warm GPU and stops at the first bar not met (`--keep-going` goes on); no scheduler, no caching, no branching |
| A large library of ready-made model evaluations, a log viewer, per-sample limits | Inspect and its extensions, lm-evaluation-harness | Graders you write; no benchmark library |
| Interventions on models you do not host | nnsight with NDIF (free remote access) | Needs your own rented GPU |
| Full autonomous idea-to-paper loops | Several agent research projects | A human approves each paid step; no paper writing |
| Notarized timestamps for a plan | PRML and `falsify`, OSF, AsPredicted | A local hash in `lock.json`, no outside witness |
| One request rejected before it is sent when its reserved cost would pass a budget | LiteLLM | A pool cap in the API caller (`Caller`), not a gateway |
| A large user base, active maintenance, many integrations | All of the above | One person's tool, not maintained as a product. Two small paid runs of the kit itself (one GPU type, small studies); no license yet |

## When to use something else instead

- **You rent from several clouds, or want spot prices or Kubernetes.** Use SkyPilot or dstack. Both fail over across
  providers and stop idle machines. Their Lambda support is thinner than their other clouds (SkyPilot marks it
  "community maintained"). SkyPilot reaches machines over SSH. You could keep this kit's `validate`, `cost` and ledger and
  swap the launch layer, but the kit does not do that for you.
- **You run model evaluations (benchmarks, agents with tools) and care about logs and viewers.** Use Inspect. It has
  per-sample cost and time limits and a large set of ready evaluations. It does not rent GPUs or check designs.
- **You study a model you do not need to host.** Use nnsight with NDIF.
- **You need dashboards, many users or hyperparameter sweeps.** Use MLflow, W&B or ClearML for tracking, with their own
  launchers for the machines.
- **You want a hard provider-side spending limit.** Use a provider that enforces one (Modal does, per its docs),
  or set any limit your provider offers on top of this kit's ledger. We did not find a Lambda spend limit in the pages
  we read, but we did not read all of them: check Lambda's own page.
- **You want an outside-witnessed pre-registration.** Use PRML with `falsify`, or a registry such as OSF. You can
  still use this kit for the rest.
- **You want studies on a schedule, with caching or branching.** `chain` covers "B after A, stop if A's bar is not met"
  and nothing more. For the rest put Prefect, Dagster or Snakemake on top. The glue is small. A study's result file
  (`results/analysis.json`) is a natural input.
- **You want an agent to write the whole paper.** Use an agent research project built for that. This kit stops at a
  results note.

## How the kit could sit beside these tools

The parts are separable in principle: the study spec and rules, the ledger, the unit queue, and the host code. The
kit is not built as a set of plug-ins today. A user who wants one piece should copy it and read its tests first.

## Sources and limits

These come from the checked notes of a November 2026 survey: SkyPilot, dstack, ten GPU or queue tools (Modal,
Runpod, Vast.ai, Ray, ClearML, submitit, Kueue and others), eight pipeline tools, seven tracking tools, nine
evaluation tools, fifteen agent research projects, pre-registration, budget and sync tools, and the audience for a
tool like this. The audience note estimated tens of serious users at first. Most pages were read through a text
fetch. Some GitHub pages could not be opened, so activity was judged from package-release dates. Treat every "not
found" as a lead to check.
