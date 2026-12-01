# Architecture: the study framework

Read this before you add a study, an operation (op) or a grader. For paid GPU sessions read [GPU.md](GPU.md).
Everything here is in `interplab/exp/` unless a path says otherwise.

## The idea

A study is a question, a design and a bar, written down as data **before** any money is spent. The framework checks
the design against 28 rules (2 more in an optional pack), proves the code runs on your CPU, locks the pass bar, sends the work to a GPU in
numbered waves, keeps every result on disk, scores results as they land, cancels early when the run looks wrong, and
writes a results skeleton. You write two files per study; the framework does the rest. Studies can run alone, or
as a pipeline that stops at the first one that did not pass (see "Test runs and real runs" and "Pipelines" below).

```
study.json --load_spec--> rules (validate) --> smoke (CPU, then pool-local) --> smoke_receipt.json
   run: run-mode check -> real-model guard (local) / ledger gate (paid) -> disk check -> lock.json
        -> next_units -> wave_NNN.jsonl (hashed, written first)
        -> compute.submit -> results/<unit>/<part>.json|.npz -> scores/<grader>.jsonl
        -> health checks + spend cap (cancel early) -> hf-sync -> close or keep the GPU warm
   analyze -> results/analysis.json (primary value, bar met?) -> report -> RESULTS.md ("Short answer" first)
```

## A study is two files

Both live in `studies/<id>/`. Copy [`studies/exp_demo/`](../studies/exp_demo/) to start.

### `study.json` (read by `spec.py`)

The loader (`load_spec`) reports every shape problem at once. A top-level key it does not know is an error, except
keys that start with `about`. An unknown key inside a block such as `hardware`, `generation` or an arm is ignored
without a message, so check the spelling there. These fields exist:

| Field | Type and default | What it does |
|---|---|---|
| `id`, `kind` | string, **required**; `gpu` (default), `api` or `cpu` | Use the folder name as `id`. `kind` decides which rules apply; `api` and `cpu` rent no GPU. |
| `question` | string | At least 10 characters (rule `question`). |
| `arms` | list of `{name, role, params}` | `name` is required. `role` is `treatment` (default), `control`, or `twin` or `base` (used by the `detection` pack). |
| `measures` | list of `{name, primary, evaluator, description}` | Exactly one has `primary: true`. `evaluator` names a grader below. |
| `bar` | `{measure, rule, threshold, text}` | `measure` and `rule` required. `rule` is `>=`, `>`, `<=`, `<` or `custom`. `custom` needs `text` and is not decided by code. |
| `stop_rule`, `cap_usd` | `{conditions: [text]}`; number | At least one condition, in words; the cap is above 0 (0 for `cpu`). |
| `hardware` | `{gpu_types {type: USD/h}, max_gpus, max_minutes, boot_minutes (25), work_minutes_estimate}` | Prices must be above 0. `max_gpus` is 1 up to the user's limit in `settings.json` (`max_gpu_instances`). |
| `generation` | `{max_new_tokens, max_model_len, prompt_tokens, max_turns, max_tool_calls, pilot_longest_message_tokens}` | All integers. Caps for ops that write text. |
| `seeds` | `{name: integer}` | `generation` seeds sampling; `units` seeds unit order and draws. |
| `ops` | list of `{name, op, args, reads, reward}` | `op` is a registered op. `reads` names earlier ops. `reward` names graders a training op of your own optimizes (the kit has none built in). |
| `evaluators`, `health` | `{name, kind, cap_usd, monitor, model, args}`; `{metric, max, min, after_units}` | Graders (see "Graders"); early-cancel checks (`after_units` defaults to 1). |
| `models` | `{key: {repo, revision}}` | `models.run` is the model the GPU host loads. `revision` must be a 40-hex commit. A `gpu` spec with no `models.run` is not refused: the host loads its config's default model, and `validate` warns and names it. Always name the model. |
| `controls`, `claims`, `rule_packs`, `parent` | `{identical_text, held_out_monitor}`; strings; strings; string | Controls and claims are read only by the optional `detection` rule pack. `rule_packs` turns optional rule packs on (default none, e.g. `["detection"]`). `parent` makes a follow-up. |
| `exploratory_note`, `waves` | text; free JSON | `waves` is the locked wave rule your `next_units` must follow. An integer `max_units`, `n_units` or `units` in it is read as the expected unit count. |

### `study.py` (the `Study` class, `experiment.py`)

`Study` subclasses `Experiment`. You must give `next_units` (adaptive waves) **or** `units` (one wave sent once), and
`analyze`. Everything else is optional:

| Member | Use |
|---|---|
| `next_units(done)` | Return the next wave as a list of unit dicts, or `[]` when done. Read `done.sent()` and `done.raw.waves()`. |
| `units()` | The simple form: the default `next_units` sends it once. |
| `analyze(data)` | Return `{"measures": {name: value}, ...}`. `data` is a `StudyData` (below). |
| `health(data)` | Extra metrics by name. Also set `extra_metrics = ("name",)` so `validate` does not warn. |
| `skip_unit(unit, data)`, `check_inputs()` | A reason to leave a unit unrun on resume; messages about missing input files (`validate` prints them as errors). |
| `cost_phases()` | Phases for the receipts cost model (see "Cost"). |
| `config_overrides`, `pool_overrides` | Dicts that change the host config, or the work pool's keyword arguments (`batch_minutes`...). Never set `model.run` in the first: `host_model_matches_spec` refuses it. |
| `before_order(hs, units)` | Work on the host before a batch's order is sent. |
| `op_files`, `local_ops()` | Host-side op files beside `study.py`; ops that run on your machine (see "Your own operations"). |
| `smoke_caller`, `smoke_plan`, `smoke_units_n` | Change what the smoke run sends (default: 2 units per arm). |
| `output_mb()`, `expected_units()` | Size estimates for the pre-launch disk check. |

A unit is a dict: `op`, `args`, usually `arm`, and optionally `unit_id` (default `w<wave>_u<index>`), `seed` and
`minutes`. Unit ids must be new in every wave. The framework fills in `seed` from `seeds.generation` (else
`seeds.units`) and refuses a unit whose op is unknown or lacks a required arg.

### What lands where

Beside the study, in git (small): `lock.json`, `smoke_receipt.json`, `results/analysis.json`, `receipts/costs.jsonl`,
`explore/*.json` (exploratory only), `RESULTS.md`, and an optional `raw.json` (`{"local": path}` moves the raw store).

In the raw store, **not** in git (`runs/exp/<id>/`, or `$INTERPLAB_EXP_RAW/<id>`): `waves/wave_NNN.jsonl`,
`results/<unit_id>/<part>.json` (and `.npz`), `scores/<grader>.jsonl`, `events.jsonl`, `study_progress.json`,
`api_calls.jsonl`, `api_cache.jsonl`, `hf_sync.json`, the pool's files and the smoke runs' folders. Load it offline:
`from interplab.exp.records import Study; data = Study.load("<id>")`, then `data.units()`, `data.transcripts()`,
`data.captures(unit_id)`, `data.scores(name)`.

## The design rules

`validate` runs every rule and prints all problems at once. An **error** blocks `run`; a **warning** only prints.
`rules.RULES` holds the same table. `RULES` has 28 rules and always runs. `PACKS` holds the optional `detection` pack (2 more rules,
`rule_pack_detection.py`), which runs only when a study lists it in `rule_packs`. Rules marked (run) are checked by `run` only.

**Apply to any study (18)**

| Rule | Checks | Prevents |
|---|---|---|
| `one_primary` | exactly one primary measure | picking the winner after the fact |
| `bar_on_primary` | a bar exists, on the primary measure, with a rule and threshold | a bar written after the data |
| `rule_packs_known` | every name in `rule_packs` is a shipped pack | a typo that silently turns a pack off |
| `stop_rule` | at least one stop condition | steps that run past their purpose |
| `question` | a question of 10+ characters | a purpose reconstructed afterwards |
| `cap_set` | `cap_usd` above 0 (exactly 0 for `cpu`) | a step with no cap |
| `worst_case_under_cap` | `max_minutes` x top hourly price x `max_gpus` + API caps is at most `cap_usd` | a worst case found only at the reservation |
| `recovery_headroom` (warning) | worst case x 1.25 is under the cap | a recovery rerun the plan cannot pay |
| `ops_registered` | every op is registered; op names are unique | a unit the host cannot run |
| `ops_support_args` (warning if an op declares nothing) | op args are ones the op declares | costing a design on a mode that does not exist |
| `evaluators_registered` | known grader kind; a judge has a model and a cap; each measure's grader exists | a measure no grader computes |
| `stage_reads` | an op reads only earlier ops | a grader that ran on partial outputs |
| `seeds_present` (warning without `seeds.units`) | sampling ops have `seeds.generation` | draws that cannot be repeated |
| `pinned_models` | every `models` revision is a 40-hex commit | a model that changed under you |
| `no_credentials` | no value in the spec is shaped like a known key (a list of shapes, not a secret scanner) | keys in the repository |
| `parent_exists` | a follow-up names a parent and adds an op | a follow-up that silently reruns the parent |
| `smoke_passed` (run) | a passing smoke receipt for this exact spec hash and code hash | paid runs of code that never ran |
| `locked_unchanged` (run) | locked fields match `lock.json`, unless amended | moving the bar after seeing data |

**Apply to a model on a GPU, or to ops that write text (10)**

| Rule | Checks | Prevents |
|---|---|---|
| `kind_fits_hardware` (warning if no GPU op) | `api` and `cpu` have no GPU op or price; `gpu` has types, prices and `max_minutes` | an API study billed for a GPU |
| `max_gpus_limit` | `max_gpus` is 1 up to `max_gpu_instances` in `settings.json` | more GPUs than the user allows |
| `time_limit_generous` | `max_minutes` is at least `boot_minutes` + 2 x `work_minutes_estimate` | a slow boot that skips the work (a 19-minute boot once cost a whole run) |
| `gen_caps_present` | an op that writes text needs `generation.max_new_tokens` | runs with no cap or a library default |
| `gen_cap_vs_pilot` (warning if no pilot) | `max_new_tokens` is at least 2 x the pilot's longest message | most runs cut at a 2,048-token cap |
| `kv_budget` | for `agent_episode`: `max_model_len` is at least `prompt_tokens` + `max_turns` x `max_new_tokens` | episodes ending as too long |
| `window_fits_prompt` (warning if fields missing) | for GPU text ops: `prompt_tokens` + `max_new_tokens` fits `max_model_len` | continuations cut by the window |
| `health_checks` (warning for an unknown metric) | at least one check; text ops need `cut_at_cap_share` with max 0.10 | broken runs noticed only at the end |
| `no_test_model_on_gpu` | no tiny test model in `models` of a `gpu` study | a paid host loading a test model |
| `host_model_matches_spec` | the model the host will load equals `models.run` | a paid host loading another model than the spec names |

**Optional `detection` pack, off by default (2)**

For studies that train models and then try to detect something in them. Turn it on with `"rule_packs": ["detection"]`
in `study.json`. The rules mean nothing for other studies.

| Rule | Checks | Prevents |
|---|---|---|
| `twins_for_detection` | claim `detection` needs a `twin` arm, a `base` arm and `controls.identical_text` | "was fine-tuned" read as the thing you wanted to detect |
| `no_monitor_reward` | a training op's `reward` is never a monitor; a held-out monitor is named | training against your own monitor |

Nine rules can warn: `recovery_headroom`, `kind_fits_hardware`, `gen_cap_vs_pilot`, `window_fits_prompt`,
`health_checks`, `ops_support_args`, `evaluators_registered` (a declared grader that no measure names),
`host_model_matches_spec` (a `gpu` spec that names no model) and `seeds_present`. `validate` also reports a missing or broken op file (including the host-file rules in "Your own operations") and what
`check_inputs` returns. `smoke` accepts a test model; `run` on `lambda` does not.

## The lock

`run` writes `lock.json` in the study folder **before** the first unit is sent, on every backend (`local` and
`pool-local` too, so a toy run locks the toy spec). It holds `locked_hash`, `locked_doc`, `spec_hash`, a time, and two
lists, `extensions` and `amendments`. `smoke` and `validate` never lock.

- **Hashed (the locked fields):** `question`, the primary measure, `bar`, `stop_rule`, `cap_usd`,
  `hardware.max_minutes`, `hardware.max_gpus`, `arms`, `seeds`, `generation` and `waves`; `rule_packs` too, when it is set.
- **Not hashed:** `models`, `ops`, `evaluators`, `health`, `controls`, `claims`, GPU types and prices, and `study.py`.
  (`study.py` and the op files are covered by the smoke receipt's `code_hash`, not by the lock. Each `run` also writes
  `run_code_hash`, the hash of the study code it used, into `lock.json`; that field is a record, not a locked field.)
  Changing a spec field or a code file makes the smoke receipt stale, so run `smoke` again; no amendment is needed. Treat these as
  locked by habit: do not change them after you have seen data.
- **Deadline extension:** raising `hardware.max_minutes` once, by at most 25%, with nothing else changed, is allowed
  without an amendment and is logged in `extensions`.
- **Amendment:** any other change to a locked field is refused until you run `run --amend "<the user's words>"`.
  The text is stored in `amendments` with the old and new hash. Nothing checks that the words are real.
- **Analyze and report:** `analyze` and `report` refuse when the locked fields differ from `lock.json`, or when the
  study has data but no lock (`analysis_problems` in `experiment.py`). So the spec a verdict is scored on is checked
  against the locked plan or a recorded amendment. The analysis code is not locked: `analyze()` in `study.py` can change
  after the data. That is only flagged: `analysis.json` stores the code hash, and `report` puts a warning at the top
  when it differs from `run_code_hash` in `lock.json` (the code the last run used; a new smoke does not move it). A
  lock written before that field existed falls back to the smoke receipt's `code_hash`.
- **Limits, plainly:** the lock is a plain JSON file in the repository, not signed or time-stamped. Deleting it makes
  the next `run` write a fresh one only for a study with no data yet; with data the run is refused (rule `lock_missing`;
  see LIMITS item 2). Editing the hashes by hand removes the refusal. Git history is the only outside
  record, so commit `lock.json` before you launch. Code that calls the pool directly skips every gate; do not.

## Operations

Nine built-in ops (`ops.py` registers them; `host/nm_exp_ops.py` runs the eight that use a GPU, and
`api_agent_episode` runs on your machine). All model operations use the Hugging Face transformers backend. The kit has no
fine-tuning operation and no large-model serving stack; a study that needs one adds its own operation. In the spec, every arg must be one the op
declares. In a built unit, only mode-changing names (`edit`, `adapter`, `backend` and similar) and wrong values are
refused, so units may carry labels in `args`.

| Op | GPU | Required args | Other args | Returns |
|---|---|---|---|---|
| `echo` | no | none | any | `echo`: the args (plumbing checks) |
| `generate` | yes | `prompts`, `max_new_tokens` | `temperature`, `n`, `enable_thinking` | `samples` (text, thinking, tokens, `cut`), `cut_at_cap` |
| `agent_episode` | yes | `env`, `task`, `limits` | `temperature`, `enable_thinking` | `episode` (full transcript), `cut_at_cap` |
| `api_agent_episode` | no | `model`, `env`, `task`, `limits` | `effort` | the same, from an API model; reports `cost_usd` |
| `record` | yes | `texts` or `inputs` | `layers`, `neurons`, `reduce` (max, mean, last, none), `chunk_tokens`, `dtype` | JSON metadata and arrays |
| `ablate` | yes | `prompts`, `targets`, `foils`, `neurons` | `baseline` (`zero` or a map) | logit margins `base`, `edited`, `delta` |
| `steer` | yes | `prompts`, `targets`, `foils`, `neurons`, `value` | `mode` (set, add), `scope` | the same margins |
| `score_text` | yes | `texts`, `neurons` | none | peak activation per neuron per text |
| `trace` | yes | `prompts`, `targets` | `foils`, `layers`, `rule` (gxa, relp), `top_k`, `save_full`, `enable_thinking` | per prompt: `objective`, `top` neurons, `layer_totals`, `edit_check`; arrays only with `save_full` |

- Agent episodes: `env` is `file_workspace` or `code_sandbox`; `limits` is `{max_turns, max_tool_calls, max_new_tokens}`;
  `task` is `{prompt, files, tests, system}`. Code runs only in the jail (`host/nm_jail.py`: lowers risk, not a
  security boundary, Linux only). `api_agent_episode` needs `api_cap_usd` in the op's args (it counts in the worst
  case) and `INTERPLAB_ANTHROPIC_KEY`.
- `record` keeps arrays `L<layer>` of shape [texts, neurons] (position 0 is left out), or `t<i>_L<layer>` per token
  with `reduce: none`; with `inputs` (token ids, sha256, spans) it keeps span means. Read them with `data.captures(unit_id)`.
- `trace` asks which neurons push the next token toward a target. Per prompt (a string, or a list of chat messages
  that gets the chat template), the objective is log p(target) - log p(foil) at the last prompt position, or
  log p(target) without a foil (first token of each, as in `ablate`). A neuron's score is its activation times the
  gradient of the objective (`gxa`, plain autograd; `relp` uses the RelP backward rules of `host/nm_hooks.py`). `top`
  ranks the last position by |score|; `top_sum` ranks the score summed over positions 1 and on. `edit_check` then sets
  the `top_k` neurons to zero at every position from 1 on and measures the objective again (`top`, the change), and
  does the same for as many seeded random neurons from the same layers (`random`). `predicted_top` is the first-order
  guess. A big `top` next to a small `random` says the traced neurons matter. `save_full` keeps `p<i>_last` and
  `p<i>_sum`, [layers, neurons]. Needs `seeds.generation` (the random draw). Not yet run on a rented GPU.
- `ablate`, `steer`, `score_text`, `record` and `trace` read **MLP neurons** through `host/nm_hooks.py`. A neuron is one
  channel of the MLP hidden vector that feeds `down_proj`; name it `"L3/N7"` (layer 3, neuron 7, zero-based) or
  `{"layer", "index", "positions"}`. Hooks need `model.model.layers[i].mlp` with `gate_proj`, `up_proj`, `down_proj`,
  plus `self_attn` with `o_proj`, and `model.model.norm`: dense decoders in the Qwen3 layout. A branch for Llama-style
  attention (no q/k norm) exists, but only Qwen3 was tested. Mixture-of-experts layouts are refused.
- Results are plain JSON with no NaN. Each result file may be at most 64 MB.

## Your own operations

Worked example: [`studies/surprisal_demo/`](../studies/surprisal_demo/) (mean negative log-likelihood per token of a
text; shuffled words should score higher than the original sentence; walked through in [FIRST_STUDY.md](FIRST_STUDY.md)).
Steps:

1. **Host file** beside `study.py`, say `my_ops.py`. Define `fn(unit, ctx) -> (json_dict, arrays_or_None)` and a table
   `EXP_OPS = {"my_op": fn}`. For ops that share one resource (a model server) across a batch, add
   `EXP_BATCH_OPS = {"my_op": fn(units, ctx, emit)}` and call `emit(unit, json_dict, arrays=None)` per finished unit.
2. **Sandbox side**, in `study.py`: `register_op(OpSpec("my_op", about=..., accepts=("texts",), requires=("texts",)))`
   and `op_files = ("my_ops.py",)`. Add `outputs=("json", "npz")` if the op returns arrays (and `outputs_of=lambda args: ...` if it writes the npz only
   for some args, as `trace` does: the pool waits for every file named), `generates=True` or
   `samples=True` for text ops, and `minutes_per_unit=lambda args: ...` so the pool can size batches.
3. **How the file reaches the host:** `op_files` joins the job bundle uploaded with the host files, and the config key
   `exp.op_modules` names it, so the host imports it by bare name before the first unit. The bundle must stay under
   900,000 bytes (a boot-script limit); send big inputs as unit args, not files.
4. **Rules for the file.** It runs flat on the host and on your machine, so: no work at import; import `torch` and
   `numpy` inside the function; do not import `interplab` and do not write a key variable name such as `HF_TOKEN`.
   Its file name must be a Python name that no host file already uses. `validate` checks the file name, that the
   file exists, parses and defines `EXP_OPS` or `EXP_BATCH_OPS`, and the host-file rules (no `interplab` import, no key
   variable name), the same way the launch does (`plugin_problems` in `ops.py`). It does not check for work at import
   or where `torch` is imported, and the size of the bundle is checked only at launch. `ctx` offers `ctx.model`, `ctx.tok`, `ctx.hooks`, `ctx.cfg`,
   `ctx.run_id`, `ctx.deadline_unix`, `ctx.status(...)` and `ctx.write(...)`; prefer `ctx.hooks` to importing
   `nm_hooks`. If you must import a sibling host module, avoid a literal `interplab` import:

   ```python
   import importlib
   try:
       import nm_hooks                      # on the GPU host, files sit flat in one folder
   except ImportError:                      # on your machine
       nm_hooks = importlib.import_module("interplab.host.nm_hooks")
   ```
5. **Returned JSON and arrays.** `json_dict` must be strict JSON: no NaN, no tensors (NumPy and torch scalars are
   converted; arrays are not). `arrays` is `None` or `{name: numpy array}`, saved as one `.npz` beside the JSON.
   Return `None` instead of NaN. An op that raises becomes a result with `status: "error"` and a trace, which the
   `error_share` check sees. A long batch op should look for the `STOP` file in `ctx.out_dir` (a pool cancel).
6. **The smoke gate runs the first units of the first wave twice:** in process on the tiny model, then one unit of
   each GPU op found in those units through the real host code (`nm_job.py serve`, flat job folder) on an emulated
   host. A result the host cannot write fails on your machine. An op that first appears in a later wave is not tried.
   `smoke --no-pool-local` skips the second pass, and a run on a rented GPU then refuses that receipt. Every smoke
   run first empties its own folders in the raw store, and its receipt says "not passed" until it finishes: run
   `smoke` again after any change to the study's code, because the receipt is tied to `study.json`, `study.py` and
   the op files (`spec_hash` and `code_hash`).
7. **`local_ops`:** an op registered with `gpu=False` runs on your machine in `local_ops()` as `{name: fn(unit, ctx)}`
   (`ctx` is `None`). If it spends money, return `cost_usd` in its result so the spend cap counts it.

List the op's args in `accepts`; without it `ops_support_args` only warns and nothing checks the args.

## Graders

`evaluators.py`. A grader maps one unit's result dict to `Score(value, cost_usd, detail)`. Only graders named in a
measure's `evaluator` are built and run, once per unit, as results land (`scores/<name>.jsonl`).

| Kind | What it does | `args` |
|---|---|---|
| `llm_judge` | A 1 to 10 grade from a model, direct calls only | `system` (rubric), `template` (with `{text}`), `field` (dotted path, default `text`), `max_tokens`, `effort`. Needs `model` and `cap_usd` |
| `rule` | A Python function of the result | `fn`: `"module:function"`; or pass `rule_fns` to `Experiment` |
| `readout` | A number at a dotted path in the result | `path`, such as `episode.outcome.tests.passed` or `shapes.L1.1` |
| `tests_pass` | Share of hidden tests passed in a code episode | none |

The capped caller is `default_caller()`: a `interplab.common.llm.Caller` with a call log (`api_calls.jsonl`) and a reply
cache (`api_cache.jsonl`, so a restart repeats no paid call). Its cap is the sum of every grader's `cap_usd` and every
op's `api_cap_usd`; with no cap there is no caller, and nothing in the study may call a paid API. The key is
`INTERPLAB_ANTHROPIC_KEY`. A smoke run swaps in `smoke_caller`, a mock with a fixed reply, so it never spends.
To add a kind: write a class with `__init__(use)` and `__call__(item) -> Score`, add it to `KINDS` in `evaluators.py`
**and** to `EVALUATOR_KINDS` in `rules.py` (the rule refuses unknown kinds).

## Health checks, early cancel and the spend cap

Metrics come from finished units: `error_share`, `cut_at_cap_share`, `empty_share`, `mean_tool_calls` and whatever
`health()` returns. Checks
run on the first 3 results, at a check's `after_units`, then every 10 results or 20 seconds, and at each wave's end.
A value above `max` or below `min` cancels the run: finished units are kept, running orders are cut, the reason goes
to `events.jsonl`, and `run` exits with code 2. The **spend cap**: after each finished unit, the run compares money
spent (GPU time so far plus grader and API cost) with `cap_usd` and cancels at the cap. This check, like the health
checks, runs only when a result lands; if no result arrives, `max_minutes` still ends the machine.
`run --hold-on-fail MINUTES` keeps the booted GPU idle after a failed check so you can fix the code: `resume SPEC
--code-dir <fresh checkout>` re-uploads changed files and goes on; `release SPEC` closes it. It cannot be combined
with `--keep-warm`. `reopen SPEC` (or `run --retry-errors`) queues errored units again.

## Cost

`python -m interplab.exp cost SPEC` prints the GPU worst case (`max_minutes` x top price x `max_gpus`), the API caps,
the worst case and the same x 1.25; it exits 1 over the cap and never spends. With `cost_phases()` it also prints a
model from `exp/receipts.json` (tables `minutes`, `rates_tok_s`, `hourly_usd`; each row has an expected value, a slow
value and a source). Build phases with `costing.fixed("boot")`, `costing.minutes(label, expected, slow=, source=)`
and `costing.tokens(label, n, rate_or_receipt, source=)`. The time rule: `max_minutes` at least 25 + 2 x expected
work, rounded up. Add a receipts row from your own run; never retype a number inside a study.
**The ledger gate.** `run` and `chain` with `--backend lambda` refuse to start unless `ledger/` has a
ceiling and holds a reservation under the study's id that is at least the study's worst case:
`python -m interplab.ledger reserve --step <id> --usd <worst case>`. `--no-ledger` skips the gate
on both. So the gate is a rule the agent follows, not a wall. `interactive` has no lock and no rules, so it
refuses a paid backend. `--experimental` (checked first), `--allow-launch` and `--wait-capacity MINUTES` are also required to launch. The flag is typed by whoever runs the command, so it records the user's approval; it does not prove it.
An optional [launch gate hook](../hooks/README.md) in the agent's own tool is a second check.

**The bill after a shared GPU.** A study's own receipt (`receipts/costs.jsonl`) holds its seconds on the GPU plus its API
calls. On a shared or warm host, the machine's boot, idle waits and close are in the host's bill and in no study's
receipt. The study that started the machine carries them (`settle_plan` in `chain.py`, `host_bill` in `compute.py`).
`chain` prints a "money" block with the exact `ledger settle` line for each study, `warm release` prints the host's
bill, and a study's `report` adds a line when that study started the machine. A receipt's cost is an upper bound
computed from minutes and the hourly price. The provider's invoice is the bill.

## Test runs and real runs

A run under `INTERPLAB_TEST=1` is a test run: the tiny model, emulated hosts and mock API replies. Test runs and real runs
are kept apart (`run_mode`, `mode_problems` and `clear_test` in `experiment.py`):

- The first run marks the study: `lock.json` gets `run_mode`, and the raw store gets `RUN_MODE.json`. The analysis
  carries `run_mode`, and a test run's `RESULTS.md` says "This is a test run".
- A real run on top of a test run is refused, because it would count the test model's results as done. A test run on top
  of a real run is refused too.
- `python -m interplab.exp clear-test SPEC` moves the test run aside to `<raw store>.test-<time>/` (raw store, lock,
  results, receipts, `RESULTS.md`; the smoke receipt stays). It refuses if anything came from a real run, or if a warm
  host of the study may still be up.
- **No test run on a paid GPU.** Under `INTERPLAB_TEST=1` every paid route refuses, `--experimental` or not: a rented GPU
  would only run the tiny test model (`paid.problem` in `interplab/common/paid.py`).
- **Real-model guard.** `--backend local` or `pool-local` runs on this machine. Without `INTERPLAB_TEST=1` it is refused
  unless you pass `--real-model`, because it would download the study's real model to this machine
  (`real_model_problem` in `cli.py`).

## Project settings

`settings.json` at the kit root holds what the user decides once (`interplab/common/settings.py`). An environment
variable wins over the file; `INTERPLAB_SETTINGS` points at another file; `python -m interplab.doctor` prints the values
in force.

| Setting | Variable | Default | Meaning |
|---|---|---|---|
| `max_gpu_instances` | `INTERPLAB_MAX_INSTANCES` | 2 (at most 64) | most GPU instances on the account at once, every session counted; a launch past it is refused |
| `hf_dataset` | `INTERPLAB_HF_DATASET` | none | the private dataset for results, `user/name`; none keeps results on disk |
| `hf_prefix` | `INTERPLAB_HF_PREFIX` | `studies` | a study uploads under `<hf_prefix>/<study id>` |
| `lambda_ssh_key` | `INTERPLAB_LAMBDA_SSH_KEY` | none | name of the account's SSH key to launch with; empty means the account's only key |

The work pool runs up to `hardware.max_gpus` single-GPU workers (`--max-gpus` changes it for one run). Neither may
pass the user's `max_gpu_instances`. The launcher has no default instance type: `--types` is required, and a study names its types and prices in
`hardware.gpu_types`, so a launch never takes a type, or a price, that nobody named. The shared GPU board is off unless
`INTERPLAB_GPU_BOARD` names a remote (`origin` or an on word `1`, `on`, `true`, `yes` for this checkout's origin, or a
URL or path; [GPU.md](GPU.md)).

## Environment variables

Besides the four settings above, every `INTERPLAB_*` name in the code, and who sets it:

| Variable | What it is for | Who sets it |
|---|---|---|
| `INTERPLAB_TEST` | `1`: test run (tiny model, emulated hosts, mock API replies) | you, for every free run |
| `INTERPLAB_ANTHROPIC_KEY` | the judge and API-episode key (never `ANTHROPIC_API_KEY`) | the user, only if a study uses a model |
| `INTERPLAB_ANTHROPIC_BASE_URL` | another address for the API calls; the study's key is sent there, so use only an address you trust | the user, rarely |
| `INTERPLAB_SETTINGS` | another settings file | optional |
| `INTERPLAB_LEDGER` | the ledger folder (default `ledger/`) | optional |
| `INTERPLAB_STUDIES`, `INTERPLAB_EXP_RAW` | where studies live; where raw stores go (default `runs/exp`) | optional |
| `INTERPLAB_EXP_CAPTURE_MB` | read cache for evicted result files (default 512) | optional (`--capture-mb`) |
| `INTERPLAB_EXP_WARM_REGISTRY`, `INTERPLAB_EXP_HELD_REGISTRY` | the warm-host and held-host registry files | optional |
| `INTERPLAB_MIN_FREE_GB` | free disk below which fetching waits (default 1) | optional |
| `INTERPLAB_GPU_BOARD` | the shared GPU board: off unless it names a remote | the user, to share one account between sessions |
| `INTERPLAB_GPU_BOARD_BRANCH`, `INTERPLAB_GPU_BOARD_DIR`, `INTERPLAB_GPU_BOARD_SESSION`, `INTERPLAB_GPU_BOARD_STEP` | the board's branch, local folder, session name and step name | optional |
| `INTERPLAB_LAUNCH_TYPES` | narrows a launch to some of the study's own types; a type the study does not list is refused | optional; nothing sets it |
| `INTERPLAB_CAPACITY_CACHE` | path of the shared capacity snapshot | optional |
| `INTERPLAB_DEADLINE_UNIX` | the session's hard deadline | the launcher sets it on the host |
| `INTERPLAB_EVENTS`, `INTERPLAB_SESSION` | telemetry events file and session label | optional |
| `INTERPLAB_ALLOW_NO_TORCH`, `INTERPLAB_ALLOW_TESTS_IN_LIVE_CHECKOUT` | test-run guards | CI and test authors |

Key values such as `LAMBDA_CLOUD_API` and `HF_TOKEN` are set by the user; [ACCOUNTS.md](ACCOUNTS.md) says how.

## Follow-ups, interactive runs and several studies in a row

- `followup PARENT --id NEW --op '{"name": ..., "op": ..., "args": {...}}'` writes `studies/NEW/study.json` with
  `parent` and your op. The child inherits the parent's spec, adds its op, and by default gets one unit per finished
  parent unit with the parent's text. Add a `study.py` with `analyze`. It is a new study: own smoke, lock and caps.
- `explore SPEC --name N --fn module:function` (or `--script x.py` defining `explore(data)`) writes `explore/<N>.json`,
  labelled exploratory; it never locks or changes the primary result.
- `interactive SPEC --max-usd U --max-minutes M ...` reads JSON lines `{"op", "args"}` from stdin on a free backend
  (`local` or `pool-local`; it refuses a paid one) under its own caps; results stay in the raw store's `interactive/` folder and are exploratory.
- **Several studies:** see "Pipelines" below. With `run --keep-warm MINUTES`, a finished one-GPU study on `lambda` leaves its
  host warm, and the next `run` attaches only if it also passes `--keep-warm` (off unless asked; see [GPU.md](GPU.md)).

## Pipelines

`python -m interplab.exp chain SPEC SPEC ... --backend ...` (`chain.py`) runs several studies in a row.

- **Every link is checked before anything runs:** design rules, smoke receipt for this exact spec and code, and for
  `--backend lambda` the ledger reservation. One refusal anywhere stops the chain before any spend.
- **Each link is a normal `run` then `analyze`.** The chain stops at the first link that did not pass: bar not met, bar not
  decided (`custom`), cancelled, refused or error. `--keep-going` goes on after a bar that is not met or not decided,
  never after a cancelled run, a refusal or an error.
- **On a rented GPU, with `--keep-warm MINUTES`,** the next link attaches to the warm host of the one before when that
  host has enough time left, so the chain pays for one boot. Without it, each link boots its own machine. A link that does not fit starts its own host. The chain
  closes the host at the end and verifies the termination (`--leave-warm` keeps it; then run `warm release --all`).
- **Exit codes:** 0 every link passed; 1 refused before anything ran; 3 stopped or not every link passed. The record is
  `<raw root>/chains/chain_<time>.json`, and the "money" block lists the `ledger settle` lines.
- A later link reads an earlier link's results in its own `study.py` with `Study.load(<id>)`; its `check_inputs` runs
  when its turn comes. A chain never changes a study: each link keeps its own spec, lock, cap and bar. Record the order
  in `plans/`.

## Where to change what

| I want to... | Go to |
|---|---|
| add a study | copy `studies/exp_demo/`; edit `study.json`, `study.py` |
| add a design rule | `exp/rules.py` (`@rule(id, checks, prevents)`); then this table and a test in `tests/` |
| add or change a spec field | `exp/spec.py` (dataclass and `parse`); decide whether `locked_doc` includes it |
| add a built-in op | `exp/ops.py` (spec, accepts, requires) and `host/nm_exp_ops.py` (function, `OPS`) |
| add an op for one study | "Your own operations" above |
| add a grader kind | `exp/evaluators.py` and `EVALUATOR_KINDS` in `exp/rules.py` |
| change the host config or pins | `config/host_config.json`, or `config_overrides` in one study |
| change cost numbers | `exp/receipts.json`; logic in `exp/costing.py` |
| change a backend or the work pool | `exp/compute.py`, `infra/gpu_pool.py`, `infra/backends.py` |
| change the instance limit, results dataset, upload prefix or SSH key name | `settings.json` (see "Project settings"; the environment variables win) |
| run several studies in a row | `exp/chain.py` |
