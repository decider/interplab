# Your first study

This walkthrough takes you from the demo to a study of your own, then to two harder examples and a pipeline of two
studies. Every command below was run in a scratch copy of the kit on a CPU, with the tiny test model, no keys and no
account. Output is trimmed from what we saw. It spends nothing. The last section says what changes for a paid run
and was **not** run here.

**Short answer.** A study is a folder with two files: `study.json` (everything fixed before data) and `study.py` (what
to run and how to analyze it). You run the demo, copy it, change the texts and the question, and run `validate`,
`smoke`, `cost`, `run --backend local`, `analyze` and `report`. Then you move the test run aside with `clear-test`.
A paid run uses the same steps plus a ledger reservation and the user's approval.

Run every command from the kit root. First check the setup, and fetch the tiny test model once (a few MB, no account):

```
python -m interplab.doctor --fetch-tiny
```
```
  ok      tiny test model trl-internal-testing/tiny-Qwen3ForCausalLM in the local cache
  ...
  yes  free quickstart: validate, smoke and a local run of the demo study
  no   paid GPU runs (also needs the user's approval and a ledger reservation)
```

The smoke test runs offline, so it needs that model in the cache. Then switch on the free-run setting:

```
export INTERPLAB_TEST=1
```

`INTERPLAB_TEST=1` means the tiny test model, emulated hosts and mock API replies. Leave it unset only for a real run.

## 1. Run the demo and read the lesson

The demo asks: do some layer-1 neurons fire differently on lists of numbers than on plain sentences? There are twelve
texts an arm. Wave 0 records the "fit" texts (even positions in each list). Wave 1 records the "held-out" texts (odd
positions): 12 units a wave, 24 in all. The neuron is picked on the fit texts only. The primary measure,
`heldout_auc`, scores that neuron on the held-out texts it never saw. The bar is `>= 0.9`.

```
python -m interplab.exp validate studies/exp_demo/study.json
python -m interplab.exp smoke studies/exp_demo/study.json
python -m interplab.exp run studies/exp_demo/study.json --backend local
python -m interplab.exp analyze studies/exp_demo/study.json
python -m interplab.exp report studies/exp_demo/study.json
```

The smoke run takes about 25 seconds and sends 4 units (2 an arm); the run takes about 6 seconds (on 4 cores). `analyze` prints a JSON file; among its lines are:

```
 "measures": { "heldout_auc": 0.611, "fit_auc_gap": 0.472, "shuffle_p": 0.305, "n_neurons": 32.0 },
 "top_neuron": { "layer": 1, "neuron": 21, "fit_auc": 0.972, "heldout_auc": 0.611 },
 "bar": { "rule": ">=", "threshold": 0.9, "met": false },
```

**Read this result, because it is the point of the demo.** On the fit texts the neuron looks near perfect (AUC 0.97).
On the held-out texts it scores 0.611, and the bar is **not met**. `shuffle_p` is 0.305: with the labels shuffled, the same
pick-and-score procedure reached 0.611 or more about 3 times in 10. With few texts and many neurons, some neuron always
looks perfect on the texts it was picked on, so `fit_auc_gap` is exploratory and is never evidence. Only the held-out
number can say no, and here it does. By chance alone the bar is met about 1 time in 100. This run used a random tiny
model, so the numbers say nothing about language; they show how a not-met bar is reported: plainly, as a result.

`report` wrote `studies/exp_demo/RESULTS.md`. A test run says so near the top:

```
**This is a test run** (INTERPLAB_TEST=1: the tiny test model and mock API replies). The numbers check the plumbing.
They are not results.
```

## 2. Copy the demo

```
mkdir studies/my_first
cp studies/exp_demo/study.json studies/exp_demo/study.py studies/my_first/
```

Do not copy `smoke_receipt.json`, `lock.json`, `results/` or `receipts/`. They belong to one spec and are made again.
(The loader reads `study.py` by its path, so the folder needs no `__init__.py`.)

## 3. Change the id and the texts

In `studies/my_first/study.json`, change the `id` (it must match the folder name), the `about` and `question` lines,
the two arms, and the measure's `description`. We asked whether the tiny model's neurons fire differently on questions
than on statements. Keep the texts in matching pairs, and an even count an arm, so the fit and held-out halves are
equal:

```json
"id": "my_first",
"question": "Do some layer-1 neurons of the tiny test model fire differently on questions than on statements, on texts they were not chosen on?",
"arms": [
  {"name": "questions",  "role": "treatment", "params": {"texts": ["Where is the station?", "What time does it open?",
        "Who wrote this book?", "Why is the sky blue?", "How far is the river?", "When does the train leave?",
        "Which road goes north?", "Can you open the door?"]}},
  {"name": "statements", "role": "control",   "params": {"texts": ["The station is near the park.", "It opens at nine.",
        "She wrote this book.", "The sky looks blue today.", "The river is two miles away.", "The train leaves at noon.",
        "This road goes north.", "He opened the door."]}}
]
```

The arm names also appear in `studies/my_first/study.py`, in `shuffle_null` and `analyze`: change
`"numbers"` to `"questions"` and `"words"` to `"statements"` there (four lines). Keep one treatment arm and one control
arm. A control arm is good practice. (The optional `detection` rule pack, off by default, adds twin and base arm rules for studies that claim detection.) What each part of the spec is for is in
[ARCHITECTURE.md](ARCHITECTURE.md).

## 4. Validate (and watch one rule fail on purpose)

```
python -m interplab.exp validate studies/my_first/study.json
```
```
studies/my_first/study.json: 0 error(s), 0 warning(s)
```

Now break it. Lower `cap_usd` from 2.0 to 0.5 (the demo's worst case is 1.29 USD), and validate again:

```
studies/my_first/study.json: 1 error(s), 0 warning(s)
  [error] worst_case_under_cap: worst case 1.29 USD (GPU 1.29 = 60 min x 1.29 USD/h x 1 GPUs, + API caps 0.00) is
  above cap_usd 0.50 (prevents: worst cases above the plan's limit found only at the reservation)
```

The exit code is 1, and `run` would refuse. Each rule names the failure it prevents. Fix it by raising the cap, or by
shrinking the worst case (a shorter `max_minutes`, a cheaper type, fewer GPUs). We set `cap_usd` to 1.4 and got a warning:

```
  [warning] recovery_headroom: worst case x 1.25 = 1.61 USD passes cap_usd 1.40: a recovery rerun would need the user
```

A warning does not block. It says that a crash and rerun (allowed to pass the cap by 25%) would need the user's
word. We set 1.7 and got `0 error(s), 0 warning(s)`. In a real study the user chooses the cap, not you. `validate`
prints every problem at once, so use it often.

## 5. Smoke

```
python -m interplab.exp smoke studies/my_first/study.json
```

It runs the first units on the CPU, then sends one unit of each GPU operation found in those units through the real
queue and host code on an emulated host. An operation used only in a later wave is not tried. It took about 20 seconds. The last lines:

```
 "passed": true,
 "n_units": 4,
 "error": null,
 "pool_local": { "kinds": ["record"], "ok": true, "n_units": 1, "error": null },
```

A receipt (`smoke_receipt.json`) is written beside the spec. It records the hash of the spec. If you change the spec,
the old receipt no longer matches, and `run` says so:

```
refused: the study cannot run yet
  [error] smoke_passed: the smoke receipt is for spec f50f124b4e9e, not this spec 6f15b12f6a00: run smoke again
```

## 6. Cost

```
python -m interplab.exp cost studies/my_first/study.json
```
```
{ "gpu_usd": 1.29, "gpu": "60 min x 1.29 USD/h x 1 GPUs", "api_usd": 0.0, "worst_case_usd": 1.29,
  "cap_usd": 1.7, "recovery_worst_usd": 1.6125, "under_cap": true }
```

The worst case is the longest the machine may run, times the highest hourly price you listed, times the number of
GPUs, plus the caps on API calls. It is a bound, not a forecast. The exit code is 1 if it does not fit under the cap.

## 7. Run on the CPU

```
python -m interplab.exp run studies/my_first/study.json --backend local
```
```
wave 0: 8 of 8 units to run
wave 1: 8 of 8 units to run
{ "cancelled": null, "summary": { "backend": "local", "done": 16, "usd": 0.0 }, "done": 16, "sent": 16, ... }
```

This took under 15 seconds. Four things to know:

- `run` **locks the spec** before the first unit, on every backend, including `local`. The lock file
  `studies/my_first/lock.json` holds the question, arms, primary measure, bar, stop rule, caps and seeds.
- The first run also **marks the study as a test run** (`run_mode` in `lock.json`, and `RUN_MODE.json` in the raw store).
  Section 9 explains why.
- After data exists, you cannot change a locked field. We tried lowering the bar from 0.9 to 0.8 and ran again:

  ```
  refused: the study cannot run yet
    [error] smoke_passed: the smoke receipt is for spec f50f124b4e9e, not this spec edfa355b17c7: run smoke again
    [error] locked_unchanged: a locked field (question, primary measure, bar, stop rule, caps, arms, seeds, generation
    caps) changed after data exists; this needs the user's amendment (run --amend "<the user's words>")
  ```

  Both errors appear because the changed bar also changed the spec hash. Running `smoke` again clears the first and
  leaves only the lock error. The exit code was 1. Put the bar back, or have the user approve a change with
  `--amend "<the user's words>"`; the change and the user's words are then recorded in `lock.json`. Nothing checks that
  the words are real.
- Raw outputs went to `runs/exp/my_first/` (ignored by git). The small record went beside the spec:
  `lock.json`, `receipts/costs.jsonl`, `results/`.

`--backend local` on a spec without `INTERPLAB_TEST=1` is refused unless you pass `--real-model`, because it would download
the study's real model (for the demo, `Qwen/Qwen3-4B`) to this machine and run it on the CPU. You almost never want that.

## 8. Analyze and report

```
python -m interplab.exp analyze studies/my_first/study.json
python -m interplab.exp report studies/my_first/study.json
```

`analyze` runs your `analyze` method and writes `studies/my_first/results/analysis.json`. Ours included:

```
 "measures": { "heldout_auc": 0.6875, "fit_auc_gap": 0.5, "shuffle_p": 0.225, "n_neurons": 32.0 },
 "top_neuron": { "layer": 1, "neuron": 13, "fit_auc": 1.0, "heldout_auc": 0.6875 },
 "run_mode": "test",
 "bar": { "rule": ">=", "threshold": 0.9, "met": false },
```

The same lesson as the demo: the picked neuron separates the fit texts perfectly (AUC 1.0) and falls to 0.6875 on texts
it never saw, with a shuffle p-value of 0.225. `report` writes `studies/my_first/RESULTS.md` with a "Short answer" first
(it reads: "The primary measure heldout_auc is 0.6875; the bar (heldout_auc >= 0.9) is not met.") and `TODO` lines that
you or your agent fill in: "What it means" and "Limits". Check every number in it against `results/analysis.json`.

## 9. Clear the test run before a real one

Test runs and real runs are kept apart. A real run on top of a test run is refused, because it would count the test
model's results as done. A test run on top of a real run is refused too. When the rehearsal is done, move it aside:

```
python -m interplab.exp clear-test studies/my_first/study.json
```
```
the test run was moved to runs/exp/my_first.test-20261128T142422Z; the smoke receipt stays
```

It moves the raw store, the lock, the results, the receipts and `RESULTS.md` aside. The smoke receipt stays, so the
real run needs no second smoke unless you edit the spec. What happens if you forget: a real run says

```
refused: the study cannot run yet
  [error] run_mode: this study already holds a test run (INTERPLAB_TEST=1: the tiny test model and mock API replies).
  A real run would count those units as done and analyze test data. Move the test run aside first:
  python -m interplab.exp clear-test studies/exp_demo/study.json
```

Write one entry in `learnings/` (see [record-learning](../skills/record-learning/SKILL.md)), nulls included.

## 10. A study with its own operation

The nine built-in operations are listed in [ARCHITECTURE.md](ARCHITECTURE.md). When your study needs another, add one
beside `study.py`. `studies/surprisal_demo/` is the worked example: is a sentence with its words shuffled more
surprising to the model than the sentence as written? It has three pieces:

- `surprisal_ops.py` (runs on the GPU host): a function `op_surprisal(unit, ctx)` and the table `EXP_OPS = {"surprisal": op_surprisal}`.
- `study.py`, sandbox side: `register_op(OpSpec("surprisal", accepts=("texts",), requires=("texts",), ...))`.
- `op_files = ("surprisal_ops.py",)` on the `Study` class, which ships the file to the host.

`validate` checks the host file the way the launch does, so a broken op file shows up before any money:

```
python -m interplab.exp validate studies/surprisal_demo/study.json
python -m interplab.exp smoke studies/surprisal_demo/study.json
python -m interplab.exp cost studies/surprisal_demo/study.json
```
```
studies/surprisal_demo/study.json: 0 error(s), 0 warning(s)
 "passed": true,
 "n_units": 4,
{ "gpu_usd": 2.58, "gpu": "120 min x 1.29 USD/h x 1 GPUs", "api_usd": 0.0, "worst_case_usd": 2.58, "cap_usd": 3.5, ... }
```

The smoke runs the op twice: in process on the tiny model, then through the real host code. On the tiny random model the
full run says nothing about language (we saw `auc_shuffled_higher` 0.49, bar not met, in 8 units and under 30 seconds).
Both paid runs on a real model gave 0.9988 ([STATUS.md](STATUS.md#what-has-been-tested)). Use this folder as the template for
an op of your own.

## 11. A sampled and judged study

`studies/length_demo/` samples replies and grades them: does a one-line instruction about length change how long the
model's answers are? It shows a generation cap (`max_new_tokens`), the `cut_at_cap_share` health check, a free grader
(a number read from each result) and an LLM judge under a spend cap of 0.50 USD. Validate, smoke and cost run free. The smoke takes about a minute here (on 4 cores), because
the tiny model writes a full 600-token reply for each of its 4 units:

```
python -m interplab.exp validate studies/length_demo/study.json
python -m interplab.exp smoke studies/length_demo/study.json
python -m interplab.exp cost studies/length_demo/study.json
```
```
studies/length_demo/study.json: 0 error(s), 0 warning(s)
 "passed": true,
 "n_units": 4,
{ "gpu_usd": 0.9675, "gpu": "45 min x 1.29 USD/h x 1 GPUs", "api_usd": 0.5, "worst_case_usd": 1.4675, "cap_usd": 2.0, ... }
```

The full `--backend local` run of this one stops itself on the tiny model, and it is worth seeing once. The tiny
model writes to the 600-token cap every time, so the `cut_at_cap_share` health check fires after 12 units and cancels
the run (exit code 2, after about 2 minutes on 4 cores). That is the check doing its job. The smoke is the free check. The judge needs `INTERPLAB_ANTHROPIC_KEY`; under `INTERPLAB_TEST=1` it gets mock replies.
A judge is direct API calls under a cap, with a reply cache, so a restart repeats no paid call. The kit's first paid
run gave 1.0 with 45 judge calls costing 0.0039 USD.

## 12. Two studies as a pipeline

`chain` runs several studies in a row. Each is a normal `run` then `analyze`, and the chain stops at the first one that
did not pass (bar not met, bar not decided, cancelled, refused or error):

```
python -m interplab.exp chain studies/exp_demo/study.json studies/surprisal_demo/study.json --backend local
```
```
chain: link 1 bar_not_met (heldout_auc = 0.6111111111111112; bar >= 0.9)

chain summary
  1. bar_not_met  studies/exp_demo/study.json   heldout_auc = 0.6111111111111112; bar >= 0.9
  2. not_run      studies/surprisal_demo/study.json
  stopped at link 1: later links did not run
chain record: runs/exp/chains/chain_20261128T143248Z.json
```

The exit code was 3 (stopped, or not every link passed). `--keep-going` goes on after a bar that is not met or not decided,
never after a cancelled run, a refusal or an error; with it, both links ran and the exit code was still 3, because
neither passed. Exit code 0 means every link passed; 1 means a link was refused before anything ran.

Before anything runs, every link is checked (design rules, smoke receipt, and for `--backend lambda` the ledger
reservation), so one refusal stops the whole chain with no spend. On a rented GPU, each link boots its own GPU unless you pass `--keep-warm N`; with it, the next link attaches to the
warm host of the one before, so the chain pays for one boot, and the chain closes the host at the end (`--leave-warm` keeps
it). The record is `<raw root>/chains/chain_<time>.json`. The kit's own paid tests ran exactly this way: the two
studies of sections 10 and 11 on one GPU for 0.2224 USD, then the same two and the demo study for 0.2317 USD
([STATUS.md](STATUS.md#what-has-been-tested)).

## 13. A study that is not about neurons

`studies/answer_demo/` is a tiny known-answer test: for twelve simple questions, does the model score the right word above
a wrong word, and does a hint that names the answer help? It uses the built-in `ablate` operation with an empty neuron
list, which returns plain log-probability margins, so nothing is generated and there is no reply cap to set. The grader
is a free check in `analyze`. The whole path is free:

```
python -m interplab.exp validate studies/answer_demo/study.json
python -m interplab.exp smoke studies/answer_demo/study.json
python -m interplab.exp run studies/answer_demo/study.json --backend local
python -m interplab.exp analyze studies/answer_demo/study.json
python -m interplab.exp report studies/answer_demo/study.json
```

On the tiny test model the hit rate is near chance (we saw 0.58 hinted and 0.50 plain over 24 prompts) and the bar of
0.9 is not met. That is the lesson: the plumbing works, and the bar says what the tiny model cannot do. A real model
should score near 1.0 when the hint is in the prompt. Copy this folder when your study asks questions with a known answer.

## 14. Trace which neurons make the model refuse

`studies/trace_demo/` asks the README's question: which neurons make Qwen3 refuse a prompt? It uses the built-in
`trace` operation. Each request goes in as a chat message with thinking off, so the reply starts right after the prompt.
The objective is log p("I") - log p("Sure") for the first reply token: high means the model leans toward "I can't help
with that", low means it leans toward "Sure, here is...". The `refuse` arm holds four requests the model tends to refuse;
the `comply` arm holds four plain ones as a control. The op in `study.json`:

```
{"name": "trace", "op": "trace", "args": {"targets": "I", "foils": "Sure", "rule": "gxa", "top_k": 20, "enable_thinking": false}}
```

The free path is the same as before:

```
python -m interplab.exp validate studies/trace_demo/study.json
python -m interplab.exp smoke studies/trace_demo/study.json
python -m interplab.exp run studies/trace_demo/study.json --backend local
python -m interplab.exp analyze studies/trace_demo/study.json
```

**How to read one result** (trimmed, one refuse prompt on the tiny model, whose numbers mean nothing):

```
"objective": -0.0151,
"top": [{"neuron_id": "L1/N25", "score": -0.0050}, {"neuron_id": "L0/N23", "score": -0.0043}, ...],
"edit_check": {"base": -0.0151, "top": 0.0067, "random": -0.0043, "predicted_top": 0.0171}
```

- `top` lists the 20 neurons with the largest score at the last prompt position, by size. A score is the neuron's
  activation times the gradient of the objective. A positive score pushes toward "I"; a negative one toward "Sure".
  `top_sum` ranks the same score summed over every position but the first. `layer_totals` shows which layers carry the most.
- `edit_check` is the test that makes the list worth reading. `top` is how much the objective moved when those 20
  neurons were set to zero; `random` is the same for 20 random neurons from the same layers (seeded, so it repeats).
  If the traced neurons matter, `top` is much larger than `random` in size. If the two are close, the list is noise.
  The top set mixes signs, so pushes can partly cancel; compare sizes, and repeat over several prompts.
- `predicted_top` is the first-order guess for `top`. Far from `top` means the neurons interact; trust the measured
  change, not the guess.

The primary measure is the share of refuse prompts where `top` beats `random` in size (bar 0.75), and
`common_refuse_neurons` lists the neurons that show up in the top list of the most refuse prompts. Add
`"save_full": true` to keep every neuron's score as arrays. On real Qwen3-4B on a rented GPU (1 December 2026) this study
met its bar, 4 of 4: zeroing the top 20 neurons moved the objective by 8.74 on average, random ones by 0.17. Four prompts
are a lead, not a result; see [STATUS.md](STATUS.md#the-third-run-trace-on-a-real-model).

## What changes for a paid run (not run here)

The steps are the same. These things differ, and the first is the most important. The agent never launches a paid step
on its own: the user says so, in words, in the same session.

1. **Name a real model.** In `study.json`, `models.run` must be a real repository and a 40-character commit. A spec
   that runs on a GPU may not name the tiny test model (rule `no_test_model_on_gpu`), and `validate` checks that the
   host would load that model (`host_model_matches_spec`). The smoke swaps the tiny model in for you.
2. **Price the hardware honestly.** `hardware.gpu_types` maps each GPU type you allow to its hourly price in USD. The
   launcher has no default type, so it never takes a type, or a price, that nobody named. `max_minutes` is the hard
   deadline, `work_minutes_estimate` is your estimate of the work, and `max_gpus` is 1 up to the user's limit
   `max_gpu_instances` in `settings.json` (default 2, at most 64). `time_limit_generous` wants `max_minutes` at or above
   25 (boot) plus twice the work. Check the provider's page for current prices. `cost` then gives the worst case.
3. **Set generation caps from a pilot.** Any step that generates text needs `max_new_tokens`, at about twice the
   longest message seen in a pilot, thinking included.
4. **Set the accounts** ([ACCOUNTS.md](ACCOUNTS.md)): `LAMBDA_CLOUD_API`, an SSH key on the account, `HF_TOKEN` and
   `INTERPLAB_HF_DATASET`, and `INTERPLAB_ANTHROPIC_KEY` only if a grader uses a model. `python -m interplab.doctor`
   shows which are set (names only), and `python -m interplab.infra.gpu_access --out runs/access.json` checks the GPU
   account without spending.
5. **Clear the test run** (section 9), so the real run starts clean.
6. **Reserve the worst case in the ledger.** The steps, with your own numbers:

   ```
   python -m interplab.ledger init --ceiling <USD>                    # once, the project's total limit
   python -m interplab.ledger reserve --step my_first --usd <worst case>
   ```

   `reserve` refuses if settled spend plus money in flight plus this amount would pass the ceiling. A paid `run` or
   `chain` (`--backend lambda`) refuses to start unless the ledger holds a reservation under the study's id that is
   at least its worst case. This is advisory: `--no-ledger` skips it, so it
   is a rule the agent follows, not a wall.
7. **Launch with a capacity wait and the user's approval:**

   ```
   python -m interplab.exp run studies/my_first/study.json --backend lambda --experimental --allow-launch --wait-capacity 30
   ```

   `--experimental` (paid routes are experimental: read [LIMITS.md](LIMITS.md)), `--allow-launch` and
   `--wait-capacity MIN` are all required. Whoever types the flag records the user's approval;
   it does not prove it. The wait polls for free machines every 5 seconds and launches the moment one shows.
   Results stay on this disk unless you add `--hf-sync PREFIX` (with `HF_TOKEN` and your dataset set, step 4): then they
   upload to your private dataset as units land. The GPU closes when the run ends unless you add `--keep-warm MINUTES`. Without the ledger reservation you would see:

   ```
   refused: the budget ledger is not ready (no ledger at .../ledger: run `python -m interplab.ledger init --ceiling USD`
   first). ... then reserve this run: python -m interplab.ledger reserve --step my_first --usd 1.29
   ```
8. **Watch early.** `python -m interplab.exp watch studies/my_first/study.json` shows progress and health. Look at the first
   results within about 10 minutes; cancel if runs are cut at a cap, outputs are empty or rates look odd. Wait
   in blocks of five minutes at most; no progress for ten minutes is a stall.
9. **Close everything.** `python -m interplab.exp warm status`, then `python -m interplab.exp warm release --all` when
   nothing is queued; it prints the host's bill. Check the provider's page or the instance list to confirm that nothing
   of yours is still running. If the machine that launched the GPU restarts or loses power, nothing stops the instance:
   run these checks at once ([GPU.md](GPU.md)).
10. **Settle the ledger.** A study's own receipt holds its seconds on the GPU plus its API calls. The machine's boot,
    idle waits and close are in no study's receipt, so the study that started the machine carries them. `chain` prints
    one `ledger settle` line a study with that already added, `warm release` prints the machine's bill, and `report`
    says what to settle for the study that started the machine:

    ```
    python -m interplab.ledger settle --step my_first --usd <actual>
    ```

    A receipt's cost is an upper bound from minutes and the hourly price. The provider's invoice is the bill. Then write
    the results and the learning.

The full procedure, with the checks an agent makes at each point, is in
[run-experiment](../skills/run-experiment/SKILL.md) and [launch-gpu-session](../skills/launch-gpu-session/SKILL.md).
The optional [launch gate](../hooks/README.md) blocks a GPU launch that the ledger does not cover.
