# What a paid run costs, and how it is bounded

The kit cannot tell you what a study costs. It can bound the worst case. Part of that bound is checked by code, on the
normal commands: `python -m interplab.exp run` and `chain`, and the GPU pool they use. The rest is a rule your agent
follows. The checks are code and plain files on your own machine. They stop slips and shortcuts. They do not stop a
person or an agent who sets out to get around them.

`python -m interplab.exp interactive` checks less: it runs no design rule, no smoke test and no lock. So it refuses a
paid backend outright; use it with `--backend local` or `pool-local`, and put paid work in a study that goes through
`run`.

**Checked by code, on `run` and `chain`:**

1. **The worst case is computed before launch.** It is the longest the machine may run (`hardware.max_minutes`), times
   the highest hourly price you listed, times the number of GPUs, plus the API caps you declared (an evaluator's
   `cap_usd`, an op's `api_cap_usd`). `python -m interplab.exp cost SPEC` prints it. `validate` and `run` refuse a study
   whose worst case is over its `cap_usd`. API calls that your own code makes outside those caps are not counted.
2. **A launch takes only a machine type you listed, at or under the highest price you listed.** There is no default
   type: a study names its types and prices in `hardware.gpu_types`.
3. **The instance limit is checked against the provider's live list before each launch.** If the list cannot be read,
   nothing launches. The list is the account's: instances started by anyone with the same key count.
4. **A run on a rented GPU (`--backend lambda`) needs five things:** `--experimental` (paid routes are experimental; it
   is checked first, before any other check or network call), `--allow-launch`, `--wait-capacity MINUTES` when it starts
   a new machine, a passing smoke test for this exact `study.json` and this exact code, and a ledger reservation at
   least as large as the worst case. A smoke test that skipped its pass through the host code does not count, neither
   does one that did not finish, and neither does a receipt with no `code_hash` or one whose `code_hash` no longer
   matches `study.py` and the op files.
5. **The run is cancelled** when a unit finishes and the spend so far (GPU minutes times the price, plus API cost) has
   reached the cap, or when a health check fires. A cancel at the cap also closes the machine. A cancel by a health
   check stops the work and closes the machine, unless you passed `--keep-warm MINUTES` or `--hold-on-fail MINUTES`;
   then it keeps the machine so that you can fix the study and run again. Release it if you will not.
6. **A watchdog ends the machine at its deadline,** and a cost controller ends it sooner if minutes times the hourly
   price would pass the cap. The close step reads the provider's list until the instance is gone. All three run on the
   launching machine (see the warning at the top of the [README](../README.md)).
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
6. **The lower-level commands.** `interplab.core.launch`, `interplab.infra.lambda_session`,
   `interplab.infra.shared_host` and `interplab.infra.gpu_pool` can each start a machine. They need `--experimental` and
   `--allow-launch`, and they run the key check. The first three need named machine types; `gpu_pool run` takes its
   config's type when you name none. They check no design rule, no smoke test and no ledger, and `lambda_session launch`
   checks no instance limit. The money and minutes options of `run`, `chain`, `gpu_pool` and `core.launch` refuse NaN,
   infinity and negatives where they are read; a price typed inside `gpu_pool run --gpu-types TYPE:PRICE` is the
   exception. Those of `lambda_session` and `shared_host start` are plain numbers, and only some are checked later.
   Launch a study with `run` or `chain`.
7. **Whether the smoke test ran all of today's code.** The smoke receipt stores the `spec_hash` of `study.json` and a
   `code_hash` over `study.py` and the study's op files (`op_files`). The `smoke_passed` rule refuses a receipt with no
   `code_hash` or a different one, so an edit to those files needs a new `smoke`. The hash does not cover a module
   that `study.py` imports from elsewhere, the host files, or the installed version of the kit. A study that changes
   only those still passes with its old receipt ([docs/LIMITS.md](LIMITS.md)).

The optional launch gate narrows gaps 2 and 6. It is a hook that your agent's own tool runs before a shell
command. It blocks a command that would rent a GPU when the ledger does not cover it, when the command passes
`--no-ledger` or points the ledger somewhere else, or when it uses a lower-level launcher. It is opt-in; see
[hooks/README.md](../hooks/README.md). It is a seatbelt against mistakes, not a wall against a script that sets out
to get past it. It reads the text of a command, so a launch started from inside a script is not seen. It does not
know whether you approved, and an agent that edits its own hook settings gets around it.

**What to settle.** A study's own receipt (`studies/<id>/receipts/costs.jsonl`) holds its seconds on the GPU plus its
API calls. On a shared or warm host, the machine's boot, idle waits and close are in the host's bill and in no study's
receipt. The study that started the machine carries that time. `chain` prints a "money" block with the exact `ledger
settle` line for each study. `warm release` prints the host's bill, and a study's `report` adds a line when that study
started the machine. A receipt's cost is an upper bound computed from minutes and the hourly price. The provider's
invoice is the bill. See [docs/LEDGER.md](LEDGER.md).

Two more costs to know. With `--keep-warm MINUTES`, the machine stays up after a study so the next study can use it (off
unless you ask), and that idle time costs money: run `python -m interplab.exp warm release --all` when nothing is
queued. Also check the provider's page for prices and balance, and confirm after every run that no instance of yours is
still running.
