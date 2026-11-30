# The launch gate: an optional hook for your coding agent

`python -m interplab.exp run --backend lambda` checks the budget ledger before it rents a GPU. But that check is a rule
your agent follows: the `--no-ledger` flag skips it, and a lower-level launcher does not ask at all. This folder holds a
small hook that narrows those gaps for agent tools that run hooks before shell commands. It is a seatbelt against
mistakes, not a wall against a script that sets out to get past it.

**What it does.** Before the agent runs any shell command, its tool sends the command to `hooks/launch_gate.py`. The
gate reads the command's text. It lets every free command through. It blocks a command that would rent a GPU when:

- the command passes `--no-ledger`, or sets, or may set, `INTERPLAB_LEDGER`, `INTERPLAB_SETTINGS` or
  `INTERPLAB_MAX_INSTANCES` earlier on the same line. That covers these named forms: `NAME=`, `NAME+=`, `export`,
  `printf -v NAME`, `read NAME`, any other word that holds the name, and a wrapper (`bash -c`, `sh -c`, `env ... sh -c`,
  `eval`) whose wrapped command runs with the variable too. It also covers `source FILE`, `. FILE`, `set -a`,
  `env $(...)`, `export $N=...`, and a shell told to read a file first (`BASH_ENV=`, `ENV=`, `--rcfile`,
  `--init-file`), since the gate cannot see which variables those set. This holds for a run with
  `--shared-host DIR` on any backend, `local` too: a shared host may be a rented GPU, and the gate cannot tell from the
  text. With `--shared-host` on a free backend the gate does not look up the reservation itself; `run` does that when
  the host's record says it is rented;
- a study it names has no reservation in the ledger as large as its worst case. Every study of a `chain` is checked.
  For `interactive` the gate also asks for the whole worst case, though the command itself needs only its `--max-usd`;
- it uses a lower-level launcher, which checks neither the design nor the ledger. `interplab.core.launch start`,
  `interplab.infra.lambda_session launch` and `interplab.infra.shared_host start` are always blocked, even for an
  emulated host. `interplab.infra.gpu_pool run` is blocked unless every backend it names is `local` or `fake-lambda`;
- the launch is written as Python code (`python -c`, a here-document or code piped into Python) that names the rented
  backend in a string, calls a launcher, or runs a module or a command line it builds (`runpy`, `os.system`,
  `subprocess`).

It also blocks, on any backend (`local` too), a study or launcher command it cannot read:

- a word holds shell expansion: a `$` (which covers `$VAR`, `${IFS}`, `$(...)` and ANSI-C quoting `$'\x6c...'`), a
  backtick, a brace list or sequence (`{a,b}`, `{a..b}`), or a glob in an option or the backend;
- Python is started on a module or file whose name the shell builds (`python -m $M run`);
- the line names a launch anywhere (even inside quotes) and a wrapper's words hold expansion (`bash -c "$(...)"`,
  `eval "$(...)"`), or the line holds process substitution (`<(...)`, `>(...)`) or defines a shell function or an alias;
- it cannot find or read a study the command names, the launch is piped into a command that names a shell or `xargs`
  (`| bash`, `| env -i bash`, `| busybox sh`), the arguments come from `xargs`, or the quotes do not balance.

The reason it gives is plain: `the launch gate cannot read this command ... Write the options out plainly`. Three
things stay allowed so that plain runs still pass, but only when the run is not inside a wrapper: `NAME=value` before
the command (`PYTHONPATH=$PWD python -m ...`), a variable as the file after a redirect (`> $LOG`), and a `$` in the
words of `--amend` (`--amend "cost $5 more"`).
The words of `--amend` may not run a command (`$(...)`, a backtick) or name a variable (`$NAME`). Inside a wrapper
(`bash -c '...'`) no `$` is allowed at all.

**Two habits to change when the gate is on.** It fails closed, so a few ordinary lines are refused too:

- A paid launch must not share a line with `set -a; . ./.env; set +a` or `source .venv/bin/activate`: the gate cannot
  see what a sourced file sets. Export the keys in your shell before you start the agent (or in your shell profile),
  and call `.venv/bin/python -m interplab.exp run ...` or `uv run python -m interplab.exp run ...` instead of
  activating the environment.
- In a `run` or `chain` command, a study path that holds `$HOME` or another variable is refused, on every backend.
  Write the path out.

It reads through the usual wrappers: a command handed to `bash -c`, `sh -c`, `eval`, `env -S` or `ssh`, an option cut
short to its first letters, a line continued with a backslash, the package's other entry points
(`interplab/exp/cli.py`, `interplab/exp/__main__.py`, the folder `interplab/exp/`), and `cd interplab && python -m exp
run`. A command that names `--backend` more than once is judged on every value.

The agent sees the reason, for example: `refused by the launch gate (hooks/launch_gate.py): the budget ledger holds
0.00 USD for step 'my_study'; this run's worst case is 2.58 USD. Reserve it first: ...`

**What it does not do.** The gate reads text, and a text check cannot be complete. A script written to get past it
can. These are the ways we know of (the same list is in [docs/LIMITS.md](../docs/LIMITS.md), item 26):

- **A launch the text does not show.** A launch started from inside a script, a Makefile (`make run`) or a notebook,
  or by a tool other than the agent's shell, is not seen. Neither is one that uses an alias or a shell function
  defined in an earlier command or a sourced file, a variable set by an earlier command, or a file written and then
  run, on the same line or a later one (`echo ... > x.sh; bash x.sh`, `sh run.sh`, `python job.py`).
- **Another copy of the package.** A copy or link made on the same line or earlier (`cp -r interplab/exp /tmp/e`,
  `ln -s`), a `PYTHONPATH` that points at another copy, or a run from inside `interplab/exp` itself
  (`cd interplab/exp && python cli.py run ...`) is not recognised. From inside the `interplab` folder only
  `python -m exp`, `python exp/` and `python exp/cli.py` are read.
- **Another folder.** `env -C DIR` runs the launch in another folder, so the gate may check a different `study.json`
  from the one that runs. A glob that matches a file named like an option or a study is not read either.
- **Python code that builds its own command line** in a way the gate does not know (code in a file, code read from
  another file, names joined from pieces such as `'lam' + 'bda'`).
- **It does not know whether you approved the spend.** That is still your word in the session.
- **It is not a limit at the provider.**
- **It looks once, at launch.** It compares the reservation with the worst case. It does not look at
  `gpu_pool set-max-usd`, which raises a running pool's bound, or at a `ledger release` while a GPU still runs.
- **It reads the ledger its own process sees.** A ledger variable set on the same line is refused. One exported in an
  earlier command, on another line, is not in the text it reads, so the gate and the launched command could then read
  different ledgers.
- **An agent that edits the hook file or its tool's settings gets around it.** Let your agent tool ask you before it
  changes hook settings.

## Turn it on

The gate needs Python 3 and nothing else. It was tested as a script (`tests/test_launch_gate.py`) and by hand, never
inside Claude Code or Codex. The settings below follow the two tools' own hook documentation as read on 28 November
2026; check that documentation if a tool has changed since.

**Claude Code.** Put this in `.claude/settings.json` at the kit root (merge it with what is already there), then accept
the tool's prompt to trust the project's hooks:

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Bash",
        "hooks": [
          {"type": "command", "command": "python3 \"$CLAUDE_PROJECT_DIR/hooks/launch_gate.py\"", "timeout": 30}
        ]
      }
    ]
  }
}
```

**Codex.** Put the same `hooks` object in `.codex/hooks.json` at the kit root, with the command
`python3 hooks/launch_gate.py` if the tool starts hooks from the project root, and trust the project's hooks when the
tool asks.

Both tools block the command when the hook exits with code 2 and show the agent the text the hook wrote to standard
error. A hook that crashes does not block a command, so the gate catches its own errors and blocks a command that looks
like a paid launch when it could not check it. If it cannot read the tool's input at all, the command passes and the
gate writes a note to standard error.

## Try it without an agent

```
echo '{"tool_name": "Bash", "cwd": "'$PWD'", "tool_input": {"command": "python -m interplab.exp run studies/exp_demo/study.json --backend lambda --experimental --allow-launch --wait-capacity 30"}}' \
  | python3 hooks/launch_gate.py; echo "exit $?"
```

Run this in a copy of the kit, not in your real project: the steps below write ledger rows. With no ledger yet, the
gate refuses and tells you to run `python -m interplab.ledger init --ceiling 10`. After that, and with no reservation
for `exp_demo`, it prints this refusal and `exit 2`:

```
refused by the launch gate (hooks/launch_gate.py): the budget ledger holds 0.00 USD for step 'exp_demo'; this run's worst case is 1.29 USD. Reserve it first: python -m interplab.ledger reserve --step exp_demo --usd 1.29
```

After `python -m interplab.ledger reserve --step exp_demo --usd 1.29` the same command prints `exit 0`. Add `--no-ledger`
to the command and it prints `exit 2` again. Nothing is launched in any case: the gate only reads the command.
