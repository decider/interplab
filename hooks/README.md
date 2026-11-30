# The launch gate: an optional hook for your coding agent

`python -m studygate.exp run --backend lambda` checks the budget ledger before it rents a GPU. But that check is a rule
your agent follows: the `--no-ledger` flag skips it, and a lower-level launcher does not ask at all. This folder holds a
small hook that narrows those gaps for agent tools that run hooks before shell commands. It is a guard against
shortcuts and slips, not a wall.

**What it does.** Before the agent runs any shell command, its tool sends the command to `hooks/launch_gate.py`. The
gate lets every free command through. It blocks a command that would rent a GPU when:

- the command passes `--no-ledger`, or sets `STUDYGATE_LEDGER` or `STUDYGATE_SETTINGS` anywhere on the same line (in the
  launch command itself, or with `export` before it);
- a study it names has no reservation in the ledger as large as its worst case. Every study of a `chain` is checked.
  For `interactive` the gate also asks for the whole worst case, though the command itself needs only its `--max-usd`;
- it uses a lower-level launcher, which checks neither the design nor the ledger. `studygate.core.launch start`,
  `studygate.infra.lambda_session launch` and `studygate.infra.shared_host start` are always blocked, even for an
  emulated host. `studygate.infra.gpu_pool run` is blocked unless every backend it names is `local` or `fake-lambda`;
- the gate cannot tell what the command would do: it cannot find or read a study the command names, the backend or
  the study is a shell variable, the launch is piped into a shell, the arguments come from `xargs`, or the quotes do
  not balance;
- the launch is written as Python code (`python -c`, or a here-document fed to Python) that names the rented backend
  in a string or calls one of the launchers.

It reads through the usual wrappers: a command handed to `bash -c`, `sh -c`, `eval`, `env -S` or `ssh`, an option cut
short to its first letters, a line continued with a backslash, and the package's other entry point. A command that
names `--backend` more than once is judged on every value. A command that the gate recognises as a paid launch is not
let through unchecked.

The agent sees the reason, for example: `refused by the launch gate (hooks/launch_gate.py): the budget ledger holds
0.00 USD for step 'my_study'; this run's worst case is 2.58 USD. Reserve it first: ...`

**What it does not do.**

- **It reads the text of a command, nothing else.** A launch started from inside a script, a Makefile or a notebook, or
  by a tool other than the agent's shell, is not seen. Python code that builds its launch in a way the gate does not
  know is not seen either. A command it does not recognise passes.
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
echo '{"tool_name": "Bash", "cwd": "'$PWD'", "tool_input": {"command": "python -m studygate.exp run studies/exp_demo/study.json --backend lambda --experimental --allow-launch --wait-capacity 30"}}' \
  | python3 hooks/launch_gate.py; echo "exit $?"
```

Run this in a copy of the kit, not in your real project: the steps below write ledger rows. With no ledger yet, the
gate refuses and tells you to run `python -m studygate.ledger init --ceiling 10`. After that, and with no reservation
for `exp_demo`, it prints this refusal and `exit 2`:

```
refused by the launch gate (hooks/launch_gate.py): the budget ledger holds 0.00 USD for step 'exp_demo'; this run's worst case is 1.29 USD. Reserve it first: python -m studygate.ledger reserve --step exp_demo --usd 1.29
```

After `python -m studygate.ledger reserve --step exp_demo --usd 1.29` the same command prints `exit 0`. Add `--no-ledger`
to the command and it prints `exit 2` again. Nothing is launched in any case: the gate only reads the command.
