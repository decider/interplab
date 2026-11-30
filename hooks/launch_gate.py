#!/usr/bin/env python3
"""A launch gate for coding agents: a hook that refuses a paid GPU launch the budget ledger does not cover.

The kit's ledger rule is a rule the agent follows: `run --backend lambda` checks the ledger, and `--no-ledger` skips
that check. This hook runs inside the agent's own tool, before any shell command, so a flag cannot switch it off. It
reads the text of the command the agent is about to run and blocks it when the command would rent a GPU and one of
these holds:

- the command passes `--no-ledger`, or points the ledger or the settings somewhere else on the same line;
- a study it names has no reservation in the ledger as large as its worst case;
- it starts a GPU with one of the low-level launchers, which check neither the design nor the ledger;
- the gate cannot tell which backend or which study the command means (a shell variable, a launch written as Python code).

It also reads a command wrapped in `bash -c`, `sh -c` or `eval`, and options cut short (`--back lambda`). It blocks a
launch piped into a shell, and it judges a command that names `--backend` twice on every value. Every other command
passes untouched. How to turn it on: `hooks/README.md`.

It is a guard against shortcuts and slips, not a wall. It reads command text only: a launch started from inside a
script, a Makefile, a notebook or another tool is not seen. An agent that edits this file or its tool's settings gets
around it, so let your agent tool ask you before it changes hook settings. It needs only the Python standard library.

Protocol (the same for the two agent tools it was written for): the tool sends one JSON object on standard input, with
the command at `tool_input.command` and the working directory at `cwd`. Exit code 0 lets the command run. Exit code 2
blocks it, and the text on standard error is shown to the agent as the reason.
"""
import json
import os
import re
import shlex
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Module names as `python -m` takes them (dots) or as a file path (slashes, with or without .py).
STUDY_CMD = re.compile(r"studygate[./]exp(?:[./](?:cli|__main__))?(?:\.py)?\s+(run|chain|interactive)\b")
RAW_LAUNCH = re.compile(r"studygate[./](?:core[./]launch(?:\.py)?\s+start|infra[./]lambda_session(?:\.py)?\s+launch|"
                        r"infra[./]shared_host(?:\.py)?\s+start)\b")
POOL_RUN = re.compile(r"studygate[./]infra[./]gpu_pool(?:\.py)?\s+run\b")      # its own default backend is lambda
SHELLS = ("bash", "sh", "zsh", "dash", "ksh")
# Commands that only show or search text: a launch quoted inside one of these is being read, not run.
READ_ONLY = ("echo", "printf", "grep", "egrep", "fgrep", "rg", "git", "cat", "sed", "awk", "less", "head", "tail", "wc",
             "ls", "find", "diff")
UNREADABLE = re.compile(r"[$`]")              # a shell variable or a command substitution: the value is not in the text
# Python code that may start a GPU: a quoted string that holds the word lambda ('lambda', "--backend=lambda"), or a
# launcher's own name together with a call that starts something. Reading a module (print, help) is left alone.
STRING_LAMBDA = re.compile(r"""['"][^'"\n]*\blambda\b[^'"\n]*['"]""")
LAUNCHER_NAME = re.compile(r"lambda_session|core[./]launch|core\s+import\s+launch|gpu_pool|shared_host|Lambda\w*Backend"
                           r"|make_compute|make_backend")
STARTS = re.compile(r"\b(?:main|start|launch|run|open|build_pool|cmd_run|try_launch)\s*\(")
HEREDOC_TO_PYTHON = re.compile(r"\bpython[0-9.]*\b[^|;&\n]*<<")
PIPE_TO_SHELL = re.compile(r"\|\s*(?:sudo\s+)?(?:env\s+)?(?:/\S*/)?(?:bash|sh|zsh|dash|ksh)\b")
REDIRECTS = ("STUDYGATE_LEDGER=", "STUDYGATE_SETTINGS=")
PATH_OPTIONS = ("--shared-host",)         # options whose value is a file that is not a study to check


def _words(text):
    lex = shlex.shlex(text, posix=True, punctuation_chars=";&|()")
    lex.whitespace_split = True
    return list(lex)


def _segments(command):
    """The simple commands of a command line, each a list of words, or None when the quotes do not balance.
    `;`, `&&`, `||`, `|`, `&` and a new line end a command; inside quotes they do not."""
    try:
        try:
            lines = [_words(line) for line in command.split("\n")]
        except ValueError:                                   # a quoted string that runs over a line break
            lines = [_words(command)]
    except ValueError:
        return None
    out = []
    for words in lines:
        cur = []
        for w in words:
            if w and set(w) <= set(";&|()"):
                out.append(cur)
                cur = []
            else:
                cur.append(w)
        out.append(cur)
    return [seg for seg in out if seg]


def _options(tokens, name, least):
    """Every value the command gives an option. The study command uses the last one, so a command that names
    `--backend` twice must be judged on all of them."""
    out = []
    for i, t in enumerate(tokens):
        key, eq, value = t.partition("=")
        if key.startswith("--") and len(key) >= least and name.startswith(key):
            out.append(value if eq else (tokens[i + 1] if i + 1 < len(tokens) else ""))
    return out


def _flag(tokens, name, least):
    return any(t.startswith("--") and len(t) >= least and name.startswith(t) for t in tokens)


def _code_may_launch(code):
    return "studygate" in code and bool(STRING_LAMBDA.search(code) or (LAUNCHER_NAME.search(code) and STARTS.search(code)))


def _all_emulated(backends):
    """`gpu_pool run` rents a GPU unless every backend it names is an emulated one (its own default is the rented one)."""
    return bool(backends) and all(b in ("local", "fake-lambda") for b in backends)


def _looks_paid(text):
    return bool(STUDY_CMD.search(text) or RAW_LAUNCH.search(text) or POOL_RUN.search(text))


def _inner_commands(tokens):
    """The command lines this command hands on to be run: `bash -c "..."`, `sh -lc '...'`, `eval ...`, and any other
    wrapper that carries a whole launch command as one quoted word (`env -S '...'`, `ssh host '...'`)."""
    out = []
    for i, t in enumerate(tokens):
        if os.path.basename(t) in SHELLS:
            for j in range(i + 1, len(tokens) - 1):
                if re.fullmatch(r"-[a-z]*c", tokens[j]):
                    out.append(tokens[j + 1])
                    break
        elif t == "eval":
            out.append(" ".join(tokens[i + 1:]))
    if not out and os.path.basename(tokens[0]) not in READ_ONLY:
        out = [t for t in tokens if " " in t.strip() and _looks_paid(t)]
    return out


def _specs(tokens):
    out = []
    for i, t in enumerate(tokens):
        if t.endswith(".json") and not t.startswith("-") and (i == 0 or tokens[i - 1] not in PATH_OPTIONS):
            out.append(t)
    return out


def check_study(path):
    """The ledger problem of one study's paid run, or None (imports the kit's own, standard-library code)."""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from studygate.exp.spec import load_spec
    from studygate.ledger import gate
    spec = load_spec(path)
    return gate.reservation_problem(spec.id, spec.worst_case_usd())


def decide(command, cwd=None, check=None, depth=0):
    """(allowed, reason) for one shell command line. ``check(path)`` returns a study's ledger problem or None
    (default: ``check_study``, the project's own ledger)."""
    cwd, check = cwd or os.getcwd(), check or check_study
    command = (command or "").replace("\\\n", " ")           # a backslash at a line end joins the next line
    if HEREDOC_TO_PYTHON.search(command) and _code_may_launch(command):
        return False, ("the launch gate cannot check a launch written as Python code in a here-document. Run the "
                       "study with `python -m studygate.exp run ...` written out")
    if PIPE_TO_SHELL.search(command) and _looks_paid(command):
        return False, ("the launch gate cannot check a launch that is piped into a shell. Write the command out: "
                       "`python -m studygate.exp run ...`")
    segments = _segments(command)
    if segments is None:
        if _looks_paid(command):
            return False, "the launch gate could not read this command (unbalanced quotes): write it more simply"
        return True, ""
    redirected = False                                       # a ledger or settings variable set earlier on this line
    for tokens in segments:
        segment = " ".join(tokens)
        redirected = redirected or any(t.startswith(REDIRECTS) for t in tokens)
        if tokens[:1] == ["cd"] and len(tokens) > 1:
            cwd = os.path.normpath(os.path.join(cwd, os.path.expanduser(tokens[1])))
            continue
        inner = _inner_commands(tokens)
        if inner:                                           # a command handed to a shell: read that command instead
            if depth >= 3:
                return False, "the launch gate will not read a command nested this deep: write it plainly"
            for line in inner:
                allowed, why = decide(line, cwd, check, depth + 1)
                if not allowed:
                    return allowed, why
            continue
        if "--help" in tokens or "-h" in tokens:
            continue
        if os.path.basename(tokens[0]) == "xargs" and _looks_paid(segment):
            return False, ("the launch gate cannot read a launch whose arguments come from another command (xargs). "
                           "Write the study and the backend out in the command")
        for k, t in enumerate(tokens[:-1]):                 # a launch written as Python code cannot be read
            if t == "-c" and _code_may_launch(tokens[k + 1]):
                return False, ("the launch gate cannot check a launch written as Python code. Run the study with "
                               "`python -m studygate.exp run ...` written out, so its ledger reservation can be checked")
        if RAW_LAUNCH.search(segment) or (POOL_RUN.search(segment)
                                          and not _all_emulated(_options(tokens, "--backend", 3))):
            return False, ("this starts a rented GPU with a low-level launcher, which checks neither the study's design "
                           "nor the budget ledger. Launch through `python -m studygate.exp run` or `chain` instead")
        if not STUDY_CMD.search(segment):
            continue
        backends = _options(tokens, "--backend", 3)
        if not backends:
            continue                                        # the commands' own default is local
        if any(not b or UNREADABLE.search(b) for b in backends):
            return False, ("the launch gate cannot read which backend this command uses (a shell variable?). Write "
                           "`--backend lambda` or `--backend local` out in the command")
        if "lambda" not in backends:                        # named twice: the command takes the last, the gate any
            continue
        if _flag(tokens, "--no-ledger", 6):
            return False, ("--no-ledger skips the budget ledger, and this project's launch gate does not allow that. "
                           "Reserve the run's worst case (python -m studygate.ledger reserve), then launch without it")
        if redirected:
            return False, "a paid launch must use the project's own ledger and settings: remove the variable set on this line"
        specs = _specs(tokens)
        if not specs:
            return False, "the launch gate found no study.json in this command, so it cannot check the ledger"
        for s in specs:
            if UNREADABLE.search(s):
                return False, f"the launch gate cannot read which study {s} is: write its path out in the command"
            path = s if os.path.isabs(s) else os.path.join(cwd, s)
            if not os.path.exists(path):
                return False, f"the launch gate cannot find {s} (looked in {cwd}), so it cannot check the ledger"
            try:
                problem = check(path)
            except Exception as e:   # noqa: BLE001  a paid launch is never let through unchecked
                return False, f"the launch gate could not check {s} ({type(e).__name__}: {str(e)[:200]})"
            if problem:
                return False, problem
    return True, ""


def main(stdin=None, stderr=None):
    stdin, stderr = stdin or sys.stdin, stderr or sys.stderr
    command, cwd = "", None
    try:
        event = json.load(stdin)
        if event.get("tool_name") not in (None, "Bash", "shell", "exec_command"):
            return 0
        tool_input = event.get("tool_input") or {}
        if isinstance(tool_input, str):                     # a tool that sends the command line itself
            tool_input = {"command": tool_input}
        command = tool_input.get("command") or tool_input.get("cmd") or ""      # the two tools name it differently
        if isinstance(command, list):
            command = " ".join(shlex.quote(str(c)) for c in command)
        command = command if isinstance(command, str) else str(command)
        cwd = tool_input.get("workdir") or event.get("cwd")
    except Exception as e:   # noqa: BLE001
        print(f"launch gate: could not read the tool's input ({type(e).__name__}): the command was not checked", file=stderr)
        return 0                            # not a command this hook understands: do not block the agent's other work
    try:
        ok, why = decide(command, cwd)
    except Exception as e:   # noqa: BLE001  fail closed, but only for a command that could rent a GPU
        paid = _looks_paid(str(command))
        ok, why = (not paid), f"the launch gate failed ({type(e).__name__}: {str(e)[:200]})"
    if ok:
        return 0
    print(f"refused by the launch gate (hooks/launch_gate.py): {why}", file=stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
