#!/usr/bin/env python3
"""A launch gate for coding agents: a hook that refuses a paid GPU launch the budget ledger does not cover.

The kit's ledger rule is a rule the agent follows: `run --backend lambda` checks the ledger, and `--no-ledger` skips
that check. This hook runs inside the agent's own tool, before any shell command, so a flag cannot switch it off. It
reads the text of the command the agent is about to run and blocks it when the command would rent a GPU and one of
these holds:

- the command passes `--no-ledger`, or sets, or may set, the ledger, settings or instance-limit variable earlier on
  the same line (`INTERPLAB_LEDGER`, `INTERPLAB_SETTINGS`, `INTERPLAB_MAX_INSTANCES`, named in any form, or through
  `source`, `.`, `set -a`, `BASH_ENV=`, `ENV=`, `--rcfile`, `env $(...)` or a variable name it cannot read); this also
  holds for a run with `--shared-host` on any backend, since a shared host may be a rented GPU;
- a study it names has no reservation in the ledger as large as its worst case;
- it starts a GPU with one of the low-level launchers, which check neither the design nor the ledger;
- the gate cannot read the line (on any backend, `local` too, since the hidden words could name the paid one):
  a word of a study or launcher command holds shell expansion (`$`, which covers `$VAR`, `${IFS}`,
  `$(...)` and `$'...'`; a backtick; a brace list `{a,b}`; a glob in an option), Python is started on a module whose
  name the shell builds, the launch is written as Python code, the words of a wrapper hold expansion
  (`bash -c "$(...)"`), or a line that names a launch holds process substitution (`<(...)`, `>(...)`) or defines a
  shell function or an alias. The words of `--amend` may hold a `$` ("cost $5").

It also reads a command wrapped in `bash -c`, `sh -c` or `eval` (a ledger or settings variable set on the outer
command, or exported before it, counts for the wrapped one), options cut short (`--back lambda`), and a run started
from inside the `interplab` folder (`cd interplab && python -m exp run`). It blocks a launch piped into a command
that names a shell or `xargs`, or into Python, and it judges a command that names `--backend` twice on every value.
Every other command passes untouched. How to turn it on: `hooks/README.md`.

It is a seatbelt against mistakes, not a wall against a script that sets out to get past it. It reads command text
only: a launch started from inside a script, a Makefile, a notebook or another tool is not seen, nor one that uses an
alias, a shell function or a variable set by an earlier command, or a file written earlier and read later. An agent
that edits this file or its tool's settings gets around it, so let your agent tool ask you before it changes hook
settings. It needs only the Python standard library. The full list of what it misses: docs/LIMITS.md, item 26.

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
# Module names as `python -m` takes them (dots) or as a path (slashes, with or without .py, or the folder itself).
STUDY_CMD = re.compile(r"interplab[./]exp(?:[./](?:cli|__main__)(?:\.py)?)?/?\s+(run|chain|interactive)\b")
# The same command run from inside the interplab folder (`cd interplab && python -m exp run ...`).
STUDY_CMD_IN_PKG = re.compile(r"(?:^|[\s/])exp(?:[./](?:cli|__main__)(?:\.py)?)?/?\s+(run|chain|interactive)\b")
RAW_LAUNCH = re.compile(r"interplab[./](?:core[./]launch(?:\.py)?\s+start|infra[./]lambda_session(?:\.py)?\s+launch|"
                        r"infra[./]shared_host(?:\.py)?\s+start)\b")
POOL_RUN = re.compile(r"interplab[./]infra[./]gpu_pool(?:\.py)?\s+run\b")      # its own default backend is lambda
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
# Code that runs a module or a command line it builds itself (runpy, os.system, subprocess, exec).
RUNS_OTHER = re.compile(r"\b(?:runpy|run_module|run_path|os\.system|os\.exec\w*|os\.spawn\w*|os\.popen|subprocess|Popen|"
                        r"exec\s*\(|eval\s*\(|__import__|importlib)")
STARTS = re.compile(r"\b(?:main|start|launch|run|open|build_pool|cmd_run|try_launch)\s*\(")
HEREDOC_TO_PYTHON = re.compile(r"\bpython[0-9.]*\b[^|;&\n]*<<")
PIPE_TO_PYTHON = re.compile(r"\|\s*(?:sudo\s+)?(?:env\s+)?(?:/\S*/)?python[0-9.]*(?:\s+-[A-Za-z]+)*(?:\s+-)?(?:\s|$)")
# A pipe (`|` or `|&`) into any command that names a shell or xargs among its words (`| bash`, `| env -i bash`,
# `| busybox sh`, `|& fish`).
PIPE_TO_SHELL = re.compile(r"(?<!\|)\|&?(?!\|)(?:[^;&|\n]*[\s/])?(?:bash|sh|zsh|dash|ksh|mksh|ash|yash|posh|fish|csh|tcsh|busybox|xargs)(?=[\s;&|)]|$)")
PROCESS_SUB = re.compile(r"[<>]\(")          # <(...) and >(...): a file whose text the shell makes
# Variables and options that make a shell read a file of commands first: the file may set the ledger variable.
# A shell function or an alias defined on the line: a later word may call it, and its body can add any option.
DEFINES_NAME = re.compile(r"(?:^|[;&|\s(])(?:function\s+[\w.:-]+|[\w.:-]+\s*\(\s*\))\s*[{(]|(?:^|[;&|\s])alias(?:\s+-\S*)*\s+[^\s-]\S*=")
SOURCED_FILE = re.compile(r"(?:BASH_ENV|ENV)\+?=|--rcfile(?:=|$)|--init-file(?:=|$)")
# Variables that point the launch at another ledger, another settings file or another instance limit.
REDIRECT_NAMES = ("INTERPLAB_LEDGER", "INTERPLAB_SETTINGS", "INTERPLAB_MAX_INSTANCES")
# Shell expansion the gate cannot read: a variable, command substitution or ANSI-C quote ($), a backtick, or a brace
# list or sequence ({a,b}, {a..b}). The shell turns these into words the text does not show.
EXPANSION = re.compile(r"[$`]|\{[^{}]*(?:,|\.\.)[^{}]*\}")
GLOB = re.compile(r"[*?\[]")
ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
REDIRECT_OP = re.compile(r"\d*(?:>>?|<|&>>?|>\|)")
# Words after which the next word is a command name (`. file` and `source file` are only read there).
COMMAND_LEAD = ("command", "builtin", "eval", "exec", "then", "do", "else", "{", "!", "time", "nohup")
DECLARE = ("export", "declare", "typeset", "readonly", "local", "read")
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
    return "interplab" in code and bool(STRING_LAMBDA.search(code) or RUNS_OTHER.search(code)
                                        or (LAUNCHER_NAME.search(code) and STARTS.search(code)))


def _python_code_launch(tokens):
    """True for `python -c CODE` whose code may start a GPU (a launch written as Python code cannot be read)."""
    for k, t in enumerate(tokens[:-1]):
        if t == "-c" and any(re.fullmatch(r"python[0-9.]*", os.path.basename(w)) for w in tokens[:k]) \
                and _code_may_launch(tokens[k + 1]):
            return True
    return False


def _all_emulated(backends):
    """`gpu_pool run` rents a GPU unless every backend it names is an emulated one (its own default is the rented one)."""
    return bool(backends) and all(b in ("local", "fake-lambda") for b in backends)


def _looks_paid(text):
    return bool(STUDY_CMD.search(text) or RAW_LAUNCH.search(text) or POOL_RUN.search(text))


def _names_launch(text):
    """True when a line names a launch anywhere, even inside quotes or `$(...)`: a study or launcher command, or the
    package together with a word that starts something or the rented backend."""
    return bool(_looks_paid(text) or STUDY_CMD_IN_PKG.search(text)
                or ("interplab" in text and re.search(r"\b(?:run|chain|interactive|start|launch)\s|\blambda\b", text)))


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


def _decode_ansi_c(command):
    """The command with each ANSI-C quoted word ($'...') decoded the way bash does it (roughly): `$'\\x6cambda'` reads
    `lambda`. Used only to see whether such a line holds a launch; such a line is then refused, not read."""
    def one(m):
        body = m.group(1)
        body = re.sub(r"\\[eE]", "\x1b", body).replace("\\?", "?")
        body = re.sub(r"\\c(.)", lambda c: chr(ord(c.group(1)) & 31), body)
        try:
            return body.encode("latin-1", "backslashreplace").decode("unicode_escape")
        except (UnicodeDecodeError, ValueError):
            return body
    return re.sub(r"\$'((?:[^'\\]|\\.)*)'", one, command)


def _amend_readable(value, positional_ok):
    """The words of `--amend` are free text, so a `$` may stand for money ("cost $5 more"). They are refused only for
    expansion that could run a command or add words: `$(...)`, a backtick, `${...}`, `$NAME`, `$'...'`, a special
    parameter, a positional one (`$1`) inside a wrapped shell or after `set`, or an unquoted brace list."""
    if "`" in value:
        return False
    for m in re.finditer(r"\$(.?)", value):
        nxt = m.group(1)
        if nxt.isdigit():
            if not positional_ok:
                return False
        elif nxt and (nxt.isalnum() or nxt in "_({'\"@*#?!$-"):
            return False
    if re.search(r"\{[^{}]*(?:,|\.\.)[^{}]*\}", value) and not re.search(r"\s", value):
        return False                                  # a word with a space in it was quoted: no brace expansion
    return True


def _unreadable_word(tokens, positional_ok):
    """The first word of a launch command that the shell would expand into something the text does not show, or None.
    Allowed: `NAME=value` before the command (a value is not split into words), the file after a redirect (`> $LOG`)
    and the words of `--amend` (``_amend_readable``)."""
    lead = True
    for i, t in enumerate(tokens):
        prev = tokens[i - 1] if i else ""
        if lead and ASSIGNMENT.match(t) and "`" not in t:
            continue
        lead = False
        if REDIRECT_OP.fullmatch(prev) or (REDIRECT_OP.match(t) and not t.startswith("-")):
            if "`" in t:
                return t
            continue
        if prev == "--amend" or t.startswith("--amend="):
            if not _amend_readable(t.partition("=")[2] if t.startswith("--amend=") else t, positional_ok):
                return t
            continue
        if EXPANSION.search(t) or (t.startswith("-") and GLOB.search(t)):
            return t
    return None


def _hidden_entry(tokens):
    """True when Python is started on a module or file whose name the shell builds (`python -m $M run`,
    `python interplab/e*p/ run`), with a study subcommand word on the line: the gate cannot tell it is not a launch."""
    if not any(t in ("run", "chain", "interactive") for t in tokens):
        return False
    for i, t in enumerate(tokens):
        if re.fullmatch(r"python[0-9.]*", os.path.basename(t)):
            rest = tokens[i + 1:]
            k = 0
            while k < len(rest) and rest[k].startswith("-") and rest[k] != "-m":
                k += 1
            target = rest[k + 1] if k < len(rest) and rest[k] == "-m" and k + 1 < len(rest) else (rest[k] if k < len(rest) else "")
            if EXPANSION.search(target) or GLOB.search(target):
                return True
    return False


def _sets_positionals(tokens):
    """True for `shift`, or `set` with words that become $1, $2 ... (`set -- a b`, `set a b`); not `set -euo pipefail`."""
    if tokens[0] == "shift":
        return True
    if tokens[0] != "set":
        return False
    words = iter(tokens[1:])
    for w in words:
        if w != "--" and w[:1] in "-+" and "o" in w[1:]:     # -o NAME, -euo NAME: the next word is an option name
            next(words, None)
        elif w == "--" or not w.startswith(("-", "+")):
            return True
    return False


def _sets_redirect(tokens):
    """True when this simple command sets, or may set, a variable that points a launch at another ledger, settings
    file or instance limit: it names one in any form (`NAME=`, `NAME+=`, `printf -v NAME`, `read NAME`, `export NAME`),
    reads a file into the shell (`source`, `.`, `set -a`), or sets variables whose names the text does not show
    (`env $(...)`, `export $N=...`)."""
    if any(name in t for t in tokens for name in REDIRECT_NAMES) or any(SOURCED_FILE.match(t) for t in tokens):
        return True
    for i, t in enumerate(tokens):
        if i and tokens[i - 1] not in COMMAND_LEAD:
            continue
        rest = tokens[i + 1:]
        if t in ("source", "."):
            return True
        if t == "set" and any(re.fullmatch(r"-[A-Za-z]*a[A-Za-z]*", w) or w == "allexport" for w in rest):
            return True
        if ((os.path.basename(t) == "env" or t in DECLARE or (t == "printf" and "-v" in rest))
                and any(UNREADABLE.search(w) for w in rest)):
            return True
    return False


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
    from interplab.exp.spec import load_spec
    from interplab.ledger import gate
    spec = load_spec(path)
    return gate.reservation_problem(spec.id, spec.worst_case_usd())


def decide(command, cwd=None, check=None, depth=0, redirected=False):
    """(allowed, reason) for one shell command line. ``check(path)`` returns a study's ledger problem or None
    (default: ``check_study``, the project's own ledger). ``redirected`` is True when an outer command already set the
    ledger or settings variable: a command handed on to `bash -c` or `eval` runs with that variable too."""
    cwd, check = cwd or os.getcwd(), check or check_study
    command = (command or "").replace("\\\n", " ")           # a backslash at a line end joins the next line
    if HEREDOC_TO_PYTHON.search(command) and _code_may_launch(command):
        return False, ("the launch gate cannot check a launch written as Python code in a here-document. Run the "
                       "study with `python -m interplab.exp run ...` written out")
    if PIPE_TO_PYTHON.search(command) and "interplab" in command:
        return False, ("the launch gate cannot check Python code piped into Python. Run the study with "
                       "`python -m interplab.exp run ...` written out")
    if PIPE_TO_SHELL.search(command) and _looks_paid(command):
        return False, ("the launch gate cannot check a launch that is piped into a shell or xargs. Write the command out: "
                       "`python -m interplab.exp run ...`")
    if PROCESS_SUB.search(command) and _names_launch(command):
        return False, ("the launch gate cannot read this command: it holds process substitution (<(...) or >(...)), "
                       "which hands a command text the gate does not see. Write the command out plainly")
    if DEFINES_NAME.search(command) and _names_launch(command):
        return False, ("the launch gate cannot read this command: it defines a shell function or an alias, whose body "
                       "the shell may run with other words. Write the launch out plainly, outside any function")
    if "$'" in command:                                       # ANSI-C quoting: \x6c, \154 and friends hide words
        decoded = _decode_ansi_c(command)
        if "interplab" in decoded or _looks_paid(decoded) or STUDY_CMD_IN_PKG.search(decoded):
            return False, ("the launch gate cannot read this command: it holds ANSI-C quoting ($'...'), which the shell "
                           "decodes into words the text does not show. Write the options out plainly")
    segments = _segments(command)
    if segments is None:
        if _looks_paid(command):
            return False, "the launch gate could not read this command (unbalanced quotes): write it more simply"
        return True, ""
    # a ledger, settings or instance-limit variable set earlier on this line, or on the outer command that hands this
    # one to a shell; and whether `set` on this line may have changed the positional parameters ($1)
    set_seen = False
    for tokens in segments:
        segment = " ".join(tokens)
        redirected = redirected or _sets_redirect(tokens)
        set_seen = set_seen or _sets_positionals(tokens)
        if tokens[:1] == ["cd"] and len(tokens) > 1:
            cwd = os.path.normpath(os.path.join(cwd, os.path.expanduser(tokens[1])))
            continue
        if _python_code_launch(tokens):                    # before wrappers: the code may quote a launch line
            return False, ("the launch gate cannot check a launch written as Python code. Run the study with "
                           "`python -m interplab.exp run ...` written out, so its ledger reservation can be checked")
        inner = _inner_commands(tokens)
        if inner:                                           # a command handed to a shell: read that command instead
            # the wrapper's own words first: `bash -c "$(echo '...')"` hands on a text the shell builds
            word = next((t for t in tokens if EXPANSION.search(t)), None)
            if word is not None and _names_launch(command):
                return False, (f"the launch gate cannot read this command: the shell would turn {word!r} into a "
                               "command the text does not show. Write the launch out plainly")
            if depth >= 3:
                return False, "the launch gate will not read a command nested this deep: write it plainly"
            for line in inner:
                allowed, why = decide(line, cwd, check, depth + 1, redirected)
                if not allowed:
                    return allowed, why
            continue
        if "--help" in tokens or "-h" in tokens:
            continue
        in_pkg = os.path.basename(os.path.normpath(cwd)) == "interplab"     # `cd interplab && python -m exp run`
        study = bool(STUDY_CMD.search(segment) or (in_pkg and STUDY_CMD_IN_PKG.search(segment)))
        if study or _looks_paid(segment):
            word = _unreadable_word(tokens, positional_ok=depth == 0 and not set_seen)
            if word is not None:
                return False, (f"the launch gate cannot read this command: the shell would turn {word!r} into words the "
                               "text does not show. Write the options out plainly")
        if _hidden_entry(tokens):
            return False, ("the launch gate cannot read this command: Python is started on a module or file whose name "
                           "the shell builds. Write the options out plainly")
        if os.path.basename(tokens[0]) == "xargs" and _looks_paid(segment):
            return False, ("the launch gate cannot read a launch whose arguments come from another command (xargs). "
                           "Write the study and the backend out in the command")
        if RAW_LAUNCH.search(segment) or (POOL_RUN.search(segment)
                                          and not _all_emulated(_options(tokens, "--backend", 3))):
            return False, ("this starts a rented GPU with a low-level launcher, which checks neither the study's design "
                           "nor the budget ledger. Launch through `python -m interplab.exp run` or `chain` instead")
        if not study:
            continue
        backends = _options(tokens, "--backend", 3)
        # a shared host that bills by the hour is a paid route on any --backend (interplab/exp/cli.py, cmd_run): the gate
        # cannot tell from the text whether the host is rented or emulated, so it keeps the ledger on for every one
        shared = bool(_options(tokens, "--shared-host", 4))
        if not backends and not shared:
            continue                                        # the commands' own default is local
        if any(not b or not re.fullmatch(r"[A-Za-z0-9_.-]+", b) for b in backends):
            return False, ("the launch gate cannot read which backend this command uses (a shell variable?). Write "
                           "`--backend lambda` or `--backend local` out in the command")
        if "lambda" not in backends and not shared:         # named twice: the command takes the last, the gate any
            continue
        if _flag(tokens, "--no-ledger", 6):
            return False, ("--no-ledger skips the budget ledger, and this project's launch gate does not allow that "
                           "on a paid backend or with --shared-host. Reserve the run's worst case (python -m "
                           "interplab.ledger reserve), then launch without it")
        if redirected:
            return False, ("a paid launch must use the project's own ledger and settings (and instance limit): this line "
                           "sets, or may set, INTERPLAB_LEDGER, INTERPLAB_SETTINGS or INTERPLAB_MAX_INSTANCES (by name, "
                           "or through source, `.`, set -a, BASH_ENV, ENV, --rcfile, env $(...) or a variable name the gate "
                           "cannot read). Remove that part")
        if "lambda" not in backends:                        # a shared host on a free backend: `run` itself checks the
            continue                                        # reservation when the host's record says it is rented
        specs = _specs(tokens)
        if not specs:
            return False, "the launch gate found no study.json in this command, so it cannot check the ledger"
        for s in specs:
            if UNREADABLE.search(s):
                return False, f"the launch gate cannot read which study {s} is: write its path out in the command"
            path = s if os.path.isabs(s) else os.path.normpath(os.path.join(cwd, s))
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
