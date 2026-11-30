"""The documents cannot drift from the code without a test failing.

The kit's documents went stale once, when the code changed under them. These tests read every Markdown file and
``.env.example`` and check three things against the real code:

- every ``python -m studygate...`` command a document shows: the module runs, the subcommand exists, and each
  ``--flag`` is one the program's own ``--help`` lists;
- every ``--flag`` a document names anywhere is a flag of some command of the kit (or of a listed other program);
- every ``STUDYGATE_*`` name: one the code reads is in ``.env.example``, and one a document names is in the code;
- every kit file a document names in backticks exists, unless it is a file a run writes.
"""
import functools
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_guidance import KIT, documents

FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.S)
SPAN = re.compile(r"`([^`]+)`")
COMMAND = re.compile(r"python3?(?:\.\d+)? -m (studygate(?:\.\w+)+)")
CHOICES = re.compile(r"\{([\w,-]+)\}")
ENV_NAME = re.compile(r"\bSTUDYGATE_[A-Z0-9]+(?:_[A-Z0-9]+)*\b")
KIT_PATH = re.compile(r"^(?:studygate|docs|skills|hooks|plans|studies|tests|learnings|ledger)/[\w./-]+\.\w+$")
# Files a run writes, a person makes, or a document names as a pattern: they need not exist in a fresh checkout.
WRITTEN_LATER = [re.compile(p) for p in (
    r"^studies/[^/]+/(?:lock\.json|smoke_receipt\.json|RESULTS\.md|results/.+|receipts/.+)$",
    r"^studies/(?:[A-Z][A-Z_]*|id|my_[a-z_]+)/.+$",          # a placeholder study: studies/NEW/..., studies/ID/...
    r"^ledger/(?:config\.json|LEDGER\.md|\.lock|rows/.+)$",
    r"^plans/(?:PROJECT_SETTINGS|ID|id|X)\.md$",
    r"^learnings/(?:YYYY-MM-DD-ID|ID)\.md$",
)]
# Names a document may show that the code does not read: other programs' variables.
NOT_OURS = {"STUDYGATE_"}
# Every program of the kit that takes flags. A new one is added here, or its flags fail the "exists somewhere" test.
ENTRY_POINTS = ("studygate.exp", "studygate.ledger", "studygate.doctor", "studygate.core.launch", "studygate.common.watch",
                "studygate.infra.gpu_access", "studygate.infra.hf_store", "studygate.infra.gpu_pool",
                "studygate.infra.shared_host", "studygate.infra.lambda_session", "studygate.infra.attach_controller",
                "studygate.infra.gpu_board", "studygate.infra.smoke_gpu_pool", "tools.export_fresh")
# Flags of other programs that the documents show (uv, pip, pytest, git).
OTHER_PROGRAMS = {"--torch-backend", "--python", "--help", "--durations", "--basetemp", "--rcfile", "--init-file"}  # bash: hooks
FLAG = re.compile(r"--[a-z][a-z0-9-]*")


def texts():
    """[(path, text)] of every document, ``.env.example`` included."""
    out = [(p, p.read_text()) for p in documents()]
    out.append((KIT / ".env.example", (KIT / ".env.example").read_text()))
    return out


def snippets(text):
    """Every piece of code a Markdown text shows: the lines of its fenced blocks (a trailing backslash joins the next
    line) and its inline spans (a span may wrap over a line break)."""
    out = []
    for block in FENCE.findall(text):
        for line in block.replace("\\\n", " ").splitlines():
            if "`" in line:                              # prose inside a block (a brief template): read its spans
                out += SPAN.findall(line)
            elif line.strip():
                out.append(line)
    for span in SPAN.findall(FENCE.sub("", text)):
        out.append(" ".join(span.split()))
    return out


def commands(text):
    """[(module, [argument, ...])] for each ``python -m studygate...`` command in a text. A comment after the command
    and anything after a pipe, a redirect or a second command are cut."""
    out = []
    for snip in snippets(text):
        for m in COMMAND.finditer(snip):
            rest = snip[m.end():]
            nxt = COMMAND.search(rest)
            if nxt:
                rest = rest[:nxt.start()]
            rest = re.split(r"\s+#\s|\s&&\s|\s\|\s|\s>\s|\s2>&1|;\s", rest)[0]
            try:
                args = shlex.split(rest)
            except ValueError:
                args = rest.split()
            out.append((m.group(1), args))
    return out


@functools.lru_cache(maxsize=None)
def help_text(module, *sub):
    """The program's own --help for a module and a chain of subcommands, or None when it does not run."""
    env = {k: v for k, v in os.environ.items() if k not in ("LAMBDA_CLOUD_API", "HF_TOKEN", "STUDYGATE_ANTHROPIC_KEY")}
    env.update(STUDYGATE_TEST="1", COLUMNS="200")
    r = subprocess.run([sys.executable, "-m", module, *sub, "--help"], cwd=KIT, env=env, capture_output=True,
                       text=True, timeout=120)
    return r.stdout if r.returncode == 0 and "usage:" in r.stdout else None


def subcommands(text):
    """The subcommand names a --help text offers (argparse prints them as {a,b,c} in its usage line)."""
    usage = text.split("\n\n")[0]
    names = set()
    for m in CHOICES.finditer(usage):
        if not re.search(r"-[\w-]+\s+$", usage[:m.start()]):      # "--backend {a,b}" lists values, not commands
            names |= set(m.group(1).split(","))
    return names


def every_help(module, path=()):
    """The --help text of a program and of each of its subcommands, all the way down."""
    text = help_text(module, *path)
    if text is not None:
        yield text
        for name in sorted(subcommands(text)):
            yield from every_help(module, path + (name,))


def is_word(token):
    return bool(re.fullmatch(r"[a-z][a-z0-9_-]*", token))


def problems_of(module, args):
    """What is wrong with one documented command, as a list of sentences (empty: nothing)."""
    text = help_text(module)
    if text is None:
        return [f"`python -m {module} --help` does not run"]
    path, rest = [], list(args)
    while rest and subcommands(text):                    # walk down the subcommands the document names
        token = rest[0]
        names = subcommands(text)
        asked = [t for t in re.split(r"[|/]", token) if t]
        if all(is_word(t) for t in asked) and len(asked) > 1 and all(t in names for t in asked):
            return []                                    # "validate|smoke|cost": a list of real subcommands
        if not is_word(token):
            break                                        # a placeholder such as <command> or SPEC
        if token not in names:
            return [f"`python -m {module} {' '.join(path + [token])}`: no such subcommand (it has: "
                    f"{', '.join(sorted(names))})"]
        path.append(rest.pop(0))
        text = help_text(module, *path)
        if text is None:
            return [f"`python -m {module} {' '.join(path)} --help` does not run"]
    out = []
    for token in rest:
        flag = token.split("=")[0]
        if not re.fullmatch(r"--[a-z][a-z0-9-]*", flag):
            continue
        if not re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", text):
            out.append(f"`python -m {module} {' '.join(path)}` has no flag {flag}")
    return out


@pytest.mark.parametrize("path", [p for p, _ in texts()], ids=lambda p: str(p.relative_to(KIT)))
def test_every_command_a_document_shows_exists(path):
    found = commands(path.read_text())
    wrong = [f"{line}   (in: python -m {module} {' '.join(args)})"
             for module, args in found for line in problems_of(module, tuple(args))]
    assert not wrong, f"{path.relative_to(KIT)}:\n  " + "\n  ".join(sorted(set(wrong)))


def test_the_command_reader_finds_commands_and_flags():
    text = ("Run `python -m studygate.exp run SPEC --backend lambda --allow-launch\n--wait-capacity 30` first.\n"
            "```\npython -m studygate.ledger reserve --step demo --usd 0.86   # held\n"
            "python -m studygate.exp warm release \\\n    --all\n```\n")
    got = commands(text)
    assert ("studygate.exp", ["run", "SPEC", "--backend", "lambda", "--allow-launch", "--wait-capacity", "30"]) in got
    assert ("studygate.ledger", ["reserve", "--step", "demo", "--usd", "0.86"]) in got
    assert ("studygate.exp", ["warm", "release", "--all"]) in got
    assert problems_of("studygate.exp", ("run", "SPEC", "--backend", "lambda")) == []
    assert problems_of("studygate.exp", ("warm", "release", "--all")) == []
    assert "no flag --no-such-flag" in problems_of("studygate.exp", ("run", "SPEC", "--no-such-flag"))[0]
    assert "no such subcommand" in problems_of("studygate.exp", ("frobnicate", "SPEC"))[0]
    assert "does not run" in problems_of("studygate.no_such_module", ())[0]


def test_every_flag_a_document_names_is_a_flag_of_some_command():
    known = set(OTHER_PROGRAMS)
    for module in ENTRY_POINTS:
        texts_of = list(every_help(module))
        assert texts_of, f"`python -m {module} --help` does not run"
        for text in texts_of:
            known |= set(FLAG.findall(text))
    stale = {}
    for path in documents():
        named = set()
        for snip in snippets(path.read_text()):
            named |= {t.split("=")[0].rstrip(".,:;)") for t in snip.split() if t.startswith("--")}
        extra = sorted(f for f in named - known if FLAG.fullmatch(f))
        if extra:
            stale[str(path.relative_to(KIT))] = extra
    assert not stale, f"documents name flags that no command of the kit has: {stale}"


@pytest.mark.parametrize("module", ["studygate.exp", "studygate.ledger"])
def test_every_subcommand_of_the_two_main_programs_is_named_in_a_document(module):
    everything = "\n".join(text for _, text in texts())
    short = module.rsplit(".", 1)[-1]
    missing = [sub for sub in sorted(subcommands(help_text(module))) if not re.search(
        rf"(?:python -m {re.escape(module)}|\b{short}) {re.escape(sub)}\b|`{re.escape(sub)}(?: [^`]*)?`", everything)]
    assert not missing, f"no document names these subcommands of `python -m {module}`: {missing}"


def code_env_names():
    names = set()
    for p in (KIT / "studygate").rglob("*.py"):
        names |= set(ENV_NAME.findall(p.read_text()))
    for p in (KIT / "hooks").glob("*.py"):
        names |= set(ENV_NAME.findall(p.read_text()))
    return names - NOT_OURS


def test_every_variable_the_code_reads_is_in_the_example_file():
    listed = set(ENV_NAME.findall((KIT / ".env.example").read_text()))
    missing = sorted(code_env_names() - listed)
    assert not missing, f".env.example does not name: {missing}"


def test_every_variable_a_document_names_is_one_the_code_reads():
    known = code_env_names() | set(ENV_NAME.findall((KIT / "tests" / "conftest.py").read_text()))
    stale = {}
    for path, text in texts():
        extra = sorted(set(ENV_NAME.findall(text)) - known - NOT_OURS)
        if extra:
            stale[str(path.relative_to(KIT))] = extra
    assert not stale, f"documents name variables the code never reads: {stale}"


@pytest.mark.parametrize("path", documents(), ids=lambda p: str(p.relative_to(KIT)))
def test_every_kit_file_a_document_names_exists(path):
    missing = []
    for span in SPAN.findall(FENCE.sub("", path.read_text())):
        token = span.strip().rstrip(".,:;")
        if not KIT_PATH.match(token) or any(rule.match(token) for rule in WRITTEN_LATER):
            continue
        if not (KIT / token).exists():
            missing.append(token)
    assert not missing, f"{path.relative_to(KIT)} names files that do not exist: {sorted(set(missing))}"
