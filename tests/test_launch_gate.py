"""The launch gate hook (hooks/launch_gate.py): a coding agent's shell command that would rent a GPU is blocked unless
the budget ledger covers it. Every other command passes."""
import importlib.util
import io
import json
import os
import shlex
import subprocess
import sys

import pytest
from tests.study_copy import copy_study

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOOK = os.path.join(KIT, "hooks", "launch_gate.py")
spec = importlib.util.spec_from_file_location("launch_gate", HOOK)
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)

LAUNCH = "python -m studygate.exp run studies/a/study.json --backend lambda --allow-launch --wait-capacity 30"


@pytest.fixture
def tree(tmp_path):
    for name in ("a", "b"):
        (tmp_path / "studies" / name).mkdir(parents=True)
        (tmp_path / "studies" / name / "study.json").write_text("{}")
    return str(tmp_path)


def ok(path):
    return None


@pytest.mark.parametrize("command", [
    "ls -la", "python -m pytest -q tests", "git status && git diff",
    "python -m studygate.exp validate studies/a/study.json",
    "python -m studygate.exp smoke studies/a/study.json",
    "python -m studygate.exp run studies/a/study.json --backend local",
    "python -m studygate.exp run studies/a/study.json",                       # the default backend is local
    "python -m studygate.exp chain studies/a/study.json studies/b/study.json --backend pool-local --no-ledger",
    "python -m studygate.exp warm release --all",
    "python -m studygate.ledger reserve --step a --usd 2.58",
    "python -m studygate.core.launch start --help",
    "echo 'unbalanced quote",
    "",
])
def test_free_commands_pass_untouched(tree, command):
    assert G.decide(command, tree, check=lambda p: pytest.fail("a free command was checked")) == (True, "")


def test_a_paid_run_passes_when_the_ledger_covers_it(tree):
    seen = []
    assert G.decide(LAUNCH, tree, check=lambda p: seen.append(p)) == (True, "")
    assert seen == [os.path.join(tree, "studies/a/study.json")]


def test_a_paid_run_is_blocked_with_the_ledgers_own_message(tree):
    allowed, why = G.decide(LAUNCH, tree, check=lambda p: "the budget ledger holds 0.00 USD for step 'a'")
    assert not allowed and why == "the budget ledger holds 0.00 USD for step 'a'"


def test_every_study_of_a_chain_is_checked_and_one_gap_blocks_it(tree):
    seen = []

    def check(path):
        seen.append(os.path.relpath(path, tree))
        return "no reservation for b" if "/b/" in path else None
    cmd = "python -m studygate.exp chain studies/a/study.json studies/b/study.json --backend=lambda --allow-launch --wait-capacity 30"
    assert G.decide(cmd, tree, check=check) == (False, "no reservation for b")
    assert seen == ["studies/a/study.json", "studies/b/study.json"]


def test_skipping_or_redirecting_the_ledger_is_blocked(tree):
    for cmd, word in ((LAUNCH + " --no-ledger", "--no-ledger"),
                      ("STUDYGATE_LEDGER=/tmp/other " + LAUNCH, "own ledger"),
                      ("env STUDYGATE_SETTINGS=/tmp/s.json " + LAUNCH, "own ledger")):
        allowed, why = G.decide(cmd, tree, check=ok)
        assert not allowed and word in why, cmd


@pytest.mark.parametrize("command", [
    "python -m studygate.core.launch start --allow-launch --spec s.json --session runs/x --types gpu_1x_a10",
    "python -m studygate.infra.lambda_session launch --job j --state s",
    "python -m studygate.infra.shared_host start --dir runs/h",
])
def test_low_level_launchers_are_blocked(tree, command):
    allowed, why = G.decide(command, tree, check=ok)
    assert not allowed and "low-level launcher" in why and "studygate.exp run" in why


def test_a_study_is_found_after_a_change_of_directory(tree):
    seen = []
    cmd = "cd studies && python -m studygate.exp run a/study.json --backend lambda --allow-launch --wait-capacity 5"
    assert G.decide(cmd, tree, check=lambda p: seen.append(p)) == (True, "")
    assert seen == [os.path.join(tree, "studies", "a", "study.json")]


def test_what_cannot_be_checked_is_blocked(tree):
    for cmd, word in (("python -m studygate.exp run studies/gone/study.json --backend lambda", "cannot find"),
                      ("python -m studygate.exp run --backend lambda", "found no study.json"),
                      ("python -m studygate.exp run 'studies/a/study.json --backend lambda", "unbalanced quotes")):
        allowed, why = G.decide(cmd, tree, check=ok)
        assert not allowed and word in why, cmd

    def boom(path):
        raise RuntimeError("ledger folder unreadable")
    allowed, why = G.decide(LAUNCH, tree, check=boom)
    assert not allowed and "could not check" in why and "ledger folder unreadable" in why


@pytest.mark.parametrize("backend", ["local", "pool-local", None])
def test_a_shared_host_run_keeps_the_ledger_on_whatever_the_backend(tree, backend):
    """A shared host may be a rented GPU on any --backend: --no-ledger and a ledger redirect are refused there too."""
    run = "python -m studygate.exp run studies/a/study.json --shared-host runs/host --allow-launch --experimental"
    if backend:
        run += f" --backend {backend}"
    check = lambda p: pytest.fail("a free-backend shared-host run is not looked up in the ledger by the gate")  # noqa: E731
    for cmd, word in ((run + " --no-ledger", "--no-ledger"),
                      (run.replace("--shared-host runs/host", "--shared-host=runs/host") + " --no-ledger", "--no-ledger"),
                      ("STUDYGATE_LEDGER=/tmp/other " + run, "own ledger"),
                      ("export STUDYGATE_SETTINGS=/tmp/s.json; " + run, "own ledger")):
        allowed, why = G.decide(cmd, tree, check=check)
        assert not allowed and word in why, cmd
    assert G.decide(run, tree, check=check) == (True, "")                 # `run` checks a paid host's reservation itself
    assert G.decide(run.replace(" --shared-host runs/host", "") + " --no-ledger", tree, check=check) == (True, "")


def test_a_shared_host_file_is_not_taken_for_a_study(tree):
    seen = []
    cmd = "python -m studygate.exp run studies/a/study.json --backend lambda --shared-host studies/b/study.json --allow-launch"
    assert G.decide(cmd, tree, check=lambda p: seen.append(os.path.relpath(p, tree))) == (True, "")
    assert seen == ["studies/a/study.json"]


def _event(command, cwd, tool="Bash"):
    return io.StringIO(json.dumps(dict(hook_event_name="PreToolUse", tool_name=tool, cwd=cwd,
                                       tool_input=dict(command=command))))


def test_main_speaks_the_hook_protocol(tree, monkeypatch):
    err = io.StringIO()
    assert G.main(_event("ls", tree), err) == 0 and err.getvalue() == ""
    monkeypatch.setattr(G, "check_study", lambda p: "nothing reserved")
    err = io.StringIO()
    assert G.main(_event(LAUNCH, tree), err) == 2
    assert err.getvalue().startswith("refused by the launch gate") and "nothing reserved" in err.getvalue()
    assert G.main(_event(LAUNCH, tree, tool="Read"), io.StringIO()) == 0        # not a shell command
    assert G.main(io.StringIO("not json"), io.StringIO()) == 0                  # not this hook's kind of input


def test_the_real_check_reads_the_projects_ledger(tmp_path, monkeypatch):
    from studygate.ledger import api as L
    folder = tmp_path / "studies" / "exp_demo"
    copy_study(os.path.join(KIT, "studies", "exp_demo"), folder)
    spec_path = str(folder / "study.json")
    monkeypatch.setenv("STUDYGATE_LEDGER", str(tmp_path / "ledger"))
    assert "not ready" in G.check_study(spec_path)                              # no ceiling yet
    L.init(10)
    problem = G.check_study(spec_path)
    assert "holds 0.00 USD for step 'exp_demo'" in problem and "1.29" in problem
    L.reserve("exp_demo", "1.29")
    assert G.check_study(spec_path) is None
    cmd = f"python -m studygate.exp run {spec_path} --backend lambda --allow-launch --wait-capacity 30"
    assert G.decide(cmd, str(tmp_path)) == (True, "")


def test_the_hook_runs_as_a_script_with_the_standard_library_only(tmp_path):
    """The agent tool starts it with whatever `python3` is on the path: no numpy, torch or other package may be needed."""
    code = ("import sys; sys.path.insert(0, %r); import studygate.exp.spec, studygate.ledger.gate; "
            "bad = sorted(m for m in ('numpy', 'torch', 'transformers', 'anthropic') if m in sys.modules); "
            "print(bad)" % KIT)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "[]", out.stdout + out.stderr
    env = dict(PATH=os.environ.get("PATH", ""), STUDYGATE_LEDGER=str(tmp_path / "ledger"))
    cmd = "python -m studygate.exp run studies/exp_demo/study.json --backend lambda --allow-launch --wait-capacity 30"
    r = subprocess.run([sys.executable, "-S", HOOK], input=json.dumps(dict(tool_name="Bash", cwd=KIT, tool_input=dict(command=cmd))),
                       capture_output=True, text=True, env=env)
    assert r.returncode == 2 and "refused by the launch gate" in r.stderr and "ledger" in r.stderr, r.stderr
    r = subprocess.run([sys.executable, "-S", HOOK], input=json.dumps(dict(tool_name="Bash", cwd=KIT, tool_input=dict(command="ls"))),
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0 and r.stderr == ""


BYPASS = "python -m studygate.exp run studies/a/study.json --allow-launch --wait-capacity 30 "
DEEP = LAUNCH
for _ in range(5):                                                # a shell inside a shell, five deep
    DEEP = "bash -c " + shlex.quote(DEEP)
TWICE = "bash -c " + shlex.quote("bash -c " + shlex.quote(LAUNCH))


@pytest.mark.parametrize("command", [
    'bash -c "' + LAUNCH + '"',                                  # a command handed to a shell
    "sh -lc '" + LAUNCH + "'",
    "env FOO=1 bash -c '" + LAUNCH + "'",
    "eval " + LAUNCH,
    TWICE,                                                       # nested twice
    BYPASS + "--back lambda",                                    # an option cut short
    BYPASS + "--backe=lambda",
    "python studygate/exp/cli.py run studies/a/study.json --backend lambda --allow-launch --wait-capacity 30",
    "setsid nohup " + LAUNCH + " > run.log 2>&1 < /dev/null & disown",
    LAUNCH.replace("studygate.exp run", "studygate.exp.__main__ run"),             # the package's other entry point
    "python -m studygate.exp run studies/a/study.json \\\n  --backend lambda --allow-launch --wait-capacity 30",
    "env -S '" + LAUNCH + "'",                                                    # other wrappers of a whole command
    "ssh somehost '" + LAUNCH + "'",
    "timeout 3600 sh -c '" + LAUNCH + "'",
])
def test_other_spellings_of_a_paid_run_are_still_checked(tree, command):
    seen = []
    assert G.decide(command, tree, check=lambda p: seen.append(p)) == (True, "")        # covered: allowed, but checked
    assert seen == [os.path.join(tree, "studies/a/study.json")], command
    allowed, why = G.decide(command, tree, check=lambda p: "nothing reserved")
    assert not allowed and why == "nothing reserved"


@pytest.mark.parametrize("command,word", [
    (BYPASS + "--backend $B", "cannot read"),                    # a shell variable: the text does not say
    ("B=lambda; " + BYPASS + "--backend $B", "cannot read"),
    (BYPASS + "--backend `cat b.txt`", "cannot read"),
    (BYPASS + "--backend lambda --no-led", "--no-ledger"),       # the skip flag, cut short
    ('bash -c "' + LAUNCH + ' --no-ledger"', "--no-ledger"),
    ("python -m studygate.exp run $SPEC --backend lambda --allow-launch --wait-capacity 30", "cannot read"),
    ("python -m studygate.exp run studies/$N/study.json --backend lambda --allow-launch", "cannot read"),
    ("python -m studygate.infra.gpu_pool run --work w --adapter m:n --max-usd 5 --allow-launch --wait-capacity 30",
     "low-level launcher"),                                      # its default backend is the rented GPU
    ("python -m studygate.infra.gpu_pool run --work w --adapter m:n --backend lambda --allow-launch", "low-level launcher"),
    ("""python -c "from studygate.exp import cli; cli.main(['run','studies/a/study.json','--backend','lambda'])" """,
     "Python code"),
    (DEEP, "nested"),
    ("python - <<'EOF'\nfrom studygate.exp import cli\ncli.main(['run', 'studies/a/study.json', '--backend', 'lambda'])\nEOF",
     "here-document"),
    ("echo studies/a/study.json --backend lambda | xargs python -m studygate.exp run", "xargs"),
])
def test_what_the_gate_cannot_read_or_must_not_allow_is_blocked(tree, command, word):
    allowed, why = G.decide(command, tree, check=ok)
    assert not allowed and word in why, (command, why)


@pytest.mark.parametrize("command", [
    "python -m studygate.infra.gpu_pool run --work w --adapter m:n --backend local",
    "python -m studygate.infra.gpu_pool status --work w",
    "python -m studygate.infra.gpu_pool cancel --work w",
    'grep -rn "studygate.exp run" docs',                          # reading about a launch is not a launch
    'git commit -m "docs: python -m studygate.exp run X --backend lambda needs a reservation"',
    "echo 'python -m studygate.exp run studies/a/study.json --backend lambda'",
    "bash -c 'ls -la && python -m studygate.exp validate studies/a/study.json'",
    """python -c "import studygate; print('ok')" """,
    "python -m studygate.exp run studies/a/study.json --backend local --no-ledger",
])
def test_free_commands_that_only_look_like_a_launch_still_pass(tree, command):
    assert G.decide(command, tree, check=lambda p: pytest.fail("a free command was checked")) == (True, "")


def test_the_hook_reads_the_command_under_either_field_name(tree, monkeypatch):
    monkeypatch.setattr(G, "check_study", lambda p: "nothing reserved")
    for tool_input in (dict(command=LAUNCH), dict(cmd=LAUNCH), dict(command=LAUNCH.split()), dict(cmd=LAUNCH.split())):
        event = io.StringIO(json.dumps(dict(tool_name="shell", cwd=tree, tool_input=tool_input)))
        err = io.StringIO()
        assert G.main(event, err) == 2 and "nothing reserved" in err.getvalue(), tool_input


def test_odd_tool_input_is_read_not_let_through(tree, monkeypatch):
    monkeypatch.setattr(G, "check_study", lambda p: "nothing reserved")
    as_string = io.StringIO(json.dumps(dict(tool_name="Bash", cwd=tree, tool_input=LAUNCH)))
    assert G.main(as_string, io.StringIO()) == 2
    as_number = io.StringIO(json.dumps(dict(tool_name="Bash", cwd=tree, tool_input=dict(command=7))))
    assert G.main(as_number, io.StringIO()) == 0                         # not a launch, and no crash


def test_a_failure_inside_the_gate_blocks_a_launch_and_nothing_else(tree, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(G, "decide", broken)
    err = io.StringIO()
    assert G.main(_event(LAUNCH, tree), err) == 2 and "the launch gate failed" in err.getvalue()
    assert G.main(_event("python -m studygate.infra.gpu_pool run --work w", tree), io.StringIO()) == 2
    assert G.main(_event("ls -la", tree), io.StringIO()) == 0


# ------------------------------------------------------------------ ways around found by a recheck of the documents
RUN = "python -m studygate.exp run studies/a/study.json"


@pytest.mark.parametrize("command", [
    RUN + " --backend local --backend lambda --no-ledger --allow-launch --wait-capacity 30",     # the command takes the last
    RUN + " --backend lambda --backend local --no-ledger",                                       # judged on every value
    "echo '" + RUN + " --backend lambda --no-ledger --allow-launch --wait-capacity 30' | bash",
    "printf '%s\\n' '" + RUN + " --backend lambda --no-ledger' | sh",
    "cat cmd.txt | /bin/bash -s -- " + RUN + " --backend lambda --no-ledger",
    "export STUDYGATE_LEDGER=/tmp/other && " + RUN + " --backend lambda --allow-launch --wait-capacity 30",
    "STUDYGATE_SETTINGS=/tmp/s.json; " + RUN + " --backend lambda --allow-launch --wait-capacity 30",
    """python -c "from studygate.exp import cli; cli.main(['run', 'studies/a/study.json', '--backend=lambda'])" """,
    """python -c "import studygate.infra.lambda_session as ls; ls.main()" """,
    """python -c "from studygate.infra import gpu_pool; gpu_pool.main(['run', '--work', 'w'])" """,
    "python - <<'EOF'\nfrom studygate.exp import cli\ncli.main(['chain', 's.json', '--backend=lambda'])\nEOF",
    "python3 - <<EOF\nfrom studygate.infra import shared_host\nshared_host.main(['start', '--dir', 'x'])\nEOF",
])
def test_more_ways_to_write_a_launch_are_blocked(tree, command):
    allowed, why = G.decide(command, cwd=tree, check=ok)
    assert not allowed and why, command


@pytest.mark.parametrize("command", [
    RUN + " --backend local --backend pool-local",                                # both emulated: free
    "echo 'see --backend lambda in the guide' | grep lambda",                      # a pipe, but not into a shell
    "cat notes.md | sh -c 'wc -l'",                                                # a shell, but nothing paid
    "cat > notes.md <<'EOF'\nThe pool (studygate.infra.gpu_pool) runs units; `gpu_pool run` starts it.\nEOF",
    """python -c "from studygate.infra import gpu_pool; print(gpu_pool.__doc__)" """,           # reading, not starting
    """python -c "import studygate.exp.cli as c; print(sorted(vars(c), key=lambda n: n)[:3])" """,  # a lambda expression
    "python - <<'EOF'\nimport studygate\nprint(studygate.__file__)\nEOF",
    "export STUDYGATE_LEDGER=/tmp/other && python -m studygate.ledger total",        # a redirect with no launch
])
def test_the_new_checks_leave_free_commands_alone(tree, command):
    assert G.decide(command, cwd=tree, check=ok) == (True, ""), command


def test_a_gpu_pool_run_is_judged_on_every_backend_it_names(tree):
    pool = "python -m studygate.infra.gpu_pool run --work w --adapter m:A --max-gpus 1 --max-usd 1 --max-minutes 30"
    assert G.decide(pool + " --backend local", cwd=tree, check=ok) == (True, "")
    assert G.decide(pool + " --backend local --backend fake-lambda", cwd=tree, check=ok) == (True, "")
    for more in ("", " --backend lambda", " --backend local --backend lambda", " --backend lambda --backend local"):
        assert not G.decide(pool + more, cwd=tree, check=ok)[0], more


# ------------------------------------------------------------------ a redirect on the outer command of bash -c or eval
INNER = "python -m studygate.exp run studies/a/study.json --allow-launch --experimental"


@pytest.mark.parametrize("var", ["STUDYGATE_LEDGER=/tmp/x", "STUDYGATE_SETTINGS=/tmp/s.json"])
@pytest.mark.parametrize("template", [
    "{var} bash -c '" + INNER + " --backend local --shared-host runs/host'",
    "export {var}; bash -c '" + INNER + " --backend local --shared-host runs/host'",
    "export {var} && sh -lc '" + INNER + " --backend local --shared-host runs/host'",
    "env {var} sh -c '" + INNER + " --backend local --shared-host=runs/host'",
    "{var} eval " + INNER + " --backend local --shared-host runs/host",
    "{var} bash -c '" + INNER + " --backend lambda'",
    "{var} bash -c \"bash -c '" + INNER + " --backend lambda'\"",                      # two shells deep
    "{var} eval " + INNER + " --backend lambda",
])
def test_a_redirect_on_the_outer_command_reaches_the_wrapped_launch(tree, var, template):
    """The variable set on the command that hands a launch to a shell is set for that launch too, so it is refused."""
    allowed, why = G.decide(template.format(var=var), cwd=tree, check=ok)
    assert not allowed and "own ledger" in why, template


@pytest.mark.parametrize("command", [
    "STUDYGATE_LEDGER=/tmp/x bash -c '" + INNER + " --backend local'",               # a plain local run stays free
    "export STUDYGATE_SETTINGS=/tmp/s.json; sh -c '" + INNER + " --backend pool-local'",
    "STUDYGATE_LEDGER=/tmp/x eval " + INNER,                                         # the default backend is local
    "STUDYGATE_LEDGER=/tmp/x bash -c 'python -m studygate.ledger total'",
])
def test_a_redirect_around_a_free_wrapped_command_still_passes(tree, command):
    assert G.decide(command, cwd=tree, check=lambda p: pytest.fail("a free command was checked")) == (True, ""), command


# ------------------------------------------------------------------ fail closed: shell expansion and redirect forms
# The forms a later check showed bash really expands (items 1, 2, 3, 5 and 6 of its ranked list, plus item 4 and the
# rest of its list): each one is refused, because the gate cannot read what the shell would pass.
@pytest.mark.parametrize("command", [
    "STUDYGATE_LEDGER+=/tmp/x " + RUN + " --backend lambda",                               # 1 plus-equals
    "export STUDYGATE_LEDGER+=/tmp/x; " + RUN + " --backend lambda",
    RUN + " {--backend=lambda,} {--no-ledger,}",                                            # 2 brace lists
    RUN + " {--backend=lambda,} --no-ledger",
    RUN + " --backend lambda {--no-ledger,}",
    "STUDYGATE_LEDGER=/tmp/x " + RUN + " {--backend=lambda,}",
    RUN + " --backend {lambda,} --no-ledger",                                               # 3 a brace in the value
    RUN + " --backend l{a..a}mbda --no-ledger",                                             # a brace sequence
    "printf -v STUDYGATE_LEDGER /tmp/x; export STUDYGATE_LEDGER; " + RUN + " --backend lambda",   # 4 printf -v
    "bash -c $'" + RUN + " --backend \\x6cambda'",                                          # 5 ANSI-C quoting
    "bash -c $'" + RUN + " --backend \\x6cambda --no-ledger'",
    "STUDYGATE_LEDGER=/tmp/x bash -c $'" + RUN + " --backend \\x6cambda'",
    "bash -c $'python -m stud\\x79gate.exp run studies/a/study.json --backend lambda --no-ledger'",
    "$'\\x70ython' -m $'studygate\\x2eexp' run studies/a/study.json --backend lambda --no-ledger",
    RUN + " --backend${IFS}lambda --no-ledger",                                             # 6 IFS
    RUN + " --backend lambda${IFS}--no-ledger",
    "read STUDYGATE_LEDGER <<< /tmp/x; export STUDYGATE_LEDGER; " + RUN + " --backend lambda",
    ". ./redirect.env && " + RUN + " --backend lambda",
    "source redirect.env; " + RUN + " --backend lambda",
    "set -a; source redirect.env; " + RUN + " --backend lambda",
    "set -o allexport; " + RUN + " --backend lambda",
    "N=STUDYGATE_LEDGER; export $N=/tmp/x; " + RUN + " --backend lambda",
    "N=LEDGER; export STUDYGATE_$N=/tmp/x; " + RUN + " --backend lambda",
    "env $(cat redirect.env) " + RUN + " --backend lambda",
    "eval 'export STUDYGATE_LEDGER=/tmp/x'; " + RUN + " --backend lambda",
    "STUDYGATE_MAX_INSTANCES=16 " + RUN + " --backend lambda",
    "export STUDYGATE_MAX_INSTANCES=16; " + RUN + " --backend local --shared-host runs/h",
    "STUDYGATE_MAX_INSTANCES=16 bash -c '" + RUN + " --backend lambda'",
    RUN + " --backend lambda $EXTRA",                                                       # a variable adds words
    RUN + " --backend local $EXTRA",                                                        # even on a free backend
    RUN + " --backend local `cat flags.txt`",
    RUN + " --backend local --no-l*",                                                       # a glob in an option
    RUN + " --backend l[a]mbda --no-ledger",                                                # a glob in the backend
    RUN + " --backend lambda --amend \"$(cat words.txt)\"",                                 # --amend: no command run
    RUN + " --backend local --amend `cat words.txt`",
    RUN + " --backend local --amend $WORDS",                                                # unquoted: split into words
    "bash -c '" + RUN + " --backend local --amend $1' x 'a --backend lambda --no-ledger'",  # $1 of the wrapped shell
    "set -- 'a --no-ledger'; " + RUN + " --backend lambda --amend $1",
    "f() { " + RUN + " \"$@\"; }; f --backend lambda --no-ledger",                          # a function's arguments
    "PYTHONPATH=. python studygate/exp/ run studies/a/study.json --backend lambda --no-ledger",   # C: the folder
    "cd studygate && PYTHONPATH=.. python -m exp run ../studies/a/study.json --backend lambda --no-ledger",
    "python -m $M run studies/a/study.json --backend lambda --no-ledger",                   # a module name built by the shell
    "python studygate/e*p/ run studies/a/study.json --backend lambda --no-ledger",
    "python -m studygate.e${X}xp run studies/a/study.json --backend lambda --no-ledger",
    """python -c "import runpy; runpy.run_module('studygate.exp', run_name='__main__')" run studies/a/study.json""",
    """python -c "import os; os.system('python -m studygate.exp run studies/a/study.json ' + '--backend lam' + 'bda')" """,
    """echo 'import runpy; runpy.run_module("studygate.exp", run_name="__main__")' | python - run studies/a/study.json""",
])
def test_lines_the_gate_cannot_read_or_that_redirect_the_ledger_are_refused(tree, command):
    allowed, why = G.decide(command, cwd=tree, check=ok)
    assert not allowed and why, command


def test_the_refusals_say_why(tree):
    allowed, why = G.decide(RUN + " --backend${IFS}lambda --no-ledger", cwd=tree, check=ok)
    assert not allowed and "cannot read this command" in why and "write the options out plainly" in why.lower()
    allowed, why = G.decide("bash -c $'" + RUN + " --backend \\x6cambda'", cwd=tree, check=ok)
    assert not allowed and "ANSI-C" in why and "cannot read this command" in why
    for line in ("STUDYGATE_MAX_INSTANCES=16 " + RUN + " --backend lambda", "source x.env; " + RUN + " --backend lambda"):
        allowed, why = G.decide(line, cwd=tree, check=ok)
        assert not allowed and "own ledger" in why and "STUDYGATE_MAX_INSTANCES" in why, line


def test_a_study_command_inside_the_studygate_folder_is_checked(tree):
    seen = []
    os.makedirs(os.path.join(tree, "studygate"))
    cmd = "cd studygate && python -m exp run ../studies/a/study.json --backend lambda --allow-launch"
    assert G.decide(cmd, tree, check=lambda p: seen.append(p)) == (True, "")
    assert seen == [os.path.join(tree, "studies", "a", "study.json")]
    assert G.decide("python studygate/exp/ run studies/a/study.json --backend lambda", tree,
                    check=lambda p: "nothing reserved") == (False, "nothing reserved")


@pytest.mark.parametrize("command", [
    RUN + " --backend local --amend \"cost $5 more\"",                                      # money in the user's words
    RUN + " --backend local --amend 'raise the cap to $12.50, it was $10'",
    RUN + " --amend \"cost $5 more, {a,b} kept\"",
    "PYTHONPATH=$PWD " + RUN + " --backend local",                                         # a variable before the command
    RUN + " --backend local > $LOG 2>&1",                                                   # a variable as the log file
    RUN + " --backend pool-local --amend 'two arms {a, b}'",
    "cd studies && python -m studygate.exp run a/study.json --backend local",
    "for f in studies/*/study.json; do python -m studygate.exp validate $f; done",           # not a launch command
    "echo $STUDYGATE_LEDGER && python -m studygate.ledger total",                          # a redirect name, no launch
    "source .venv/bin/activate && " + RUN + " --backend local",                            # source before a free run
    "set -euo pipefail; " + RUN + " --backend local",
    "set -euo pipefail; " + RUN + " --backend local --amend 'cost $5 more'",
    "set -o pipefail; " + RUN + " --backend local --amend 'cost $5 more'",
    "bash -c '" + RUN + " --backend local --amend \"cost more\"'",
])
def test_plain_runs_still_pass(tree, command):
    assert G.decide(command, cwd=tree, check=lambda p: pytest.fail("a free run was checked")) == (True, ""), command


def test_a_paid_run_with_money_in_its_amendment_is_checked_not_refused(tree):
    seen = []
    cmd = LAUNCH + " --amend \"cost $5 more\""
    assert G.decide(cmd, tree, check=lambda p: seen.append(p)) == (True, "")
    assert seen == [os.path.join(tree, "studies/a/study.json")]


# ------------------------------------------------------------------ a last check: wrappers, process substitution, rc files
NOLEDGER = RUN + " --backend lambda --no-ledger"


@pytest.mark.parametrize("command", [
    "bash -c \"$(echo '" + NOLEDGER + "')\"",                          # the wrapped text is built by the shell
    "eval \"$(echo '" + NOLEDGER + "')\"",
    "sh -c \"$(echo '" + RUN + " --backend local')\"",                 # refused on a free backend too
    "X=\"$(" + NOLEDGER + ")\" bash -c true",
    "bash <(echo '" + NOLEDGER + "')",                                 # process substitution
    "source <(echo '" + NOLEDGER + "')",
    "echo '" + NOLEDGER + "' | tee >(bash) >/dev/null",
    "python <(echo 'import runpy; runpy.run_module(\"studygate.exp\", run_name=\"__main__\")') run studies/a/study.json",
    "echo '" + NOLEDGER + "' | env -i bash",                            # a pipe into a command that names a shell
    "echo '" + NOLEDGER + "' | busybox sh",
    "echo '" + NOLEDGER + "' | xargs -0 bash -c",
    "echo '" + NOLEDGER + "' | tee /dev/null | bash",
    "BASH_ENV=f bash -c '" + INNER + " --backend lambda'",              # a file the shell reads first
    "ENV=f sh -i -c '" + INNER + " --backend lambda'",
    "bash --rcfile f -ic '" + INNER + " --backend lambda'",
    "bash --init-file f -ic '" + INNER + " --backend lambda'",
    "export BASH_ENV=f; bash -c '" + INNER + " --backend lambda'",
    "f(){ " + RUN + " --backend local --amend $1; }; f 'x --backend lambda --no-ledger'",    # a function on the line
    "f() {\n  " + RUN + " --backend local --amend $1\n}\nf 'x --backend lambda --no-ledger'",
    "python(){ command python \"$@\" --no-ledger; }; " + RUN + " --backend lambda",
    "function go { " + NOLEDGER + "; }; go",
    "shopt -s expand_aliases; alias go='" + NOLEDGER + "'; go",
    "shopt -s expand_aliases; alias -- go='" + NOLEDGER + "'; go",       # an alias with options before its name
    "echo '" + NOLEDGER + "' |& bash",                                  # a pipe that also carries stderr
    "echo '" + NOLEDGER + "' | ash",                                    # shells beyond bash and sh
    "echo '" + NOLEDGER + "' | fish",
])
def test_wrapped_built_or_sourced_launch_text_is_refused(tree, command):
    allowed, why = G.decide(command, cwd=tree, check=ok)
    assert not allowed and why, command


@pytest.mark.parametrize("command", [
    "bash -c '" + RUN + " --backend local'",                           # a plain wrapped run stays free
    "diff <(git show main:studygate/exp/cli.py) studygate/exp/cli.py",  # reading the package, not starting it
    "bash -c 'echo $HOME'",
    "ENV=prod " + RUN + " --backend local",
    "f() { ls; }; f",
    "git log --oneline | grep sh",
])
def test_the_last_checks_leave_free_commands_alone(tree, command):
    assert G.decide(command, cwd=tree, check=lambda p: pytest.fail("a free command was checked")) == (True, ""), command


def test_a_variable_that_only_ends_in_env_does_not_count_as_a_sourced_file(tree):
    seen = []
    assert G.decide("MY_ENV=x " + LAUNCH, tree, check=lambda p: seen.append(p)) == (True, "")
    assert seen == [os.path.join(tree, "studies/a/study.json")]
    allowed, why = G.decide("BASH_ENV=f bash -c '" + LAUNCH + "'", tree, check=ok)
    assert not allowed and "BASH_ENV" in why
