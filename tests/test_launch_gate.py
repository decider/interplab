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
    (BYPASS + "--backend $B", "which backend"),                  # a shell variable: the text does not say
    ("B=lambda; " + BYPASS + "--backend $B", "which backend"),
    (BYPASS + "--backend `cat b.txt`", "which backend"),
    (BYPASS + "--backend lambda --no-led", "--no-ledger"),       # the skip flag, cut short
    ('bash -c "' + LAUNCH + ' --no-ledger"', "--no-ledger"),
    ("python -m studygate.exp run $SPEC --backend lambda --allow-launch --wait-capacity 30", "no study.json"),
    ("python -m studygate.exp run studies/$N/study.json --backend lambda --allow-launch", "which study"),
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
