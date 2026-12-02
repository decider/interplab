"""Export the kit into a brand-new git repository with one commit and no history.

    python -m tools.export_fresh --source CHECKOUT --out NEW_DIR [--ref HEAD] [--subdir research-kit]

What it does, in order:

1. Takes the ``research-kit/`` folder of ``--source`` at ``--ref`` with ``git archive`` (tracked files only).
2. Scans the text of every file, every file name and every symlink name and target for the private-detail shapes
   named in ``SCAN_RULES`` (key shapes, secret assignments, email addresses, user@IP, links to the assistant's web
   pages, dataset paths, home folders, links to a code host or model hub account, model names). Zero-width
   characters are removed before matching. Binary files are listed, not read. The scan finds known shapes only: it
   is not proof that nothing private is left, so read the diff too. Anything not on the allow list stops the
   export: it prints ``rule path:line`` (a file name or link is masked, never the matched text), makes no folder
   and exits 1.
3. Makes a new git repository with one commit, checks that it has no history from the source and no ignored or
   untracked file, and moves it to ``--out``.
4. Prints the next commands for you. It never pushes and never uses the network.
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

# ---------------------------------------------------------------------------------------------------------------------
# The scan rules. Each is a name and a regular expression. A hit is reported as "rule path:line", never with its text.
# ---------------------------------------------------------------------------------------------------------------------
SCAN_RULES = {
    # Key shapes. A shape needs its value characters, so a regular expression that merely names the shape is no hit.
    "key_shape": r"(?<![A-Za-z0-9_])(sk-ant-[A-Za-z0-9_-]{10,}|sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}"
                 r"|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
                 r"|AIza[0-9A-Za-z_-]{35}|xox[abprs]-[0-9A-Za-z-]{10,}|BEGIN [A-Z ]*PRIVATE KEY)",
    # A bare assignment of a long value to a name that says it is a secret (placeholders are skipped, see PLACEHOLDER).
    "secret_assign": r"(?i)(?:API_KEY|TOKEN|SECRET|PASSWORD)\s*=\s*['\"]?[A-Za-z0-9_\-]{20,}",
    "email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}",
    "claude_ai_link": r"claude\.ai/[A-Za-z0-9_/.-]+",
    "dataset_path": r"(?:huggingface\.co|hf\.co)/datasets\b|(?<![A-Za-z0-9_./-])datasets/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",
    "user_at_ip": r"[A-Za-z0-9._-]+@(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b",
    "host_account": r"(?:github\.com|huggingface\.co|hf\.co)/[A-Za-z0-9_.-]+",
    "home_path": r"/(?:home|Users)/[A-Za-z_][A-Za-z0-9_.-]*|/root/|[A-Za-z]:\\Users\\[A-Za-z_][A-Za-z0-9_.-]*",
    # Model names and ids of AI models. The kit's price table needs them; nothing else should.
    "model_name": r"(?i)\bclaude-[a-z0-9.-]*[0-9]|\b(?:opus|sonnet|haiku)\b|\bgpt-[0-9]|\bgemini-[0-9]",
}

# A secret_assign match that contains one of these is an obvious placeholder, not a secret.
PLACEHOLDER = re.compile(r"(?i)x{3,}|your[-_]?(?:key|token|secret|password)|dummy|fake|placeholder|example")
ZERO_WIDTH = re.compile("[\u200b-\u200d\ufeff\u2060]")

# The address given to the one commit: a placeholder, not a mailbox.
AUTHOR_NAME = "interplab authors"
AUTHOR_EMAIL = "interplab-authors@noreply.invalid"

# The allow list. An entry lets one rule pass on the files its glob matches (``*`` also crosses ``/``), and only for
# matched text that fully matches ``value`` when ``value`` is given. Keep it narrow; each entry says why.
ALLOW = [
    {"rule": "email", "path": "*", "value": re.escape(AUTHOR_EMAIL),
     "why": "the placeholder no-reply address of the one commit"},
    {"rule": "model_name", "path": "interplab/common/llm.py",
     "why": "the price table: prices are per model, so the table names its two models"},
    {"rule": "model_name", "path": "tests/test_common_llm.py", "why": "tests of the price table"},
    {"rule": "model_name", "path": "tests/fixtures/common_llm_golden.json", "why": "golden numbers of the price table"},
    {"rule": "model_name", "path": "tests/test_exp_caller.py", "why": "tests of the judge caller, which prices a model"},
    {"rule": "model_name", "path": "tests/test_exp_framework.py",
     "why": "tests of the spec rules that price an API agent episode by model id"},
    {"rule": "model_name", "path": "studies/length_demo/study.json", "why": "the example study's LLM judge model"},
    {"rule": "key_shape", "path": "tests/test_doctor.py", "value": r"(?:hf_fake|sk-fake)[A-Za-z0-9_-]*",
     "why": "fake keys, plainly marked 'fake', fed to the doctor to prove it prints names and never values"},
    {"rule": "home_path", "path": "*", "value": r"/home/ubuntu",
     "why": "the default account of the rented machine image, not a person"},
    {"rule": "home_path", "path": "tests/test_jupyter_term.py", "value": r"/home/user",
     "why": "a regular expression in a test that asserts no session path leaks into a log"},
    {"rule": "home_path", "path": "interplab/infra/lambda_session.py", "value": r"/root/",
     "why": "the boot script runs as the root account of the rented machine and names its uv and cache folders"},
    {"rule": "home_path", "path": "tests/test_jupyter_term.py", "value": r"/root/",
     "why": "a regular expression in a test that asserts no session path leaks into a log"},
    {"rule": "key_shape", "path": "tests/test_gates.py", "value": r"BEGIN RSA " r"PRIVATE KEY",
     "why": "the header words of a private key, as a fixture word the gate must refuse; no key follows"},
    {"rule": "secret_assign", "path": "tests/test_gpu_access.py", "value": r"SEC" r"RET = 'secret-should-never-appear",
     "why": "a made-up value, plainly marked, fed to the check to prove it never prints values"},
    {"rule": "secret_assign", "path": "tests/test_lambda_ssh_key.py",
     "value": r"TOKEN = \"tok_0123456789abcdef-never-in-a-message",
     "why": "a made-up value, plainly marked, fed to the check to prove it never prints values"},
    {"rule": "host_account", "path": "docs/COMPARISON.md",
     "value": r"github\.com/(?:zjunlp|view321|akozlo|marcopatzelt|TransformerLensOrg|ndif-team)",
     "why": "links to six public third-party projects the comparison page names; none is our account"},
    # This tool and its test hold the rule patterns and plant fake values built at run time.
    {"rule": "model_name", "path": "tools/export_fresh.py", "why": "the pattern of the model_name rule"},
    {"rule": "home_path", "path": "tools/export_fresh.py", "value": r"/home/user",
     "why": "this allow list names the one test path it excuses"},
    {"rule": "home_path", "path": "tools/export_fresh.py", "value": r"/root/",
     "why": "the home_path pattern and this allow list name the root home folder"},
    {"rule": "model_name", "path": "tests/test_export_fresh.py", "why": "plants a model name to check the scan"},
    {"rule": "email", "path": "tests/test_export_fresh.py", "value": r"[A-Za-z0-9._%+-]+@example\.invalid",
     "why": "plants an address on the reserved .invalid domain to check the scan"},
]

SKIP_DIRS = {".git"}
MAX_SCAN_BYTES = 20_000_000


class Refusal(Exception):
    """The export stops here, with this reason, and leaves no repository."""


def run_git(args, cwd=None, env=None, text=True):
    base = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0")
    base.update(env or {})
    r = subprocess.run(["git", *args], cwd=cwd, env=base, capture_output=True, text=text)
    if r.returncode != 0:
        err = r.stderr if text else r.stderr.decode("utf-8", "replace")
        raise Refusal(f"git {' '.join(args[:2])} failed: {err.strip()[:300]}")
    return r.stdout


def extract(source: Path, ref: str, subdir: str, dest: Path) -> None:
    """``git archive REF:SUBDIR`` into ``dest``, refusing any path that would leave it."""
    try:
        run_git(["cat-file", "-e", f"{ref}:{subdir}"], cwd=source)
    except Refusal:
        raise Refusal(f"{ref} has no folder {subdir}/ in {source}")
    proc = subprocess.Popen(["git", "archive", "--format=tar", f"{ref}:{subdir}"], cwd=source,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env=dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1"))
    try:
        name = "?"
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
                for member in tar:
                    name = member.name
                    if ".git" in Path(member.name).parts:
                        raise Refusal(f"the archive holds a path named .git: {member.name}")
                    tar.extract(member, dest, filter="data")
        except tarfile.TarError as e:                   # FilterError: a link or path that would leave the folder
            info = getattr(e, "tarinfo", None)
            raise Refusal(f"unsafe archive entry: {getattr(info, 'name', name)}")
    finally:
        proc.stdout.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        proc.stderr.close()
        code = proc.wait()
    if code != 0:
        raise Refusal(f"git archive failed: {err.strip()[:300]}")


def files_of(root: Path):
    """Every file and symlink under ``root`` (relative posix path), not following links, not entering .git."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        links = [d for d in dirnames if (Path(dirpath) / d).is_symlink()]    # a link to a folder is listed as a folder
        for name in sorted(filenames + links):
            full = Path(dirpath) / name
            yield full, full.relative_to(root).as_posix()


def allowed(rule: str, rel: str, text: str) -> bool:
    for entry in ALLOW:
        if entry["rule"] == rule and fnmatch.fnmatchcase(rel, entry["path"]):
            if "value" not in entry or re.fullmatch(entry["value"], text):
                return True
    return False


def find(compiled, rel: str, text: str):
    """Rule names of the matches in ``text`` (zero-width characters removed) that the allow list does not excuse."""
    out = []
    for rule, rx in compiled.items():
        for m in rx.finditer(ZERO_WIDTH.sub("", text)):
            if rule == "secret_assign" and PLACEHOLDER.search(m.group(0)):
                continue
            if not allowed(rule, rel, m.group(0)):
                out.append((rule, m))
    return out


def masked(compiled, rel: str) -> str:
    """``rel`` with every match of a not-excused rule replaced by ``*``, so a leaking name is never printed."""
    clean = ZERO_WIDTH.sub("", rel)
    for _, m in sorted(find(compiled, rel, rel), key=lambda x: -x[1].start()):
        clean = clean[:m.start()] + "*" + clean[m.end():]
    return clean


def scan(root: Path):
    """[(rule, path, where)] for every match not on the allow list, plus the number of files read and skipped.

    ``where`` is a line number, ``name`` (the file's own path) or ``link`` (a symlink's target). A path is printed
    masked where it matches a rule."""
    compiled = {name: re.compile(p) for name, p in SCAN_RULES.items()}
    hits, read, skipped = [], 0, []
    for full, rel in files_of(root):
        shown = masked(compiled, rel)
        hits += [(rule, shown, "name") for rule, _ in find(compiled, rel, rel)]
        if full.is_symlink():                           # a link holds a path, not content
            hits += [(rule, shown, "link") for rule, _ in find(compiled, rel, os.readlink(full))]
            continue
        size = full.stat().st_size
        data = full.read_bytes() if size <= MAX_SCAN_BYTES else b"\0"
        if b"\0" in data[:8192]:
            skipped.append(rel)
            continue
        read += 1
        for number, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
            hits += [(rule, shown, number) for rule, _ in find(compiled, rel, line)]
    return sorted(set(hits), key=lambda h: (h[1], str(h[2]), h[0])), read, skipped


def check_repository(repo: Path, expected: list[str]) -> str:
    """One commit, no history from the source, no ignored or untracked file. Returns the commit id."""
    if run_git(["rev-list", "--count", "HEAD"], cwd=repo).strip() != "1":
        raise Refusal("the new repository does not have exactly one commit")
    if len(run_git(["rev-list", "--all"], cwd=repo).split()) != 1:
        raise Refusal("the new repository has more than one commit reachable")
    if run_git(["status", "--porcelain", "--ignored", "--untracked-files=all"], cwd=repo).strip():
        raise Refusal("the export holds ignored or untracked files (the source tracked a file its .gitignore hides)")
    tracked = sorted(run_git(["ls-files", "-z"], cwd=repo).split("\0")[:-1])
    if tracked != sorted(expected):
        raise Refusal("the files committed are not the files exported")
    return run_git(["rev-parse", "HEAD"], cwd=repo).strip()


def export(source: Path, ref: str, out: Path, subdir: str = "research-kit"):
    """Do the whole export. Returns a dict of facts. Raises ``Refusal`` and leaves nothing at ``out``."""
    source, out = source.resolve(), out.resolve()
    top = Path(run_git(["rev-parse", "--show-toplevel"], cwd=source).strip()).resolve()
    if out == top or top in out.parents:
        raise Refusal("--out must be outside the source checkout")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise Refusal(f"{out} exists and is not an empty folder; give a new one")
    stage = Path(tempfile.mkdtemp(prefix="export_fresh_"))
    try:
        extract(source, ref, subdir, stage)
        hits, read, skipped = scan(stage)
        if hits:
            raise Refusal("the private-detail scan found:\n" + "\n".join(f"  {r} {p}:{n}" for r, p, n in hits)
                          + "\nFix the source, or add a narrow entry to ALLOW with its reason. Nothing was made.")
        expected = [rel for _, rel in files_of(stage)]
        who = {"GIT_AUTHOR_NAME": AUTHOR_NAME, "GIT_AUTHOR_EMAIL": AUTHOR_EMAIL,
               "GIT_COMMITTER_NAME": AUTHOR_NAME, "GIT_COMMITTER_EMAIL": AUTHOR_EMAIL}
        run_git(["init", "-q", "-b", "main"], cwd=stage)
        run_git(["add", "-A"], cwd=stage)
        run_git(["-c", "commit.gpgsign=false", "-c", "core.hooksPath=" + os.devnull,
                 "commit", "-q", "-m", "Initial import"], cwd=stage, env=who)
        sha = check_repository(stage, expected)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.rmdir()
        shutil.move(str(stage), str(out))               # the stage is no longer ours to remove
        stage = None
        return {"out": out, "files": len(expected), "scanned": read, "skipped_binary": skipped, "commit": sha}
    finally:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.export_fresh", description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", required=True, type=Path, help="a git checkout that holds the kit folder")
    ap.add_argument("--ref", default="HEAD", help="commit, branch or tag to export (default HEAD)")
    ap.add_argument("--out", required=True, type=Path, help="a new or empty folder for the fresh repository")
    ap.add_argument("--subdir", default="research-kit", help="the kit folder inside the source (default research-kit)")
    args = ap.parse_args(argv)
    try:
        r = export(args.source, args.ref, args.out, args.subdir)
    except Refusal as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1
    print(f"Exported {r['files']} files to {r['out']}; the scan read {r['scanned']} and passed "
          f"({len(r['skipped_binary'])} binary skipped).")
    print(f"One commit {r['commit']}, author {AUTHOR_NAME} <{AUTHOR_EMAIL}>.")
    print("\nNext, by hand (this tool never pushes):\n"
          "  1. On your Git host, create a new PRIVATE repository with no files. Turn on its issues and its\n"
          "     private vulnerability reporting.\n"
          f"  2. cd {r['out']}\n"
          "     git remote add origin <repository link>\n"
          "     git push -u origin main\n"
          "  3. Add collaborators under Settings, then Collaborators, if others should see it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
