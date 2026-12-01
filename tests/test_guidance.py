"""The kit's guidance for agents and people stays usable: the two agent guides are the same file, every skill is linked
for both kinds of agent tool, and every relative link in a document points at something that exists."""
import os
import re
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1]
SKILLS = sorted(p.parent for p in (KIT / "skills").glob("*/SKILL.md"))
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
FENCE = re.compile(r"```.*?```", re.S)
SUBSTITUTED = re.compile(r"\$(?:ARGUMENTS|\d)")     # some agent tools rewrite these inside a skill


def documents():
    skip = ("runs", ".venv", "node_modules", ".pytest_cache")
    out = []
    for p in KIT.rglob("*.md"):
        rel = p.relative_to(KIT).parts
        if not any(part in skip or part.startswith(".test-") for part in rel) and not p.is_symlink():
            if not any((KIT.joinpath(*rel[:i + 1])).is_symlink() for i in range(len(rel))):
                out.append(p)
    return sorted(out)


def test_the_two_agent_guides_are_the_same_file():
    assert (KIT / "AGENTS.md").read_bytes() == (KIT / "CLAUDE.md").read_bytes(), "edit AGENTS.md, then cp AGENTS.md CLAUDE.md"


def test_there_are_skills_and_each_is_linked_for_both_agent_tools():
    assert len(SKILLS) >= 6
    for folder in SKILLS:
        for alias in (".claude/skills", ".agents/skills"):
            link = KIT / alias / folder.name
            assert link.is_symlink() and not os.path.isabs(os.readlink(link)), f"{link} must be a relative symlink"
            assert (link / "SKILL.md").read_bytes() == (folder / "SKILL.md").read_bytes()


@pytest.mark.parametrize("folder", SKILLS, ids=lambda p: p.name)
def test_a_skill_has_a_name_a_description_and_no_text_an_agent_tool_would_rewrite(folder):
    text = (folder / "SKILL.md").read_text()
    head = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    assert head, "a skill starts with a front matter block"
    fields = dict(line.split(":", 1) for line in head.group(1).splitlines() if ":" in line)
    assert fields.get("name", "").strip() == folder.name
    assert 20 <= len(fields.get("description", "").strip()) <= 200
    assert not SUBSTITUTED.search(text), "write amounts as '10.12 USD', never a dollar sign followed by a digit"


@pytest.mark.parametrize("path", documents(), ids=lambda p: str(p.relative_to(KIT)))
def test_every_relative_link_in_a_document_resolves(path):
    text = FENCE.sub("", path.read_text())
    broken = []
    for target in LINK.findall(text):
        if re.match(r"^(?:[a-z]+:|#|<)", target):
            continue                                     # a web address, a mail address or a jump inside the page
        if not (path.parent / target.split("#")[0]).exists():
            broken.append(target)
    assert not broken, f"{path.relative_to(KIT)} links to missing files: {broken}"


def test_the_readme_states_what_a_user_must_know():
    """The limits nobody should learn late stay in the README itself, not only in a linked page: what the checks do
    not stop (with the page that lists it), that paid runs are experimental, no promise of support, and that a GPU keeps
    billing when the machine that launched it dies, with the commands that find and end it. The opening says what the
    kit does; these live under "Good to know" and "License"."""
    text = (KIT / "README.md").read_text()
    for must in ("do **not** stop", "docs/LIMITS.md", "no promise of support", "--experimental", "keeps billing",
                 "python -m interplab.exp warm status", "python -m interplab.infra.gpu_access --out", "python -m interplab.exp warm release --all"):
        assert must in text, f"the README no longer says: {must}"


def test_the_suite_does_not_depend_on_the_test_switch_left_in_the_shell():
    """The README has a new user export INTERPLAB_TEST=1 and then run the tests. The test setup clears the switch
    before any test module is loaded, so a test sees it only when the test itself sets it."""
    import subprocess
    import sys
    code = "import os, tests.conftest; print(os.environ.get('INTERPLAB_TEST'))"
    env = dict(os.environ, INTERPLAB_TEST="1")
    out = subprocess.run([sys.executable, "-c", code], cwd=KIT, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-400:]
    assert out.stdout.strip() == "None", "tests/conftest.py no longer clears INTERPLAB_TEST"
