"""The fresh-history export tool: one commit, the right files, and a refusal that leaves nothing behind."""
import os
import subprocess

import pytest

from tools import export_fresh as EF

GIT_ENV = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_AUTHOR_NAME="someone",
               GIT_AUTHOR_EMAIL="someone@example.invalid", GIT_COMMITTER_NAME="someone",
               GIT_COMMITTER_EMAIL="someone@example.invalid")


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, env=GIT_ENV, capture_output=True, text=True, check=True).stdout


def make_source(root, extra=None):
    """A tiny repository: a README outside the kit, a kit folder with a few files, a link and a second commit."""
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    (root / "outside.txt").write_text("not part of the kit\n")
    kit = root / "research-kit"
    (kit / "docs").mkdir(parents=True)
    (kit / "README.md").write_text("# tiny kit\n")
    (kit / "docs" / "a.md").write_text("plain words\n")
    (kit / ".gitignore").write_text("runs/\n*.npz\n")
    (kit / "link").symlink_to("docs")
    for rel, text in (extra or {}).items():
        (kit / rel).parent.mkdir(parents=True, exist_ok=True)
        (kit / rel).write_text(text)
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "first")
    (kit / "docs" / "a.md").write_text("plain words, changed\n")
    git(root, "commit", "-q", "-am", "second")
    return root


def test_export_makes_one_commit_with_the_kit_files(tmp_path):
    src = make_source(tmp_path / "src")
    (src / "research-kit" / "untracked.txt").write_text("not committed\n")      # must not travel
    out = tmp_path / "out"
    r = EF.export(src, "HEAD", out)
    assert r["files"] == 4 and not r["skipped_binary"]
    assert git(out, "rev-list", "--count", "HEAD").strip() == "1"
    assert git(out, "log", "-1", "--format=%an|%ae|%s").strip() == f"{EF.AUTHOR_NAME}|{EF.AUTHOR_EMAIL}|Initial import"
    assert git(out, "log", "-1", "--format=%cn|%ce").strip() == f"{EF.AUTHOR_NAME}|{EF.AUTHOR_EMAIL}"
    assert sorted(git(out, "ls-files").split()) == [".gitignore", "README.md", "docs/a.md", "link"]
    assert not (out / "outside.txt").exists() and not (out / "untracked.txt").exists()
    assert (out / "link").is_symlink() and (out / "docs" / "a.md").read_text() == "plain words, changed\n"
    assert git(out, "status", "--porcelain", "--ignored", "--untracked-files=all") == ""
    assert "first" not in git(out, "log", "--all", "--format=%s")                # no history of the source
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("export_fresh_")]


def test_export_follows_the_ref(tmp_path):
    src = make_source(tmp_path / "src")
    EF.export(src, "HEAD~1", tmp_path / "old")
    assert (tmp_path / "old" / "docs" / "a.md").read_text() == "plain words\n"


@pytest.mark.parametrize("rule, text", [
    ("key_shape", "key = " + "sk-ant-" + "a" * 30 + "\n"),
    ("key_shape", "token " + "hf_" + "B" * 25 + "\n"),
    ("key_shape", "id " + "AKIA" + "A1B2C3D4E5F6G7H8" + "\n"),
    ("key_shape", "tok " + "ghp_" + "e" * 36 + "\n"),
    ("email", "write to " + "someone.else" + "@example.invalid" + " today\n"),
    ("claude_ai_link", "see https://" + "claude" + ".ai/code/session_abc\n"),
    ("dataset_path", "data at " + "datasets/" + "someone/private-set" + "\n"),
    ("dataset_path", "https://" + "hf" + ".co/datasets" + "\n"),
    ("home_path", "cd " + "/home/" + "someone/work" + "\n"),
    ("home_path", "cd " + "/ro" + "ot/work" + "\n"),
    ("key_shape", "k " + "AI" + "za" + "A" * 35 + "\n"),
    ("key_shape", "k " + "xo" + "xb-" + "1234567890-abcdef" + "\n"),
    ("key_shape", "-----" + "BEGIN RSA " + "PRIVATE KEY" + "-----\n"),
    ("secret_assign", "API_" + "KEY = " + "'" + "q" * 24 + "'\n"),
    ("secret_assign", "password" + '="' + "r1" * 12 + '"\n'),
    ("host_account", "see https://" + "github" + ".com/some-owner/repo\n"),
    ("host_account", "model " + "huggingface" + ".co/some-owner/model\n"),
    ("user_at_ip", "ssh " + "ubuntu" + "@" + "10.20.30.40" + "\n"),
    ("key_shape", "t " + "hf_" + "\u200b" + "C" * 25 + "\n"),          # a zero-width character hides nothing
    ("model_name", "model " + "claude-" + "sonnet-5-5" + "\n"),
])
def test_a_planted_private_detail_makes_the_export_refuse_and_leaves_nothing(tmp_path, rule, text):
    src = make_source(tmp_path / "src", extra={"docs/planted.md": "fine line\n" + text})
    out = tmp_path / "out"
    with pytest.raises(EF.Refusal) as e:
        EF.export(src, "HEAD", out)
    msg = str(e.value)
    assert f"{rule} docs/planted.md:2" in msg
    assert "aaaaaaaa" not in msg and "jane" not in msg and "someone" not in msg      # never the matched text
    assert not out.exists()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("export_fresh_")]


def test_the_command_line_refuses_with_exit_1_and_no_folder(tmp_path, capsys):
    src = make_source(tmp_path / "src", extra={"x.txt": "mail " + "a.b" + "@example.invalid\n"})
    out = tmp_path / "out"
    assert EF.main(["--source", str(src), "--out", str(out)]) == 1
    err = capsys.readouterr().err
    assert "REFUSED" in err and "email x.txt:1" in err and "example.invalid" not in err
    assert not out.exists()


def test_the_command_line_passes_and_prints_the_next_commands(tmp_path, capsys):
    src = make_source(tmp_path / "src")
    out = tmp_path / "out"
    assert EF.main(["--source", str(src), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "git remote add origin <repository link>" in text and "git push -u origin main" in text
    assert "never pushes" in text and git(out, "remote").strip() == ""


def test_the_allow_list_is_narrow(tmp_path):
    ok = {"interplab/common/llm.py": "HAIKU = " + "'claude-" + "haiku-5-5'\n",         # the price table
          "studies/length_demo/study.json": '{"judge": "' + "claude-" + 'haiku-5-5"}\n',  # the demo's judge
          "notes.md": "the placeholder " + EF.AUTHOR_EMAIL + "\n",
          "docs/deep/notes.md": "the placeholder " + EF.AUTHOR_EMAIL + "\n"}  # a glob entry: "*" crosses "/"
    src = make_source(tmp_path / "src", extra=ok)
    EF.export(src, "HEAD", tmp_path / "out")
    # The same model name elsewhere, an email in a file that may name a model, and another address all refuse.
    for rel, text, rule in (("interplab/other.py", "m = " + "claude-" + "haiku-5-5\n", "model_name"),
                            ("studies/length_demo/study.json", "x" + "@example.invalid\n", "email"),
                            ("notes.md", "other" + "@example.invalid\n", "email")):
        s = make_source(tmp_path / ("s" + rel.replace("/", "_")), extra={rel: text})
        with pytest.raises(EF.Refusal, match=rule):
            EF.export(s, "HEAD", tmp_path / ("o" + rel.replace("/", "_")))


def test_it_refuses_an_ignored_file_the_source_tracked(tmp_path):
    src = make_source(tmp_path / "src")
    (src / "research-kit" / "big.npz").write_text("x")
    git(src, "add", "-f", "research-kit/big.npz")
    git(src, "commit", "-q", "-m", "forced")
    out = tmp_path / "out"
    with pytest.raises(EF.Refusal, match="ignored or untracked"):
        EF.export(src, "HEAD", out)
    assert not out.exists()


def test_it_refuses_a_bad_out_or_ref(tmp_path):
    src = make_source(tmp_path / "src")
    full = tmp_path / "full"
    full.mkdir()
    (full / "f").write_text("x")
    with pytest.raises(EF.Refusal, match="empty folder"):
        EF.export(src, "HEAD", full)
    with pytest.raises(EF.Refusal, match="outside the source"):
        EF.export(src, "HEAD", src / "inside")
    with pytest.raises(EF.Refusal, match="no folder"):
        EF.export(src, "HEAD", tmp_path / "o1", subdir="nothing-here")
    (tmp_path / "empty").mkdir()
    assert EF.export(src, "HEAD", tmp_path / "empty")["files"] == 4                 # an empty folder is fine


def test_the_scan_skips_binary_files_and_reports_them(tmp_path):
    root = tmp_path / "r"
    root.mkdir()
    (root / "a.bin").write_bytes(b"\0\1\2" + ("sk-ant-" + "z" * 30).encode())
    (root / "b.txt").write_text("plain\n")
    hits, read, skipped = EF.scan(root)
    assert hits == [] and read == 1 and skipped == ["a.bin"]


def test_placeholders_and_short_values_are_not_secret_assignments(tmp_path):
    ok = "API_" + "KEY = '<your key>'\nTOKEN = 'xxxxxxxxxxxxxxxxxxxxxxxx'\nSECRET=your-key-goes-here-please\n" \
         "password = 'short'\nhf_token = 'dummy_value_for_the_test_0000'\n"
    src = make_source(tmp_path / "src", extra={"docs/ok.md": ok})
    EF.export(src, "HEAD", tmp_path / "out")


def test_an_unsafe_archive_entry_is_a_refusal_not_a_traceback(tmp_path):
    src = make_source(tmp_path / "src")
    (src / "research-kit" / "abs_link").symlink_to("/home/" + "someone/x")
    git(src, "add", "-A")
    git(src, "commit", "-q", "-m", "link")
    out = tmp_path / "out"
    with pytest.raises(EF.Refusal, match="unsafe archive entry: abs_link"):
        EF.export(src, "HEAD", out)
    assert not out.exists()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("export_fresh_")]


def test_file_names_are_scanned_and_never_printed(tmp_path):
    src = make_source(tmp_path / "src", extra={"docs/" + "someone.else" + "@example.invalid.txt": "fine\n"})
    out = tmp_path / "out"
    with pytest.raises(EF.Refusal) as e:
        EF.export(src, "HEAD", out)
    msg = str(e.value)
    assert "email docs/*:name" in msg and "someone" not in msg and "example.invalid" not in msg
    assert not out.exists()


def test_symlink_names_and_targets_are_scanned(tmp_path):
    src = make_source(tmp_path / "src")
    (src / "research-kit" / "docs" / "l").symlink_to("../home/" + "someone/x")      # stays inside the folder
    git(src, "add", "-A")
    git(src, "commit", "-q", "-m", "link")
    with pytest.raises(EF.Refusal) as e:
        EF.export(src, "HEAD", tmp_path / "out")
    assert "home_path docs/l:link" in str(e.value) and "someone" not in str(e.value)
    src2 = make_source(tmp_path / "src2")
    (src2 / "research-kit" / ("k" + "@example.invalid")).symlink_to("docs")
    git(src2, "add", "-A")
    git(src2, "commit", "-q", "-m", "link")
    with pytest.raises(EF.Refusal, match="email .*:name"):
        EF.export(src2, "HEAD", tmp_path / "out2")
