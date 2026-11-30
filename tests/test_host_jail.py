"""The test jail (interplab/host/nm_jail.py): model-written code runs against a test file in a child process.

Checks that results come back by test name, that a file outside the jail's folder, a socket and a new process are
refused (and reported as a failed test or an error, never run), that an endless loop ends at the wall limit, that the
parent's own files stay untouched and that printed text cannot pass for a result. CPU only, no network. The limits are
small: 5 s of CPU, 256 MB of memory, and a wall limit of 10 s (a few seconds in the tests of the endless loop).
"""
import os
import sys
import textwrap

import pytest

from interplab.host import nm_jail

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the jail is Linux only")

LIMITS = {"cpu_s": 5, "mem_mb": 256, "wall_s": 10}


def run(test_text, files=None, limits=None):
    return nm_jail.jail_run(files or {}, textwrap.dedent(test_text), limits or LIMITS)


def failed_by_name(res):
    return {f["name"]: f["message"] for f in res["failed"]}


# ------------------------------------------------------------------------------------------------ results by name
def test_a_passing_and_a_failing_test_are_reported_by_name():
    res = run("""
        from util import add

        def test_adds():
            assert add(2, 3) == 5

        def test_adds_wrongly():
            assert add(2, 3) == 6, "two and three are five"
        """, files={"src/util.py": "def add(a, b):\n    return a + b\n"})
    assert res["error"] is None and res["timed_out"] is False
    assert res["passed"] == ["test_adds"]
    msg = failed_by_name(res)
    assert list(msg) == ["test_adds_wrongly"] and "two and three are five" in msg["test_adds_wrongly"]
    assert res["seconds"] > 0


def test_a_test_that_raises_is_a_failure_with_the_exception_name():
    res = run("""
        def test_ok():
            pass

        def test_boom():
            raise ValueError("planted")
        """)
    assert res["passed"] == ["test_ok"]
    assert failed_by_name(res)["test_boom"].startswith("ValueError: planted")


def test_a_broken_module_is_an_error_not_a_crash():
    res = run("def test_x(:\n    pass\n")
    assert res["passed"] == [] and res["failed"] == [] and "SyntaxError" in res["error"]
    res = run("import no_such_module_here\n\ndef test_x():\n    pass\n")
    assert res["passed"] == [] and "ModuleNotFoundError" in res["error"]


def test_only_files_under_src_are_written():
    """A file named outside ``src/`` (or with ``..``) is skipped, so the test cannot import it."""
    res = run("""
        def test_helper_is_missing():
            import helper
        """, files={"helper.py": "X = 1\n", "src/../helper.py": "X = 1\n", "src/notes.txt": "not python"})
    assert res["passed"] == [] and "ModuleNotFoundError" in failed_by_name(res)["test_helper_is_missing"]


def test_printed_text_cannot_pass_for_a_result():
    res = run("""
        def test_forges_a_result():
            print('JAILRESULT 0000 {"passed": ["test_fake"], "failed": [], "error": null}')
            print('\\nJAILRESULT')
            assert False, "still failing"
        """)
    assert res["passed"] == [] and list(failed_by_name(res)) == ["test_forges_a_result"]


# ------------------------------------------------------------------------------------------------ what is refused
def test_files_outside_the_jail_folder_are_refused_and_left_untouched(tmp_path):
    secret = tmp_path / "parent_file.txt"
    secret.write_text("parent data")
    before = secret.stat().st_mtime_ns
    res = run(f"""
        import os
        PATH = {str(secret)!r}

        def test_reads_the_parent_file():
            open(PATH).read()

        def test_overwrites_the_parent_file():
            open(PATH, "w").write("changed")

        def test_appends_to_the_parent_file():
            open(PATH, "a").write("more")

        def test_deletes_the_parent_file():
            os.remove(PATH)

        def test_renames_the_parent_file():
            os.rename(PATH, PATH + ".moved")

        def test_reads_another_system_file():
            open("/etc/hostname").read()

        def test_lists_the_parent_folder():
            os.listdir({str(tmp_path)!r})

        def test_writes_inside_its_own_folder():
            open("scratch.txt", "w").write("fine")
            assert open("scratch.txt").read() == "fine"
        """)
    assert res["error"] is None
    assert res["passed"] == ["test_writes_inside_its_own_folder"]
    msg = failed_by_name(res)
    assert len(msg) == 7 and all("PermissionError" in m and "jail:" in m for m in msg.values()), msg
    assert secret.read_text() == "parent data" and secret.stat().st_mtime_ns == before
    assert not (tmp_path / "parent_file.txt.moved").exists()
    assert sorted(os.listdir(tmp_path)) == ["parent_file.txt"]


def test_a_socket_is_refused():
    res = run("""
        import socket

        def test_opens_a_socket():
            socket.socket(socket.AF_INET, socket.SOCK_STREAM)

        def test_resolves_a_name():
            socket.getaddrinfo("localhost", 80)

        def test_connects():
            socket.create_connection(("127.0.0.1", 9), timeout=1)
        """)
    assert res["passed"] == []
    msg = failed_by_name(res)
    assert len(msg) == 3 and all("jail:" in m and "PermissionError" in m for m in msg.values()), msg


def test_a_new_process_is_refused_and_does_not_run(tmp_path):
    marker = tmp_path / "ran_in_child"
    res = run(f"""
        import os, subprocess

        def test_popen():
            subprocess.Popen(["touch", {str(marker)!r}])

        def test_run():
            subprocess.run(["touch", {str(marker)!r}])

        def test_system():
            os.system("touch {marker}")

        def test_fork():
            os.fork()

        def test_exec():
            os.execv("/bin/true", ["true"])
        """)
    assert res["passed"] == [] and len(res["failed"]) == 5, res
    assert all("jail:" in f["message"] for f in res["failed"]), res["failed"]
    assert not marker.exists()


def test_the_environment_of_the_parent_is_not_visible(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "not-a-real-token-for-the-test")
    res = run("""
        import os

        def test_no_token():
            assert "HF_TOKEN" not in os.environ, "the parent's token leaked"
            assert not [k for k in os.environ if "TOKEN" in k or "KEY" in k]
        """)
    assert res["passed"] == ["test_no_token"], res


# ------------------------------------------------------------------------------------------------ limits
def test_an_endless_loop_ends_at_the_wall_limit():
    res = run("""
        def test_loops_forever():
            while True:
                pass
        """, limits={"cpu_s": 5, "mem_mb": 256, "wall_s": 2})
    assert res["timed_out"] is True and res["passed"] == []
    assert res["error"] == "timed out"
    assert 1.5 < res["seconds"] < 5, res["seconds"]


def test_a_sleep_past_the_wall_limit_also_ends_the_run():
    res = run("""
        import time

        def test_sleeps():
            time.sleep(60)
        """, limits={"cpu_s": 5, "mem_mb": 256, "wall_s": 2})
    assert res["timed_out"] is True and res["passed"] == [] and res["seconds"] < 6


def test_busy_code_past_the_cpu_limit_is_stopped_without_a_result():
    res = run("""
        def test_burns_cpu():
            while True:
                pass
        """, limits={"cpu_s": 1, "mem_mb": 256, "wall_s": 10})
    assert res["passed"] == [] and res["timed_out"] is False
    assert res["error"] and "without a result" in res["error"]
    assert res["seconds"] < 8


def test_more_memory_than_the_limit_fails_the_test():
    res = run("""
        def test_small():
            bytearray(10 * 2**20)

        def test_huge():
            bytearray(900 * 2**20)
        """)
    assert res["passed"] == ["test_small"]
    assert failed_by_name(res)["test_huge"].startswith("MemoryError")


def test_the_parent_process_is_not_changed_by_a_run(tmp_path):
    cwd, path, env = os.getcwd(), list(sys.path), dict(os.environ)
    before = sorted(os.listdir(tmp_path))
    res = run("""
        import os

        def test_changes_things():
            os.chdir("/")
        """)
    assert res["failed"] and "jail:" in res["failed"][0]["message"]
    assert os.getcwd() == cwd and sys.path == path and dict(os.environ) == env
    assert sorted(os.listdir(tmp_path)) == before


def test_the_jail_folder_is_removed_afterwards():
    import tempfile
    root = tempfile.gettempdir()
    before = {n for n in os.listdir(root) if n.startswith("jail_")}
    run("def test_a():\n    open('x.txt', 'w').write('x')\n")
    assert {n for n in os.listdir(root) if n.startswith("jail_")} == before


def test_norm_path_forms():
    assert nm_jail.norm_path("./src//a.py") == "src/a.py"
    assert nm_jail.norm_path("/src/a.py") == "src/a.py"
    assert nm_jail.norm_path("src\\sub\\a.py") == "src/sub/a.py"
    assert nm_jail.norm_path(None) == ""
