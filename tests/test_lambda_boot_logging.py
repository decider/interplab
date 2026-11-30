"""Boot timestamps and the optional filesystem cache in lambda_session's cloud-init script (no network, no spend).

The script is checked as text, parsed by `bash -n`, and its filesystem blocks run against a fake mount."""
import json
import os
import re
import subprocess

import pytest

from interplab.infra import lambda_session as ls

T0 = 1_800_000_000.0


def script(tmp_path, **kw):
    job = tmp_path / "job"
    job.mkdir(exist_ok=True)
    return ls.boot_script(str(job), kw.pop("setup", "true"), kw.pop("runs", ["python runner.py finish"]), **kw)


def test_every_traced_line_has_a_clock_and_phases_are_marked(tmp_path):
    s = script(tmp_path)
    assert s.index("export PS4='+ [$(date +%s)] '") < s.index("set -x")
    for name in ("cloud_init_start", "job_unpacked", "uv_installed", "venv_done", "setup_start", "setup_done"):
        assert f"bt {name}\n" in s
    assert '"booting_unix":%s' in s and "hf_bytes" in s
    subprocess.run(["bash", "-n", "-c", s], check=True)


def test_without_a_filesystem_the_script_is_the_plain_venv_step(tmp_path):
    s = script(tmp_path)
    assert "uv venv -p 3.12 /opt/venv && . /opt/venv/bin/activate" in s
    assert "/lambda/nfs" not in s and "HF_HOME=$FS" not in s and "venv_saved" not in s


def test_filesystem_variant_caches_hf_uv_and_venv_and_parses(tmp_path):
    s = script(tmp_path, file_system="fb-test")
    assert "/lambda/nfs/fb-test" in s and "/home/ubuntu/fb-test" in s and "FS=$MNT/interplab-cache" in s
    assert "export HF_HOME=$FS/hf UV_CACHE_DIR=$FS/uv UV_PYTHON_INSTALL_DIR=$FS/python" in s
    for name in ("fs_attached", "fs_missing", "venv_restored", "venv_built", "venv_saved"):
        assert f"bt {name}" in s
    subprocess.run(["bash", "-n", "-c", s], check=True)
    # a different setup string is a different venv tar
    key = lambda text: re.search(r"venv-([0-9a-f]{12})\.tar", text).group(1)
    assert key(s) != key(script(tmp_path, file_system="fb-test", setup="other"))


@pytest.mark.parametrize("bad", ["a b", "x;rm -rf /", "../up", "", "-lead"])
def test_filesystem_name_is_checked(tmp_path, bad):
    with pytest.raises(ValueError):
        script(tmp_path, file_system=bad) if bad else ls.check_fs_name(bad)


def run_blocks(tmp_path, mount_exists):
    """Run the filesystem and venv blocks of the script on this machine: `uv`, `tar` targets and the mount are faked."""
    mount = tmp_path / "nfs" / "fb-test"
    if mount_exists:
        mount.mkdir(parents=True, exist_ok=True)
    s = script(tmp_path, file_system="fb-test").replace("/lambda/nfs/fb-test", str(mount)).replace("/opt", str(tmp_path / "opt"))
    start = s.index("MNT=")
    end = s.index("bt venv_done")
    body = s[start:end]
    fake = tmp_path / "bin"
    fake.mkdir(exist_ok=True)
    (fake / "uv").write_text("#!/bin/bash\nmkdir -p \"$4/bin\"; : > \"$4/bin/activate\"; printf '#!/bin/sh\\n' > \"$4/bin/python\"; "
                             "chmod +x \"$4/bin/python\"\n")
    (fake / "uv").chmod(0o755)
    pre = 'bt() { echo "BOOT_T $1"; }\nmkdir -p ' + str(tmp_path / "opt") + "\n"
    out = subprocess.run(["bash", "-c", pre + body + 'echo "HF=${HF_HOME:-unset}"'], capture_output=True, text=True,
                         env={**os.environ, "PATH": f"{fake}:{os.environ['PATH']}"})
    return out, mount


def test_missing_mount_falls_back_to_a_plain_venv(tmp_path):
    out, mount = run_blocks(tmp_path, mount_exists=False)
    assert out.returncode == 0, out.stderr
    assert "BOOT_T fs_missing" in out.stdout and "BOOT_T venv_built" in out.stdout and "HF=unset" in out.stdout
    assert not mount.exists()


def test_present_mount_sets_the_cache_and_builds_then_restores(tmp_path):
    out, mount = run_blocks(tmp_path, mount_exists=True)
    assert out.returncode == 0, out.stderr
    assert "BOOT_T fs_attached" in out.stdout and "BOOT_T venv_built" in out.stdout
    assert f"HF={mount}/interplab-cache/hf" in out.stdout
    # save a tar the way the script does, then a second boot restores it
    key = re.search(r"venv-([0-9a-f]{12})", script(tmp_path, file_system="fb-test")).group(1)
    tar = mount / "interplab-cache" / f"venv-{key}.tar"
    subprocess.run(["tar", "-cf", str(tar), "-C", str(tmp_path / "opt"), "venv"], check=True)
    out2, _ = run_blocks(tmp_path, mount_exists=True)
    assert "BOOT_T venv_restored" in out2.stdout and "venv_built" not in out2.stdout


def test_user_data_stays_under_the_limit_for_both_variants(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    (job / "blob.bin").write_bytes(os.urandom(500_000))
    for fs in (None, "fb-test"):
        s = ls.boot_script(str(job), "setup", ["run"], file_system=fs)
        assert len(s.encode()) < ls.USER_DATA_LIMIT


# ---- the launcher: filesystem names go to the API, in the filesystem's region only
def listing(regions):
    return {"gpu": {"instance_type": {"price_cents_per_hour": 329},
                    "regions_with_capacity_available": [{"name": r} for r in regions]}}


def launcher(tmp_path, **kw):
    job = tmp_path / "job"
    job.mkdir(exist_ok=True)
    return ls.Launcher(str(tmp_path / "state"), str(job), "", [], 30, ["gpu"], ssh_key="test-key", sleep=lambda _: None,
                       now=lambda: T0, **kw)


def fake_api(posts):
    def api(method, path, body=None, timeout=60):
        if method == "POST":
            posts.append(body)
            return {"data": {"instance_ids": ["i-1"]}}
        return {"data": []}
    return api


def test_default_launch_sends_no_filesystem(tmp_path, monkeypatch):
    posts = []
    monkeypatch.setattr(ls, "api", fake_api(posts))
    assert launcher(tmp_path).try_launch(listing(["us-west-3"]))
    assert posts[0]["file_system_names"] == [] and "/lambda/nfs" not in posts[0]["user_data"]


def test_filesystem_launch_goes_to_its_region_with_the_name(tmp_path, monkeypatch):
    posts = []
    monkeypatch.setattr(ls, "api", fake_api(posts))
    L = launcher(tmp_path, file_systems=["fb-test"], fs_region="us-west-3")
    assert L.try_launch(listing(["us-east-1", "us-west-3"]))
    assert posts[0]["region_name"] == "us-west-3" and posts[0]["file_system_names"] == ["fb-test"]
    assert "/lambda/nfs/fb-test" in posts[0]["user_data"]


def test_filesystem_never_launches_in_another_region(tmp_path, monkeypatch):
    posts = []
    monkeypatch.setattr(ls, "api", fake_api(posts))
    L = launcher(tmp_path, file_systems=["fb-test"], fs_region="us-west-3")
    assert L.try_launch(listing(["us-east-1"])) is False and posts == []


def test_filesystem_needs_a_region_and_at_most_one_name(tmp_path):
    with pytest.raises(ValueError):
        launcher(tmp_path, file_systems=["a"])
    with pytest.raises(ValueError):
        launcher(tmp_path, file_systems=["a", "b"], fs_region="us-west-3")


# ---- the controller stamps booting and first-ready times in the receipt
def test_ready_phases_cover_the_known_serving_phases():
    assert {"nm_serving", "shared_serving"} <= set(ls.READY_PHASES)


def test_session_stamps_booting_active_jupyter_and_first_ready(tmp_path, monkeypatch):
    import argparse
    clock = [T0]
    monkeypatch.setattr(ls.time, "time", lambda: clock[0])
    monkeypatch.setattr(ls.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    s = ls.Session(str(tmp_path / "state"))
    s.r = dict(name="n", instance_id="i-1", deadline_unix=T0 + 10_000, hourly_usd=3.29)
    s.save()
    seen = iter([{"status": "booting"}, {"status": "booting"}, {"status": "active"}] + [{"status": "active"}] * 20)
    s.find = lambda: next(seen)
    phases = iter(["boot", "setup", "shared_serving", "all_done"])
    monkeypatch.setattr(ls, "jupyter", lambda inst: ("http://h", {}))
    monkeypatch.setattr(ls, "http", lambda *a, **k: {})
    monkeypatch.setattr(ls, "jget", lambda j, rel, binary=False, timeout=300: json.dumps({"phase": next(phases)}))
    monkeypatch.setattr(ls, "jlist", lambda j, sub="": [])
    s.terminate = lambda why: None
    args = argparse.Namespace(upload=[], upload_binary=[], endpoint_wait=900, done_phase="all_done", fail_phase=[],
                              stop_on_error=False, fetch=[], state=str(tmp_path / "state"))
    ls.run_session(s, args)
    r = s.r
    assert r["booting_unix"] == T0 and r["active_unix"] == T0 + 40 and r["jupyter_unix"] == r["active_unix"]
    assert r["first_ready_unix"] == r["phases"][2][1] and r["phases"][2][0] == "shared_serving"
