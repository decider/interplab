"""The sandbox side of the handshake and the pre-launch check (studygate/infra/gpu_session.py)."""
import json
import os
import time

import pytest

from studygate.host import nm_orders
from studygate.infra import gpu_session
from studygate.smoke import common

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "transport_echo", "nm_echo.py")
HOST = [os.path.join(common.HOST_DIR, f)                       # nm_config imports nm_ids (one model_key)
        for f in ("nm_job.py", "nm_config.py", "nm_orders.py", "nm_ids.py")]


def public(repo, rev, kind):
    return dict(gated=False, private=False, sha=rev)


def setup(tmp_path):
    cfg = common.smoke_config({"job.handler_modules": ["nm_echo"], "job.poll_seconds": 0.05})
    job = str(tmp_path / "job")
    common.build_job_dir(job, cfg, "gpu_phase-20261106T000000-abcd", files=HOST + [FIX],
                         job_extra=dict(deadline_unix=time.time() + 3600))
    host = common.LocalHost(job)
    host.mark_uploaded(os.listdir(job))
    return cfg, host, gpu_session.Handshake(host, str(tmp_path / "phase"))


def test_handshake_new_files_only_and_verified_results(tmp_path):
    """Acceptance: the handshake uploads only new files, reads orders only after the end marker (host side), and
    indexes every result with sha256."""
    cfg, host, hs = setup(tmp_path)
    host.start()
    n = hs.next_orders_number()
    assert n == 1
    orders = nm_orders.make_orders(n, [("echo", {"i": 1}), ("parts", {"n": 2})], cfg.hash)
    hs.orders_text(n, orders)
    assert hs.send_orders(n) is True
    assert hs.send_orders(n) is False          # a resumed sandbox does not send it twice
    t0 = time.time()
    got = []
    while not got and time.time() - t0 < 60:
        got = hs.poll()
        time.sleep(0.05)
    (m, doc), = got
    assert m == 1 and len(doc["results"]) == 4
    for r in doc["results"]:
        p = hs.result_path(r["name"])
        assert nm_orders.sha256_file(p) == r["sha256"] and os.path.getsize(p) == r["bytes"]
    assert hs.poll() == []                     # each index is taken once
    # a second handshake object (a restarted sandbox) keeps the numbering and what was taken
    hs2 = gpu_session.Handshake(host, hs.dir)
    assert hs2.next_orders_number() == 2 and hs2.poll() == []
    hs2.send_stop()
    assert host.wait(timeout=60) == 0
    assert not host.replaced()
    assert {p["name"] for p in host.puts} == {"orders_0001.jsonl", "stop_0001.txt"}
    # the host's own files can never be replaced through the transport
    with pytest.raises(common.HostRefused):
        host.jput("nm_echo_0001-1.json", "{}")
    with pytest.raises(RuntimeError, match="not ours"):
        hs2.put_new("nm_index_0001.json", "{}")


def test_a_kill_around_the_put_never_orphans_our_own_file(tmp_path):
    """The sandbox records what it sends before the put: killed right after the put (found by smoke_t5), the
    resumed sandbox sees its own file on the host; killed before it, the resumed sandbox sends it."""
    cfg, host, hs = setup(tmp_path)

    class Killed(Exception):
        pass

    real = host.jput

    def put_then_die(name, data):
        real(name, data)
        raise Killed

    host.jput = put_then_die
    orders = nm_orders.make_orders(1, [("echo", {"i": 1})], cfg.hash)
    hs.orders_text(1, orders)
    with pytest.raises(Killed):
        hs.send_orders(1)
    host.jput = real
    assert gpu_session.Handshake(host, hs.dir).send_orders(1) is False   # ours: nothing to do, nothing refused

    def die_first(name, data):
        raise Killed

    host.jput = die_first
    hs.orders_text(2, nm_orders.make_orders(2, [("echo", {"i": 2})], cfg.hash))
    with pytest.raises(Killed):
        hs.send_orders(2)
    host.jput = real
    assert gpu_session.Handshake(host, hs.dir).send_orders(2) is True    # never arrived: sent now
    assert [p["name"] for p in host.puts] == ["orders_0001.jsonl", "orders_0002.jsonl"]


def test_corrupt_result_is_refetched_then_refused(tmp_path):
    cfg, host, hs = setup(tmp_path)
    host.start()
    hs.orders_text(1, nm_orders.make_orders(1, [("echo", {})], cfg.hash))
    hs.send_orders(1)
    t0 = time.time()
    while not os.path.exists(os.path.join(host.dir, "nm_index_0001.json")) and time.time() - t0 < 60:
        time.sleep(0.05)
    hs.send_stop()
    host.wait(timeout=60)
    with open(os.path.join(host.dir, "nm_echo_0001-1.json"), "a") as fh:   # damage the host copy
        fh.write(" ")
    with pytest.raises(RuntimeError, match="sha256"):
        hs.poll()


def test_prelaunch_check_refuses_keys_kit_imports_and_bad_repos(tmp_path):
    """Acceptance: the pre-launch check refuses a job dir with a key pattern, a host file that imports the kit, or a
    gated or unpinned repo."""
    cfg = common.smoke_config()
    spec, files = gpu_session.prepare_job_files(str(tmp_path / "prep"), cfg, "gpu_phase-x", common.host_files(), 60)
    job = gpu_session.preview_job_dir(str(tmp_path / "prep"), spec, files)
    assert gpu_session.prelaunch_check(job, cfg, repo_info=public, env={}) == []

    def bad(name, text, **kw):
        with open(os.path.join(job, name), "w") as fh:
            fh.write(text)
        probs = gpu_session.prelaunch_check(job, cfg, repo_info=public, **kw)
        os.remove(os.path.join(job, name))
        return probs

    assert any("key pattern" in p for p in bad("notes.txt", "token hf_" + "a" * 34 + "\n", env={}))
    fake_key = "sk-" + "ant-" + "api03-" + "x" * 20   # built at run time, so no file in the repo holds one
    assert any("key pattern" in p for p in bad("x.json", '{"k": "%s"}' % fake_key, env={}))
    assert any("value of LAMBDA_CLOUD_API" in p
               for p in bad("y.txt", "secret-lambda-value-123", env={"LAMBDA_CLOUD_API": "secret-lambda-value-123"}))
    assert any("imports studygate" in p for p in bad("nm_bad.py", "import studygate.core.launch\n", env={}))
    assert any("imports from studygate" in p for p in bad("nm_bad2.py", "from studygate.infra import hf_store\n", env={}))
    assert any("names key variable HF_TOKEN" in p
               for p in bad("nm_bad3.py", "import os\nt = os.environ.get('HF_TOKEN')\n", env={}))
    gated = lambda repo, rev, kind: dict(gated="auto", private=False, sha=rev)   # noqa: E731
    assert any("gated" in p for p in gpu_session.prelaunch_check(job, cfg, repo_info=gated, env={}))
    unpinned = common.smoke_config({"host.repos": [{"repo": common.TINY["repo"], "revision": "main"}]})
    probs = gpu_session.prelaunch_check(job, unpinned, repo_info=public, env={})
    assert any("not pinned" in p for p in probs)
    big = tmp_path / "prep" / "job_preview" / "inputs.bin"
    big.write_bytes(os.urandom(700_000))   # incompressible: about 930 KB once base64-encoded in the boot script
    assert any("user data" in p for p in gpu_session.prelaunch_check(job, cfg, repo_info=public, env={}))


def test_launch_command_shape():
    cfg = common.smoke_config()
    cmd = gpu_session.launch_command("spec.json", "runs/job_a", ["nm_job.py", "host_config.json"], cfg, 180,
                                     upload_binary=["ckpt.npz"])
    s = " ".join(cmd)
    assert "--run python nm_job.py serve --run python runner.py finish" in s
    assert "--max-minutes 180" in s and "--upload-binary ckpt.npz" in s
    fetch = [cmd[i + 1] for i, x in enumerate(cmd) if x == "--fetch"]
    assert fetch == list(nm_orders.FETCH) and "nm_*" not in fetch and not any(f.endswith(".py") for f in fetch)
    setup = gpu_session.setup_command(cfg)   # the host --setup installs exactly pins.host_packages
    assert setup in cmd and all(f'"{p}"' in setup for p in cfg["pins.host_packages"])
    assert '"torch==2.8.0"' in setup and '"transformers==5.22.1"' in setup
    assert json.loads(json.dumps(cmd)) == cmd
