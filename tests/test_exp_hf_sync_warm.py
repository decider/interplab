"""``run`` HF sync and eviction, the pre-launch disk check, and ``--keep-warm`` (interplab/exp/hf_sync.py, compute.WarmHost).

Toy hosts and a fake HF store (a folder): no GPU, no network, no money. The warm host is a fake with the
``SharedHost`` methods the keep-warm code uses; the real shared host is tested in test_shared_host.py.
"""
import json
import os
import threading
import time

import numpy as np
import pytest

from interplab.common import io as cio
from interplab.exp import cli as exp_cli
from interplab.exp import compute as CP
from interplab.exp import hf_sync as H
from interplab.exp.records import RawStore, Study
from interplab.exp.spec import SpecError, spec_hash
from test_exp_framework import POOL_STUDY, exp_for, gpu_doc, make_study, pool_compute, quiet, toy_op  # noqa: F401
from test_gpu_pool import no_leftover_hosts  # noqa: F401  (autouse)


class FakeHF:
    """The HF dataset as a folder. ``fail`` uploads raise that many times first; ``lose`` unlists files (verify fails)."""

    def __init__(self, root, fail=0):
        self.root, self.fail, self.lose = str(root), fail, set()
        self.commits = []
        self.lock = threading.Lock()

    def upload(self, pairs, message):
        with self.lock:
            if self.fail > 0:
                self.fail -= 1
                raise OSError("connection reset (HF_TOKEN=hf_secret_value)")
            for src, dst in pairs:
                p = os.path.join(self.root, dst)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(src, "rb") as a, open(p, "wb") as b:
                    b.write(a.read())
            self.commits.append([d for _, d in pairs])
            return f"commit{len(self.commits)}"

    def list(self, prefix):
        out = {}
        base = os.path.join(self.root, prefix)
        for d, _, fs in os.walk(base):
            for f in fs:
                p = os.path.join(d, f)
                rel = os.path.relpath(p, self.root)
                if rel not in self.lose:
                    out[rel] = os.path.getsize(p)
        return out

    def download(self, path, dest):
        with open(os.path.join(self.root, path), "rb") as a, open(dest, "wb") as b:
            b.write(a.read())
        return dest


def put_unit(raw, uid, mb=0.2):
    raw.write_result(uid, dict(status="ok", unit_id=uid), dict(x=np.zeros(int(mb * 1e6 / 8))))


def wait_for(fn, t=10.0):
    end = time.time() + t
    while time.time() < end:
        if fn():
            return True
        time.sleep(0.02)
    return False


# ------------------------------------------------------------------------------------------------ hf sync
def test_uploads_batch_every_n_units_and_writes_the_manifest(tmp_path):
    raw, hf = RawStore(str(tmp_path / "raw")), FakeHF(tmp_path / "hf")
    s = H.HfSync(raw.root, "studies/x", every=3, io=hf, log=quiet, retry_s=0.05).start()
    for i in range(6):
        put_unit(raw, f"u{i:03d}")
        s.notify(f"u{i:03d}")
    assert wait_for(lambda: len(hf.commits) >= 2 or s.summary()["uploaded"] >= 12)
    put_unit(raw, "u006")
    s.notify("u006")          # under N: it waits for kick (the wave's end) or close
    out = s.close()
    m = cio.read_json(H.manifest_path(raw.root))
    assert out["pending_units"] == 0 and out["uploaded"] == 14 and len(m["files"]) == 14   # 7 units x (json + npz)
    assert all(f["verified"] and len(f["sha256"]) == 64 for f in m["files"].values())
    assert "studies/x/results/u006/" + os.listdir(raw.path("results", "u006"))[0] in hf.list("studies/x/results")
    assert max(len(c) for c in hf.commits) <= 6 + 6     # batches, not one commit per unit


def test_is_temp_catches_a_writer_tag_after_the_suffix():
    assert H.is_temp("x.npz.tmp.2605") and H.is_temp("a/x.npz.part") and H.is_temp("x.hfpart.7")
    assert not H.is_temp("x.npz") and not H.is_temp("tmp.json") and not H.is_temp("x.tmpl")


def test_a_unit_with_a_live_temp_file_waits_then_uploads_the_real_file(tmp_path):
    """A past run: the host's ``x.npz.tmp.<pid>`` was uploaded (0 bytes) and the real npz never was."""
    raw, hf = RawStore(str(tmp_path / "raw")), FakeHF(tmp_path / "hf")
    put_unit(raw, "u000")
    d = raw.path("results", "u000")
    npz = [n for n in os.listdir(d) if n.endswith(".npz")][0]
    os.rename(os.path.join(d, npz), os.path.join(d, npz + ".tmp.2605"))     # still being renamed into place
    s = H.HfSync(raw.root, "p", every=1, io=hf, log=quiet, retry_s=0.05).start()
    s.notify("u000")
    time.sleep(0.3)
    assert hf.commits == [] and s.summary()["pending_units"] == 1           # nothing sent while the writer is busy
    os.rename(os.path.join(d, npz + ".tmp.2605"), os.path.join(d, npz))
    assert wait_for(lambda: s.summary()["pending_units"] == 0)
    s.close()
    sent = [x for c in hf.commits for x in c]
    assert any(x.endswith(npz) for x in sent) and not any(".tmp" in x for x in sent)


def test_a_stale_temp_file_does_not_hold_the_unit_forever(tmp_path):
    raw, hf = RawStore(str(tmp_path / "raw")), FakeHF(tmp_path / "hf")
    put_unit(raw, "u000")
    left = raw.path("results", "u000", "old.npz.tmp.99")
    open(left, "wb").close()
    os.utime(left, (time.time() - 2 * H.STALE_SCRATCH_S,) * 2)              # a killed writer left it
    s = H.HfSync(raw.root, "p", every=1, io=hf, log=quiet, retry_s=0.05).start()
    s.notify("u000")
    assert wait_for(lambda: s.summary()["pending_units"] == 0)
    s.close()
    assert not any(".tmp" in x for c in hf.commits for x in c)


def test_a_failed_upload_is_retried_never_fatal_and_never_prints_the_token(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret_value")
    raw, hf, said = RawStore(str(tmp_path / "raw")), FakeHF(tmp_path / "hf", fail=2), []
    s = H.HfSync(raw.root, "p", every=1, evict=True, io=hf, log=said.append, retry_s=0.05).start()
    put_unit(raw, "u000")
    s.notify("u000")
    out = s.close()
    assert out["pending_units"] == 0 and out["failures"] == 2 and out["evicted"] == 1
    assert any("upload failed" in m for m in said) and not any("hf_secret_value" in m for m in said)
    assert "<token>" in (cio.read_json(H.manifest_path(raw.root)).get("last_error") or "<token>")


def test_unverified_uploads_are_never_evicted(tmp_path):
    raw, hf = RawStore(str(tmp_path / "raw")), FakeHF(tmp_path / "hf")
    put_unit(raw, "u000")
    npz = [f for f in os.listdir(raw.path("results", "u000")) if f.endswith(".npz")][0]
    hf.lose.add(f"p/results/u000/{npz}")                  # uploaded but not listed: verification fails
    s = H.HfSync(raw.root, "p", every=1, evict=True, io=hf, log=quiet, retry_s=0.05).start()
    out = s.close(timeout=0.5)
    assert out["pending_units"] == 1 and out["evicted"] == 0
    assert os.path.exists(raw.path("results", "u000", npz))


def test_eviction_keeps_json_and_capture_is_fetched_back_with_a_sha_check(tmp_path):
    raw, hf = RawStore(str(tmp_path / "raw")), FakeHF(tmp_path / "hf")
    put_unit(raw, "u000")
    before = raw.capture("u000")["x"].copy()
    s = H.HfSync(raw.root, "p", every=1, evict=True, io=hf, log=quiet).start()
    s.notify("u000")
    out = s.close()
    d = raw.path("results", "u000")
    assert out["evicted"] == 1 and sorted(os.listdir(d)) == [f for f in os.listdir(d) if f.endswith(".json")]
    assert raw.result("u000")["status"] == "ok"           # the json stays: health checks and analysis read it offline
    raw.hf_io = hf
    got = raw.capture("u000")["x"]                         # fetched on demand, into the cache, never into results/
    assert np.array_equal(got, before) and not [f for f in os.listdir(d) if f.endswith(".npz")]
    assert H.read_manifest(raw.root)["files"][f"results/u000/{[f for f in os.listdir(os.path.join(raw.root, H.CACHE_DIR, 'results/u000'))][0]}"]["evicted"]
    H.trim_cache(raw.root, 0)
    # a corrupted copy on HF is refused and leaves nothing behind
    hp = os.path.join(hf.root, "p/results/u000", [f for f in os.listdir(os.path.join(hf.root, "p/results/u000")) if f.endswith(".npz")][0])
    open(hp, "ab").write(b"x")
    with pytest.raises(RuntimeError, match="sha256"):
        raw.capture("u000")
    assert not [f for f in os.listdir(d) if f.endswith((".npz", ".hfpart"))] and H.cache_bytes(raw.root) == 0


def test_study_load_reads_an_evicted_capture_offline_first(tmp_path):
    raw, hf = RawStore(str(tmp_path / "raw")), FakeHF(tmp_path / "hf")
    put_unit(raw, "u000")
    assert raw.capture("u000") is not None and H.read_manifest(raw.root) is None   # local file: no manifest, no network
    assert RawStore(str(tmp_path / "nowhere")).capture("u404") is None             # not listed: None, as before


def test_run_syncs_per_wave_and_the_manifest_lands_in_the_run_dir(tmp_path, toy_op):
    doc = gpu_doc(ops=[dict(name="t", op="toy")], health=[dict(metric="error_share", max=0.5)])
    sp = make_study(tmp_path, doc, POOL_STUDY)
    exp, hf = exp_for(tmp_path, sp), FakeHF(tmp_path / "hf")
    exp.record.write_smoke_receipt(dict(spec_hash=spec_hash(exp.spec), code_hash=exp.code_hash(), passed=True))
    exp.hf_sync_cfg = dict(prefix="studies/demo", every=100, evict=True, io=hf)
    comp, _ = pool_compute(tmp_path, 1, [0.0])
    out = exp.run(comp)
    assert out["done"] == 12 and out["hf_sync"]["pending_units"] == 0 and out["hf_sync"]["uploaded"] == 12
    assert len(hf.commits) >= 2                            # every=100 never fires: the two wave ends did
    assert os.path.exists(H.manifest_path(exp.raw.root))


# ------------------------------------------------------------------------------------------------ defaults (cli)
class A:
    def __init__(self, **kw):
        self.__dict__.update(dict(backend="lambda", hf_sync=None, no_hf_sync=False, keep_local=False, hf_sync_every=20), **kw)


def test_hf_sync_is_off_by_default_on_every_backend_and_on_only_with_a_prefix(tmp_path, monkeypatch):
    class S:
        id = "demo"
    monkeypatch.setenv("INTERPLAB_SETTINGS", str(tmp_path / "none.json"))
    env = dict(HF_TOKEN="t", INTERPLAB_HF_DATASET="someone/results")
    for backend in ("lambda", "pool-local", "local"):               # nothing is uploaded unless --hf-sync PREFIX is given
        assert exp_cli.hf_sync_cfg(A(backend=backend), S, env, quiet) is None
    assert exp_cli.hf_sync_cfg(A(no_hf_sync=True, hf_sync="x/y"), S, env, quiet) is None     # the old flag still wins
    c = exp_cli.hf_sync_cfg(A(hf_sync="studies/demo"), S, env, quiet)
    assert c == dict(prefix="studies/demo", every=20, evict=True)
    assert exp_cli.hf_sync_cfg(A(hf_sync="x/y", keep_local=True), S, env, quiet)["evict"] is False
    assert exp_cli.hf_sync_cfg(A(hf_sync="x/y/", backend="pool-local"), S, env, quiet)["prefix"] == "x/y"
    # the user's folder setting no longer builds a default prefix: --hf-sync names the whole prefix
    env2 = dict(env, INTERPLAB_HF_PREFIX="project-a/studies")
    assert exp_cli.hf_sync_cfg(A(), S, env2, quiet) is None
    assert exp_cli.hf_sync_cfg(A(hf_sync="x/y"), S, env2, quiet)["prefix"] == "x/y"


def test_the_dataset_setting_from_settings_json_is_still_needed_when_sync_is_asked_for(tmp_path, monkeypatch):
    class S:
        id = "demo"
    (tmp_path / "settings.json").write_text(json.dumps({"hf_dataset": "someone/results"}))
    monkeypatch.setenv("INTERPLAB_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.delenv("INTERPLAB_HF_DATASET", raising=False)
    assert exp_cli.hf_sync_cfg(A(), S, dict(HF_TOKEN="t"), quiet) is None          # a dataset alone starts nothing
    assert exp_cli.hf_sync_cfg(A(hf_sync="studies/demo"), S, dict(HF_TOKEN="t"), quiet)["prefix"] == "studies/demo"


def test_no_token_or_no_dataset_warns_once_when_sync_was_asked_for_and_runs_with_sync_off(tmp_path, monkeypatch):
    class S:
        id = "demo"
    monkeypatch.setenv("INTERPLAB_SETTINGS", str(tmp_path / "none.json"))
    said = []
    assert exp_cli.hf_sync_cfg(A(), S, {}, said.append) is None and said == []       # not asked for: no warning either
    assert exp_cli.hf_sync_cfg(A(hf_sync="p"), S, {}, said.append) is None
    assert len(said) == 1 and "HF_TOKEN" in said[0] and "hf_dataset" in said[0]
    said.clear()   # a token but no dataset: the warning names the dataset only, and never prints the token
    assert exp_cli.hf_sync_cfg(A(hf_sync="p"), S, dict(HF_TOKEN="hf_secret_value_123"), said.append) is None
    assert len(said) == 1 and "hf_dataset" in said[0] and "HF_TOKEN" not in said[0] and "secret_value" not in said[0]
    said.clear()   # a dataset but no token
    assert exp_cli.hf_sync_cfg(A(hf_sync="p"), S, dict(INTERPLAB_HF_DATASET="someone/results"), said.append) is None
    assert len(said) == 1 and "HF_TOKEN" in said[0] and "hf_dataset" not in said[0]


# ------------------------------------------------------------------------------------------------ disk check
def test_disk_problem_refuses_below_estimate_plus_two_gb_unless_eviction_covers_it():
    GB = 1024 ** 3
    msg = H.disk_problem(4 * GB, 52, 52.0)                  # 52 x 52 MB = 2.6 GB + 2 GB margin > 4 GB
    assert msg and "not enough free disk" in msg and "--hf-sync" in msg
    assert H.disk_problem(8 * GB, 52, 52.0) is None
    assert H.disk_problem(4 * GB, 52, 52.0, 0.01, evict=True, every=20) is None     # two batches (2.0 GB) + margin fit
    msg = H.disk_problem(2.5 * GB, 52, 52.0, 0.01, evict=True, every=20)
    assert msg and "Even with eviction" in msg and "--hf-evict" not in msg
    assert H.disk_problem(GB, None, None) is None            # no estimate: skipped (the caller warns)
    assert H.disk_problem(GB, 1, 1.0, total_mb=10_000) is not None   # a study hook's total wins


def test_run_refuses_to_launch_on_a_full_disk_and_names_the_numbers(tmp_path, toy_op):
    doc = gpu_doc(ops=[dict(name="t", op="toy")], health=[dict(metric="error_share", max=0.5)],
                  waves=dict(max_units=52))
    sp = make_study(tmp_path, doc, POOL_STUDY)
    exp = exp_for(tmp_path, sp)
    exp.record.write_smoke_receipt(dict(spec_hash=spec_hash(exp.spec), code_hash=exp.code_hash(), passed=True, unit_mb=52.0, unit_json_mb=0.01))
    exp.disk_free_bytes = lambda: 3 * 1024 ** 3
    comp, launches = pool_compute(tmp_path, 1, [0.0])
    with pytest.raises(SpecError) as e:
        exp.run(comp)
    assert "not enough free disk" in str(e.value.problems[0]) and not launches and not os.path.exists(exp.raw.path("waves"))
    exp.hf_sync_cfg = dict(prefix="p", every=20, evict=True, io=FakeHF(tmp_path / "hf"))
    assert exp.disk_problems() != []                         # two batches of npz do not fit in 3 GB either
    exp.disk_free_bytes = lambda: 5 * 1024 ** 3
    assert exp.disk_problems() == []                         # eviction covers it (without it 5 GB < 4.7 GB + ... see below)


# ------------------------------------------------------------------------------------------------ keep-warm
@pytest.fixture(autouse=True)
def warm_registry(tmp_path, monkeypatch):
    """Every test gets its own warm registry; none touches runs/exp."""
    p = str(tmp_path / "WARM_REGISTRY.json")
    monkeypatch.setenv("INTERPLAB_EXP_WARM_REGISTRY", p)
    return p


class FakeSharedHost:
    """What ``WarmHost`` and ``release_warm`` use of ``SharedHost``; one shared state per directory."""
    STATE = {}

    def __init__(self, dir, log=print, **kw):
        self.dir = dir
        self.st = FakeSharedHost.STATE.setdefault(dir, dict(status=None, starts=0, closes=0, left_s=3600.0, idle=None))

    def state(self):
        return dict(status=self.st["status"])

    def is_open(self):
        return self.st["status"] == "open"

    def alive(self):
        return self.is_open()

    def start(self, kind, cfg, max_minutes, reserved_usd, hourly_usd, **kw):
        self.st.update(status="open", starts=self.st["starts"] + 1, idle=kw["idle_minutes"], kind=kind)
        os.makedirs(self.dir, exist_ok=True)
        open(os.path.join(self.dir, "host.json"), "w").write("{}")      # the registry checks that a host record exists

    def info(self):
        return dict(instance_id="i-fake")

    def queue(self):
        return list(self.st.get("queue") or [])

    def time_left_s(self):
        return self.st["left_s"]

    def deadline_unix(self):
        return time.time() + self.st["left_s"] + 300

    def hourly_usd(self):
        return 3.0

    def lambda_receipt(self):
        return {}

    def close(self, timeout=0):
        self.st.update(status="closed", closes=self.st["closes"] + 1)


def warm_run(tmp_path, keep=30.0, cancel=False, left_s=3600.0, name="warm"):
    doc = gpu_doc(ops=[dict(name="t", op="toy")], health=[dict(metric="error_share", max=0.5)])
    sp = make_study(tmp_path, doc, POOL_STUDY, sid=name)
    exp = exp_for(tmp_path, sp)
    exp.record.write_smoke_receipt(dict(spec_hash=spec_hash(exp.spec), code_hash=exp.code_hash(), passed=True))
    exp.keep_warm_minutes = keep
    comp, launches = pool_compute(tmp_path, 1, [0.0])
    d = str(tmp_path / name / "warm_host")
    FakeSharedHost.STATE.pop(d, None)
    FakeSharedHost.STATE.setdefault(d, dict(status=None, starts=0, closes=0, left_s=left_s, idle=None))
    comp.warm = CP.WarmHost(d, "local", comp.cfg, comp.kw, keep, log=quiet, host_factory=FakeSharedHost)
    if cancel:
        exp.eval_cost = lambda raw=None: 99.0      # spend passes cap_usd at the first result
    return exp, comp, FakeSharedHost.STATE[d], d


def test_keep_warm_holds_the_host_after_a_normal_end_and_the_receipt_records_it(tmp_path, toy_op):
    exp, comp, st, d = warm_run(tmp_path)
    out = exp.run(comp)
    assert out["cancelled"] is None and st["starts"] == 1 and st["status"] == "open" and st["closes"] == 0
    assert st["idle"] == 30.0                                    # the host's own idle stop is the hold
    w = out["summary"]["warm"]
    assert w["minutes"] == 30.0 and w["worst_hold_usd"] == pytest.approx(1.5) and w["dir"] == d
    assert cio.read_json(exp.raw.path("WARM.json"))["until"] == w["until"]
    assert cio.read_json(exp.raw.path("pool_receipt.json"))["warm"]["minutes"] == 30.0


def test_keep_warm_is_capped_at_the_time_left_and_skipped_when_too_little(tmp_path, toy_op):
    exp, comp, st, d = warm_run(tmp_path, keep=30.0, left_s=600.0)          # 10 min left on the host
    out = exp.run(comp)
    assert out["summary"]["warm"]["minutes"] == pytest.approx(10.0, abs=0.1)
    exp, comp, st, d = warm_run(tmp_path, keep=30.0, left_s=60.0, name="warm2")
    out = exp.run(comp)
    assert out["summary"]["warm"]["kept"] is False and st["status"] == "closed"        # under 2 min: closed at once
    assert "too little time" in out["summary"]["warm"]["closed_because"]


def test_keep_warm_release_closes_the_host_and_records_held_minutes_and_cost(tmp_path, toy_op):
    exp, comp, st, d = warm_run(tmp_path)
    exp.run(comp)
    doc = CP.release_warm(exp.raw.root, log=quiet, host_factory=FakeSharedHost, now=lambda: time.time() + 600)
    assert st["status"] == "closed" and st["closes"] == 1
    assert doc["held_minutes"] == pytest.approx(10.0, abs=0.5) and doc["hold_usd"] == pytest.approx(0.5, abs=0.05)
    assert cio.read_json(exp.raw.path("pool_receipt.json"))["warm"]["hold_usd"] == doc["hold_usd"]
    assert CP.release_warm(str(tmp_path / "none"), log=quiet) is None


def test_keep_warm_is_not_applied_on_a_cost_cap_stop(tmp_path, toy_op):
    exp, comp, st, d = warm_run(tmp_path, cancel=True)
    out = exp.run(comp)
    assert out["cancelled"].startswith("spend ") and st["status"] == "closed" and st["closes"] == 1
    assert out["summary"]["warm"]["kept"] is False and out["summary"]["warm"]["closed_because"].startswith("cost cap")
    assert not os.path.exists(exp.raw.path("WARM.json"))
    assert cio.read_json(exp.raw.path("pool_receipt.json"))["warm"]["closed_because"].startswith("cost cap")


def test_keep_warm_holds_the_host_after_a_health_failure(tmp_path, toy_op):
    exp, comp, st, d = warm_run(tmp_path)
    exp.spec = exp.spec          # a failing check: any error share above max cancels
    exp.check_health = lambda data: "health check failed: forced"
    out = exp.run(comp)
    w = out["summary"]["warm"]
    assert out["cancelled"] and st["status"] == "open" and st["closes"] == 0       # a study failure: the boot is kept
    assert w["kept"] is True and w["kept_after"] == "study_failure" and w["closed_because"] is None
    assert cio.read_json(exp.raw.path("pool_receipt.json"))["warm"]["kept_after"] == "study_failure"


def test_a_second_study_attaches_to_the_warm_host_by_dir_or_by_the_first_studys_spec(tmp_path, toy_op, monkeypatch):
    mp = monkeypatch
    exp, comp, st, d = warm_run(tmp_path)
    exp.run(comp)
    spec1 = exp.spec_path if os.path.exists(str(exp.spec_path)) else os.path.join(exp.record.folder, "study.json")
    exp.raw.root                                                     # the raw store of study 1 holds WARM.json
    assert cio.read_json(exp.raw.path("WARM.json"))["dir"] == d
    # `--shared-host <study 1 study.json>` resolves to the warm dir (the raw store is found like `run` finds it)
    mp.setattr(exp_cli, "load_experiment", lambda path: exp)
    assert exp_cli._shared_dir(spec1) == d
    assert exp_cli._shared_dir("runs/shared_h1") == "runs/shared_h1"
    # study 2 attaches: make_compute builds a slot backend on that dir and starts nothing
    doc2 = gpu_doc(id="demo2", ops=[dict(name="t", op="toy")])
    sp2 = make_study(tmp_path, doc2, POOL_STUDY, sid="second")
    e2 = exp_for(tmp_path, sp2)
    c2 = CP.make_compute(e2.spec, "pool-local", e2.raw, cfg=comp.cfg, max_gpus=1, shared_host=d, log=quiet)
    assert isinstance(c2, CP.PoolCompute) and c2.warm is None
    b = c2.factory("w01")
    assert b.name == "shared" and os.path.abspath(b.host.dir) == os.path.abspath(d)
    assert st["starts"] == 1 and st["status"] == "open"              # nothing launched or closed by attaching


def test_keep_warm_flag_rules():
    from interplab.exp.spec import load_spec  # noqa: F401
    doc = gpu_doc()
    from interplab.exp.spec import parse
    spec = parse(doc)[0]
    with pytest.raises(SystemExit, match="keep-warm"):
        CP.make_compute(spec, "local", None, keep_warm=10)
    with pytest.raises(SystemExit, match="keep-warm"):
        CP.make_compute(spec, "pool-local", None, keep_warm=10, shared_host="d")
    with pytest.raises(SystemExit, match="max-gpus 1"):
        CP.make_compute(spec, "pool-local", type("R", (), dict(root="/tmp/x"))(), keep_warm=10, max_gpus=2)


# ------------------------------------------------------------------------------------------------ bounded reads, evict-now
def synced_store(tmp_path, n=6, mb=0.2, evict=True):
    """A store of ``n`` units uploaded to the fake HF dataset; npz evicted when ``evict``."""
    raw, hf = RawStore(str(tmp_path / "raw")), FakeHF(tmp_path / "hf")
    for i in range(n):
        put_unit(raw, f"u{i:03d}", mb)
    s = H.HfSync(raw.root, "p", every=100, evict=evict, io=hf, log=quiet, retry_s=0.05).start()
    for i in range(n):
        s.notify(f"u{i:03d}")
    assert s.close()["pending_units"] == 0
    raw.hf_io = hf
    return raw, hf


def npz_on_disk(raw):
    return [os.path.join(d, f) for d, _, fs in os.walk(raw.root) for f in fs if f.endswith(".npz")]


def test_reading_every_capture_twice_keeps_the_disk_under_the_bound_and_results_equal(tmp_path):
    raw, hf = synced_store(tmp_path, n=6, mb=0.2)
    raw.capture_mb = 0.5                                   # room for two files of 0.2 MB, not six
    peak = 0
    runs = []
    for _ in range(2):
        got = {}
        for i in range(6):
            got[f"u{i:03d}"] = raw.capture(f"u{i:03d}")["x"].copy()
            peak = max(peak, H.cache_bytes(raw.root))
        runs.append(got)
    assert all(np.array_equal(runs[0][k], runs[1][k]) and runs[0][k].size for k in runs[0])
    assert peak <= 0.5e6 + 1                               # after each read the cache is within the bound
    assert H.cache_bytes(raw.root) <= 0.5e6 and not npz_on_disk_results(raw)
    assert all(e["evicted"] for e in H.read_manifest(raw.root)["files"].values() if e["size"] > 1000)


def npz_on_disk_results(raw):
    return [p for p in npz_on_disk(raw) if f"{os.sep}{H.CACHE_DIR}{os.sep}" not in p]


def test_a_local_file_never_touches_the_network_or_the_cache(tmp_path):
    raw, hf = synced_store(tmp_path, n=2, evict=False)
    raw.hf_io = None                                       # the real HF call would fail offline
    assert raw.capture("u000") is not None and not os.path.exists(raw.path(H.CACHE_DIR))


def test_study_captures_with_a_low_disk_drops_each_file_after_use_and_logs_once(tmp_path, monkeypatch):
    from interplab.exp.records import Record, StudyData
    raw, hf = synced_store(tmp_path, n=4)
    os.makedirs(raw.path("waves"), exist_ok=True)
    raw.write_wave(0, [dict(unit_id=f"u{i:03d}", op="t") for i in range(4)])
    monkeypatch.setattr(H, "free_bytes", lambda p: 3.0e9)  # free minus the fetch estimate is under 3 GB
    said = []
    raw.log = said.append
    data = StudyData(Record(str(tmp_path / "rec")), raw)
    out = data.captures()
    assert len(out) == 4 and H.cache_bytes(raw.root) == 0
    assert len([m for m in said if "bounded path" in m]) == 1
    assert H.evicted_bytes(raw.root) > 0


def test_evict_now_frees_exactly_the_verified_files_and_fixes_the_flags(tmp_path):
    raw, hf = synced_store(tmp_path, n=4, evict=False)
    # a fetched-back file: the manifest says evicted but the file is local (stale flag), one is edited, one is new
    m = H.read_manifest(raw.root)
    rels = sorted(m["files"])
    npz = [r for r in rels if r.endswith(".npz")]
    m["files"][npz[0]]["evicted"] = True                   # stale: file is on disk
    cio.write_json(H.manifest_path(raw.root), m)
    edited = raw.path(npz[1])
    with open(edited, "ab") as fh:
        fh.write(b"edit")                                  # size and sha no longer match
    new = raw.path("results", "u003", "extra.npz")
    open(new, "wb").write(b"unlisted")                     # not in the manifest
    sizes = {r: m["files"][r]["size"] for r in (npz[0], npz[2], npz[3])}
    out = H.evict_now(raw.root, quiet)
    assert out["evicted"] == 3 and out["bytes_freed"] == sum(sizes.values()) and out["kept_changed"] == 1
    assert os.path.exists(edited) and os.path.exists(new)
    assert all(not os.path.exists(raw.path(r)) for r in sizes)
    assert all(os.path.exists(raw.path(r)) for r in rels if r.endswith(".json"))
    flags = {r: e["evicted"] for r, e in H.read_manifest(raw.root)["files"].items()}
    assert flags[npz[1]] is False and all(flags[r] for r in sizes)
    assert H.evict_now(raw.root, quiet)["evicted"] == 0    # idempotent


def test_evict_now_never_deletes_an_unverified_entry(tmp_path):
    raw, hf = synced_store(tmp_path, n=1, evict=False)
    m = H.read_manifest(raw.root)
    rel = [r for r in m["files"] if r.endswith(".npz")][0]
    m["files"][rel]["verified"] = False
    cio.write_json(H.manifest_path(raw.root), m)
    assert H.evict_now(raw.root, quiet)["evicted"] == 0 and os.path.exists(raw.path(rel))


def test_cli_evict_now_needs_no_token_and_prints_the_bytes(tmp_path, monkeypatch, capsys):
    raw, hf = synced_store(tmp_path, n=2, evict=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    class Exp:
        pass
    e = Exp()
    e.raw = raw
    monkeypatch.setattr(exp_cli, "load_experiment", lambda spec: e)
    assert exp_cli.main(["hf-sync", "spec.json", "--evict-now"]) == 0
    text = capsys.readouterr().out
    assert "freed" in text and json.loads(text[text.index("{"):])["evicted"] == 2 and not npz_on_disk(raw)


def test_reconcile_fixes_stale_flags_both_ways_and_hfsync_start_calls_it(tmp_path):
    raw, hf = synced_store(tmp_path, n=2, evict=True)
    m = H.read_manifest(raw.root)
    rel = [r for r in sorted(m["files"]) if r.endswith(".npz")]
    m["files"][rel[0]]["evicted"] = False                  # file is gone but the flag says local
    cio.write_json(H.manifest_path(raw.root), m)
    open(raw.path(rel[1]), "wb").write(b"back")            # file is back but the flag says evicted
    said = []
    H.HfSync(raw.root, "p", io=hf, log=said.append)
    flags = {r: e["evicted"] for r, e in H.read_manifest(raw.root)["files"].items()}
    assert flags[rel[0]] is True and flags[rel[1]] is False
    assert any("reconcile fixed 2" in x for x in said) and H.reconcile(raw.root) == 0


def test_a_sha_mismatch_is_refused_and_a_crash_mid_fetch_leaves_no_partial_file(tmp_path):
    raw, hf = synced_store(tmp_path, n=1)
    rel = [r for r in H.read_manifest(raw.root)["files"] if r.endswith(".npz")][0]
    uid = rel.split("/")[1]

    class Crash:
        def download(self, path, dest):
            with open(dest, "wb") as fh:
                fh.write(b"half")
            raise OSError("connection reset")

    raw.hf_io = Crash()
    with pytest.raises(OSError):
        raw.capture(uid)
    assert not [f for d, _, fs in os.walk(raw.root) for f in fs if f.endswith((".hfpart", ".npz"))]
    raw.hf_io = hf
    open(os.path.join(hf.root, "p", rel), "ab").write(b"x")
    with pytest.raises(RuntimeError, match="sha256"):
        raw.capture(uid)
    assert not [f for d, _, fs in os.walk(raw.root) for f in fs if f.endswith((".hfpart", ".npz"))]


def test_cli_hf_sync_uploads_to_the_folder_a_run_uses(tmp_path, monkeypatch, capsys):
    """`hf-sync SPEC` finishes the uploads a crash left. It once used the fixed folder `studies/<id>`, so with the
    the user's `hf_prefix` changed the recovered files went to another folder than the run's own."""
    raw, hf = synced_store(tmp_path, n=1, evict=False)
    seen = {}

    class Sync:
        def __init__(self, root, prefix, **kw):
            seen.update(root=root, prefix=prefix)

        def start(self):
            return self

        def close(self, timeout=None):
            return dict(pending_units=0)

    class Spec:
        id = "my_study"

    class Exp:
        pass
    e = Exp()
    e.raw, e.spec = raw, Spec()
    monkeypatch.setattr(exp_cli, "load_experiment", lambda spec: e)
    monkeypatch.setattr(H, "HfSync", Sync)
    monkeypatch.setenv("HF_TOKEN", "not-a-real-token")
    monkeypatch.setenv("INTERPLAB_SETTINGS", str(tmp_path / "no_settings.json"))
    monkeypatch.delenv("INTERPLAB_HF_PREFIX", raising=False)
    assert exp_cli.main(["hf-sync", "spec.json"]) == 0 and seen["prefix"] == "studies/my_study"
    monkeypatch.setenv("INTERPLAB_HF_PREFIX", "team-a/studies")
    assert exp_cli.main(["hf-sync", "spec.json"]) == 0 and seen["prefix"] == "team-a/studies/my_study"
    assert exp_cli.main(["hf-sync", "spec.json", "--hf-sync", "other/place"]) == 0 and seen["prefix"] == "other/place"
    capsys.readouterr()
