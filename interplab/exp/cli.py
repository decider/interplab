"""One CLI for every study.

    python -m interplab.exp validate    <study.json>                 every problem at once; exit 1 on an error
    python -m interplab.exp smoke       <study.json> [--no-pool-local]  CPU run of the first units, then one unit of each
                                                                    GPU op on pool-local hosts; writes the receipt
    python -m interplab.exp cost        <study.json>                 worst case per part, against the cap
    python -m interplab.exp run         <study.json> --backend lambda --experimental --allow-launch --wait-capacity 30 [--max-gpus N]
                                                                    [--amend "<user's words>"] [--shared-host DIR]
                                                                    [--hold-on-fail MINUTES] [--keep-warm MINUTES]
                                                                    [--hf-sync PREFIX] [--keep-local]
    python -m interplab.exp hf-sync     <study.json> [--hf-sync PREFIX] [--keep-local]   upload what a run left pending
    python -m interplab.exp hf-sync     <study.json> --evict-now     delete local npz that match verified uploads (frees disk)
    python -m interplab.exp resume      <study.json> --code-dir D    after a hold: re-upload the code, go on
    python -m interplab.exp release     <study.json>                 after a hold: close the host now
    python -m interplab.exp warm status                              live warm hosts, minutes left, USD held so far
    python -m interplab.exp warm release [--all | <study.json>]      close warm host(s), verify, record held minutes and USD
    python -m interplab.exp watch       <study.json>                 progress, health metrics, a cancel reason
    python -m interplab.exp analyze     <study.json>                 the study's analyze -> results/analysis.json
    python -m interplab.exp report      <study.json>                 RESULTS.md skeleton, "Short answer" first
    python -m interplab.exp explore     <study.json> --name N --fn module:function | --script x.py
    python -m interplab.exp followup    <parent study.json> --id NEW --op '{"name": ..., "op": ..., "args": {...}}'
    python -m interplab.exp interactive <study.json> --max-usd U --max-minutes M [--backend local|pool-local] ...   (never a paid backend)

``run`` refuses when validation finds an error, when no passing smoke receipt matches the spec hash, or when a locked
field changed after data exists (except one deadline extension of up to 25% of max_minutes). Backends: ``local``
(this machine, the tiny model under INTERPLAB_TEST=1), ``pool-local`` (the pool over local ``nm_job.py`` hosts) and
``lambda`` (paid and experimental: needs --experimental, and the user's approval and the ledger reservation
pass --allow-launch).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys

from interplab.common.cliargs import amount
from interplab.common import live_lock
from interplab.common import paid
from interplab.exp import rules as R
from interplab.exp import warm as Wm
from interplab.exp.experiment import load_experiment
from interplab.exp.spec import SpecError, load_spec


def _print_problems(problems):
    for p in problems:
        print(f"  {p}")


def cmd_validate(a):
    try:
        exp = load_experiment(a.spec)
    except SpecError as e:
        print(f"{a.spec}: {len(e.problems)} schema problem(s)")
        _print_problems(e.problems)
        return 1
    ps = exp.validate()
    try:
        ps = list(ps) + [R.Problem("inputs", m, "a plan-time failure after the GPU is paid for") for m in exp.check_inputs()]
    except Exception as e:   # noqa: BLE001  a hook that crashes is itself an input problem
        ps = list(ps) + [R.Problem("inputs", f"check_inputs failed: {type(e).__name__}: {e}")]
    errs = R.errors(ps)
    print(f"{a.spec}: {len(errs)} error(s), {len(ps) - len(errs)} warning(s)")
    _print_problems(ps)
    return 1 if errs else 0


def cmd_smoke(a):
    exp = load_experiment(a.spec)
    exp.smoke_started()       # before a study's own preparation: a smoke that dies there must not leave an old pass
    r = exp.smoke(pool_local=not a.no_pool_local, host_pass_skipped=a.no_pool_local)
    print(json.dumps(r, indent=1))
    return 0 if r["passed"] else 1


def cmd_cost(a):
    s = load_spec(a.spec)
    h = s.hardware
    rows = dict(gpu_usd=round(h.worst_gpu_usd(), 4), gpu=f"{h.max_minutes:g} min x {h.worst_hourly_usd:.2f} USD/h x "
                                                          f"{h.max_gpus} GPUs",
                api_usd=round(s.api_caps_usd(), 4), worst_case_usd=s.worst_case_usd(), cap_usd=s.cap_usd,
                recovery_worst_usd=round(s.worst_case_usd() * R.RECOVERY_FACTOR, 4),
                under_cap=s.worst_case_usd() <= s.cap_usd + 1e-9)
    model = _cost_model(a.spec, s)
    if model is not None:
        rows["cost_model"] = model
    print(json.dumps(rows, indent=1))
    if model is not None and "note" in model:
        print(model["note"])
    return 0 if rows["under_cap"] else 1


def _cost_model(path, s):
    """The receipts cost model (``costing.py``) when the study's ``cost_phases()`` returns phases, else None. Additive:
    studies without it print what they printed before."""
    try:
        exp = load_experiment(path)
    except Exception:   # noqa: BLE001  a study that cannot load here keeps the spec-only cost
        return None
    phases = exp.cost_phases()
    if not phases:
        return None
    from interplab.exp import costing as C
    h = s.hardware
    m = C.cost_model(phases, h.worst_hourly_usd, gpus=max(1, h.max_gpus), max_minutes=h.max_minutes or None)
    m["note"] = C.note(m)
    return m


def _cfg(exp):
    return exp.host_config()


def _shared_dir(v):
    """``--shared-host`` takes a shared host's folder, or a ``study.json`` whose ``--keep-warm`` run left a warm host."""
    import os
    if v and v.endswith(".json") and os.path.exists(v):
        from interplab.exp.compute import WarmHost
        doc = load_experiment(v).raw.path(WarmHost.DOC)
        from interplab.common import io as cio
        d = cio.read_json(doc, None, missing_ok=True)
        if not d:
            raise SystemExit(f"{v} has no warm host (no {WarmHost.DOC} in its raw store)")
        return d["dir"]
    return v


def _paid_shared_host(a):
    """The ``--shared-host`` folder when the host it records is paid (not an emulated local one), else None. Read from the
    host's own record, whatever ``--backend`` says. A folder (not a ``study.json``) is read without touching a study."""
    v = getattr(a, "shared_host", None)
    if not v:
        return None
    d = _shared_dir(v)
    from interplab.infra import shared_host as SH
    return d if d and SH.host_is_paid(d) else None


def _compute(exp, a, raw=None):
    from interplab.exp.compute import make_compute
    return make_compute(exp.spec, a.backend, raw or exp.raw, cfg=_cfg(exp) if exp.spec.kind == "gpu" else None,
                        caller=exp.api_caller(), allow_launch=a.allow_launch, wait_capacity=a.wait_capacity,
                        max_gpus=a.max_gpus, pool_over=getattr(exp, "pool_overrides", None),
                        shared_host=_shared_dir(getattr(a, "shared_host", None)),
                        experimental=getattr(a, "experimental", False),
                        keep_warm=exp.keep_warm_minutes, warm_attach=getattr(exp, "warm_attach", None),
                        before_order=getattr(exp, "before_order", None),
                        op_files=exp.op_paths(), local_ops=exp.local_ops())


def hf_sync_cfg(a, spec, env=None, log=print):
    """The run's HF sync settings, or None. Off by default for every backend. ``--hf-sync PREFIX`` sets the whole
    prefix and turns it on (eviction of verified npz on); ``--keep-local`` keeps the npz on disk. ``--no-hf-sync`` is
    the default and does nothing more. With ``--hf-sync`` but no HF_TOKEN: one warning, sync off, the run goes on."""
    import os
    env = os.environ if env is None else env
    if a.no_hf_sync or a.hf_sync is None:
        return None
    from interplab.common import settings
    missing = [w for w, ok in (("HF_TOKEN", bool(env.get("HF_TOKEN"))),
                               ("hf_dataset in settings.json", bool(settings.hf_dataset(env)))) if not ok]
    if missing:
        log(f"WARNING: --hf-sync was given but {' and '.join(missing)} not set, so results are NOT uploaded and stay "
            "on this disk")
        return None
    return dict(prefix=a.hf_sync.strip("/"), every=a.hf_sync_every,
                evict=not a.keep_local)


def _warm_attach(exp, a, log=print):
    """Keep-warm is on and no ``--shared-host`` was given: attach to a live warm host of the registry that has time for
    this study, else say a new warm host starts. One log line says which; returns the host's dir or None."""
    h = exp.spec.hardware
    kind = "lambda" if a.backend == "lambda" else "local"
    host, row, why = Wm.pick(h.max_minutes, kind)
    if host is not None:
        log(f"keep-warm: attaching to the warm host {row['dir']} (instance {row.get('instance_id') or '?'}, "
            f"{row['host_minutes_left']:g} min left); it stays up idle up to {exp.keep_warm_minutes:g} min after this "
            f"study, worst case {Wm.worst_idle_usd(exp.keep_warm_minutes, row['hourly_usd']):.2f} USD idle")
        return host.dir
    taken = _board_take(exp, a, log)
    if taken:
        return taken
    log(f"keep-warm: {why}; starting a new warm host. After a normal end it stays up idle up to "
        f"{exp.keep_warm_minutes:g} min: worst case idle cost {exp.keep_warm_minutes:g} min x {h.worst_hourly_usd:.2f} USD/h "
        f"= {Wm.worst_idle_usd(exp.keep_warm_minutes, h.worst_hourly_usd):.2f} USD "
        f"(`warm release` closes it sooner)")
    return None


def _board_take(exp, a, log):
    """Single session: with the GPU board on, take a fitting offered warm host before starting a new one (``--no-shared-take``
    opts out). Returns the taken host's dir, or None (launch as today). The study's own ``max_minutes`` and
    ``max_usd`` cap the taker, counted from the hand-over."""
    if a.backend != "lambda" or getattr(a, "no_shared_take", False):
        return None
    from interplab.infra import gpu_board as GB
    if not GB.enabled():
        return None
    board = GB.board_or_none()
    if board is None:
        return None
    from interplab.infra import gpu_handoff as GH
    h = exp.spec.hardware
    try:
        got = GH.auto_take(board, files=GH.SH.host_job_files(), cfg=exp.host_config(), step=exp.spec.id,
                           reserved_usd=float(h.max_minutes / 60.0 * h.worst_hourly_usd), max_minutes=h.max_minutes,
                           batch_minutes=15.0, workdir=os.path.abspath(exp.raw.root), log=log)
    except Exception as e:   # noqa: BLE001
        log(f"gpu board: take failed ({type(e).__name__}: {str(e)[:120]}); launching")
        return None
    if got:
        log(f"launch path: {got['path']} (host {got['dir']}); closes with the idle stop, or `warm release --all`")
        return got["dir"]
    log("launch path: launched")
    return None


def cmd_warm(a):
    """``warm status``: the live warm hosts. ``warm release [--all | SPEC]``: close them, verify termination, record the
    held minutes and USD (``compute.release_warm``)."""
    import os
    from interplab.exp import compute as CP
    if a.warm_cmd == "status":
        rows = [r for _, r in Wm.live()]
        held = Wm.held_read()
        if a.json:
            print(json.dumps(rows + [dict(r, held=True) for r in held], indent=1))
        else:
            print("\n".join(Wm.held_text(held) + Wm.status_text(rows)))
        return 0
    if bool(a.all) == bool(a.target):
        print("warm release: give --all or one study.json")
        return 1
    if a.target:
        exp = load_experiment(a.target)
        doc = CP.release_warm(exp.raw.root) if os.path.exists(exp.raw.path(CP.WarmHost.DOC)) else None
        if doc is None:
            print(f"{a.target} has no warm host (no {CP.WarmHost.DOC} in its raw store)")
            return 1
        print(json.dumps(doc, indent=1))
        return 0
    entries = Wm.read()
    if not entries:
        print("no warm host in the registry")
    for e in entries:
        doc = CP.release_entry(e)
        print(json.dumps(doc, indent=1))
    return 0


def cmd_hf_sync(a):
    """Upload the finished units a run left pending (a crash, a failed batch) and verify them; no GPU involved.
    ``--evict-now`` instead frees the disk: every local npz that matches a verified manifest entry is deleted."""
    import os
    if a.evict_now:
        from interplab.exp.hf_sync import evict_now
        print(json.dumps(evict_now(load_experiment(a.spec).raw.root), indent=1))
        return 0
    if not os.environ.get("HF_TOKEN"):
        print("HF_TOKEN is not set")
        return 1
    from interplab.common import settings
    from interplab.exp.hf_sync import HfSync
    exp = load_experiment(a.spec)
    prefix = (a.hf_sync or f"{settings.hf_prefix()}/{exp.spec.id}").strip("/")     # the folder `run` uploads to
    sync = HfSync(exp.raw.root, prefix, every=a.hf_sync_every, evict=not a.keep_local).start()
    out = sync.close(timeout=a.wait)
    print(json.dumps(out, indent=1))
    return 0 if not out["pending_units"] else 1


def _print_warm_line(exp, doc):
    """One line at the end of ``run``: the warm host is still up (how long, worst-case idle USD, how to reuse or close it)
    or was closed (why). After a crash the summary is gone: the registry entry for this run's store says."""
    if doc is None and exp.keep_warm_minutes > 0 and getattr(exp, "raw", None) is not None:
        root = os.path.abspath(exp.raw.root)
        doc = next((e for e in Wm.read() if e.get("raw_root") == root), None)
        if doc is not None:
            doc = dict(doc, kept=True)
    line = Wm.end_line(doc)
    if line:
        print(line)


FREE_BACKENDS = ("local", "pool-local", "test")     # run on this machine and cost nothing; every other backend costs money


def is_free_backend(backend):
    return backend in FREE_BACKENDS


def ledger_problem(spec, backend, skip=False, need=None):
    """Why a paid run may not start yet, as far as the budget ledger goes, or None. A run on a rented GPU needs its
    worst case (GPU time at the hard limit plus the API caps) reserved under the study's id first, so that two studies
    can never both count on the same headroom. ``skip``: the user keeps the budget somewhere else."""
    if is_free_backend(backend) or skip:
        return None
    from interplab.ledger import gate
    return gate.reservation_problem(spec.id, float(spec.worst_case_usd() if need is None else need))


def real_model_problem(spec, backend, allow=False, env=None):
    """Why a run on this machine may not start yet, or None. ``local`` and ``pool-local`` run here, not on a rented
    GPU. With ``INTERPLAB_TEST=1`` they use the tiny test model. Without it they would download the spec's real model
    to this machine and run it on its CPU, which is rarely what anyone wants (it once filled a disk), so it needs
    ``--real-model``."""
    from interplab.common.design import is_test
    if backend not in ("local", "pool-local") or spec.kind != "gpu" or allow or is_test():
        return None
    run = spec.models.get("run")
    name = f"{run.repo} " if run is not None else ""
    return (f"--backend {backend} runs on this machine. Set INTERPLAB_TEST=1 to use the tiny test model (what the "
            f"quickstart does), or pass --real-model to download the study's model {name}here and run it on this "
            "machine. A paid GPU run is --backend lambda.")


def cmd_run(a):
    if getattr(a, "no_board", False):      # this run ignores the shared GPU board
        os.environ["INTERPLAB_GPU_BOARD"] = "off"
    if a.backend == "lambda" and paid.problem(getattr(a, "experimental", False)):  # first: before any ledger read or network call
        print("refused: " + paid.problem(getattr(a, "experimental", False)))
        return 1
    paid_host = _paid_shared_host(a)       # a shared host that bills by the hour is a paid route on any --backend
    if paid_host and a.backend != "lambda":
        if paid.problem(getattr(a, "experimental", False)):    # no flag, or a test run (INTERPLAB_TEST=1)
            print("refused: " + paid.problem(getattr(a, "experimental", False)))
            return 1
        if not a.allow_launch:
            print("refused: a slot on a paid shared host needs --allow-launch (only the session holding the user's "
                  "approval and the ledger reservation runs paid work)")
            return 1
    exp = load_experiment(a.spec)
    lock_problems = exp.missing_lock_problems()
    if lock_problems:                      # before the ledger, a warm host or the board: nothing is touched
        print("refused: the study cannot run yet")
        _print_problems(lock_problems)
        return 1
    problem = ledger_problem(exp.spec, "lambda" if paid_host else a.backend, skip=getattr(a, "no_ledger", False)) or \
        real_model_problem(exp.spec, a.backend, allow=getattr(a, "real_model", False))
    if problem:
        print("refused: " + problem)
        return 1
    if a.backend == "lambda" and not os.environ.get("LAMBDA_CLOUD_API"):   # before the pool, which would retry forever
        print("refused: LAMBDA_CLOUD_API is not set: renting a GPU needs the provider's API key "
              "(python -m interplab.doctor shows what is set up)")
        return 1
    exp.hold_on_fail_minutes = max(float(a.hold_on_fail), 0.0)
    gpus = a.max_gpus if a.max_gpus is not None else exp.spec.hardware.max_gpus
    exp.keep_warm_minutes = Wm.resolve_keep_warm(a.backend, exp.spec.kind, gpus, a.keep_warm, a.no_keep_warm,
                                                 exp.hold_on_fail_minutes, a.shared_host)
    if a.keep_warm is not None and exp.keep_warm_minutes and exp.hold_on_fail_minutes:
        print("--keep-warm and --hold-on-fail cannot be combined (the hold resumes on a host of the study's own)")
        return 1
    if exp.keep_warm_minutes and not a.shared_host:
        exp.warm_attach = _warm_attach(exp, a)
    exp.hf_sync_cfg = hf_sync_cfg(a, exp.spec)
    exp.spec_path = a.spec
    exp.backend = a.backend
    if getattr(a, "retry_errors", False):
        try:
            exp.reopen_errors()
        except SpecError as e:
            print("refused: errored units were not reopened")
            _print_problems(e.problems)
            return 1
    try:
        # a paid run executes from this checkout: mark it so a test run here refuses to start (interplab/common/live_lock.py)
        with (live_lock.hold(exp.spec.id) if (a.backend == "lambda" or paid_host) else contextlib.nullcontext()):
            out = exp.run(_compute(exp, a), amend=a.amend)
    except SpecError as e:
        print("refused: the study cannot run yet")
        _print_problems(e.problems)
        return 1
    except BaseException:
        _print_warm_line(exp, None)       # a crash or Ctrl-C: say whether the host was kept
        raise
    print(json.dumps(out, indent=1, default=str))
    _print_warm_line(exp, (out.get("summary") or {}).get("warm"))
    if a.backend == "lambda" or paid_host:
        print(f"ledger: once every GPU of this run is closed (a warm host too: `warm release --all`), settle the "
              f"reservation with the real cost: python -m interplab.ledger settle --step {exp.spec.id} --usd <USD> "
              f"--receipt {os.path.join(exp.record.folder, 'receipts', 'costs.jsonl')}")
    return 0 if not out["cancelled"] else 2


def cmd_chain(a):
    """Several studies in a row, each only if the one before it met its bar (``interplab/exp/chain.py``)."""
    from interplab.exp import chain
    return chain.main_from_args(a)


def cmd_clear_test(a):
    """Move a test run of the study aside (``Experiment.clear_test``), so a real run starts clean."""
    exp = load_experiment(a.spec)
    try:
        dest = exp.clear_test()
    except SpecError as e:
        print("refused: the test run was not moved")
        _print_problems(e.problems)
        return 1
    print(f"the test run was moved to {dest}; the smoke receipt stays" if dest else
          "nothing to clear: this study has no lock and no results yet")
    return 0


def cmd_reopen(a):
    """Move errored results aside and put their units back in the queue; then `run` sends them again."""
    exp = load_experiment(a.spec)
    try:
        bad = exp.reopen_errors(a.wave)
    except SpecError as e:
        print("refused: errored units were not reopened")
        _print_problems(e.problems)
        return 1
    print(f"{len(bad)} errored unit(s) reopened" + (f" (wave {a.wave})" if a.wave is not None else "")
          + ("; now `python -m interplab.exp run SPEC ...`" if bad else ": nothing to do"))
    return 0


def cmd_resume(a):
    """Write RESUME into the held run's folder and wait for the live ``run`` process to answer (it re-uploads the job's
    code files from ``--code-dir`` to the held host, reloads them there and goes on with the pending units)."""
    import os
    import time
    exp = load_experiment(a.spec)
    raw = exp.raw
    if not os.path.isdir(a.code_dir):
        print(f"--code-dir {a.code_dir} is not a folder")
        return 1
    for name in ("RESUME_RESULT",):
        if os.path.exists(raw.path(name)):
            os.remove(raw.path(name))
    from interplab.common import io as cio
    cio.write_json(raw.path("RESUME"), dict(code_dir=os.path.abspath(a.code_dir)))
    end = time.time() + a.wait
    while time.time() < end:
        if os.path.exists(raw.path("RESUME_RESULT")):
            res = cio.read_json(raw.path("RESUME_RESULT"))
            print(json.dumps(res, indent=1))
            return 0 if res.get("ok") else 1
        time.sleep(1.0)
    print(f"no answer within {a.wait:g} s: is the run process alive (was a hold on)?")
    return 1


def cmd_release(a):
    """Close the held host at once (the run process ends the pool; termination is verified as usual). After a
    ``--keep-warm`` run has ended there is no run process: this closes the warm shared host itself, verifies its
    termination and records the held minutes and their cost in WARM.json and pool_receipt.json."""
    import os
    exp = load_experiment(a.spec)
    from interplab.exp.compute import release_warm
    if os.path.exists(exp.raw.path("WARM.json")):
        doc = release_warm(exp.raw.root)
        print(json.dumps(doc, indent=1))
        return 0
    os.makedirs(exp.raw.root, exist_ok=True)
    open(exp.raw.path("RELEASE"), "w").write("release\n")
    print(f"RELEASE written in {exp.raw.root}")
    return 0


def cmd_watch(a):
    print(json.dumps(load_experiment(a.spec).watch(), indent=1, default=str))
    return 0


def cmd_analyze(a):
    try:
        res = load_experiment(a.spec).do_analyze()
    except SpecError as e:
        print("refused: no verdict was written")
        _print_problems(e.problems)
        return 1
    print(json.dumps(res, indent=1, default=str))
    return 0


def cmd_report(a):
    try:
        text = load_experiment(a.spec).report()
    except SpecError as e:
        print("refused: no report was written")
        _print_problems(e.problems)
        return 1
    print(text)
    return 0


def cmd_explore(a):
    from interplab.exp.explore import explore, load_fn
    path, out = explore(a.spec, a.name, load_fn(a.fn or a.script))
    print(f"exploratory output: {path}")
    print(json.dumps(out, indent=1, default=str)[:4000])
    return 0


def cmd_followup(a):
    from interplab.exp.explore import create_followup
    path = create_followup(a.spec, a.id, json.loads(a.op))
    print(f"wrote {path}; add study.py with analyze(), then validate and smoke it")
    return 0


INTERACTIVE_PAID_REFUSAL = ("interactive mode skips the rules, the smoke test and the lock, so it never starts a paid "
                            "run (--backend lambda). Use --backend local or pool-local here, or put the work in a "
                            "study and use `run`")


def cmd_interactive(a):
    from interplab.exp.explore import Interactive, read_units_stream
    if a.backend == "lambda":       # first: before any ledger read or network call
        print("refused: " + INTERACTIVE_PAID_REFUSAL)
        return 1
    exp = load_experiment(a.spec)
    if not (a.max_usd > 0 and a.max_minutes > 0 and a.max_usd < float("inf") and a.max_minutes < float("inf")):
        print("refused: --max-usd and --max-minutes must be numbers above 0 (they are the session's own caps)")
        return 1
    problem = real_model_problem(exp.spec, a.backend, allow=getattr(a, "real_model", False))
    if problem:
        print("refused: " + problem)
        return 1
    over = dict(max_usd=a.max_usd, max_minutes=a.max_minutes)
    from interplab.exp.compute import make_compute
    comp = make_compute(exp.spec, a.backend, exp.raw, cfg=_cfg(exp), caller=exp.api_caller(),
                        allow_launch=False, wait_capacity=0.0, max_gpus=1, pool_over=over,
                        op_files=exp.op_paths(), local_ops=exp.local_ops())
    print("send one JSON line per unit: {\"op\": ..., \"args\": {...}}; end with EOF", file=sys.stderr)
    with Interactive(exp.raw.root, comp, a.max_usd, a.max_minutes) as it:
        for u in read_units_stream(sys.stdin):
            r = it.send(u["op"], u.get("args") or {}, u.get("arm"))
            print(json.dumps(dict(result=r, left=it.left()), default=str))
    return 0


def main(argv=None):
    # allow_abbrev=False everywhere: a cut-short option such as `--back lambda` is an error, never a quiet match
    ap = argparse.ArgumentParser(prog="python -m interplab.exp", description=__doc__, allow_abbrev=False,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("validate", "smoke", "cost", "run", "watch", "analyze", "report", "explore", "followup",
                 "interactive", "resume", "release", "hf-sync", "reopen", "clear-test"):
        p = sub.add_parser(name, allow_abbrev=False)
        p.add_argument("spec")
        if name in ("run", "interactive"):
            p.add_argument("--backend", choices=["local", "pool-local", "lambda"], default="local",
                           help="lambda is paid and experimental: it also needs --experimental (read docs/LIMITS.md)"
                                if name == "run" else "local or pool-local; lambda (paid) is refused here")
        if name == "run":
            paid.add_flag(p)
            p.add_argument("--allow-launch", action="store_true",
                           help="required for --backend lambda: the user approved this spend in this session")
        if name in ("run", "interactive"):
            p.add_argument("--real-model", action="store_true",
                           help="for --backend local or pool-local without INTERPLAB_TEST=1: download the study's real "
                                "model to this machine and run it here")
        if name == "run":
            p.add_argument("--no-ledger", action="store_true",
                           help="skip the ledger check of a paid run (only when the user keeps the budget elsewhere)")
            p.add_argument("--wait-capacity", type=amount, default=0.0)
            p.add_argument("--max-gpus", type=int, default=None,
                           help="GPUs to run at once, at most the user's limit (max_gpu_instances); default: the spec's")
        if name == "reopen":
            p.add_argument("--wave", type=int, default=None, metavar="K", help="only wave K (0-based); default every wave")
        if name == "run":
            p.add_argument("--retry-errors", action="store_true",
                           help="first move every errored result to results_err_<stamp>/ and reopen its unit (as `reopen`); "
                                "refused while a pool is live")
            p.add_argument("--amend", default=None, help="the user's words approving a change to a locked field")
            p.add_argument("--shared-host", default=None, metavar="DIR",
                           help="attach to a running shared host (interplab.infra.shared_host) instead of launching; "
                                "one GPU, the study's slot capped at its worst GPU cost")
            p.add_argument("--hold-on-fail", type=amount, default=0.0, metavar="MINUTES",
                           help="after a failed health check keep the booted GPU idle up to MINUTES (0 = close it as "
                                "before); then `resume --code-dir DIR` or `release`")
        if name in ("run", "hf-sync"):
            p.add_argument("--hf-sync", default=None, metavar="PREFIX",
                           help="upload finished unit results to the private HF dataset under PREFIX as they land "
                                "(off unless given)")
            p.add_argument("--hf-sync-every", type=int, default=20, metavar="N", help="also after every N finished units")
            p.add_argument("--keep-local", action="store_true",
                           help="do not delete local npz files after a verified upload (default: evict them)")
        if name == "run":
            p.add_argument("--no-hf-sync", action="store_true", help="no HF upload (already the default; kept so old command lines work)")
            p.add_argument("--no-shared-take", action="store_true",
                           help="do not take another session's offered warm GPU: always launch")
            p.add_argument("--no-board", action="store_true",
                           help="turn the GPU board off for this run: no launch claim, no warm-host offer")
            g = p.add_mutually_exclusive_group()
            g.add_argument("--keep-warm", type=amount, default=None, metavar="MINUTES",
                           help="after a normal end (or the study's own stop rule) keep the GPU host idle up to MINUTES; "
                                "a later `run` attaches only if it also passes --keep-warm. Off unless given (needs --max-gpus 1)")
            g.add_argument("--no-keep-warm", action="store_true",
                           help="close the GPU host at the end (already the default; kept so old command lines work)")
        if name in ("analyze", "report", "explore", "run"):
            p.add_argument("--capture-mb", type=amount, default=None, metavar="MB",
                           help="bound on evicted captures fetched back from HF while reading (default 512)")
        if name == "hf-sync":
            p.add_argument("--evict-now", action="store_true",
                           help="delete every local npz that matches a verified manifest entry; no upload, no network")
            p.add_argument("--wait", type=amount, default=600.0, help="seconds to wait for the uploads")
        if name == "resume":
            p.add_argument("--code-dir", required=True, help="a fresh checkout with the fixed job code")
            p.add_argument("--wait", type=amount, default=600.0, help="seconds to wait for the run's answer")
        if name == "smoke":
            p.add_argument("--no-pool-local", action="store_true",
                           help="skip the pool-local pass (one unit of each GPU op through the real host code)")
        if name == "explore":
            p.add_argument("--name", required=True)
            g = p.add_mutually_exclusive_group(required=True)
            g.add_argument("--fn")
            g.add_argument("--script")
        if name == "followup":
            p.add_argument("--id", required=True)
            p.add_argument("--op", required=True, help="the added op as JSON")
        if name == "interactive":
            # kept so old command lines parse; each does nothing (interactive mode never starts a paid run)
            p.add_argument("--no-ledger", action="store_true", help="kept so old command lines parse; does nothing")
            p.add_argument("--allow-launch", action="store_true", help="kept so old command lines parse; does nothing")
            p.add_argument("--wait-capacity", type=amount, default=0.0, help="kept so old command lines parse; does nothing")
            p.add_argument("--max-gpus", type=int, default=None, help="kept so old command lines parse; does nothing")
            p.add_argument("--max-usd", type=amount, required=True)
            p.add_argument("--max-minutes", type=amount, required=True)
    ch = sub.add_parser("chain", allow_abbrev=False,
                        help="run several studies in a row, each only if the one before met its bar")
    ch.add_argument("specs", nargs="+", metavar="SPEC", help="study.json files, in the order they run")
    ch.add_argument("--backend", choices=["local", "pool-local", "lambda"], default="local")
    paid.add_flag(ch)
    ch.add_argument("--allow-launch", action="store_true",
                    help="required for --backend lambda: the user approved this spend in this session")
    ch.add_argument("--wait-capacity", type=amount, default=0.0)
    ch.add_argument("--max-gpus", type=int, default=None, help="as for `run`")
    ch.add_argument("--real-model", action="store_true", help="as for `run`")
    ch.add_argument("--no-ledger", action="store_true", help="as for `run`")
    ch.add_argument("--no-hf-sync", action="store_true", help="as for `run`")
    ch.add_argument("--keep-local", action="store_true", help="as for `run`")
    ch.add_argument("--keep-warm", type=amount, default=None, metavar="MINUTES",
                    help="keep each link's GPU idle up to MINUTES so the next link attaches to it (off unless given)")
    ch.add_argument("--keep-going", action="store_true",
                    help="go on after a bar that is not met or not decided (never after a cancelled run, a refusal or an error)")
    ch.add_argument("--leave-warm", action="store_true",
                    help="do not close the warm GPU at the end (then close it yourself: warm release --all)")
    w = sub.add_parser("warm", allow_abbrev=False, help="live warm GPU hosts: status, release")
    ws = w.add_subparsers(dest="warm_cmd", required=True)
    st = ws.add_parser("status", allow_abbrev=False)
    st.add_argument("--json", action="store_true")
    rl = ws.add_parser("release", allow_abbrev=False)
    rl.add_argument("--all", action="store_true", help="close every warm host in the registry")
    rl.add_argument("target", nargs="?", default=None, metavar="SPEC", help="a study.json whose run left a warm host")
    a = ap.parse_args(argv)
    if getattr(a, "capture_mb", None) is not None:
        os.environ["INTERPLAB_EXP_CAPTURE_MB"] = str(a.capture_mb)
    return globals()[f"cmd_{a.cmd.replace('-', '_')}"](a)
