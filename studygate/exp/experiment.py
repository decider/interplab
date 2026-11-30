"""The experiment lifecycle: prepare -> run (waves) -> watch -> analyze -> report.

A study is a subclass in its record folder's ``study.py``::

    class Study(Experiment):
        def next_units(self, done):        # adaptive waves: called until it returns []
            return [] if done.sent() else [dict(unit_id="u0001", op="generate", arm="a", args={...}), ...]
        def analyze(self, data):           # any Python over the loader; returns {"measures": {name: value}, ...}
            ...

Built in: validation gates; each wave's units written and hashed before they are sent; resume (a wave on disk is
reused, never redrawn; a unit with a result is never sent again); scores per evaluator as results land; a progress
file every minute plus ``faulthandler`` stack dumps; health checks that cancel early; the spend cap; the lock on the
confirmatory fields; a results skeleton with "Short answer" first.

The rule ``next_units`` follows (top-up criteria, halving steps) is written in the spec's locked ``waves`` block
before data exists; the code implements it.
"""
from __future__ import annotations

import importlib.util
import os
import threading
import time

from studygate.common import io as cio
from studygate.common.seeds import rng
from studygate.exp import ops as O
from studygate.exp import rules as R
from studygate.exp.evaluators import make_evaluator
from studygate.exp.records import RawStore, Record, StudyData, raw_root_for
from studygate.exp.spec import SpecError, code_hash, load_spec, locked_doc, locked_hash, spec_hash

def _generates(op):
    """True for an op that samples text (looked up when asked, so a study's own ops count too)."""
    spec = O.OPS.get(op)
    return bool(spec and spec.generates)


class Cancelled(RuntimeError):
    pass


RUN_MODE_FILE = "RUN_MODE.json"     # in the raw store: which kind of run made the results there


def run_mode():
    """The kind of run this process makes: "test" under ``STUDYGATE_TEST=1`` (the tiny test model and mock API
    replies), else "real"."""
    from studygate.common.design import is_test
    return "test" if is_test() else "real"


def bar_met(bar, value):
    if bar is None or value is None or bar.rule == "custom":
        return None
    t = bar.threshold
    return {">=": value >= t, ">": value > t, "<=": value <= t, "<": value < t}[bar.rule]


SMOKE_FOLDERS = ("smoke", "smoke_empty", "smoke_pool_local")      # a smoke test's own folders in a study's raw store
SMOKE_UNFINISHED = R.SMOKE_UNFINISHED                              # the receipt's error while a smoke run is going

class Experiment:
    #: units the smoke run takes from the first wave
    smoke_units_n = 2
    #: the study's own host-side op files, beside study.py (see ``studygate/exp/ops.py``, "Your own ops")
    op_files = ()

    def __init__(self, spec_path, *, raw=None, compute=None, caller=None, rule_fns=None, log=print,
                 progress_every_s=60.0, heartbeat_s=30.0, now=time.time):
        self.spec = load_spec(spec_path)
        self.record = Record(os.path.dirname(os.path.abspath(spec_path)))
        self.raw = RawStore(raw or raw_root_for(self.record.folder, self.spec.id))
        self.compute, self.caller, self.rule_fns = compute, caller, dict(rule_fns or {})
        self.log, self.progress_every_s, self.heartbeat_s, self.now = log, progress_every_s, heartbeat_s, now
        self.cancel_reason = None
        self._evals = None

    # ------------------------------------------------------------------------------------------ supplied by a study
    def next_units(self, done: StudyData) -> list[dict]:
        """The next wave of units given everything done so far, or [] when the study is complete. The default sends
        ``units()`` once."""
        if self.spec.parent:
            from studygate.exp.explore import followup_units
            return followup_units(self, done)
        return [] if done.sent() else list(self.units())

    def units(self) -> list[dict]:
        return []

    def analyze(self, data: StudyData) -> dict:
        """{"measures": {name: value}, ...}: the study's own analysis over the loader."""
        raise NotImplementedError

    def cost_phases(self):
        """Optional: the session's phases for the receipts cost model (``costing.fixed``, ``tokens``, ``minutes``);
        ``python -m studygate.exp cost`` then prints the model and its note. None keeps the spec-only cost."""
        return None

    def health(self, data: StudyData) -> dict:
        """Extra health metrics by name (the built-in ones are in ``rules.BUILTIN_METRICS``)."""
        return {}

    def local_ops(self) -> dict:
        """Optional: the study's own ops that run on this machine, {name: fn(unit, ctx) -> (json_dict, arrays)}, for
        ops registered with ``gpu=False`` (an API call with its own logic, a rule check). ``ctx`` is None. An op that
        spends money reports it as ``cost_usd`` in its result, so the spend cap sees it."""
        return {}

    def op_paths(self) -> list:
        """``op_files`` as absolute paths (names are relative to the study's folder)."""
        return [p if os.path.isabs(p) else os.path.join(self.record.folder, p) for p in self.op_files]

    def code_paths(self) -> list:
        """The study's code files, as absolute paths: its ``study.py`` and its op files. The smoke receipt hashes them."""
        return [self.record.path("study.py")] + self.op_paths()

    def code_hash(self) -> str:
        return code_hash(self.code_paths())

    def default_caller(self):
        """The API caller for LLM judges and API episodes when the study was given none: direct calls, the spec's API
        caps as its spend cap (each evaluator's ``cap_usd`` plus each op's ``api_cap_usd``), and a call log and a reply
        cache in the raw store, so a restart repeats no paid call. None when the spec has no API cap: then nothing in
        the study may call a paid API."""
        cap = self.spec.api_caps_usd()
        if cap <= 0:
            return None
        from studygate.common import llm as CL
        return CL.Caller(self.raw.path("api_calls.jsonl"), cap, cache_path=self.raw.path("api_cache.jsonl"))

    def api_caller(self):
        """The caller every judge and API episode of this study uses. Under ``STUDYGATE_TEST=1`` (the tiny model,
        emulated hosts) it is the smoke run's mock, so a test-mode run never spends; otherwise the capped real one."""
        if self.caller is None:
            from studygate.common.design import is_test
            self.caller = self.smoke_caller(self.raw) if is_test() and self.spec.api_caps_usd() > 0 else self.default_caller()
        return self.caller

    def api_key_problems(self):
        """A study with an API cap needs the judge's key before a real run starts, not at its first result."""
        from studygate.common.design import is_test
        if self.spec.api_caps_usd() <= 0 or is_test():
            return []
        if self.caller is not None and getattr(self.caller, "_client", None) is not None:
            return []                      # a caller that brings its own client (a test's mock)
        if not os.environ.get("STUDYGATE_ANTHROPIC_KEY"):
            return [R.Problem("api_key", "this study has an LLM judge or an API op, and STUDYGATE_ANTHROPIC_KEY is not set",
                              "a paid GPU run whose first result cannot be graded")]
        return []

    def smoke_caller(self, raw):
        """The caller of a smoke run: a mock that answers every call with a fixed reply, so a smoke run never spends.
        Override it to script replies (``studygate.common.llm.MockClient``)."""
        from studygate.common import llm as CL
        note = "smoke run: no model was called"
        return CL.Caller(raw.path("api_calls.jsonl"), 1e9, client=CL.MockClient(reply=dict(score=5, reason=note, reply=note)))

    def skip_unit(self, unit: dict, data: StudyData):
        """Optional: a reason (text) to leave a unit that is already in a wave on disk unrun when a run resumes, or None. A resumed run sends every unit of the waves on disk that has no
        result, before ``next_units`` is asked; a study uses this for a unit whose input it has since found unusable (for example a probe of a run that has no final answer). A skipped unit gets no
        result and stays pending, so the study's own rows must ignore it. The default skips nothing."""
        return None

    # ------------------------------------------------------------------------------------------ gates
    def problems(self, mode="validate", amend=None, test_model_ok=False):
        ps = R.validate(self.spec, mode, record=self.record if mode == "run" else None,
                        metrics=tuple(self.health_names()), amend=amend, test_model_ok=test_model_ok,
                        host_model=None if test_model_ok or self.spec.kind != "gpu" else self.host_run_pin(),
                        code_paths=self.code_paths())
        ps = list(ps) + [R.Problem("op_files", m, "a unit the GPU host cannot run") for m in O.plugin_problems(self.op_paths())]
        return ps + ((self.missing_lock_problems() + self.mode_problems()) if mode == "run" else [])

    def earlier_data(self):
        """What an earlier run of this study left: waves, unit results, cost receipts or the run-mode marker, as short
        names. A smoke test's own folders are not a run, and neither is results/analysis.json: ``analyze`` and ``report``
        write it on a fresh study with no unit behind it. Empty when there is nothing."""
        out = []
        if self.raw.wave_paths():
            out.append("waves in the raw store")
        res = self.raw.path("results")
        if os.path.isdir(res) and os.listdir(res):
            out.append("unit results in the raw store")
        if self.record.receipts():
            out.append("cost receipts (receipts/costs.jsonl)")
        if os.path.exists(self.raw.path(RUN_MODE_FILE)):
            out.append("a run-mode marker (a run started here)")
        return out

    def missing_lock_problems(self):
        """A study that already holds data but has no ``lock.json`` may not launch. ``lock()`` would write a fresh
        lock from today's spec, so a changed bar, cap or arm would look as if it had always been the plan."""
        if self.record.lock():
            return []
        have = self.earlier_data()
        if not have:
            return []
        spec = os.path.relpath(self.record.path("study.json"))
        return [R.Problem("lock_missing", "this study holds data from an earlier run (" + ", ".join(have) + ") but "
                          "lock.json is missing, so the plan it ran under cannot be checked. Restore lock.json from git "
                          f"(git checkout -- {os.path.relpath(self.record.path('lock.json'))}) if it was deleted. If "
                          f"the data is a test run, move it aside: python -m studygate.exp clear-test {spec}. "
                          "Otherwise give the new run a fresh study id: copy only study.json, study.py and the op files to a new "
                          "folder and set a new id in study.json (copying the whole folder also copies receipts and "
                          "results, and the new id is refused the same way)",
                          "a fresh lock hiding a plan that changed after data existed")]

    # ------------------------------------------------------------------------------------------ test runs and real runs
    def stored_modes(self):
        """The kind of run ("test" or "real") that made what this study already holds: ``lock`` from ``lock.json``,
        ``store`` from the raw store. None where nothing says."""
        lock = self.record.lock() or {}
        marker = cio.read_json(self.raw.path(RUN_MODE_FILE), default=None, missing_ok=True) or {}
        return dict(lock=lock.get("run_mode"), store=marker.get("mode"))

    def mode_problems(self, mode=None):
        """A study's lock and results belong to one kind of run. A run only sends units that have no result yet, so
        a real run on top of a test run would count the test model's results as done and analyze them; a test run
        on top of a real run would mix test results into real ones. Either is refused here."""
        mode = mode or run_mode()
        have = {m for m in self.stored_modes().values() if m}
        if not have or have == {mode}:
            return []
        spec = os.path.relpath(self.record.path("study.json"))
        if mode == "real":
            return [R.Problem("run_mode", "this study already holds a test run (STUDYGATE_TEST=1: the tiny test model and "
                              "mock API replies). A real run would count those units as done and analyze test data. "
                              f"Move the test run aside first: python -m studygate.exp clear-test {spec}",
                              "a paid study that reuses test-model results without saying so")]
        return [R.Problem("run_mode", "this study already holds a real run. A test run (STUDYGATE_TEST=1) would mix "
                          "test-model results into it. Use `smoke` for a free check, or copy the study folder to a new "
                          "id to rehearse", "real results mixed with test-model results")]

    def mark_run_mode(self):
        """Write the raw store's marker the first time a run starts there."""
        path = self.raw.path(RUN_MODE_FILE)
        if not os.path.exists(path):
            os.makedirs(self.raw.root, exist_ok=True)
            cio.write_json(path, dict(mode=run_mode(), at=_now(), backend=getattr(self, "backend", None)))

    def clear_test(self):
        """Move a test run of this study aside, so a real run starts clean: the raw store, ``lock.json``, ``results/``,
        ``receipts/`` and ``RESULTS.md`` go to ``<raw store>.test-<time>/``. The smoke receipt stays (it belongs to
        the spec, not to a run). Refuses when anything here came from a real run. Returns the folder, or None when
        there was nothing to move."""
        modes = self.stored_modes()
        names = [n for n in ("lock.json", "results", "receipts", "RESULTS.md") if os.path.exists(self.record.path(n))]
        smoke_only = set(SMOKE_FOLDERS)                                 # a smoke test's own folders are not a run
        store = os.path.isdir(self.raw.root) and bool(set(os.listdir(self.raw.root)) - smoke_only)
        if not names and not store:
            return None
        if "real" in modes.values():
            raise SpecError([R.Problem("run_mode", "this study holds a real run: nothing was moved",
                                       "real results moved away by mistake")])
        if not any(modes.values()) and (os.path.exists(self.record.path("lock.json")) or self.raw.waves()):
            raise SpecError([R.Problem("run_mode", "the lock and results of this study do not say which kind of run "
                                       "made them: nothing was moved. Move them by hand if they are a test run",
                                       "real results moved away by mistake")])
        from studygate.exp.compute import WarmHost
        warm = cio.read_json(self.raw.path(WarmHost.DOC), default=None, missing_ok=True)
        if warm and warm.get("kept") and not warm.get("released"):
            raise SpecError([R.Problem("run_mode", "a warm host of this study may still be up: close it first "
                                       "(python -m studygate.exp warm release --all), then clear the test run",
                                       "a host left running with its folder moved away")])
        dest = self.raw.root.rstrip(os.sep) + ".test-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        os.makedirs(os.path.join(dest, "record"))
        if store:
            os.rename(self.raw.root, os.path.join(dest, "store"))
        for n in names:
            os.rename(self.record.path(n), os.path.join(dest, "record", n))
        return dest

    def host_run_pin(self):
        """(pin key, pin) of the model a real host loads: the default host config plus ``host_overrides()``, without
        the test relaxations. None when the config cannot be read (the launch reports that itself)."""
        from studygate.common.hostcfg import build_cfg
        from studygate.host import nm_config
        try:
            cfg = build_cfg([O.HOST_MODULE], self.host_overrides(), test=False)
            key = nm_config.val(cfg, "model.run")
            return key, dict(nm_config.val(cfg, key))
        except Exception:   # noqa: BLE001
            return None

    def check_inputs(self) -> list:
        """Problems with the input files this study reads before wave 0 (source stores, locked shas), as messages
        that name the env var to set. ``validate`` prints them as errors; none by default."""
        return []

    def health_names(self):
        return getattr(self, "extra_metrics", ())

    def data(self) -> StudyData:
        return StudyData(self.record, self.raw, self.spec)

    # ------------------------------------------------------------------------------------------ evaluators
    def evaluators(self):
        if self._evals is None:
            self._evals = {}
            for m in self.spec.measures:
                if not m.evaluator:
                    continue
                use = self.spec.evaluator(m.evaluator)
                self._evals[use.name] = make_evaluator(use, caller=self.api_caller() if use.kind == "llm_judge" else None,
                                                       fn=self.rule_fns.get(use.name))
        return self._evals

    def score(self, uid, res, raw=None):
        raw = raw or self.raw
        if res is None or res.get("status") != "ok":
            return
        for name, ev in self.evaluators().items():
            if uid in raw.scores(name):
                continue
            s = ev(res)
            raw.add_scores(name, [dict(unit_id=uid, value=s.value, cost_usd=s.cost_usd, detail=s.detail)])

    def eval_cost(self, raw=None):
        raw = raw or self.raw
        return sum(float(r.get("cost_usd") or 0) for n in self.evaluators() for r in raw.scores(n).values())

    # ------------------------------------------------------------------------------------------ health
    def metrics(self, data: StudyData):
        done = data.done()
        n = len(done)
        out = dict(n_done=n)
        if not n:
            return out
        gen = [u for u in done if _generates(u["op"]) and u["status"] == "ok"]
        out["error_share"] = sum(u["status"] == "error" or
                                 (u["result"].get("episode") or {}).get("end") == "error" for u in done) / n
        if gen:
            out["cut_at_cap_share"] = sum(bool(u["result"].get("cut_at_cap")) for u in gen) / len(gen)
            out["empty_share"] = sum(_empty(u["result"]) for u in gen) / len(gen)
        eps = [u["result"]["episode"] for u in done if "episode" in (u["result"] or {})]
        if eps:
            out["mean_tool_calls"] = sum(e["n_tool_calls"] for e in eps) / len(eps)
        out.update(self.health(data) or {})
        return out

    def check_health(self, data):
        m = self.metrics(data)
        for h in self.spec.health:
            v = m.get(h.metric)
            if v is None or m["n_done"] < h.after_units:
                continue
            if h.max is not None and v > h.max:
                return f"health check failed: {h.metric} = {v:.3g} > max {h.max:g} after {m['n_done']} units"
            if h.min is not None and v < h.min:
                return f"health check failed: {h.metric} = {v:.3g} < min {h.min:g} after {m['n_done']} units"
        return None

    HEALTH_EVERY_N = 10      # after the early checks, look at health every N results or T seconds, whichever first
    HEALTH_EVERY_S = 20.0
    HEALTH_EARLY = 3         # the first results are always checked: they are what catches a broken run

    def check_health_due(self, state, data):
        """``check_health`` on the first results, when a check's ``after_units`` is reached, then every
        ``HEALTH_EVERY_N`` results or ``HEALTH_EVERY_S`` seconds (the metrics re-read every result: cost grew with
        the square of the units)."""
        state["n"] += 1
        n, now = state["n"], time.time()
        due = state.get("force") or n <= self.HEALTH_EARLY or any(h.after_units == n for h in self.spec.health) or \
            n - state["last_n"] >= self.HEALTH_EVERY_N or now - state["last_t"] >= self.HEALTH_EVERY_S
        if not due:
            return None
        state["last_n"], state["last_t"] = n, now
        reason = self.check_health(data)
        state["force"] = bool(reason)     # a failed check is repeated on every result until it passes (a hold or a cancel)
        return reason

    # ------------------------------------------------------------------------------------------ waves
    def _ids(self, k, units, taken):
        out = []
        base = self.spec.seeds.get("generation", self.spec.seeds.get("units", 0))
        for i, u in enumerate(units):
            u = dict(u)
            u.setdefault("unit_id", f"w{k:03d}_u{i:04d}")
            if u["unit_id"] in taken:
                raise ValueError(f"unit_id {u['unit_id']!r} was already used in an earlier wave")
            if u.get("op") not in O.OPS:
                raise ValueError(f"unit {u['unit_id']}: unknown op {u.get('op')!r}")
            bad = R.unit_arg_problems(u)
            if bad:
                raise ValueError("; ".join(bad))
            u.setdefault("seed", rng(base, self.spec.id, u["unit_id"]).randrange(2 ** 31))
            taken.add(u["unit_id"])
            out.append(u)
        return out

    def _waves(self, raw, data, plan=None, max_waves=10_000):
        """Yield (k, units): waves on disk first (resume), then new ones from ``plan`` (default ``next_units``)."""
        plan = plan or self.next_units
        taken = set()
        on_disk = raw.waves()
        for k, units in enumerate(on_disk):
            taken |= {u["unit_id"] for u in units}
            yield k, units, None
        k = len(on_disk)
        while k < max_waves:
            new = plan(data)
            if not new:
                return
            units = self._ids(k, new, taken)
            sha = raw.write_wave(k, units)     # written and hashed before anything is sent
            yield k, units, sha
            k += 1

    def _execute(self, raw, compute, plan=None, max_waves=10_000, cap_usd=None):
        data = StudyData(self.record, raw, self.spec)
        from studygate.common.progress import Progress
        prog = Progress(raw.path("study_progress.json"), total=None, every_s=self.progress_every_s,
                        label=f"study {self.spec.id}", done=len(data.done()))
        stop_hb = threading.Event()

        def heartbeat():
            while not stop_hb.wait(self.heartbeat_s):
                prog.set(prog.done)
        hb = threading.Thread(target=heartbeat, daemon=True)
        hb.start()
        cap = self.spec.cap_usd if cap_usd is None else cap_usd
        state = dict(reason=None, units=[], n=0, last_n=0, last_t=0.0, force=False, incomplete=False, exception=None,
                     in_compute=False, cb=False, cb_exc=False)
        sync = None
        if self.hf_sync_cfg and raw is self.raw:
            from studygate.exp.hf_sync import HfSync
            c = self.hf_sync_cfg
            sync = HfSync(raw.root, c["prefix"], every=c.get("every") or 20, evict=bool(c.get("evict")), io=c.get("io"),
                          log=self.log).start()
            self.log(f"hf-sync on: results go to {c['prefix']} every {sync.every} units and after each wave"
                     f"{', local npz evicted once verified' if sync.evict else ''}")

        def should_stop():
            return state["reason"]          # the cancel reason (truthy) or None

        def on_result(uid, res):
            state["cb"] = True
            try:
                _on_result(uid, res)
            except BaseException:
                state["cb_exc"] = True        # the study's own scoring or health code raised, not the compute
                raise
            finally:
                state["cb"] = False

        def _on_result(uid, res):
            if sync:
                sync.notify(uid)            # records the id only; the upload runs in its own thread
            self.score(uid, res, raw)
            prog.step(note=uid)
            reason = self.check_health_due(state, data)
            if reason and self.hold_on_fail_minutes > 0:
                from studygate.exp.compute import StopReason
                reason = StopReason(reason, self.hold_on_fail_minutes,
                                    lambda: [u["unit_id"] for u in state["units"]
                                             if self._failed_result(raw.result(u["unit_id"]))])
            spent = getattr(compute, "accrued_usd", compute.spent_usd)() + self.eval_cost(raw)   # actual, not worst case
            if reason is None and cap and spent >= cap:
                reason = f"spend {spent:.2f} USD reached cap_usd {cap:.2f}"
            if reason and state["reason"] is None:
                state["reason"] = reason
                self.log(f"cancelling: {reason}")
                self._event(raw, "cancel", reason=reason)
        try:
            for k, units, sha in self._waves(raw, data, plan, max_waves):
                if sha:
                    self._event(raw, "wave", k=k, n=len(units), sha256=sha)
                todo = [u for u in units if raw.result(u["unit_id"]) is None]
                skipped = [(u["unit_id"], why) for u in todo if (why := self.skip_unit(u, data))]
                if skipped:
                    gone = {i for i, _ in skipped}
                    todo = [u for u in todo if u["unit_id"] not in gone]
                    self.log(f"wave {k}: {len(skipped)} unit(s) left unrun by the study: " + "; ".join(f"{i} ({why})" for i, why in skipped[:5]) + (" ..." if len(skipped) > 5 else ""))
                    self._event(raw, "units_skipped", k=k, units=[dict(unit_id=i, why=why) for i, why in skipped])
                    if hasattr(compute, "skip_units"):       # a pool queue from an earlier run may still hold them
                        compute.skip_units(dict(skipped))
                for u in units:                       # resume: score results that landed before a restart
                    if raw.result(u["unit_id"]) is not None:
                        self.score(u["unit_id"], raw.result(u["unit_id"]), raw)
                prog.total = len(data.sent())
                state["units"] = units
                ran = bool(todo)
                while todo:
                    self.log(f"wave {k}: {len(todo)} of {len(units)} units to run")
                    state["in_compute"] = True
                    out = compute.submit(todo, raw, on_result=on_result, should_stop=should_stop)
                    state["in_compute"] = False       # left set when submit raises: the failure is the compute's
                    if out.get("left") and not out.get("stopped"):
                        state["incomplete"] = True      # the pool ended with units unfinished (a deadline, a lost host)
                    if out.get("pool_error"):
                        state["reason"] = state["reason"] or f"pool error: {out['pool_error']}"
                    if out.get("held") and self._hold(raw, compute, out["held"]):   # held, fixed and resumed
                        state["reason"] = None
                        todo = [u for u in units if raw.result(u["unit_id"]) is None]
                        continue
                    break
                if sync:
                    sync.kick()                           # the wave's results go up now
                if not state["reason"] and ran:      # the tail of a wave is always checked
                    state["reason"] = self.check_health(data)
                    if state["reason"]:
                        self.log(f"cancelling: {state['reason']}")
                        self._event(raw, "cancel", reason=state["reason"])
                if state["reason"]:
                    break
        except BaseException as e:
            state["exception"] = e
            raise
        finally:
            end = None
            if self.keep_warm_minutes > 0:
                end = self._classify_end(state, data, raw, compute)
                self.log(f"keep-warm: the host is {'kept' if end['keep'] else 'closed'} "
                         f"({end['kept_after'] or end['closed_because']})")
            keep = self.keep_warm_minutes if end and end["keep"] else 0.0
            summary = compute.close(keep_warm=keep, end=end) if self.keep_warm_minutes > 0 else compute.close()
            stop_hb.set()
            prog.close(error=state["reason"])
            hf = sync.close() if sync else None            # flush and verify everything; the manifest is in the run dir
            if hf:
                self.log(f"hf-sync done: {hf['uploaded']} file(s) verified, {hf['evicted']} evicted, "
                         f"{hf['pending_units']} unit(s) pending, {hf['failures']} failure(s)")
        self._event(raw, "end", reason=state["reason"], summary=summary, hf_sync=hf)
        return dict(cancelled=state["reason"], summary=summary, done=len(data.done()), sent=len(data.sent()), hf_sync=hf)

    def _classify_end(self, state, data, raw, compute):
        """Keep the warm host or close it (``warm.classify_end``): study-level failures keep it, money, time and host
        failures close it. A Ctrl-C first cuts the running orders, so the kept host has nothing left running."""
        from studygate.exp import warm as W
        exc = state["exception"]
        if isinstance(exc, KeyboardInterrupt) and hasattr(compute, "stop"):
            try:
                compute.stop(raw, "driver interrupted")
            except Exception as e:    # noqa: BLE001  the host check in ``leave`` still decides
                self.log(f"keep-warm: could not cancel the pool after the interrupt ({e!r})")
        failed, oom = 0, False
        try:
            for u in data.done():
                res = u["result"] or {}
                bad = u["status"] == "error" or (res.get("episode") or {}).get("end") == "error"
                failed += bool(bad)
                oom = oom or (bad and "out of memory" in str(res.get("error") or "").lower())
        except Exception:     # noqa: BLE001  unreadable results: not a reason to close, the other checks still apply
            pass
        host_exc = exc is not None and state["in_compute"] and not state["cb_exc"]
        return W.classify_end(reason=state["reason"], incomplete=state["incomplete"], exception=exc,
                              host_exception=host_exc, failed_units=failed, oom=oom)

    hf_sync_cfg = None               # dict(prefix, every, evict, io): set by ``run`` (cli) for lambda runs; None = off
    warm_attach = None               # the warm-registry host this run joins (set by ``run``, cli)
    keep_warm_minutes = 0.0          # ``run --keep-warm MINUTES``: leave the GPU host idle after a normal end
    disk_free_bytes = None           # tests: a function returning the free bytes in place of ``shutil.disk_usage``

    def output_mb(self):
        """Optional hook: the study's whole output in MB (results, npz). None: estimated as units x the smoke receipt's
        ``unit_mb``. Used by the pre-launch disk check."""
        return None

    def expected_units(self):
        """Optional hook: how many units the study sends in all. Default: an int ``max_units`` / ``n_units`` / ``units``
        in the spec's locked ``waves`` block, else None (the disk check then warns and skips)."""
        for k in ("max_units", "n_units", "units"):
            if isinstance(self.spec.waves.get(k), int):
                return self.spec.waves[k]
        return None

    def disk_problems(self):
        """The pre-launch disk check (rule: refuse, with a clear message, when free disk is below the estimated output plus
        2 GB, unless ``--hf-sync`` eviction covers it). Output already on disk counts as used."""
        from studygate.exp import hf_sync as H
        rec = self.record.smoke_receipt() or {}
        units = self.expected_units()
        if units is not None:
            units = max(units - len(self.data().done()), 0)
        cfg = self.hf_sync_cfg or {}
        free = (self.disk_free_bytes or (lambda: H.free_bytes(self.raw.root)))()
        msg = H.disk_problem(free, units, rec.get("unit_mb"), rec.get("unit_json_mb", 0.0), evict=bool(cfg.get("evict")),
                             every=cfg.get("every") or H.DEFAULT_EVERY, total_mb=self.output_mb())
        if msg:
            return [R.Problem("disk", msg)]
        if self.output_mb() is None and not (units and rec.get("unit_mb")) and self.spec.kind == "gpu":
            self.log("disk check skipped: no output estimate (add output_mb() or expected_units() to the study, "
                     "and run smoke so the receipt has unit_mb)")
        return []

    hold_on_fail_minutes = 0.0       # ``run --hold-on-fail MINUTES``: keep the booted GPUs after a failed health check
    hold_poll_s = 2.0
    spec_path = "<study.json>"

    @staticmethod
    def _failed_result(res):
        return bool(res) and (res.get("status") == "error" or (res.get("episode") or {}).get("end") == "error")

    def _hold(self, raw, compute, doc):
        """The hold, made hard to miss: ``HELD.json`` in the raw folder and a row in the held registry (``warm status``
        lists it) for as long as the hold lasts, then the wait (``_hold_wait``). True when resumed."""
        from studygate.exp import warm as Wm
        entry = Wm.held_entry(raw.root, self.spec.id if hasattr(self, "spec") else None, doc, self.spec_path)
        try:
            cio.write_json(raw.path(Wm.HELD_FILE), entry)
            Wm.held_register(entry)
        except OSError as e:   # noqa: BLE001  the flag must never stop the hold itself
            self.log(f"held flag not written ({e})")
        try:
            return self._hold_wait(raw, compute, doc)
        finally:
            Wm.held_clear(raw.root)
            try:
                os.remove(raw.path(Wm.HELD_FILE))
            except OSError:
                pass

    def _hold_wait(self, raw, compute, doc):
        """The pool is holding its GPUs after a failed health check: print how to go on, then wait for ``RESUME`` (a
        fresh checkout's code goes to the host, then the pending units run), ``RELEASE`` (close at once) or the hold's
        end. True when resumed."""
        until = time.strftime("%H:%M:%S UTC", time.gmtime(doc["until"]))
        cmd = f"python -m studygate.exp {{}} {self.spec_path}"
        self.log(f"HOST HELD until {until} ({doc['minutes']:g} min, {doc['hourly_usd']:.2f} USD/h, "
                 f"{len(doc['requeued'])} failed units reopened): fix the code, then "
                 f"`{cmd.format('resume')} --code-dir <fresh checkout>` or `{cmd.format('release')}` to close it now")
        self._event(raw, "hold", until=doc["until"], hourly_usd=doc["hourly_usd"], reason=doc["reason"])
        for name in ("RESUME", "RELEASE", "RESUME_RESULT"):
            try:
                os.remove(raw.path(name))
            except OSError:
                pass
        while True:
            if os.path.exists(raw.path("RELEASE")):
                compute.release("released by the user")
                self.log("hold released: closing the host")
                return False
            if os.path.exists(raw.path("RESUME")):
                req = cio.read_json(raw.path("RESUME"), {}, missing_ok=True) or {}
                os.remove(raw.path("RESUME"))
                res = compute.resume(req.get("code_dir") or ".")
                cio.write_json(raw.path("RESUME_RESULT"), res)
                if res["ok"]:
                    self.log(f"resumed from {req.get('code_dir')}: the pending units run on the held host")
                    self._event(raw, "resume", code_dir=req.get("code_dir"))
                    return True
                self.log(f"resume failed, still held: {res['errors']}")
            elif not compute.held():
                self.log("hold ended (no resume in time): the host is closed")
                return False
            time.sleep(self.hold_poll_s)

    @staticmethod
    def _event(raw, kind, **kw):
        os.makedirs(raw.root, exist_ok=True)
        import json
        with open(raw.path("events.jsonl"), "a") as fh:
            fh.write(json.dumps(dict(t=round(time.time(), 3), event=kind, **kw), sort_keys=True, default=str) + "\n")

    # ------------------------------------------------------------------------------------------ lifecycle steps
    def validate(self):
        return self.problems("validate")

    def host_config(self):
        """The host config of this study: the default host config plus ``host_overrides()``; under ``STUDYGATE_TEST=1``
        the test values and the tiny model."""
        from studygate.common.hostcfg import build_cfg
        return build_cfg([O.HOST_MODULE], self.host_overrides())

    def host_overrides(self):
        """What this study changes in the default host config: the model (the spec's ``models.run``, written once, in
        the spec), the hardware (the spec's GPU types and worst-case price), its own op modules, and last the Study's
        ``config_overrides`` (which win; a Study that sets ``model.run`` there chooses the model itself)."""
        over = {}
        run = self.spec.models.get("run")
        if run is not None:
            over["model.study"] = dict(repo=run.repo, revision=run.revision, tokenizer_revision=run.revision)
            over["model.run"] = "model.study"
        if self.spec.hardware.gpu_types:
            over.update({"host.instance_types": list(self.spec.hardware.gpu_types),
                         "host.hourly_usd": self.spec.hardware.worst_hourly_usd})
        if self.op_files:
            over["exp.op_modules"] = [O.module_name(p) for p in self.op_paths()]
        over.update(dict(getattr(self, "config_overrides", {}) or {}))
        return over

    def smoke_pool_local(self, units, raw=None, compute=None):
        """One unit of each distinct op in ``units`` through the ``pool-local`` backend: the real ``nm_job.py`` host code
        on this machine (the tiny model under STUDYGATE_TEST=1), so a unit the host cannot run or save fails here and not on
        the first paid GPU unit. {kinds, ok, n_units, error}. ``compute``: tests pass a pool over a toy backend."""
        from studygate.exp.compute import make_compute
        raw = raw or RawStore(self.raw.path("smoke_pool_local"))
        one = {}
        for u in units:
            one.setdefault(u["op"], {k: v for k, v in u.items() if k != "wave"})
        kinds = sorted(one)
        out = dict(kinds=kinds, ok=False, n_units=len(one), error=None)
        if not one:
            out["error"] = "no GPU units to send"
            return out
        try:
            comp = compute or make_compute(self.spec, "pool-local", raw, cfg=self.host_config(), caller=self.caller,
                                           pool_over=getattr(self, "pool_overrides", None), max_gpus=1,
                                           before_order=getattr(self, "before_order", None),
                                           op_files=self.op_paths(), local_ops=self.local_ops())
            res = self._execute(raw, comp, lambda data: [] if data.sent() else [dict(u) for u in one.values()],
                                max_waves=1, cap_usd=0)
            data = StudyData(self.record, raw, self.spec)
            bad = [u["unit_id"] for u in data.units() if u["status"] != "ok"]
            if bad or res.get("cancelled"):
                out["error"] = res.get("cancelled") or f"units not ok on the pool-local host: {bad[:5]}"
            else:
                out["ok"] = True
        except Exception as e:   # noqa: BLE001  recorded in the receipt
            out["error"] = f"{type(e).__name__}: {e}"
        return out

    def smoke_started(self):
        """Mark the smoke receipt "not passed" until the smoke run that is starting writes its own result. A run that is
        killed, times out or crashes where nothing catches it then leaves no earlier pass for a paid run to accept."""
        self.record.write_smoke_receipt(dict(spec_hash=spec_hash(self.spec), code_hash=self.code_hash(), passed=False,
                                             at=_now(), n_units=0,
                                             problems=[], error=SMOKE_UNFINISHED))

    def smoke(self, compute=None, pool_local=False, host_pass_skipped=False):
        """A CPU run of the first ``smoke_units_n`` units through the local backend, then ``analyze``. Writes the
        smoke receipt that ``run`` requires for this exact spec hash. ``host_pass_skipped`` (the command's
        ``--no-pool-local``): the receipt says that the pass through the real host code was skipped on purpose, and
        a run on a rented GPU then refuses it (rule ``smoke_passed``)."""
        import shutil
        from studygate.exp.compute import ApiCompute, LocalCompute
        # Every smoke run starts from nothing. Results left by an earlier smoke run were once counted as done: a second
        # `smoke` then ran no unit and still wrote "passed", for code or a spec that had never run.
        self.smoke_started()
        for name in SMOKE_FOLDERS:
            shutil.rmtree(self.raw.path(name), ignore_errors=True)
        raw = RawStore(self.raw.path("smoke"))
        first = {}
        real_caller, real_evals = self.caller, self._evals
        self.caller, self._evals = self.smoke_caller(raw), None      # a smoke run never calls a paid API

        def plan(data):
            if data.sent():
                return []
            units = self.smoke_plan(data)
            first["n"] = len(units)
            return units
        problems = [str(p) for p in R.errors(self.problems("validate", test_model_ok=True))]
        out, err = None, None
        try:
            api = getattr(self, "smoke_api", None) or ApiCompute(self.caller, self.local_ops())
            out = self._execute(raw, compute or LocalCompute(api=api, op_files=self.op_paths()), plan,
                                max_waves=1, cap_usd=0)
            data = StudyData(self.record, raw, self.spec)
            bad = [u["unit_id"] for u in data.done() if u["status"] != "ok"]
            if bad:
                err = f"units failed in the smoke run: {bad[:5]}"
            else:
                self.analyze(data)
        except Exception as e:   # noqa: BLE001  recorded in the receipt
            err = f"{type(e).__name__}: {e}"
        pl = None
        if pool_local and err is None and self.spec.kind == "gpu":
            gpu_units = [u for u in StudyData(self.record, raw, self.spec).sent() if O.OPS.get(u["op"]) and O.OPS[u["op"]].gpu]
            if gpu_units:
                pl = self.smoke_pool_local(gpu_units)
                if not pl["ok"]:
                    err = f"pool-local smoke failed: {pl['error']}"
        self.caller, self._evals = real_caller, real_evals
        passed = not problems and err is None and (out or {}).get("done", 0) > 0
        rec = dict(spec_hash=spec_hash(self.spec), code_hash=self.code_hash(), passed=passed, at=_now(), n_units=first.get("n", 0),
                   problems=problems, error=err)
        if pl is not None:
            rec["pool_local"] = pl
        elif host_pass_skipped and self.spec.kind == "gpu":
            rec["host_pass_skipped"] = True
        from studygate.exp.hf_sync import unit_sizes_mb
        mb, jmb = unit_sizes_mb(raw.root)
        if mb:
            rec.update(unit_mb=round(mb, 4), unit_json_mb=round(jmb, 4))   # the disk check's per-unit size
        self.record.write_smoke_receipt(rec)
        return rec

    def smoke_plan(self, data):
        """The smoke run's units from the first wave: the first ``smoke_units_n`` units of each arm (units without an
        arm count as one arm). Override to shrink args."""
        first = self.next_units(StudyData(self.record, RawStore(self.raw.path("smoke_empty")), self.spec))
        seen, out = {}, []
        for u in first:
            k = u.get("arm")
            if seen.get(k, 0) < self.smoke_units_n:
                seen[k] = seen.get(k, 0) + 1
                out.append(u)
        return out

    def lock(self, amend=None):
        """Write lock.json the first time; record a deadline extension or a user amendment after that. Every call (each
        ``run``) also stores ``run_code_hash``: the hash of the study code (``study.py`` and its op files) this run uses,
        so ``report`` can say later when the code that scored the data is not the code that ran. ``smoke`` never locks,
        so a new smoke does not move it."""
        lock = self.record.lock()
        now = _now()
        if not lock:
            lock = dict(locked_hash=locked_hash(self.spec), locked_doc=locked_doc(self.spec),
                        spec_hash=spec_hash(self.spec), at=now, extensions=[], amendments=[], run_mode=run_mode())
        elif lock["locked_hash"] != locked_hash(self.spec):
            ext = R.deadline_extension(lock, self.spec)
            if ext is not None:
                lock["extensions"].append(dict(at=now, max_minutes_from=lock["locked_doc"]["max_minutes"],
                                               max_minutes_to=ext))
            elif amend:
                lock["amendments"].append(dict(at=now, words=amend, from_hash=lock["locked_hash"],
                                               to_hash=locked_hash(self.spec)))
            else:
                raise SpecError([p for p in self.problems("run") if p.rule == "locked_unchanged"])
            lock.update(locked_hash=locked_hash(self.spec), locked_doc=locked_doc(self.spec),
                        spec_hash=spec_hash(self.spec))
        lock.update(run_code_hash=self.code_hash(), run_code_at=now)
        self.record.write_lock(lock)
        return lock

    def run(self, compute=None, amend=None):
        # a test model is refused on a paid host (backend lambda, or unknown); local and pool-local runs stay on this machine
        errs = R.errors(self.problems("run", amend=amend, test_model_ok=getattr(self, "backend", None) in ("local", "pool-local")))
        if errs:
            raise SpecError(errs)
        self.clear_stale_controls()
        disk = self.disk_problems() + self.api_key_problems()
        if disk:
            raise SpecError(disk)
        self.lock(amend)
        self.mark_run_mode()
        compute = compute or self.compute
        if compute is None:
            raise ValueError("run needs a compute backend (studygate.exp.compute.make_compute)")
        out = self._execute(self.raw, compute)
        self.record.add_receipt(dict(at=_now(), usd=round((out["summary"] or {}).get("usd", 0.0) + self.eval_cost(), 4),
                                     backend=(out["summary"] or {}).get("backend"), done=out["done"],
                                     cancelled=out["cancelled"]))
        self.cancel_reason = out["cancelled"]
        return out

    def clear_stale_controls(self):
        """Before any launch: STOP, CANCEL or HOLD left in the work dir by a pool that has ended would close the new
        host at once ("no launch: stop file"). Move them aside (``<name>.<stamp>``, logged, in events.jsonl). A live
        pool's files are never touched; an unclear holder (pid alive, status stale) refuses the run."""
        from studygate.infra import gpu_pool as GP
        try:
            moved = GP.clear_stale_controls(self.raw.root, log=self.log)
        except RuntimeError as e:
            raise SpecError([R.Problem("stale_control", str(e), "a paid GPU booted and closed at once")]) from None
        if moved:
            self._event(self.raw, "stale_controls_moved", files=moved)
        return moved

    def reopen_errors(self, wave=None):
        """Put the units whose result is an error back in the queue (``run --retry-errors``, ``reopen``): each result
        folder moves to ``results_err_<stamp>/<unit_id>`` (evidence stays), the pool queue reopens the unit (a unit the
        pool gave up on gets fresh tries) and the run's events say what was reopened. ``wave``: only that wave (0-based).
        Refuses while a pool is live (or unclear). Returns the reopened unit ids."""
        from studygate.infra import gpu_pool as GP
        state, why = GP.pool_liveness(self.raw.root)
        if state in ("live", "unclear"):
            raise SpecError([R.Problem("pool_live", f"a pool may be running in {self.raw.root} ({why}); "
                                       "reopen only after it has ended", "two writers on one results folder")])
        bad = [u["unit_id"] for u in self.data().sent()
               if (wave is None or u["wave"] == wave) and self._failed_result(self.raw.result(u["unit_id"]))]
        if not bad:
            return []
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        dest = self.raw.path(f"results_err_{stamp}")
        k = 1
        while os.path.exists(dest):
            k += 1
            dest = self.raw.path(f"results_err_{stamp}.{k}")
        os.makedirs(dest)
        for uid in bad:
            os.replace(self.raw.result_dir(uid), os.path.join(dest, uid))
        reopened = []
        units_file = self.raw.path("units.jsonl")
        if os.path.exists(units_file):
            q = GP.UnitQueue(self.raw.root, est=lambda row: 0.0)
            q.load()
            reopened = q.retry_errors(bad, "exp reopen: errored result moved to " + os.path.basename(dest))
        self._event(self.raw, "reopen_errors", wave=wave, units=bad, queue_reopened=len(reopened),
                    moved_to=os.path.basename(dest))
        self.log(f"reopen: {len(bad)} errored result(s) moved to {os.path.basename(dest)}/, "
                 f"{len(reopened)} reopened in the pool queue")
        return bad

    def watch(self):
        st = cio.read_json(self.raw.path("study_progress.json"), default={}) or {}
        m = self.metrics(self.data())
        return dict(progress=st, metrics=m, cancelled=self._last_cancel())

    def _last_cancel(self):
        p = self.raw.path("events.jsonl")
        if not os.path.exists(p):
            return None
        reason = None
        for e in cio.read_jsonl(p):
            if e.get("event") == "cancel":
                reason = e.get("reason")
        return reason

    def analysis_problems(self):
        """Why ``analyze`` and ``report`` may not score this study yet. The verdict uses today's spec (its bar and
        primary measure), so it must be the plan that was locked: a spec edited after data exists, with no amendment in
        ``lock.json``, would give a verdict that no reader can tell was changed. A study with data but no lock cannot be
        checked at all. A fresh study with no data and no lock is fine (nothing was locked yet)."""
        lock = self.record.lock()
        spec = os.path.relpath(self.record.path("study.json"))
        if not lock:
            have = self.earlier_data()
            if not have:
                return []
            return [R.Problem("lock_missing", "this study holds data (" + ", ".join(have) + ") but lock.json is "
                              "missing, so the plan it ran under cannot be checked and no verdict is given. Restore "
                              f"lock.json from git (git checkout -- {os.path.relpath(self.record.path('lock.json'))})",
                              "a verdict scored against a plan that may have changed after data existed")]
        if lock.get("locked_hash") == locked_hash(self.spec):
            return []
        return [R.Problem("locked_unchanged", f"a locked field of {spec} (question, primary measure, bar, stop rule, "
                          "caps, arms, seeds, generation caps) differs from lock.json, so the verdict would use a plan "
                          "that was changed after it was locked, with no amendment on record. Either restore study.json "
                          f"(git checkout -- {spec}), or record the change in the user's own words: python -m "
                          f"studygate.exp run {spec} --amend \"<the user's words>\" (same backend as before; it sends "
                          "only units that have no result yet), then analyze again",
                          "changing the bar or primary measure after seeing data")]

    def do_analyze(self):
        """The confirmatory analysis: the study's ``analyze`` over the loader, plus the bar on the primary measure.
        Refuses (``SpecError``) when the spec no longer matches ``lock.json`` (``analysis_problems``)."""
        bad = self.analysis_problems()
        if bad:
            raise SpecError(bad)
        data = self.data()
        res = dict(self.analyze(data))
        prim = self.spec.primary[0].name if self.spec.primary else None
        value = (res.get("measures") or {}).get(prim)
        met = bar_met(self.spec.bar, value if isinstance(value, (int, float)) else None)
        modes = self.stored_modes()
        ran, source = self.ran_code_hash()
        res.update(label="confirmatory", study=self.spec.id, spec_hash=spec_hash(self.spec), at=_now(),
                   code_hash=self.code_hash(), run_code_hash=ran, run_code_source=source,
                   run_mode=modes["store"] or modes["lock"],
                   primary=dict(name=prim, value=value), bar=dict(rule=getattr(self.spec.bar, "rule", None),
                                                                 threshold=getattr(self.spec.bar, "threshold", None),
                                                                 met=met),
                   cancelled=self._last_cancel())
        warning = self.code_change_text(res)
        if warning:
            res["warning"] = warning
            self.log("warning: " + warning)
        self.record.write_analysis(res)
        return res

    def ran_code_hash(self):
        """(hash, file) of the study code the last run used: ``run_code_hash`` in lock.json, written by every ``run``.
        A lock written before that field existed falls back to the smoke receipt's ``code_hash`` (the code that run
        checked; a new smoke moves it). (None, None) when neither has one."""
        ran = (self.record.lock() or {}).get("run_code_hash")
        if ran:
            return ran, "lock.json"
        ran = (self.record.smoke_receipt() or {}).get("code_hash")
        return (ran, "smoke_receipt.json") if ran else (None, None)

    @staticmethod
    def code_change_text(a):
        """A warning when the study code that scored ``a`` (an analysis.json document) is not the code that ran.
        The lock covers the spec only: ``analyze`` in study.py can change after data exists and change the verdict.
        This is not a refusal; it puts the change in front of the reader. "The code that ran" is ``run_code_hash`` in
        lock.json, which every run writes (``ran_code_hash``)."""
        now, ran = a.get("code_hash"), a.get("run_code_hash")
        if not now or not ran or now == ran:
            return ""
        where = a.get("run_code_source") or "smoke_receipt.json"
        return (f"the analysis code changed since the run. The study code that scored these numbers (study.py and its "
                f"op files, hash {now[:12]}) is not the code that ran (hash {ran[:12]} in {where}). A change "
                "to analyze() can change the verdict: read the change (git diff, git log -p) before you trust it")

    def amendment_lines(self):
        """The top of the report: every change to the locked plan after data existed, in the user's words, so a
        reader sees it before any number. Empty when the plan was never changed."""
        lock = self.record.lock() or {}
        ams, exts = list(lock.get("amendments") or []), list(lock.get("extensions") or [])
        if not ams and not exts:
            return []
        out = ["## Amendments to the locked plan", "",
               f"**The plan was changed after it was locked ({len(ams)} amendment(s), {len(exts)} deadline "
               "extension(s)). Read the numbers below with that in mind.**", ""]
        for i, am in enumerate(ams, 1):
            out.append(f"- Amendment {i} ({am.get('at', '?')}): \"{am.get('words', am.get('owner_words', ''))}\" "
                       f"(locked hash {str(am.get('from_hash', '?'))[:12]} to {str(am.get('to_hash', '?'))[:12]})")
        for i, ex in enumerate(exts, 1):
            out.append(f"- Deadline extension {i} ({ex.get('at', '?')}): max_minutes {ex.get('max_minutes_from')} "
                       f"to {ex.get('max_minutes_to')}")
        return out + [""]

    def report(self):
        """RESULTS.md skeleton: "Short answer" first, then setup, results, what it means, limits. Numbers come from
        results/analysis.json; prose is left for the author."""
        bad = self.analysis_problems()     # a stored analysis.json is checked too: the spec may have changed since
        if bad:
            raise SpecError(bad)
        a = self.record.analysis()
        ran, _ = self.ran_code_hash()
        if (not a or a.get("spec_hash") != spec_hash(self.spec) or a.get("code_hash") != self.code_hash()
                or a.get("run_code_hash") != ran):
            a = self.do_analyze()        # scored under another spec, other study code or another smoke: score again
        s = self.spec
        p = a["primary"]
        verdict = {True: "met", False: "not met", None: "not decided by rule"}[a["bar"]["met"]]
        warning = self.code_change_text(a)
        warn = [f"**Warning: {warning}.**", ""] if warning else []
        lines = [f"# {s.id}: results", ""] + warn + self.amendment_lines() + ["## Short answer", "",
                 f"The primary measure {p['name']} is {_fmt(p['value'])}; the bar ({_bar_text(s.bar)}) is {verdict}."]
        if a.get("run_mode") == "test":
            lines += ["", "**This is a test run** (STUDYGATE_TEST=1: the tiny test model and mock API replies). The numbers "
                      "check the plumbing. They are not results."]
        if a.get("cancelled"):
            lines.append(f"The run stopped early: {a['cancelled']}.")
        lines += ["", "TODO: one or two plain sentences on what this answers.", "", "## Setup", "",
                  f"Question: {s.question}", "", f"Arms: {', '.join(f'{x.name} ({x.role})' for x in s.arms)}.",
                  f"Cap {s.cap_usd:.2f} USD; worst case {s.worst_case_usd():.2f} USD; spec "
                  f"`{a['spec_hash'][:12]}`.", "", "## Results", "", "| Measure | Value |", "|---|---|"]
        for k, v in (a.get("measures") or {}).items():
            lines.append(f"| {k}{' (primary)' if k == p['name'] else ''} | {_fmt(v)} |")
        spent = sum(float(r.get("usd") or 0) for r in self.record.receipts())
        lines += ["", f"Spent: {spent:.4f} USD (receipts/costs.jsonl). Numbers: results/analysis.json."]
        for use in s.evaluators:          # a grader that left units unscored (a judge reply cut at its limit, say)
            rows = self.raw.scores(use.name)
            unscored = sum(1 for r in rows.values() if r.get("value") is None)
            if unscored:
                lines.append(f"The grader {use.name} left {unscored} of {len(rows)} units without a score: its measures "
                             f"rest on the other {len(rows) - unscored} (scores/{use.name}.jsonl in the raw store says why).")
        host = cio.read_json(self.raw.path("warm_host", "shared_receipt.json"), default=None, missing_ok=True)
        if host and host.get("shared_idle") and host.get("total_usd") is not None:
            # a study's own receipt counts its seconds on the GPU; the machine's other time belongs to whoever started it
            extra = float(host["shared_idle"]["usd"])
            state = "the machine is closed" if host.get("closed") else "so far: the machine is still open"
            lines += [f"This study started the GPU, so it also carries the machine's boot, idle and close time: "
                      f"{extra:.4f} USD ({state}). To settle in the ledger: {spent + extra:.4f} USD. The whole machine "
                      f"cost {float(host['total_usd']):.4f} USD, an upper bound from its receipt."]
        lines += ["", "## What it means", "", "TODO", "", "## Limits", "", "TODO", ""]
        ex = sorted(os.listdir(self.record.path("explore"))) if os.path.isdir(self.record.path("explore")) else []
        if ex:
            lines += ["## Exploratory (not pre-registered)", ""] + [f"- explore/{n}" for n in ex] + [""]
        text = "\n".join(lines)
        with open(self.record.path("RESULTS.md"), "w") as fh:
            fh.write(text)
        return text

    def lifecycle(self, compute=None, amend=None):
        self.run(compute, amend)
        self.do_analyze()
        return self.report()


def _empty(res):
    if "samples" in res:
        return all(not (s.get("text") or "").strip() for s in res["samples"])
    if "episode" in res:
        return not any((m.get("content") or "").strip() for m in res["episode"]["messages"] if m["role"] == "assistant")
    return False


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, dict):
        return ", ".join(f"{k} {_fmt(x)}" for k, x in v.items())
    return str(v)


def _bar_text(bar):
    if bar is None:
        return "none"
    return bar.text if bar.rule == "custom" else f"{bar.measure} {bar.rule} {bar.threshold:g}"


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_experiment(spec_path, **kw) -> Experiment:
    """The study's Experiment: ``Study`` in study.py next to the spec (``Experiment`` itself when there is none). A
    follow-up's study.py usually defines only ``analyze``: its default ``next_units`` feeds the parent's outputs to the
    added op."""
    folder = os.path.dirname(os.path.abspath(spec_path))
    path = os.path.join(folder, "study.py")
    if not os.path.exists(path):
        return Experiment(spec_path, **kw)
    sp = importlib.util.spec_from_file_location(f"exp_study_{os.path.basename(folder)}", path)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod.Study(spec_path, **kw)
