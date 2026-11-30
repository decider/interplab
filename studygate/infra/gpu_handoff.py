"""Warm-GPU hand-off between sessions, through the GPU board (``gpu_board.py``).

When a study ends, keep-warm leaves its shared host idle for up to ``warm_until``. With a board configured, the
session also posts an *offer* for that host. A session on the same code can *take* it instead of paying for a
new boot. If nobody takes it by ``warm_until``, the old release applies (``python -m studygate.exp warm release``).

**The board is data, never approval.** An offer gives no right to use the GPU. Taking it is new spending: the taker
needs its own approval and its own ledger reservation (``--reserved-usd``), and its own cost-cap controller
runs on that reservation. The offerer never approves, pays for or controls the taker's work.

What an offer holds: instance id, GPU type, model loaded, the host's deadline, ``warm_until``, the price, and a code
fingerprint, the same check ``shared_host.SharedBackend.check`` makes ("a study attaches only if its host files and
package pins equal the host's"): sha256 of the host's file manifest and package pins. No IP, Jupyter link or token.

Re-attach needs only the Lambda API and the taker's own key. The instance listing carries ``ip``, ``jupyter_url`` and
``jupyter_token`` of every instance on the account (``gpu_access.summarize`` reads those three fields; ``lambda_session
.jupyter`` builds the endpoint from them). The taker rebuilds a session directory from the listing
(``lambda_session.rebuild``), writes its own ``host.json`` from the offer, and starts its own controller, watchdog and
side fetcher (``shared_host.restart_helpers``). Nothing secret is on the board.

The order, so the host is never unwatched and is watched by two only for a short overlap::

    offerer                                         taker
    offer posted (state offered)
                                                    take claim written (state claimed, fingerprint checked)
    grants the earliest matching claim (granted)
                                                    rebuilds the session dir, starts its controller and watchdog,
                                                    checks they stay up and Jupyter answers
                                                    take state attached  (handoff_unix = when its share began)
    sees "attached": only now stops its controller,
    watchdog and fetcher; host record -> handed_off;
    offer state handed_off

Money: the offerer's share of the host ends at ``handoff_unix`` and the taker's begins there. ``receipt_lines`` gives
each side's ledger lines the way ``shared_host receipt`` does (a share per study plus the shared idle line); the
offerer's host record carries ``handed_off_unix`` and the taker's starts its receipt at the same instant.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import types

from studygate.common import io as cio
from studygate.exp import warm as W
from studygate.infra import gpu_board as GB
from studygate.infra import shared_host as SH

GRANT_TTL_S = 180.0        # a granted taker has this long to attach, else the offer opens again
MIN_TAKE_S = 180.0         # an offer with less than this left is not taken
SETTLE_S = 3.0             # helpers must still be up this long after they start
HELPER_MARK = "gpu-board-helper"      # argv marker of the emulated helpers (STUDYGATE_TEST only)
OPEN_STATES = ("offered", "granted")
#: Host files the supervisor and worker import once at host start: a different copy cannot be swapped in later, so
#: these must be identical for any hand-over. Every other host file is a handler or library module, imported by bare
#: name from the job dir at each slot start: a name the host lacks can be added (new files only), never replaced.
CORE_FILES = ("nm_shared.py", "nm_job.py", "nm_orders.py", "nm_config.py", "progress.py", "runner.py")
WATCHER_FILE = "board_serve.json"


class TakeRefused(RuntimeError):
    """The offer cannot be taken (other code, too little time, already granted, gone). Nothing was started."""


def is_test():
    return os.environ.get("STUDYGATE_TEST") == "1"


# ------------------------------------------------------------------------------------------------ the fingerprint
def fingerprint(manifest, pins):
    """sha256 of the host's file manifest and package pins (the two things ``SharedBackend.check`` compares)."""
    return hashlib.sha256(json.dumps(dict(manifest=manifest, pins=pins), sort_keys=True).encode()).hexdigest()


def local_identity(cfg=None, files=None):
    """``(manifest, pins)`` of this checkout, built the way ``SharedHost.start`` builds a host's."""
    cfg = cfg or SH.host_cfg("model.default", ["gpu_1x_h100_pcie"], 1.0)
    return SH.manifest(files or SH.host_job_files()), {k: cfg[k] for k in SH.PIN_KEYS}


def mismatch_reasons(offer, manifest, pins):
    """Every reason this checkout's host code differs from the offered host's (empty: it matches)."""
    out = []
    theirs = offer.get("manifest") or {}
    for name in sorted(set(theirs) | set(manifest)):
        if name not in theirs:
            out.append(f"{name}: not on the offered host")
        elif name not in manifest:
            out.append(f"{name}: on the offered host, not in this checkout")
        elif theirs[name] != manifest[name]:
            out.append(f"{name}: differs from the offered host's copy")
    for k, v in (offer.get("pins") or {}).items():
        if pins.get(k) != v:
            out.append(f"{k}: {pins.get(k)!r} differs from the host's {v!r}")
    if not out and fingerprint(manifest, pins) != offer.get("fingerprint"):
        out.append("fingerprint differs")
    return out


def pins_fingerprint(pins):
    return hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest()


def wide_check(offer, manifest, pins):
    """Wide matching (the default): ``(reasons, ship)``. A taker may use a host built from other host files when its
    package pins equal the host's and every core file equals. ``ship`` lists the taker's non-core files that the host
    lacks or holds with other content; ``ship_code`` puts them in the host's job dir (a new name is added, a changed
    one is replaced). That is safe because the worker drops every non-core module from ``sys.modules`` before each
    slot (``nm_shared.fresh_modules``) and the next slot imports the files now on disk. Core files (``CORE_FILES``) are
    read once by the host's supervisor and worker, so a difference there cannot be swapped in: it is a reason."""
    theirs, out, ship = offer.get("manifest") or {}, [], []
    for k, v in (offer.get("pins") or {}).items():
        if pins.get(k) != v:
            out.append(f"{k}: {pins.get(k)!r} differs from the host's {v!r}")
    for name in CORE_FILES:
        if name in manifest and theirs.get(name) != manifest[name]:
            out.append(f"{name}: core host file differs from the offered host's copy" if name in theirs
                       else f"{name}: core host file is not on the offered host")
    for name, sha in sorted(manifest.items()):
        if name not in CORE_FILES and theirs.get(name) != sha:
            ship.append(name)
    return out, ship


# ------------------------------------------------------------------------------------------------ helper processes
def _cmdline(pid):
    try:
        with open(f"/proc/{int(pid)}/cmdline", "rb") as fh:
            return fh.read().replace(b"\0", b" ").decode(errors="replace")
    except (OSError, ValueError):
        return ""


def scan_helpers(sdir):
    """``{name: pid}`` of a Lambda session's controller, watchdog and side fetcher found by their command lines
    (a host started by an older process may have no recorded PIDs). Matches the session dir exactly."""
    want = dict(controller=("attach_controller", sdir), watchdog=("lambda_session", "watchdog", sdir),
                fetch=("core.launch", "fetch", sdir))
    out = {}
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == os.getpid():
            continue
        c = _cmdline(d)
        for name, parts in want.items():
            if all(p in c for p in parts) and name not in out:
                out[name] = int(d)
    return out


def kill_pid(pid, expect=None, grace_s=2.0, sleep=time.sleep):
    """SIGTERM one exact PID (never a pattern); with ``expect`` only if its command line still has that text, so a
    reused PID is left alone. True when it is gone."""
    if not pid or (expect and expect not in _cmdline(pid)):
        return True
    try:
        os.kill(int(pid), signal.SIGTERM)
    except OSError:
        return True
    t0 = time.time()
    while time.time() - t0 < grace_s:
        if not os.path.exists(f"/proc/{int(pid)}") or "(zombie)" in _status(pid):
            return True
        sleep(0.1)
    try:
        os.kill(int(pid), signal.SIGKILL)
    except OSError:
        pass
    return True


def _status(pid):
    try:
        return open(f"/proc/{int(pid)}/status").read().split("State:")[1].split("\n")[0]
    except (OSError, IndexError, ValueError):
        return "(zombie)"


def helper_up(pid):
    """True while ``pid`` runs (a zombie, an exited child, does not count)."""
    return bool(pid) and os.path.exists(f"/proc/{int(pid)}") and "zombie" not in _status(pid)


# ------------------------------------------------------------------------------------------------ adapters
class LambdaAdapter:
    """Everything that touches the real host: its facts, the taker's re-attach, helper start and stop. ``api`` is
    ``lambda_session.api``; ``start`` is ``shared_host.restart_helpers``; tests replace either."""
    kind = "lambda"

    def __init__(self, api=None, start=None, scan=scan_helpers, settle_s=SETTLE_S, sleep=time.sleep, log=print):
        from studygate.infra import lambda_session as ls
        self.ls = ls
        self.api, self.start = api or ls.api, start or SH.restart_helpers
        self.scan, self.settle_s, self.sleep, self.log = scan, settle_s, sleep, log

    # -- offerer
    def facts(self, host):
        st, r = host.state(), host.lambda_receipt()
        if not r.get("instance_id") or r.get("termination_verified"):
            raise TakeRefused("the host's instance is not live; nothing to offer")
        prog = host.read_progress() or {}
        return dict(instance_id=r["instance_id"], gpu_type=r.get("type") or host.host_type(), hourly_usd=host.hourly_usd(),
                    launch_requested_unix=float(r["launch_requested_unix"]), deadline_unix=host.deadline_unix(),
                    model=prog.get("model") or prog.get("current_model"), emulated=None)

    def stop_helpers(self, host):
        """Stop the offerer's controller, watchdog and fetcher (recorded PIDs, else found by command line). Returns
        ``{name: pid}`` of what was stopped. Each by its exact PID, after checking its command line."""
        sdir = host.info().get("dir")
        pids = {k: v for k, v in (host.state().get("helpers") or {}).items() if helper_up(v)}
        for k, v in self.scan(sdir).items():
            pids.setdefault(k, v)
        for pid in pids.values():
            kill_pid(pid, expect=sdir, sleep=self.sleep)
        return pids

    # -- taker
    def attach(self, offer, host, *, reserved_usd, handoff_unix, deadline_unix=None):
        """Build the taker's record of the host from the offer and the Lambda listing, and start its helpers. Returns
        ``dict(helpers=..., first_n=...)``. Raises if the instance is not live. ``deadline_unix``: this session's own
        earlier deadline for its watchdog (default the host's)."""
        deadline = float(deadline_unix) if deadline_unix else float(offer["deadline_unix"])
        sdir = os.path.join(host.dir, "sessions", f"handoff_{offer['offer_id']}")
        saved, self.ls.api = self.ls.api, self.api
        try:
            self.ls.rebuild(types.SimpleNamespace(state=sdir, instance_id=offer["instance_id"], hourly_usd=offer["hourly_usd"],
                                                  launch_requested_unix=handoff_unix, deadline_unix=deadline,
                                                  source=f"handoff:{offer['offer_id']}", fetch=[]))
        finally:
            self.ls.api = saved
        host.put(host_record(offer, dict(backend="lambda", dir=sdir), reserved_usd, handoff_unix))
        st = host.state()
        st["first_n"] = first_queue_number(host)
        st["helpers"] = self.start(sdir, float(reserved_usd), None, self.log)
        host.put(st)
        return dict(helpers=st["helpers"], first_n=st["first_n"])

    def confirm(self, host):
        """``(ok, why)``: this session's controller and watchdog are up (and still up after ``settle_s``), the instance
        is listed as active, and the host's Jupyter answers with the credentials the listing gave."""
        self.sleep(self.settle_s)
        helpers = host.state().get("helpers") or {}
        for name in ("controller", "watchdog"):
            if not helper_up(helpers.get(name)):
                return False, f"{name} is not running"
        rows = self.api("GET", "/instances")["data"]
        inst = next((i for i in rows if i.get("id") == (host.lambda_receipt() or {}).get("instance_id")), None)
        if inst is None or inst.get("status") != "active":
            return False, f"instance not active in the listing ({(inst or {}).get('status')})"
        if host.phase() is None:
            return False, "Jupyter did not answer"
        return True, "ok"

    def rollback(self, host):
        for pid in (host.state().get("helpers") or {}).values():
            kill_pid(pid, sleep=self.sleep)


class LocalAdapter(LambdaAdapter):
    """An emulated host (``STUDYGATE_TEST=1``): the host is a local job directory shared by two processes, and the
    "controller" and "watchdog" are stand-in sleeper processes, so the order of a hand-off can be watched. Never used
    outside test mode: the job path would be on the board."""
    kind = "local"

    def __init__(self, settle_s=0.5, sleep=time.sleep, log=print):
        self.settle_s, self.sleep, self.log = settle_s, sleep, log

    def facts(self, host):
        if not is_test():
            raise TakeRefused("a local host can be offered only under STUDYGATE_TEST=1")
        st, info = host.state(), host.info()
        t = float(info.get("started") or st.get("launch_started_at") or time.time())
        return dict(instance_id=f"local-{st['run_id']}", gpu_type="local", hourly_usd=host.hourly_usd(),
                    launch_requested_unix=t, deadline_unix=host.deadline_unix(), model=None,
                    emulated=dict(job=info["job"]))

    def start_stand_ins(self, host_dir):
        procs = {}
        for role in ("controller", "watchdog"):
            p = subprocess.Popen([sys.executable, "-c", "import time\nwhile True: time.sleep(1)", HELPER_MARK, role,
                                  os.path.abspath(host_dir)], start_new_session=True)
            procs[role] = p.pid
        return procs

    def stop_helpers(self, host):
        pids = {k: v for k, v in (host.state().get("helpers") or {}).items() if helper_up(v)}
        for pid in pids.values():
            kill_pid(pid, expect=HELPER_MARK, sleep=self.sleep)
        return pids

    def attach(self, offer, host, *, reserved_usd, handoff_unix, deadline_unix=None):
        job = (offer.get("emulated") or {}).get("job")
        if not (is_test() and job):
            raise TakeRefused("an emulated host can be taken only under STUDYGATE_TEST=1")
        host.put(host_record(offer, dict(backend="local", job=job, started=handoff_unix, taken=True), reserved_usd,
                             handoff_unix))
        st = host.state()
        st["first_n"] = first_queue_number(host)
        st["helpers"] = self.start_stand_ins(host.dir)
        host.put(st)
        return dict(helpers=st["helpers"], first_n=st["first_n"])

    def confirm(self, host):
        self.sleep(self.settle_s)
        helpers = host.state().get("helpers") or {}
        for name in ("controller", "watchdog"):
            if not helper_up(helpers.get(name)):
                return False, f"{name} is not running"
        if host.phase() is None:
            return False, "the host did not answer"
        return True, "ok"


def adapter_for(host, **kw):
    """The adapter for ``host``: Lambda for a Lambda host, the emulated one for a local host under STUDYGATE_TEST."""
    if host.info().get("backend") == "lambda" or not host.info():
        return LambdaAdapter(**kw)
    return LocalAdapter(**{k: v for k, v in kw.items() if k in ("settle_s", "sleep", "log")})


def host_record(offer, info, reserved_usd, handoff_unix):
    """The taker's ``host.json``: the same fields ``SharedHost.start`` writes, from the offer (no secret in any)."""
    return dict(status="open", info=info, run_id=offer["host_run_id"], kind=offer["kind"], max_minutes=offer["max_minutes"],
                reserved_usd=float(reserved_usd), hourly_usd=float(offer["hourly_usd"]), settings=offer["settings"],
                manifest=offer["manifest"], pins=offer["pins"], chunk_mb=offer["chunk_mb"], created=handoff_unix,
                opened_at=float(offer["launch_requested_unix"]), launch_started_at=handoff_unix,
                taken_unix=handoff_unix, taken_from=offer["offer_id"], taken_from_session=offer["session"])


def first_queue_number(host):
    """The highest study slot number on the host now: the taker's receipt and queue start after it."""
    from studygate.host import nm_shared
    return max([int(n[6:10]) for n in host.base_names() if nm_shared.QUEUE_RE.match(n)], default=0)


# ------------------------------------------------------------------------------------------------ the offerer
def _own_open_offer(board, instance_id):
    return next((o for o in board.read(include_expired=True)["offers"] if o["session"] == board.session
                 and o["instance_id"] == instance_id and o["state"] in OPEN_STATES), None)


def offer_host(board, host_dir, *, step=None, warm_until=None, adapter=None, registry=None, now=time.time, host=None):
    """Post an offer for the warm host in ``host_dir`` (idempotent: an open offer for the same instance only has its
    ``warm_until`` renewed). Records the instance on the board too. Returns the offer."""
    host = host or SH.SharedHost(host_dir, log=lambda *a: None)
    if not (host.is_open() and host.alive()):
        raise TakeRefused(f"{host_dir} holds no live host to offer")
    ad = adapter or adapter_for(host)
    f = ad.facts(host)
    until = warm_until
    if until is None:
        until = next((e["until"] for e in W.read(registry) if e["dir"] == os.path.abspath(host_dir)), None)
    if until is None:
        raise TakeRefused("no warm_until: the host is not in the warm registry; pass --warm-until")
    until = min(float(until), float(f["deadline_unix"]) - W.DEADLINE_MARGIN_S)
    if until - now() < MIN_TAKE_S:
        raise TakeRefused("too little warm time left to offer")
    st = host.state()
    manifest, pins = st.get("manifest") or {}, st.get("pins") or {}
    old = _own_open_offer(board, f["instance_id"])
    if old:
        if old["state"] == "offered":
            return board.update_offer(old["offer_id"], only_from=("offered",), warm_until=until, expires_at=until)
        return old
    if isinstance(ad, LocalAdapter) and not (host.state().get("helpers")):   # stand-in helpers: watchable order
        st["helpers"] = ad.start_stand_ins(host.dir)
        host.put(st)
    offer = dict(offer_id=GB.new_id("o"), state="offered", posted_at=now(), expires_at=until, warm_until=until,
                 instance_id=f["instance_id"], gpu_type=f["gpu_type"], model=f.get("model"), hourly_usd=f["hourly_usd"],
                 launch_requested_unix=f["launch_requested_unix"], deadline_unix=f["deadline_unix"],
                 host_run_id=st["run_id"], kind=st.get("kind"), max_minutes=st.get("max_minutes"),
                 settings=st.get("settings") or {}, manifest=manifest, pins=pins, chunk_mb=st.get("chunk_mb"),
                 fingerprint=fingerprint(manifest, pins), step=step, emulated=f.get("emulated"))
    board.post_offer(offer)
    if not any(i["instance_id"] == f["instance_id"] and i["session"] == board.session for i in board.read()["instances"]):
        board.record_instance(None, f["instance_id"], step=step, gpu_type=f["gpu_type"], deadline_unix=f["deadline_unix"],
                              hourly_usd=f["hourly_usd"], note="warm host offered")
    return dict(offer, session=board.session)


def guard_attach(board, host):
    """Called when a study of this session is about to attach to a host it has offered: an open offer is withdrawn (the
    host is no longer idle); an offer already granted to another session stops the attach (the host is theirs)."""
    inst = host.lambda_receipt().get("instance_id") if host.info().get("backend") == "lambda" else \
        f"local-{host.state().get('run_id')}"
    o = _own_open_offer(board, inst)
    if o is None:
        return
    if o["state"] == "granted":
        raise SystemExit(f"the warm host was granted to {o.get('granted_to')} (offer {o['offer_id']}); wait for the "
                         "hand-over, or withdraw it with `python -m studygate.infra.gpu_board release --instance ...`")
    board.update_offer(o["offer_id"], only_from=("offered",), state="withdrawn", closed_at=board.now(), why="own study attached")


def serve_once(board, host_dir, *, adapter=None, release=None, registry=None, now=time.time, log=print, host=None):
    """One pass of the offerer's watcher. Grants the earliest matching claim, stops its helpers only after the taker's
    ``attached``, hands the host record over, and expires an offer nobody took (then ``release`` runs: today's
    ``warm release``). Returns the actions taken, as a list of dicts."""
    host = host or SH.SharedHost(host_dir, log=lambda *a: None)
    ad = adapter or adapter_for(host)
    acts = []
    snap = board.read(include_expired=True)
    mine = [o for o in snap["offers"] if o["session"] == board.session and o["state"] in OPEN_STATES
            and host.state().get("run_id") == o["host_run_id"]]
    for o in mine:
        takes = [k for k in snap["takes"] if k["offer_id"] == o["offer_id"]]
        t = now()
        if o["state"] == "offered":
            if t >= float(o["expires_at"]):
                board.update_offer(o["offer_id"], only_from=("offered",), state="expired", closed_at=t)
                acts.append(dict(offer=o["offer_id"], did="expired"))
                (release or default_release)(host_dir, registry, log)
                acts.append(dict(offer=o["offer_id"], did="released"))
                continue
            claims = sorted((k for k in takes if k["state"] == "claimed" and k["session"] != board.session
                             and (k.get("fingerprint") == o["fingerprint"]
                                  or (k.get("compat") == "wide" and k.get("pins_sha") == pins_fingerprint(o.get("pins") or {})))), key=lambda k: (float(k["claimed_at"]), k["session"]))
            if claims and float(o["expires_at"]) - t >= MIN_TAKE_S:
                w = claims[0]
                board.update_offer(o["offer_id"], only_from=("offered",), state="granted", granted_to=w["session"], grant_at=t)
                acts.append(dict(offer=o["offer_id"], did="granted", to=w["session"]))
        elif o["state"] == "granted":
            k = next((k for k in takes if k["session"] == o.get("granted_to")), None)
            if k is not None and k["state"] == "attached":
                acts.append(_hand_over(board, host, o, k, ad, registry, now, log))
            elif (k is None or k["state"] in ("failed", "withdrawn")) or t > float(o["grant_at"]) + GRANT_TTL_S:
                state = "offered" if float(o["expires_at"]) - t >= MIN_TAKE_S else "expired"
                board.update_offer(o["offer_id"], only_from=("granted",), state=state, granted_to=None, grant_at=None,
                                   **({"closed_at": t} if state == "expired" else {}))
                acts.append(dict(offer=o["offer_id"], did=f"grant lapsed -> {state}"))
    return acts


def _hand_over(board, host, o, take, adapter, registry, now, log):
    """The taker confirmed its own helpers: only now stop this session's, and give the host record up."""
    H = float(take["handoff_unix"])
    stopped = adapter.stop_helpers(host)
    t_stop = now()
    st = host.state()
    st.update(status="handed_off", handed_off_unix=H, handed_off_to=o["granted_to"], handed_off_offer=o["offer_id"],
              last_n=int(take.get("first_n") or 0), helpers={})
    host.put(st)
    entry = next((e for e in W.read(registry) if e["dir"] == host.dir), None)
    board.update_offer(o["offer_id"], only_from=("granted",), state="handed_off", handoff_at=H, closed_at=t_stop,
                       offerer_stopped_helpers_at=t_stop, taker_attached_at=take.get("attached_at"))
    W.unregister(host.dir, registry)
    board.release(instance_id=o["instance_id"], why="handed over")     # the instance is the taker's now
    if entry and entry.get("raw_root"):
        p = os.path.join(entry["raw_root"], "WARM.json")
        doc = cio.read_json(p, None, missing_ok=True)
        if doc:
            held = max(0.0, H - float(doc["since"]))
            doc.update(released=H, held_minutes=round(held / 60, 3), hold_usd=round(held / 3600 * float(doc["hourly_usd"]), 4),
                       handed_off_to=o["granted_to"], termination_verified=False)
            cio.write_json(p, doc)
    log(f"hand-over {o['offer_id']}: {o['granted_to']} watches the host from {time.strftime('%H:%M:%S', time.gmtime(H))} UTC; "
        f"this session stopped {sorted(stopped)}")
    return dict(offer=o["offer_id"], did="handed_off", to=o["granted_to"], stopped=sorted(stopped), handoff_unix=H)


def default_release(host_dir, registry=None, log=print):
    """The fallback for an offer nobody took: today's ``studygate.exp warm release`` for that one host."""
    from studygate.exp import compute as CP
    entry = next((e for e in W.read(registry) if e["dir"] == os.path.abspath(host_dir)), None)
    if entry is None:
        log(f"offer expired; {host_dir} is not in the warm registry, nothing to release")
        return None
    return CP.release_entry(entry, log=log, registry=registry)


def serve(board, host_dir, *, poll_s=10.0, sleep=time.sleep, until_idle=True, max_s=None, now=time.time, **kw):
    """Watch this session's offers for ``host_dir`` until none is open (handed over, expired or withdrawn), or until
    ``max_s`` seconds have passed (the warm window plus a margin, for a watcher started by ``start_watcher``)."""
    host = SH.SharedHost(host_dir, log=lambda *a: None)
    t0 = now()
    try:
        _serve_loop(board, host, host_dir, poll_s, sleep, until_idle, max_s, now, t0, kw)
    finally:
        rec = cio.read_json(os.path.join(host_dir, WATCHER_FILE), None, missing_ok=True)
        if rec and rec.get("pid") == os.getpid():
            try:
                os.remove(os.path.join(host_dir, WATCHER_FILE))
            except OSError:
                pass


def _serve_loop(board, host, host_dir, poll_s, sleep, until_idle, max_s, now, t0, kw):
    while True:
        if max_s is not None and now() - t0 > max_s:
            return
        acts = serve_once(board, host_dir, host=host, **kw)
        for a in acts:
            print(json.dumps(a, sort_keys=True), flush=True)
        run_id = host.state().get("run_id")
        if until_idle and not any(o["session"] == board.session and o["state"] in OPEN_STATES and o["host_run_id"] == run_id
                                  for o in board.read(include_expired=True)["offers"]):
            return
        sleep(poll_s)


# ------------------------------------------------------------------------------------------------ the automatic watcher
def _spawn_watcher(cmd, env, log_path):
    return subprocess.Popen(cmd, env=env, stdout=open(log_path, "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True, cwd=GB._repo_root())


def start_watcher(host_dir, until, *, spawn=None, env=None, now=time.time):
    """Start ``gpu_board serve`` for ``host_dir`` as a detached process for the warm window (``until`` plus 2 minutes),
    and record its PID in ``<host_dir>/board_serve.json``. One watcher per host dir: a live one is kept. It dies with a
    container restart; then the offer expires at ``warm_until`` and the host closes as without the board (the host's idle
    stop, its deadline, or ``warm release``). Returns the record."""
    path = os.path.join(host_dir, WATCHER_FILE)
    old = cio.read_json(path, None, missing_ok=True)
    if old and helper_up(old.get("pid")) and "gpu_board" in _cmdline(old["pid"]):
        return old
    cmd = [sys.executable, "-m", "studygate.infra.gpu_board", "serve", "--dir", os.path.abspath(host_dir), "--max-s",
           f"{max(60.0, float(until) - now() + 120.0):.0f}", "--poll-s", "5"]
    e = dict(os.environ if env is None else env)
    p = (spawn or _spawn_watcher)(cmd, e, os.path.join(host_dir, "board_serve.log"))
    rec = dict(pid=p.pid, started=now(), until=float(until), cmd=cmd[2:4])
    cio.write_json(path, rec)
    return rec


def stop_watcher(host_dir):
    """Stop the host's watcher by its exact PID (after checking its command line), unless it is this process (the
    watcher itself calls this when it hands the host over). True when one was stopped."""
    path = os.path.join(host_dir, WATCHER_FILE)
    rec = cio.read_json(path, None, missing_ok=True)
    if not rec:
        return False
    pid = rec.get("pid")
    if pid == os.getpid():
        return False
    if helper_up(pid) and "gpu_board" in _cmdline(pid):
        kill_pid(pid, expect="gpu_board")
    try:
        os.remove(path)
    except OSError:
        pass
    return True


# ------------------------------------------------------------------------------------------------ the automatic take
def auto_take(board, *, files, cfg, step, reserved_usd, max_minutes, batch_minutes, workdir, allowed_types=None,
              bound_s=180.0, wide=True, adapter=None, now=time.time, sleep=time.sleep, tick=None, registry=None, log=print):
    """Look at the board's offers before a launch and take a fitting one; None means "launch as today". An offer fits
    when its GPU type is allowed (``allowed_types``: None allows any), the code is compatible (the same fingerprint, or
    with ``wide`` the same pins and core files, see ``wide_check``) and its remaining time (warm window and host
    deadline) holds at least one batch. The whole hand-over is bounded by ``bound_s`` (default 3 min): past it the take
    is withdrawn and the caller launches. New spending, under the caller's own approval: ``reserved_usd`` and
    ``max_minutes`` become the taker's cost cap and watchdog deadline, counted from the hand-over."""
    try:
        offers = board.offers()
    except Exception as e:   # noqa: BLE001  an unreadable board means "launch as today"
        log(f"gpu board: offers unreadable ({type(e).__name__}); launching")
        return None
    manifest, pins = SH.manifest(files), local_identity(cfg, files)[1]
    t = now()
    need = max(MIN_TAKE_S, float(batch_minutes) * 60.0)
    fits = []
    for o in offers:
        if o["session"] == board.session:
            continue
        why = None
        if allowed_types and o.get("gpu_type") not in allowed_types:
            why = f"GPU type {o.get('gpu_type')} not allowed"
        elif float(o["warm_until"]) - t < need or float(o["deadline_unix"]) - t - W.DEADLINE_MARGIN_S < need:
            why = "too little time left for one batch"
        else:
            exact = not mismatch_reasons(o, manifest, pins)
            if not exact:
                bad, _ = wide_check(o, manifest, pins) if wide else (["exact fingerprint needed"], [])
                if bad:
                    why = "incompatible: " + bad[0]
        if why:
            log(f"gpu board: skip offer {o['offer_id']}: {why}")
        else:
            fits.append((0 if not mismatch_reasons(o, manifest, pins) else 1, -float(o["warm_until"]), o))
    deadline = t + float(bound_s)
    for _, _, o in sorted(fits, key=lambda x: x[:2]):
        left = deadline - now()
        if left < 5.0:
            break
        d = os.path.join(workdir, "taken", o["offer_id"])
        try:
            out = take(board, o["offer_id"], d, reserved_usd=reserved_usd, step=step, wait_s=left, files=files, wide=wide,
                       max_minutes=max_minutes, confirm_wait_s=min(20.0, left), identity=(manifest, pins), now=now, sleep=sleep,
                       tick=tick or (lambda: sleep(1.0)), registry=registry, log=log, adapter=adapter)
        except TakeRefused as e:
            log(f"gpu board: offer {o['offer_id']} not taken: {str(e)[:200]}")
            continue
        except Exception as e:   # noqa: BLE001  never let the board stop a launch
            log(f"gpu board: offer {o['offer_id']} failed ({type(e).__name__}: {str(e)[:160]}); launching")
            continue
        out["path"] = f"took offer {o['offer_id']}"
        return out
    return None


# ------------------------------------------------------------------------------------------------ the taker
def ship_code(host, files, names, *, verify=True):
    """Wide take: put the taker's own host files ``names`` into the host's job dir over Jupyter. A name the host lacks is
    added with ``Handshake.put_new``; a name it holds with other content is replaced (``transport.jput``). With
    ``verify`` every file is read back and its sha256 must equal the taker's, or this raises (a take never runs on
    code that did not arrive). The taker's record of the host's manifest then holds the taker's sha256 for each name,
    so the taker's own studies pass ``SharedBackend.check``. Returns ``{name: sha256}``."""
    from studygate.host import nm_orders
    by = {os.path.basename(f): f for f in files}
    have = set(host.transport().jlist())
    sent, replaced = {}, []
    for name in names:
        if name in CORE_FILES:
            raise TakeRefused(f"{name} is a core host file and cannot be swapped on a running host")
        with open(by[name], "rb") as fh:
            data = fh.read()
        with host.lock():
            if name in have:
                host.transport().jput(name, data)
                replaced.append(name)
            else:
                host.handshake().put_new(name, data)
        sent[name] = nm_orders.sha256_bytes(data)
    if verify:
        for name, sha in sent.items():
            got = nm_orders.sha256_bytes(host.transport().jget(name, True))
            if got != sha:
                raise TakeRefused(f"{name}: the host holds another copy after the upload (sha256 {got[:12]}, expected {sha[:12]})")
    st = host.state()
    st["manifest"] = dict(st.get("manifest") or {}, **sent)
    st["uploaded_files"] = sorted(sent)
    st["replaced_files"] = sorted(replaced)
    host.put(st)
    return sent


def take(board, offer_id, host_dir, *, reserved_usd, step, wait_s=180.0, adapter=None, cfg=None, identity=None, now=time.time,
         sleep=time.sleep, tick=None, registry=None, log=print, files=None, wide=True, max_minutes=None,
         confirm_wait_s=None, uploader=None):
    """Take an offered warm host. **New spending, under this session's own approval and ``reserved_usd``**; the board
    approves nothing. Steps: check the offer and the code fingerprint; write the take claim; wait for the offerer's
    grant; rebuild the host record and start this session's controller and watchdog; confirm they run and Jupyter
    answers; write ``attached``; wait (bounded) for the offerer to stop its own. Returns ``dict(dir=..., ...)``; run
    studies on it with ``--shared-host <dir>``. Raises ``TakeRefused`` with nothing started when it cannot be taken.
    ``tick`` replaces sleeping between polls (tests drive the offerer's ``serve_once`` there).
    ``wide``: accept a host with other host files when ``wide_check`` passes (same pins and core files; files the host
    lacks in ``files`` are uploaded as new files). ``max_minutes``: this session's own limit for the host, counted from
    the hand-over: its watchdog deadline is the earlier of that and the host's. ``confirm_wait_s``: how long to wait for
    the offerer's confirmation after attaching (default ``wait_s``)."""
    def pause():
        (tick or (lambda: sleep(2.0)))()

    o = next((o for o in board.read()["offers"] if o["offer_id"] == offer_id), None)
    if o is None:
        raise TakeRefused(f"offer {offer_id} is not on the board (taken, withdrawn or expired)")
    if o["session"] == board.session:
        raise TakeRefused("this session made the offer")
    if identity:
        manifest, pins = identity
    elif files:
        manifest, pins = SH.manifest(files), local_identity(cfg, files)[1]
    else:
        manifest, pins = local_identity(cfg)
    extra, reasons = [], mismatch_reasons(o, manifest, pins)
    exact_differs = bool(reasons)
    if reasons and wide:
        reasons, extra = wide_check(o, manifest, pins)
    if reasons:
        raise TakeRefused("host code differs from this checkout: " + "; ".join(reasons[:6]))
    if extra and not files:
        raise TakeRefused("host files to upload need the file paths (files=...)")
    if o["state"] != "offered":
        raise TakeRefused(f"offer {offer_id} is {o['state']}")
    left = float(o["warm_until"]) - now()
    if left < MIN_TAKE_S:
        raise TakeRefused(f"only {left:.0f} s of the warm window left")
    if float(reserved_usd) <= 0:
        raise TakeRefused("--reserved-usd must be your own ledger reservation (> 0)")
    host = SH.SharedHost(host_dir, log=log)
    if host.state():
        raise TakeRefused(f"{host_dir} already holds a host record; use a new directory")
    ad = adapter or (LocalAdapter(log=log) if o.get("emulated") else LambdaAdapter(log=log))
    board.put_take(offer_id, state="claimed", fingerprint=o["fingerprint"], step=step, claimed_at=now(), reserved_usd=float(reserved_usd),
                   compat="wide" if exact_differs else "exact",
                   pins_sha=pins_fingerprint(pins))
    log(f"take claim written for {offer_id}; waiting for {o['session']} to grant it")
    t0 = now()
    while True:
        cur = next((x for x in board.read(include_expired=True)["offers"] if x["offer_id"] == offer_id), None)
        if cur and cur["state"] == "granted" and cur.get("granted_to") == board.session:
            break
        if cur is None or cur["state"] not in OPEN_STATES or (cur["state"] == "granted" and cur.get("granted_to") != board.session):
            board.put_take(offer_id, state="withdrawn", why="not granted to this session")
            raise TakeRefused(f"offer {offer_id} was not granted to this session ({(cur or {}).get('state', 'gone')})")
        if now() - t0 > wait_s:
            board.put_take(offer_id, state="withdrawn", why="no grant in time")
            raise TakeRefused(f"{o['session']} did not grant the offer within {wait_s:.0f} s (is its `gpu_board serve` running?)")
        pause()
    H = now()                      # this session's share of the host begins here
    kw = {}
    if max_minutes:
        kw["deadline_unix"] = min(float(cur["deadline_unix"]), H + float(max_minutes) * 60.0)
    try:
        got = ad.attach(cur, host, reserved_usd=reserved_usd, handoff_unix=H, **kw)
        ok, why = ad.confirm(host)
        if ok and extra:
            (uploader or ship_code)(host, files, extra)
    except Exception as e:   # noqa: BLE001
        ok, why, got = False, f"attach failed: {type(e).__name__}: {str(e)[:160]}", None
    if not ok:
        ad.rollback(host)
        board.put_take(offer_id, state="failed", why=why)
        raise TakeRefused(f"could not attach: {why}")
    board.put_take(offer_id, state="attached", attached_at=now(), handoff_unix=H, first_n=got["first_n"])
    log(f"attached: own controller and watchdog are up; the offerer may stop its own now (handoff {H:.0f})")
    t1, confirmed = now(), False
    while now() - t1 <= (wait_s if confirm_wait_s is None else confirm_wait_s):
        cur = next((x for x in board.read(include_expired=True)["offers"] if x["offer_id"] == offer_id), None)
        if cur and cur["state"] == "handed_off":
            confirmed = True
            break
        pause()
    if not confirmed:
        log("WARNING: the offerer has not confirmed that it stopped its controller; both watch the host until it does "
            "(safe: each only ends the host at its own cap or deadline)")
    st = host.state()
    st["handoff_confirmed"] = confirmed
    host.put(st)
    inst = (cur or o)["instance_id"]
    board.record_instance(None, inst, step=step, gpu_type=o.get("gpu_type"), deadline_unix=o["deadline_unix"],
                          hourly_usd=o["hourly_usd"], note="taken warm host", via=offer_id)
    try:
        W.register(dict(dir=host.dir, kind=o["kind"], instance_id=inst, deadline_unix=float(o["deadline_unix"]),
                        until=float(o["warm_until"]), since=H, minutes=round((float(o["warm_until"]) - H) / 60, 3),
                        hourly_usd=float(o["hourly_usd"]),
                        worst_hold_usd=W.worst_idle_usd(max(0.0, float(o["warm_until"]) - H) / 60, o["hourly_usd"]),
                        study=step, raw_root=None), registry)
    except OSError as e:
        log(f"could not write the warm registry ({e})")
    return dict(dir=host.dir, offer=offer_id, instance_id=inst, handoff_unix=H, offerer_confirmed=confirmed,
                reserved_usd=float(reserved_usd), warm_until=float(o["warm_until"]),
                use=f"python -m studygate.exp run <study.json> --shared-host {host.dir} ...")


# ------------------------------------------------------------------------------------------------ money
def receipt_lines(board, host_dir, offer_id):
    """This session's ledger lines for a handed-over host, from ``SharedHost.receipts``: a share per study plus the
    shared idle line, for this side's part only. Offerer: launch to ``handoff_unix``. Taker: ``handoff_unix`` to the
    end. They split the host's cost at one instant (each side rounds to 0.0001 USD)."""
    host = SH.SharedHost(host_dir, log=lambda *a: None)
    rec = host.receipts(write=False)
    o = next((o for o in board.read(include_expired=True)["offers"] if o["offer_id"] == offer_id), None)
    st = host.state()
    role = "offerer" if st.get("handed_off_offer") == offer_id else "taker" if st.get("taken_from") == offer_id else None
    if o is None or role is None:
        raise SystemExit(f"offer {offer_id} is not this host's hand-over")
    H = float(st.get("handed_off_unix") or st.get("taken_unix"))
    rows = [dict(ledger_row=f"{k}: {v['usd']:.4f} USD", study=k, **v) for k, v in rec["studies"].items()]
    return dict(role=role, offer=offer_id, handoff_unix=H, closed=rec["closed"], hourly_usd=rec["hourly_usd"],
                total_usd=rec["total_usd"], studies=rows, shared_idle=rec["shared_idle"], check=rec.get("check"),
                note=("the offerer's share ends at handoff_unix and the taker's begins there; settle each side in its own "
                      "ledger. A taker's total is provisional until its host closes."))
