"""A pipeline of studies: run several studies in a row, each one only if the study before it met its bar.

    python -m interplab.exp chain studies/a/study.json studies/b/study.json [...] --backend lambda --experimental --allow-launch --wait-capacity 30

What it does, in this order:

1. **Checks every link before anything runs.** Each study must pass the design rules, hold a smoke receipt for this
   exact spec, and (for a paid backend) have its worst case reserved in the ledger. One refusal anywhere stops the
   whole chain before any money is spent.
2. **Runs the links in order.** Each link is a normal ``run`` followed by ``analyze``. Keep-warm is off by default, so
   on a rented GPU each link boots its own host. With ``--keep-warm MINUTES`` each link leaves its host warm and the
   next link attaches to it, so the chain pays for one boot. (A link that needs more minutes than the warm host has
   left starts a host of its own, inside its own reservation.)
3. **Stops at the first link that did not pass.** "Passed" means the run was not cancelled and the bar on the study's
   primary measure is met. A bar that is not met, a bar that no rule decides (``custom``), a cancelled run, a refusal
   or an error all stop the chain. ``--keep-going`` continues after a bar that is not met or not decided; nothing
   continues after a cancelled run, a refusal or an error.
4. **Closes what it left warm** (only under ``--keep-warm``) (unless ``--leave-warm``), verifies the termination, and writes a record of the
   chain. This happens however the chain ended: a pass, a stop, a refusal or a crash.

A chain never runs a paid link twice and never changes a study: a link's spec, lock, cap and bar are its own. A later
link that reads an earlier link's results does so in its own ``study.py`` (``Study.load(<id>)``); its input check
(``check_inputs``) runs when its turn comes, not at the start.
"""
from __future__ import annotations

import json
import os
import time

from interplab.common import paid

VERDICTS = ("passed", "bar_not_met", "not_decided", "cancelled", "refused", "error", "not_run")
STOP_ALWAYS = ("cancelled", "refused", "error")


def link_problems(spec_path, backend, *, first, no_ledger=False, real_model=False, allow_launch=True, wait_capacity=1.0):
    """Why this link could not start, as plain messages (empty: it could). ``first``: also run the study's input
    check now (a later link's inputs may be made by the links before it). ``allow_launch`` and ``wait_capacity``:
    the command's launch flags, so a link that needs a rented GPU is refused here and not after earlier links ran."""
    from interplab.exp import cli
    from interplab.exp import rules as R
    from interplab.exp.experiment import load_experiment
    from interplab.exp.spec import SpecError
    try:
        exp = load_experiment(spec_path)
    except SpecError as e:
        return [str(p) for p in e.problems]
    out = [str(p) for p in R.errors(exp.problems("run", test_model_ok=backend in ("local", "pool-local")))]
    if first:
        try:
            out += [f"inputs: {m}" for m in exp.check_inputs()]
        except Exception as e:   # noqa: BLE001  a hook that crashes is itself a problem
            out.append(f"inputs: check_inputs failed: {type(e).__name__}: {e}")
    for problem in (cli.ledger_problem(exp.spec, backend, skip=no_ledger),
                    cli.real_model_problem(exp.spec, backend, allow=real_model)):
        if problem:
            out.append(problem)
    if backend == "lambda" and exp.spec.kind == "gpu":
        if not allow_launch:
            out.append("a paid launch needs --allow-launch (only the session that holds the user's approval and the "
                       "ledger reservation launches)")
        if not wait_capacity > 0:
            out.append("a lambda launch needs --wait-capacity <minutes> (GPUs free up for seconds at a time, so the "
                       "launch must wait for capacity itself)")
        if not os.environ.get("LAMBDA_CLOUD_API"):
            out.append("LAMBDA_CLOUD_API is not set: renting a GPU needs the provider's API key "
                       "(python -m interplab.doctor shows what is set up)")
    return out


def shown_path(path, cwd=None):
    """A path as a person reads it: from the current folder when it lies inside it, else in full."""
    cwd = os.path.abspath(cwd or os.getcwd())
    full = os.path.abspath(path)
    return os.path.relpath(full, cwd) if os.path.commonpath([full, cwd]) == cwd else full


def verdict_of(run_rc, analysis):
    """One of ``VERDICTS`` from a run's exit code (0 ran, 2 cancelled, anything else refused) and its analysis."""
    if run_rc == 2:
        return "cancelled"
    if run_rc != 0:
        return "refused"
    met = ((analysis or {}).get("bar") or {}).get("met")
    return "passed" if met is True else "bar_not_met" if met is False else "not_decided"


def run_chain(specs, *, check, run, analyze, release, keep_going=False, log=print):
    """Run the chain. The four functions are injected so that a test can drive it without a GPU:
    ``check(spec, first) -> [problem]``, ``run(spec, last) -> exit code``, ``analyze(spec) -> analysis dict``,
    ``release(specs_that_ran) -> None``. Returns the chain record."""
    record = dict(started=_now(), specs=list(specs), keep_going=bool(keep_going), links=[], stopped_at=None, ok=False)
    twice = sorted({s for s in specs if list(specs).count(s) > 1})
    if twice:
        log("chain: refused, a study is listed twice: " + ", ".join(twice))
        record.update(refused_before_start={s: ["listed twice in the chain"] for s in twice}, ended=_now())
        return record
    problems = {s: check(s, i == 0) for i, s in enumerate(specs)}
    bad = {s: p for s, p in problems.items() if p}
    if bad:
        for s, ps in bad.items():
            log(f"chain: {s} cannot start:")
            for p in ps:
                log(f"  {p}")
        record.update(refused_before_start=bad, ended=_now())
        log("chain: refused before anything ran; fix the problems above and start the chain again")
        return record
    ran = []
    try:
        for i, s in enumerate(specs):
            if i:                                  # a later link's inputs exist only now
                late = check(s, True)
                if late:
                    log(f"chain: link {i + 1} ({s}) cannot start: " + "; ".join(late))
                    record["links"].append(dict(spec=s, verdict="refused", problems=late))
                    record["stopped_at"] = i + 1
                    break
            log(f"chain: link {i + 1} of {len(specs)}: {s}")
            link = dict(spec=s, started=_now())
            ran.append(s)
            try:
                rc = run(s, i == len(specs) - 1)
                analysis = analyze(s) if rc in (0, 2) else None
                link.update(run_exit=rc, verdict=verdict_of(rc, analysis))
                if analysis:
                    link.update(primary=analysis.get("primary"), bar=analysis.get("bar"), cancelled=analysis.get("cancelled"))
            except Exception as e:   # noqa: BLE001  recorded; the chain stops here and still closes what it left warm
                link.update(verdict="error", error=f"{type(e).__name__}: {e}")
            link["ended"] = _now()
            record["links"].append(link)
            v = link["verdict"]
            log(f"chain: link {i + 1} {v}" + (f" ({_bar_line(link)})" if link.get("bar") else ""))
            if v == "passed" or (keep_going and v not in STOP_ALWAYS):
                continue
            record["stopped_at"] = i + 1
            break
    finally:
        try:
            release(ran)
        except Exception as e:   # noqa: BLE001  said loudly: a warm GPU may still be up
            log(f"chain: WARNING, closing the warm host failed ({type(e).__name__}: {e}). Check: python -m interplab.exp warm status")
            record["release_error"] = f"{type(e).__name__}: {e}"
    for s in specs[len(record["links"]):]:
        record["links"].append(dict(spec=s, verdict="not_run"))
    record["ok"] = all(link["verdict"] == "passed" for link in record["links"])
    record["ended"] = _now()
    return record


def warm_holds(specs_that_ran, raw_root_of, doc_name):
    """The warm hosts this chain's links still hold, as ``(spec, raw_root)``, newest link first and one per host.

    Each link that ended on a warm host left a hold document in its raw store. When the next link attached to the same
    host it wrote a newer one, so the older document is out of date: only the newest hold on a host is released. A
    document that is already marked released (an earlier run of the same study) is skipped."""
    out, seen = [], set()
    for spec in reversed(list(specs_that_ran)):
        raw_root = raw_root_of(spec)
        path = os.path.join(raw_root, doc_name)
        try:
            with open(path) as fh:
                doc = json.load(fh)
        except (OSError, ValueError):
            continue
        host = doc.get("dir")
        if not host or host in seen:
            continue
        seen.add(host)
        if not doc.get("released"):
            out.append((spec, raw_root))
    return out


def settle_plan(receipts, bills):
    """What to settle for each study that ran, in USD: its own receipts (its seconds on the GPU plus its API calls)
    plus, for a study that started a host, that host's boot, idle and close time, which no study's receipt holds.
    ``receipts``: {study id: USD}; ``bills``: the closed hosts' bills (``compute.host_bill``)."""
    settle = {sid: round(float(usd), 4) for sid, usd in receipts.items()}
    overhead = {}
    for bill in bills:
        sid, extra = bill.get("started_by"), bill.get("overhead_usd")
        if sid in settle and extra is not None:
            overhead[sid] = round(overhead.get(sid, 0.0) + float(extra), 4)
            settle[sid] = round(settle[sid] + float(extra), 4)
    return dict(settle=settle, receipts={k: round(float(v), 4) for k, v in receipts.items()}, host_overhead=overhead,
                hosts=[dict(type=b.get("type"), hourly_usd=b.get("hourly_usd"), total_minutes=b.get("total_minutes"),
                            total_usd=b.get("total_usd"), closed=b.get("closed")) for b in bills],
                total_usd=round(sum(settle.values()), 4))


def money_lines(money, leave_warm=False):
    out = ["", "money (upper bounds from the receipts; the provider's invoice is the bill)"]
    for sid, usd in money["settle"].items():
        extra = money["host_overhead"].get(sid)
        note = f"  (its receipts {money['receipts'][sid]:.4f} + the host's boot, idle and close {extra:.4f})" if extra else ""
        out.append(f"  python -m interplab.ledger settle --step {sid} --usd {usd:.4f}{note}")
    out.append(f"  total {money['total_usd']:.4f} USD. Release the reservation of a study that did not run: "
               "python -m interplab.ledger release --step <id>")
    if leave_warm or not money["hosts"]:
        out.append("  a warm host may still be up: its boot and idle time are not in these numbers until it is closed "
                   "(python -m interplab.exp warm release --all prints the host's bill)")
    return out


def _bar_line(link):
    p, b = link.get("primary") or {}, link.get("bar") or {}
    return f"{p.get('name')} = {p.get('value')}; bar {b.get('rule')} {b.get('threshold')}"


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def summary_lines(record):
    out = ["", "chain summary"]
    for i, link in enumerate(record["links"], 1):
        out.append(f"  {i}. {link['verdict']:12s} {link['spec']}" + (f"   {_bar_line(link)}" if link.get("bar") else ""))
    if record.get("refused_before_start"):
        out.append("  refused before anything ran")
    elif record["ok"]:
        out.append("  every link passed")
    elif record.get("stopped_at") is None:               # --keep-going reached the end
        out.append("  every link ran; not every link passed")
    else:
        out.append(f"  stopped at link {record['stopped_at']}: later links did not run")
    return out


def main_from_args(a):
    """The ``chain`` command (``interplab.exp.cli``): wires the real check, run, analyze and release."""
    from interplab.exp import cli
    from interplab.exp import compute as CP
    from interplab.exp.experiment import load_experiment
    is_paid = a.backend == "lambda"
    if is_paid and paid.problem(getattr(a, "experimental", False)):   # first: before any ledger read or network call
        print("refused: " + paid.problem(getattr(a, "experimental", False)))   # no flag, or a test run (INTERPLAB_TEST=1)
        return 1

    def check(spec, first):
        return link_problems(spec, a.backend, first=first, no_ledger=a.no_ledger, real_model=a.real_model,
                             allow_launch=a.allow_launch, wait_capacity=a.wait_capacity)

    def run(spec, last):
        argv = ["run", spec, "--backend", a.backend]
        if a.allow_launch:
            argv.append("--allow-launch")
        if getattr(a, "experimental", False):
            argv.append("--experimental")
        if a.wait_capacity:
            argv += ["--wait-capacity", str(a.wait_capacity)]
        for flag, on in (("--no-ledger", a.no_ledger), ("--real-model", a.real_model), ("--no-hf-sync", a.no_hf_sync),
                         ("--keep-local", a.keep_local)):
            if on:
                argv.append(flag)
        if a.max_gpus is not None:
            argv += ["--max-gpus", str(a.max_gpus)]
        # With --keep-warm every link keeps the host warm, the last one too: a link without it would not attach to the
        # warm host the link before it left, it would start a GPU of its own. The chain closes the host itself (``release``).
        if a.keep_warm is not None:
            argv += ["--keep-warm", str(a.keep_warm)]
        try:
            return cli.main(argv)
        except SystemExit as e:      # a refusal raised deeper down (for example a launch without --allow-launch)
            if isinstance(e.code, int):
                return e.code
            print(e.code)
            return 1

    def analyze(spec):
        return load_experiment(spec).do_analyze()

    def release(specs_that_ran):
        if a.leave_warm:
            return
        for spec, raw_root in warm_holds(specs_that_ran, lambda sp: load_experiment(sp).raw.root, CP.WarmHost.DOC):
            doc = CP.release_warm(raw_root)
            if doc and doc.get("released"):
                print(f"chain: closed the warm host left by {spec} (termination verified: "
                      f"{doc.get('termination_verified')})")
                if doc.get("host_bill"):
                    bills.append(doc["host_bill"])

    bills = []
    record = run_chain(a.specs, check=check, run=run, analyze=analyze, release=release, keep_going=a.keep_going)
    ran = [link["spec"] for link in record["links"] if "run_exit" in link]
    receipts = {}
    for spec in ran:
        exp = load_experiment(spec)
        receipts[exp.spec.id] = sum(float(r.get("usd") or 0) for r in exp.record.receipts())
    record["money"] = settle_plan(receipts, bills)
    first = load_experiment(a.specs[0])
    folder = os.path.join(os.path.dirname(os.path.abspath(first.raw.root)), "chains")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"chain_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json")
    with open(path, "w") as fh:
        json.dump(record, fh, indent=1, default=str)
    print("\n".join(summary_lines(record)))
    print(f"chain record: {shown_path(path)}")
    if is_paid and record["links"]:
        print("\n".join(money_lines(record["money"], leave_warm=a.leave_warm)))
    if record.get("refused_before_start"):
        return 1
    return 0 if record["ok"] else 3
