"""What is set up on this machine and what is missing.

    python -m interplab.doctor                 # read-only: prints a checklist, exit 0 if the free quickstart can run
    python -m interplab.doctor --fetch-tiny    # also downloads the tiny test model once (a few MB, no account needed)
    python -m interplab.doctor --json          # the same facts as JSON

It never prints the value of a key: for account variables it says only "set" or "not set". The one network action
is ``--fetch-tiny``.

Three levels, each needing the one before:

1. **Free quickstart** (validate, smoke, a local run): Python, the packages, and the tiny test model in the local
   cache.
2. **Paid GPU runs**: the GPU provider's API key, and for results storage a Hugging Face token plus the name of your
   private dataset.
3. **LLM judges and API episodes**: an API key for the judge model.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACCOUNT_VARS = (
    ("LAMBDA_CLOUD_API", "gpu", "the GPU provider's API key: needed to rent a GPU"),
    ("HF_TOKEN", "store", "a Hugging Face token with write access: needed to upload results"),
    ("INTERPLAB_ANTHROPIC_KEY", "judge", "an API key for LLM judges and API episodes"),
)
PACKAGES = (("torch", True), ("transformers", True), ("numpy", True), ("huggingface_hub", False), ("anthropic", False),
            ("pytest", False))


def _version(name):
    try:
        mod = importlib.import_module(name)
    except Exception as e:   # noqa: BLE001  a broken install is reported, not raised
        return None, f"{type(e).__name__}: {str(e)[:120]}"
    return str(getattr(mod, "__version__", "unknown")).split("+")[0], None


def _pins():
    from interplab.host import nm_config
    from interplab.common.hostcfg import HOST_CONFIG
    cfg = nm_config.load(HOST_CONFIG, test=False)
    return {"torch": cfg["pins.torch"], "transformers": cfg["pins.transformers"]}, cfg["model.tiny"]


def tiny_in_cache(pin):
    """The tiny test model's snapshot folder if every file is in the local cache, else None. No network."""
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(pin["repo"], revision=pin["revision"], local_files_only=True)
    except Exception:   # noqa: BLE001  any failure means "not here"
        return None


def fetch_tiny(pin):
    """Download the tiny test model (public, a few MB; no token is sent)."""
    from huggingface_hub import snapshot_download
    return snapshot_download(pin["repo"], revision=pin["revision"], token=False)


def collect(fetch=False, env=None):
    env = os.environ if env is None else env
    out = dict(python=dict(version=".".join(map(str, sys.version_info[:3])), ok=sys.version_info >= (3, 10)),
               platform=sys.platform, packages={}, accounts={}, problems=[], notes=[])
    try:
        pins, tiny = _pins()
    except Exception as e:   # noqa: BLE001
        pins, tiny = {}, None
        out["problems"].append(f"the default host config could not be read: {type(e).__name__}: {e}")
    for name, needed in PACKAGES:
        v, err = _version(name)
        row = dict(version=v, needed_for_quickstart=needed, pinned=pins.get(name))
        if err:
            row["error"] = err
            if needed:
                out["problems"].append(f"package {name} is not importable ({err})")
        elif pins.get(name) and v != pins[name]:
            out["notes"].append(f"{name} {v} is installed; rented hosts install {pins[name]} (the tested version)")
        out["packages"][name] = row
    if not out["python"]["ok"]:
        out["problems"].append(f"Python {out['python']['version']} is too old: use 3.12 (the tested version)")
    elif sys.version_info[:2] != (3, 12):
        out["notes"].append(f"Python {out['python']['version']}: the kit is tested on Python 3.12 only")
    if sys.platform not in ("linux", "darwin"):
        out["problems"].append(f"platform {sys.platform}: the kit needs Linux or macOS (file locks, process groups)")
    path = None
    if tiny:
        path = tiny_in_cache(tiny)
        if path is None and fetch:
            try:
                path = fetch_tiny(tiny)
            except Exception as e:   # noqa: BLE001
                out["problems"].append(f"the tiny test model could not be downloaded: {type(e).__name__}: {str(e)[:160]}")
        out["tiny_model"] = dict(repo=tiny["repo"], revision=tiny["revision"][:12], in_cache=path is not None)
        if path is None and not any("tiny test model" in p for p in out["problems"]):
            out["problems"].append("the tiny test model is not in the local cache: run `python -m interplab.doctor --fetch-tiny`")
    for name, group, what in ACCOUNT_VARS:
        out["accounts"][name] = dict(set=bool(env.get(name)), group=group, what=what)
    try:
        from interplab.common import settings
        out["settings"] = dict(file=settings.path(), exists=os.path.exists(settings.path()),
                               max_gpu_instances=settings.max_gpu_instances(env), hf_dataset=settings.hf_dataset(env),
                               hf_prefix=settings.hf_prefix(env))
    except Exception as e:   # noqa: BLE001
        out["settings"] = dict(error=f"{type(e).__name__}: {e}")
        out["problems"].append(f"settings.json is not readable: {e}")
    ledger = env.get("INTERPLAB_LEDGER") or os.path.join(ROOT, "ledger")
    out["ledger"] = dict(dir=ledger, initialized=os.path.exists(os.path.join(ledger, "config.json")))
    try:
        free = shutil.disk_usage(ROOT).free / 2 ** 30
    except OSError:
        free = None
    out["disk_free_gb"] = None if free is None else round(free, 1)
    out["jail_network_namespace"] = bool(shutil.which("unshare"))
    a, st = out["accounts"], out.get("settings") or {}
    out["ready"] = dict(
        quickstart=not out["problems"],
        paid_gpu=not out["problems"] and a["LAMBDA_CLOUD_API"]["set"],
        results_upload=a["HF_TOKEN"]["set"] and bool(st.get("hf_dataset")),
        llm_judges=a["INTERPLAB_ANTHROPIC_KEY"]["set"],
        ledger=out["ledger"]["initialized"])
    return out


def render(d):
    def mark(ok):
        return "ok     " if ok else "MISSING"

    def opt(ok):
        return "ok     " if ok else "absent "
    lines = ["Setup check", "", f"  {mark(d['python']['ok'])} Python {d['python']['version']} on {d['platform']}"]
    for name, row in d["packages"].items():
        need = "" if row["needed_for_quickstart"] else "  (optional)"
        got = row["version"] or "not installed"
        lines.append(f"  {(mark if row['needed_for_quickstart'] else opt)(bool(row['version']))} {name} {got}{need}")
    t = d.get("tiny_model")
    if t:
        lines.append(f"  {mark(t['in_cache'])} tiny test model {t['repo']} in the local cache")
    lines += ["", "Accounts (names only; values are never shown)"]
    for name, row in d["accounts"].items():
        lines.append(f"  {'set    ' if row['set'] else 'not set'} {name}: {row['what']}")
    s = d.get("settings") or {}
    if "error" not in s:
        lines += ["", "Project settings (settings.json; an environment variable wins)",
                  f"  max_gpu_instances = {s['max_gpu_instances']}",
                  f"  hf_dataset        = {s['hf_dataset'] or '(none: results stay on this disk)'}",
                  f"  hf_prefix         = {s['hf_prefix']}  (a study uploads under <hf_prefix>/<study id>)"]
    led = d["ledger"]
    lines += ["", "Budget ledger",
              f"  {'ok     ' if led['initialized'] else 'not yet'} {led['dir']}"
              + ("" if led["initialized"] else "  (python -m interplab.ledger init --ceiling <USD>)")]
    if d["disk_free_gb"] is not None:
        lines += ["", f"Free disk: {d['disk_free_gb']} GB"]
    r = d["ready"]
    lines += ["", "What you can do now",
              f"  {'yes' if r['quickstart'] else 'no '}  free quickstart: validate, smoke and a local run of the demo study",
              f"  {'yes' if r['paid_gpu'] else 'no '}  paid GPU runs (also needs the user's approval and a ledger reservation)",
              f"  {'yes' if r['results_upload'] else 'no '}  upload results to your private dataset",
              f"  {'yes' if r['llm_judges'] else 'no '}  LLM judges and API episodes"]
    if d["problems"]:
        lines += ["", "To fix"] + [f"  - {p}" for p in d["problems"]]
    if d["notes"]:
        lines += ["", "Notes"] + [f"  - {n}" for n in d["notes"]]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Check what is set up for the research kit (read-only unless --fetch-tiny).")
    ap.add_argument("--fetch-tiny", action="store_true", help="download the tiny test model if it is not in the cache")
    ap.add_argument("--json", action="store_true", help="print the facts as JSON")
    a = ap.parse_args(argv)
    d = collect(fetch=a.fetch_tiny)
    print(json.dumps(d, indent=1) if a.json else render(d))
    return 0 if d["ready"]["quickstart"] else 1


if __name__ == "__main__":
    sys.exit(main())
