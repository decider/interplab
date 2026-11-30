"""Budget ledger: reserve the worst case before a paid run, settle from receipts after, never pass the ceiling.

Layout of the ledger folder (``$INTERPLAB_LEDGER``, else ``<kit root>/ledger``):

    config.json        {"ceiling_usd": "100.0000", "currency": "USD"}
    rows/<id>.json     one row each, never edited after it is written
    LEDGER.md          written by ``render``
    .lock              lock file for read-check-write (``fcntl.flock``: Linux or macOS only)

Amounts are ``decimal.Decimal`` inside and strings with four decimals on disk. The public totals return floats
for convenience; the files never hold a float.
"""
from __future__ import annotations

import json
import os
import secrets
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path

try:  # fcntl exists on Linux and macOS only
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

KINDS = ("reservation", "receipt", "release", "ceiling")
CENT4 = Decimal("0.0001")
ENV_VAR = "INTERPLAB_LEDGER"
MAX_USD = Decimal("1000000000")  # a typo guard; also keeps Decimal sums exact


def _step(step) -> str:
    if not isinstance(step, str) or not step.strip() or step != step.strip():
        raise LedgerError("a step id must be a non-empty string without leading or trailing spaces")
    return step


class LedgerError(Exception):
    """A refusal or a broken ledger. The message says what to do."""


# ---------------------------------------------------------------- paths and numbers
def default_root() -> Path:
    env = os.environ.get(ENV_VAR)
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "ledger"


def _root(root) -> Path:
    return Path(root) if root is not None else default_root()


def dec(value) -> Decimal:
    """Parse an amount. Floats are refused; pass a string or an int."""
    if isinstance(value, float):
        raise LedgerError("amounts must be strings or ints, never floats")
    if isinstance(value, bool):
        raise LedgerError(f"not a number: {value!r}")
    try:
        d = Decimal(str(value).strip())
    except InvalidOperation:
        raise LedgerError(f"not a number: {value!r}") from None
    if not d.is_finite():
        raise LedgerError(f"not a finite number: {value!r}")
    if abs(d) > MAX_USD:
        raise LedgerError(f"amount too large (the limit is {MAX_USD}): {value!r}")
    q = d.quantize(CENT4, rounding=ROUND_HALF_UP)
    if q != d:
        raise LedgerError(f"too many decimals (4 at most): {value!r}")
    return q


def fmt(d: Decimal) -> str:
    return f"{d.quantize(CENT4, rounding=ROUND_HALF_UP):.4f}"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


@contextmanager
def _locked(root: Path):
    """Exclusive lock for a read-check-write. Needs ``fcntl`` (Linux or macOS)."""
    if fcntl is None:
        raise LedgerError("the ledger lock needs fcntl, which exists on Linux and macOS only")
    root.mkdir(parents=True, exist_ok=True)
    with open(root / ".lock", "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


# ---------------------------------------------------------------- config and rows
def config(root=None) -> dict:
    path = _root(root) / "config.json"
    if not path.exists():
        raise LedgerError(f"no ledger at {path.parent}: run `python -m interplab.ledger init --ceiling USD` first")
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        cfg["ceiling_usd"] = fmt(dec(cfg["ceiling_usd"]))
    except (ValueError, KeyError, TypeError, LedgerError) as e:
        raise LedgerError(f"config.json is broken ({e})") from None
    return cfg


def ceiling(root=None) -> Decimal:
    return dec(config(root)["ceiling_usd"])


def _row_files(root: Path) -> list[Path]:
    d = root / "rows"
    return sorted(p for p in d.glob("*.json") if not p.name.startswith(".")) if d.is_dir() else []


def _problems(row, path: Path) -> list[str]:
    """What is wrong with one parsed row (empty when fine). Used by ``load_rows`` and ``check``."""
    name = path.name
    if not isinstance(row, dict):
        return [f"{name}: not a JSON object"]
    out = []
    for key in ("id", "step", "kind", "usd", "at", "note", "receipts"):
        if key not in row:
            out.append(f"{name}: missing field {key!r}")
    if out:
        return out
    if row["id"] != path.stem:
        out.append(f"{name}: id {row['id']!r} does not match the file name")
    if row["kind"] not in KINDS:
        out.append(f"{name}: unknown kind {row['kind']!r}")
    if not isinstance(row["step"], str) or not row["step"]:
        out.append(f"{name}: step must be a non-empty string")
    if not isinstance(row["usd"], str):
        out.append(f"{name}: usd must be a string")
    else:
        try:
            if dec(row["usd"]) < 0:
                out.append(f"{name}: usd is negative")
        except LedgerError:
            out.append(f"{name}: usd is not a number")
    if not isinstance(row["receipts"], list):
        out.append(f"{name}: receipts must be a list")
    try:
        datetime.fromisoformat(str(row["at"]).replace("Z", "+00:00"))
    except ValueError:
        out.append(f"{name}: at is not a time")
    if row["kind"] in ("release",) and not row.get("replaces"):
        out.append(f"{name}: a release must name the reservation it closes (replaces)")
    return out


def load_rows(root=None, strict=True) -> list[dict]:
    """All rows in file-name (time) order. A malformed row raises ``LedgerError`` when ``strict``."""
    r = _root(root)
    rows, bad = [], []
    for p in _row_files(r):
        try:
            row = json.loads(p.read_text(encoding="utf-8"))
        except ValueError as e:
            bad.append(f"{p.name}: not valid JSON ({e})")
            continue
        probs = _problems(row, p)
        if probs:
            bad.extend(probs)
        else:
            rows.append(row)
    if bad and strict:
        raise LedgerError("malformed ledger rows (run `python -m interplab.ledger check`): " + "; ".join(bad))
    return rows


def _closed_ids(rows) -> set:
    return {r["replaces"] for r in rows if r["kind"] in ("receipt", "release") and r.get("replaces")}


def open_reservations(rows) -> list[dict]:
    closed = _closed_ids(rows)
    return [r for r in rows if r["kind"] == "reservation" and r["id"] not in closed]


def _open_for(rows, step):
    return [r for r in open_reservations(rows) if r["step"] == step]


def _settled(rows) -> Decimal:
    return sum((dec(r["usd"]) for r in rows if r["kind"] == "receipt"), Decimal(0))


def _in_flight(rows) -> Decimal:
    return sum((dec(r["usd"]) for r in open_reservations(rows)), Decimal(0))


def _new_row(root: Path, kind, step, usd, note="", receipts=(), replaces=None, **extra) -> dict:
    t = _now()
    rid = t.strftime("%Y%m%dT%H%M%S%fZ") + "-" + secrets.token_hex(3)
    row = {"format_version": 1, "id": rid, "step": step, "kind": kind, "usd": fmt(usd),
           "at": t.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), "note": note or "",
           "receipts": [str(x) for x in receipts]}
    if replaces:
        row["replaces"] = replaces
    row.update(extra)
    _atomic_write(root / "rows" / f"{rid}.json", json.dumps(row, indent=1, sort_keys=True) + "\n")
    return row


# ---------------------------------------------------------------- totals
def settled_usd(root=None) -> float:
    return float(_settled(load_rows(root)))


def in_flight_usd(root=None) -> float:
    return float(_in_flight(load_rows(root)))


def reserved_usd(step, root=None) -> float:
    """The step's open reservation (0 when there is none)."""
    return float(sum((dec(r["usd"]) for r in _open_for(load_rows(root), step)), Decimal(0)))


def headroom_usd(root=None) -> float:
    rows = load_rows(root)
    return float(ceiling(root) - _settled(rows) - _in_flight(rows))


def totals(root=None) -> dict:
    rows = load_rows(root)
    c, s, f = ceiling(root), _settled(rows), _in_flight(rows)
    return {"settled_usd": fmt(s), "in_flight_usd": fmt(f), "ceiling_usd": fmt(c), "headroom_usd": fmt(c - s - f)}


# ---------------------------------------------------------------- writes
def init(ceiling_usd=None, root=None, raise_to=None) -> dict:
    r = _root(root)
    with _locked(r):
        path = r / "config.json"
        if path.exists():
            if raise_to is None:
                raise LedgerError(f"{path} already exists; the ceiling is the hard stop. To raise it on purpose use "
                                  f"`init --raise-to USD`, which leaves a trace row")
            old, new = ceiling(r), dec(raise_to)
            if new <= old:
                raise LedgerError(f"--raise-to {fmt(new)} must be above the current ceiling {fmt(old)}")
            _new_row(r, "ceiling", "ceiling", new, note=f"ceiling raised from {fmt(old)} to {fmt(new)}",
                     old_usd=fmt(old), new_usd=fmt(new))
            cfg = {"ceiling_usd": fmt(new), "currency": "USD"}
            _atomic_write(path, json.dumps(cfg, indent=1) + "\n")
            return cfg
        if raise_to is not None:
            raise LedgerError("no ledger yet: use `init --ceiling USD`")
        if ceiling_usd is None:
            raise LedgerError("`init` needs --ceiling USD")
        c = dec(ceiling_usd)
        if c <= 0:
            raise LedgerError("the ceiling must be above zero")
        cfg = {"ceiling_usd": fmt(c), "currency": "USD"}
        (r / "rows").mkdir(parents=True, exist_ok=True)
        _atomic_write(path, json.dumps(cfg, indent=1) + "\n")
        return cfg


def reserve(step, usd, note="", add=False, root=None) -> dict:
    """Reserve ``usd`` (the worst case) for ``step``. Refuses past the ceiling or a second open reservation.

    With ``add=True`` the amount is added to the step's open reservation: the old one is closed by a release row and
    a new one for the sum is written, so a step still has one open reservation. The ceiling is checked either way."""
    r = _root(root)
    step = _step(step)
    amount = dec(usd)
    if amount <= 0:
        raise LedgerError("a reservation must be above zero")
    with _locked(r):
        rows = load_rows(r)
        cap = ceiling(r)
        s, f = _settled(rows), _in_flight(rows)
        open_ = _open_for(rows, step)
        if len(open_) > 1:
            raise LedgerError(f"step {step!r} has {len(open_)} open reservations; run `check`")
        if open_ and not add:
            raise LedgerError(f"step {step!r} already has an open reservation of {open_[0]['usd']}; settle or release it, "
                              f"or use --add to raise it")
        if add and not open_:
            raise LedgerError(f"step {step!r} has no open reservation to add to; reserve without --add")
        extra = amount
        if s + f + extra > cap:
            raise LedgerError(f"refused: settled {fmt(s)} + in flight {fmt(f)} + new {fmt(extra)} = {fmt(s + f + extra)} "
                              f"is above the ceiling {fmt(cap)} (headroom {fmt(cap - s - f)})")
        if open_:
            old = open_[0]
            total = dec(old["usd"]) + amount
            # New row first: a crash between the two writes over-counts (safe) and `check` flags it.
            row = _new_row(r, "reservation", step, total, note=note or f"raised by {fmt(amount)}")
            _new_row(r, "release", step, Decimal(0), note=f"raised to {fmt(total)}", replaces=old["id"])
            return row
        return _new_row(r, "reservation", step, amount, note=note)


def settle(step, usd, receipts=(), note="", root=None) -> dict:
    """Close the step's open reservation with a receipt for the real amount.

    Returns the receipt row plus ``reserved`` (0 if none), ``had_reservation`` and ``overrun`` (receipt minus
    reservation when positive, else 0). A receipt is always recorded, even over the reservation or the ceiling."""
    r = _root(root)
    step = _step(step)
    amount = dec(usd)
    if amount < 0:
        raise LedgerError("a receipt cannot be negative")
    with _locked(r):
        rows = load_rows(r)
        ceiling(r)  # the ledger must exist
        open_ = _open_for(rows, step)
        if len(open_) > 1:
            raise LedgerError(f"step {step!r} has {len(open_)} open reservations; run `check`")
        res = open_[0] if open_ else None
        row = _new_row(r, "receipt", step, amount, note=note, receipts=receipts, replaces=res["id"] if res else None)
        reserved = dec(res["usd"]) if res else Decimal(0)
        over = amount - reserved if res and amount > reserved else Decimal(0)
        return dict(row, reserved=fmt(reserved), had_reservation=res is not None, overrun=fmt(over))


def release(step, note="", root=None) -> dict:
    r = _root(root)
    step = _step(step)
    with _locked(r):
        rows = load_rows(r)
        open_ = _open_for(rows, step)
        if not open_:
            raise LedgerError(f"step {step!r} has no open reservation to release")
        if len(open_) > 1:
            raise LedgerError(f"step {step!r} has {len(open_)} open reservations; run `check`")
        return _new_row(r, "release", step, Decimal(0), note=note or "released unused", replaces=open_[0]["id"])


# ---------------------------------------------------------------- check and render
def check(root=None) -> list[str]:
    """Problems found (empty list = fine)."""
    r = _root(root)
    out = []
    try:
        cap = ceiling(r)
    except LedgerError as e:
        return [str(e)]
    rows = []
    for p in _row_files(r):
        try:
            row = json.loads(p.read_text(encoding="utf-8"))
        except ValueError as e:
            out.append(f"{p.name}: not valid JSON ({e})")
            continue
        probs = _problems(row, p)
        out.extend(probs)
        if not probs:
            rows.append(row)
    by_id = {x["id"]: x for x in rows}
    seen = {}
    for x in rows:
        if x["kind"] in ("receipt", "release") and x.get("replaces"):
            tgt = by_id.get(x["replaces"])
            if tgt is None or tgt["kind"] != "reservation":
                out.append(f"{x['id']}: replaces {x['replaces']!r}, which is not a reservation row")
            elif tgt["step"] != x["step"]:
                out.append(f"{x['id']}: closes a reservation of another step ({tgt['step']!r})")
            if x["replaces"] in seen:
                out.append(f"{x['id']} and {seen[x['replaces']]}: both close reservation {x['replaces']}")
            seen[x["replaces"]] = x["id"]
    per_step = {}
    for x in open_reservations(rows):
        per_step[x["step"]] = per_step.get(x["step"], 0) + 1
    out += [f"step {st!r} has {n} open reservations (one is allowed)" for st, n in sorted(per_step.items()) if n > 1]
    s, f = _settled(rows), _in_flight(rows)
    if s + f > cap:
        out.append(f"settled {fmt(s)} + in flight {fmt(f)} = {fmt(s + f)} is above the ceiling {fmt(cap)}")
    return out


def render(root=None) -> str:
    """Write ``LEDGER.md`` (deterministic: same rows, same bytes) and return its text."""
    r = _root(root)
    rows = load_rows(r)
    cap = ceiling(r)
    open_ids = {x["id"] for x in open_reservations(rows)}
    steps = sorted({x["step"] for x in rows if x["kind"] != "ceiling"})
    lines = ["# Budget ledger", "",
             "Written by `python -m interplab.ledger render`. Do not edit by hand; the rows in `rows/` are the data.", "",
             "| Step | Reserved (USD) | Settled (USD) | Status |", "|---|---:|---:|---|"]
    for st in steps:
        mine = [x for x in rows if x["step"] == st]
        res = [x for x in mine if x["kind"] == "reservation"]
        reserved = dec(res[-1]["usd"]) if res else Decimal(0)
        settled = sum((dec(x["usd"]) for x in mine if x["kind"] == "receipt"), Decimal(0))
        if any(x["id"] in open_ids for x in res):
            status = "in flight"
        elif any(x["kind"] == "receipt" for x in mine):
            status = "overrun" if res and settled > reserved else "settled"
        else:
            status = "released"
        lines.append(f"| {st} | {fmt(reserved)} | {fmt(settled)} | {status} |")
    if not steps:
        lines.append("| (none yet) | 0.0000 | 0.0000 | |")
    s, f = _settled(rows), _in_flight(rows)
    lines += ["", f"**Totals:** settled {fmt(s)}, in flight {fmt(f)}, ceiling {fmt(cap)}, headroom {fmt(cap - s - f)} (USD)."]
    changes = [x for x in rows if x["kind"] == "ceiling"]
    if changes:
        lines += ["", "Ceiling changes:", ""]
        lines += [f"- {x['old_usd']} to {x['new_usd']}" for x in changes]
    text = "\n".join(lines) + "\n"
    _atomic_write(r / "LEDGER.md", text)
    return text
