"""CPU tests for the budget ledger (no network, no keys)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from interplab.ledger import api
from interplab.ledger.__main__ import main

KIT = Path(__file__).resolve().parents[1]


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "ledger"
    api.init("10", root=r)
    return r


def test_init_and_refusal_to_overwrite(tmp_path):
    r = tmp_path / "l"
    api.init("10", root=r)
    assert json.loads((r / "config.json").read_text()) == {"ceiling_usd": "10.0000", "currency": "USD"}
    with pytest.raises(api.LedgerError):
        api.init("20", root=r)
    assert api.ceiling(r) == 10
    api.init(root=r, raise_to="25")
    assert api.ceiling(r) == 25
    rows = api.load_rows(r)
    assert [x["kind"] for x in rows] == ["ceiling"] and rows[0]["old_usd"] == "10.0000" and rows[0]["new_usd"] == "25.0000"
    with pytest.raises(api.LedgerError):
        api.init(root=r, raise_to="5")   # not a raise


def test_floats_refused(root):
    with pytest.raises(api.LedgerError):
        api.reserve("s", 1.5, root=root)


def test_reserve_under_and_over_ceiling(root):
    api.reserve("a", "3.50", root=root)
    assert api.reserved_usd("a", root) == 3.5
    assert api.in_flight_usd(root) == 3.5 and api.headroom_usd(root) == 6.5
    api.reserve("b", "6.50", root=root)           # exactly at the ceiling is allowed
    assert api.headroom_usd(root) == 0
    with pytest.raises(api.LedgerError, match="above the ceiling"):
        api.reserve("c", "0.0001", root=root)
    assert api.reserved_usd("c", root) == 0
    assert len(api.load_rows(root)) == 2


def test_second_reservation_same_step(root):
    api.reserve("a", "3", root=root)
    with pytest.raises(api.LedgerError, match="already has an open reservation"):
        api.reserve("a", "1", root=root)
    api.reserve("a", "2", add=True, root=root)     # raises to 5
    assert api.reserved_usd("a", root) == 5 and api.in_flight_usd(root) == 5
    with pytest.raises(api.LedgerError, match="above the ceiling"):
        api.reserve("a", "5.5", add=True, root=root)
    assert api.reserved_usd("a", root) == 5
    with pytest.raises(api.LedgerError):
        api.reserve("nope", "1", add=True, root=root)
    assert api.check(root) == []


def test_settle_below_at_above(root):
    api.reserve("a", "3.50", root=root)
    r = api.settle("a", "2.44", receipts=["x/receipt.json"], root=root)
    assert r["had_reservation"] and r["overrun"] == "0.0000" and r["receipts"] == ["x/receipt.json"]
    assert (api.settled_usd(root), api.in_flight_usd(root), api.headroom_usd(root)) == (2.44, 0, 7.56)
    api.reserve("b", "2", root=root)
    api.settle("b", "2", root=root)
    assert api.settled_usd(root) == 4.44 and api.in_flight_usd(root) == 0
    api.reserve("c", "1", root=root)
    r = api.settle("c", "1.5", root=root)
    assert r["overrun"] == "0.5000"
    assert api.settled_usd(root) == 5.94 and api.headroom_usd(root) == pytest.approx(4.06)
    r = api.settle("d", "1", root=root)            # no reservation: still recorded
    assert not r["had_reservation"] and api.settled_usd(root) == 6.94
    assert api.check(root) == []


def test_release(root):
    api.reserve("a", "4", root=root)
    api.release("a", root=root)
    assert api.in_flight_usd(root) == 0 and api.settled_usd(root) == 0 and api.headroom_usd(root) == 10
    with pytest.raises(api.LedgerError):
        api.release("a", root=root)
    api.reserve("a", "4", root=root)               # can reserve again after a release
    assert api.check(root) == []


def test_total_json_and_cli(root, capsys):
    api.reserve("a", "3.50", root=root)
    assert main(["--root", str(root), "settle", "--step", "a", "--usd", "2.44"]) == 0
    capsys.readouterr()
    assert main(["--root", str(root), "total", "--json"]) == 0
    t = json.loads(capsys.readouterr().out)
    assert t == {"settled_usd": "2.4400", "in_flight_usd": "0.0000", "ceiling_usd": "10.0000", "headroom_usd": "7.5600"}
    assert main(["--root", str(root), "reserve", "--step", "z", "--usd", "99"]) == 1
    assert main(["--root", str(root), "check"]) == 0


def test_cli_overrun_message(root, capsys):
    main(["--root", str(root), "reserve", "--step", "a", "--usd", "1"])
    main(["--root", str(root), "settle", "--step", "a", "--usd", "2"])
    assert "OVERRUN" in capsys.readouterr().out


def test_check_catches_broken_rows(root):
    api.reserve("a", "3", root=root)
    assert api.check(root) == []
    f = next((root / "rows").glob("*.json"))
    good = f.read_text()
    f.write_text(good.replace('"usd": "3.0000"', '"usd": "three"'))
    assert any("usd" in p for p in api.check(root))
    with pytest.raises(api.LedgerError):
        api.settled_usd(root)
    f.write_text("{not json")
    assert api.check(root)
    f.write_text(good)
    assert api.check(root) == []


def test_check_double_close_and_over_ceiling(root):
    row = api.reserve("a", "3", root=root)
    api.settle("a", "1", root=root)
    # hand-written second close of the same reservation
    dup = {"id": "99990101T000000000000Z-aaaaaa", "step": "a", "kind": "release", "usd": "0.0000",
           "at": "2999-01-01T00:00:00Z", "note": "", "receipts": [], "replaces": row["id"]}
    (root / "rows" / (dup["id"] + ".json")).write_text(json.dumps(dup))
    assert any("both close" in p for p in api.check(root))
    assert main(["--root", str(root), "check"]) == 1
    (root / "rows" / (dup["id"] + ".json")).unlink()
    api.settle("big", "50", root=root)             # receipts are recorded even above the ceiling
    assert any("above the ceiling" in p for p in api.check(root))


def test_render_is_deterministic(root):
    api.reserve("a", "3.50", root=root)
    api.settle("a", "2.44", root=root)
    api.reserve("b", "1", root=root)
    api.reserve("c", "1", root=root)
    api.release("c", root=root)
    api.reserve("d", "1", root=root)
    api.settle("d", "1.2", root=root)
    t1 = api.render(root)
    b1 = (root / "LEDGER.md").read_bytes()
    t2 = api.render(root)
    assert t1 == t2 and (root / "LEDGER.md").read_bytes() == b1
    assert "| a | 3.5000 | 2.4400 | settled |" in t1
    assert "| b | 1.0000 | 0.0000 | in flight |" in t1
    assert "| c | 1.0000 | 0.0000 | released |" in t1
    assert "| d | 1.0000 | 1.2000 | overrun |" in t1
    assert "settled 3.6400, in flight 1.0000, ceiling 10.0000, headroom 5.3600" in t1


def test_race_holds_the_ceiling(tmp_path):
    r = tmp_path / "race"
    api.init("10", root=r)
    code = ("import sys\nfrom interplab.ledger import api\n"
            "try:\n    api.reserve(sys.argv[2], '3', root=sys.argv[1])\nexcept api.LedgerError:\n    sys.exit(3)\n")
    env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", ""), "PYTHONPATH": str(KIT)}
    procs = [subprocess.Popen([sys.executable, "-c", code, str(r), f"s{i}"], cwd=KIT, env=env) for i in range(8)]
    codes = [p.wait() for p in procs]
    assert codes.count(0) == 3 and codes.count(3) == 5, codes
    assert api.in_flight_usd(r) == 9 and api.headroom_usd(r) == 1 and api.check(r) == []


@pytest.mark.parametrize("bad", ["abc", "nan", "inf", "1e30", "1e1000", "-1", "0", "1.00005", "", "True"])
def test_bad_amounts_are_refused_cleanly(root, bad):
    with pytest.raises(api.LedgerError):
        api.reserve("a", bad, root=root)
    assert api.load_rows(root) == []
    assert main(["--root", str(root), "reserve", "--step", "a", "--usd", bad]) == 1


def test_bad_step_writes_nothing(root):
    for st in ("", " ", " a"):
        with pytest.raises(api.LedgerError):
            api.reserve(st, "1", root=root)
        with pytest.raises(api.LedgerError):
            api.settle(st, "1", root=root)
    assert api.load_rows(root) == [] and api.check(root) == []


def test_check_flags_two_open_reservations(root):
    api.reserve("a", "1", root=root)
    f = next((root / "rows").glob("*.json"))
    d = json.loads(f.read_text())
    d["id"] = "99990101T000000000000Z-bbbbbb"
    (root / "rows" / (d["id"] + ".json")).write_text(json.dumps(d))
    assert any("open reservations" in p for p in api.check(root))
