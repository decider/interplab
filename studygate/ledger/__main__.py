"""Command line: ``python -m studygate.ledger init|reserve|settle|release|total|render|check``."""
from __future__ import annotations

import argparse
import json
import sys

from studygate.ledger import api


def _parser():
    p = argparse.ArgumentParser(prog="python -m studygate.ledger", description=__doc__)
    p.add_argument("--root", help="ledger folder (default: $STUDYGATE_LEDGER, else <kit root>/ledger)")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("init", help="write config.json with the hard ceiling")
    a.add_argument("--ceiling", help="the ceiling in USD (first time)")
    a.add_argument("--raise-to", help="raise an existing ceiling to this amount; leaves a trace row")
    a = sub.add_parser("reserve", help="reserve a step's worst case before a paid run")
    a.add_argument("--step", required=True)
    a.add_argument("--usd", required=True)
    a.add_argument("--note", default="")
    a.add_argument("--add", action="store_true", help="raise the step's open reservation by --usd")
    a = sub.add_parser("settle", help="close a step's reservation with the real cost")
    a.add_argument("--step", required=True)
    a.add_argument("--usd", required=True)
    a.add_argument("--receipt", action="append", default=[], help="path of a receipt file (repeatable)")
    a.add_argument("--note", default="")
    a = sub.add_parser("release", help="close an unused reservation at zero cost")
    a.add_argument("--step", required=True)
    a.add_argument("--note", default="")
    a = sub.add_parser("total", help="settled, in flight, ceiling and headroom")
    a.add_argument("--json", action="store_true")
    sub.add_parser("render", help="write LEDGER.md")
    sub.add_parser("check", help="exit non-zero on a broken row, a double close or a total over the ceiling")
    return p


def main(argv=None) -> int:
    a = _parser().parse_args(argv)
    root = a.root
    try:
        if a.cmd == "init":
            cfg = api.init(a.ceiling, root=root, raise_to=a.raise_to)
            print(f"ceiling is now {cfg['ceiling_usd']} USD")
        elif a.cmd == "reserve":
            row = api.reserve(a.step, a.usd, note=a.note, add=a.add, root=root)
            print(f"reserved {row['usd']} USD for {a.step}; headroom {api.totals(root)['headroom_usd']} USD")
        elif a.cmd == "settle":
            row = api.settle(a.step, a.usd, receipts=a.receipt, note=a.note, root=root)
            if not row["had_reservation"]:
                print(f"note: {a.step} had no open reservation; the receipt was recorded anyway")
            if api.dec(row["overrun"]) > 0:
                print(f"OVERRUN: {a.step} cost {row['usd']} against a reservation of {row['reserved']} "
                      f"(over by {row['overrun']}). Tell the user.")
            print(f"settled {row['usd']} USD for {a.step}; headroom {api.totals(root)['headroom_usd']} USD")
            if api.dec(api.totals(root)["headroom_usd"]) < 0:
                print("WARNING: the ledger is now above its ceiling. Stop paid work and tell the user.", file=sys.stderr)
                return 1
        elif a.cmd == "release":
            api.release(a.step, note=a.note, root=root)
            print(f"released the reservation of {a.step}")
        elif a.cmd == "total":
            t = api.totals(root)
            if a.json:
                print(json.dumps(t, indent=1))
            else:
                print(f"settled   {t['settled_usd']} USD\nin flight {t['in_flight_usd']} USD\n"
                      f"ceiling   {t['ceiling_usd']} USD\nheadroom  {t['headroom_usd']} USD")
        elif a.cmd == "render":
            api.render(root)
            print(f"wrote {(api._root(root) / 'LEDGER.md')}")
        elif a.cmd == "check":
            probs = api.check(root)
            for x in probs:
                print("problem:", x, file=sys.stderr)
            print("ledger ok" if not probs else f"{len(probs)} problem(s)")
            return 1 if probs else 0
    except api.LedgerError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
