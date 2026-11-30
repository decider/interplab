"""The check a paid launch must pass: is the run's worst case reserved in the budget ledger?

Standard library only, so the launch gate hook (``hooks/launch_gate.py``) can run it without the model libraries.
``studygate.exp`` uses the same function for ``run``, ``chain`` and ``interactive``.
"""
from __future__ import annotations

import math

from studygate.ledger import api as L


def reservation_problem(step, need_usd):
    """Why a paid run of ``step`` may not start yet, or None: the ledger needs a ceiling, and a reservation under the
    step's name at least as large as the run's worst case ``need_usd``."""
    need = float(need_usd)
    if not math.isfinite(need) or need < 0:
        return (f"this run's worst case is {need_usd!r} USD, which is not an amount, so the budget ledger cannot "
                "cover it. Fix the study's numbers (for interactive: --max-usd)")
    try:
        have = float(L.reserved_usd(step))
        L.totals()                       # raises when the ledger has no ceiling yet
    except L.LedgerError as e:
        return (f"the budget ledger is not ready ({e}). Set the ceiling once: python -m studygate.ledger init --ceiling "
                f"<USD>, then reserve this run: python -m studygate.ledger reserve --step {step} --usd {need:.2f}")
    if have + 1e-9 < need:
        return (f"the budget ledger holds {have:.2f} USD for step {step!r}; this run's worst case is {need:.2f} USD. "
                f"Reserve it first: python -m studygate.ledger reserve --step {step} --usd {need:.2f}"
                + (" --add" if have > 0 else ""))
    return None
