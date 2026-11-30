"""The running cost cap compares money actually spent, not the pool's worst case."""
from types import SimpleNamespace

from interplab.exp.compute import PoolCompute


class FakePool:
    def committed_usd(self):
        return 9.87          # each live worker at its hard limit: equals the cap when --max-minutes was sized to it

    def spent_usd(self):
        return 1.25          # GPU time accrued so far


def test_accrued_is_actual_spend_not_worst_case():
    pc = PoolCompute.__new__(PoolCompute)
    pc.pool, pc.api = FakePool(), SimpleNamespace(cost_usd=0.5)
    assert pc.spent_usd() == 9.87 + 0.5
    assert pc.accrued_usd() == 1.25 + 0.5


def test_accrued_before_pool_starts():
    pc = PoolCompute.__new__(PoolCompute)
    pc.pool, pc.api = None, SimpleNamespace(cost_usd=0.0)
    assert pc.accrued_usd() == 0.0
