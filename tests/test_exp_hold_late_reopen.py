"""A unit that fails inside a batch the hold cuts is marked done only after the cut; the hold reopens it then too."""
import os
import types

from interplab.exp import compute as CO


class FakeQueue:
    def __init__(self, st):
        self.st, self.reopened = st, []

    def counts(self):
        c = {"claimed": 0, "done": 0, "pending": 0}
        for v in self.st.values():
            c[v] += 1
        return c

    def reopen(self, uids, why=""):
        n = 0
        for u in uids:
            if self.st.get(u) == "done":
                self.st[u] = "pending"
                self.reopened.append(u)
                n += 1
        return n


class FakePool:
    cancel_grace_s = 0.0

    def __init__(self, q):
        self.queue, self.logs = q, []

    def hold_on_fail(self, reason, minutes, requeue=()):
        n = self.queue.reopen(list(requeue))     # the batch is still claimed: nothing is done yet, so nothing reopens
        for u in requeue:                        # the cut worker then settles its batch: the error results count as done
            if self.queue.st[u] == "claimed":
                self.queue.st[u] = "done"
        return dict(reopened=n)

    def log(self, m):
        self.logs.append(m)


class FakeRaw:
    def __init__(self, root):
        self.root = root

    def result_dir(self, uid):
        return os.path.join(self.root, "results", uid)

    def path(self, *p):
        return os.path.join(self.root, *p)


def test_failed_units_still_claimed_at_the_hold_are_reopened_once_their_batch_settles(tmp_path):
    q = FakeQueue({"a": "claimed", "b": "claimed", "c": "done"})
    pc = CO.PoolCompute.__new__(CO.PoolCompute)
    pc.pool, pc.poll_s = FakePool(q), 0.01
    pc.thread = types.SimpleNamespace(is_alive=lambda: True)
    raw = FakeRaw(str(tmp_path))
    for u in "abc":
        os.makedirs(raw.result_dir(u))
    why = types.SimpleNamespace(failed_fn=lambda: ["a", "b", "c"], hold_minutes=5.0, __str__=lambda s: "health")
    doc = pc.hold(raw, why)
    assert doc is not None
    assert all(v == "pending" for v in q.st.values())                    # all three run again on resume
    assert sorted(q.reopened) == ["a", "b", "c"]
    assert any("2 more failed units reopened" in m for m in pc.pool.logs)
    assert len(os.listdir(raw.path("failed_results"))) == 3
