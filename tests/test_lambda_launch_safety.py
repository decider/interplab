"""No-network regression cases for uncertain launch ownership and cost limits."""
import argparse
import io
import json
import urllib.error

import pytest

from interplab.infra import lambda_session as ls


def listing(price=429):
    return {'gpu': {'instance_type': {'price_cents_per_hour': price},
                    'regions_with_capacity_available': [{'name': 'a'}, {'name': 'b'}]}}


def launcher(tmp_path, **kwargs):
    job = tmp_path / 'job'
    job.mkdir(exist_ok=True)
    return ls.Launcher(str(tmp_path / 'state'), str(job), '', [], 30, ['gpu'], ssh_key='test-key',
                       sleep=lambda _: None, now=lambda: 100, **kwargs)


@pytest.mark.parametrize('outcome', [408, 500, 503, TimeoutError('timeout'), {}, {'data': {'instance_ids': [None]}}])
def test_uncertain_empty_listing_retains_receipt_and_never_reposts(tmp_path, monkeypatch, outcome):
    posts = []
    def api(method, path, body=None):
        if method == 'GET':
            return {'data': []}
        posts.append(body)
        if isinstance(outcome, int):
            raise urllib.error.HTTPError('x', outcome, 'uncertain', {}, io.BytesIO(b'{}'))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    monkeypatch.setattr(ls, 'api', api)
    obj = launcher(tmp_path)
    with pytest.raises(ls.LaunchUnknown):
        obj.try_launch(listing())
    receipt = ls.Session(obj.s.state).r
    assert receipt['launch_pending'] and receipt['billing_unknown']
    assert receipt['launch_requested_unix'] == 100 and receipt['deadline_unix'] == 1900
    assert 'cost_upper_bound_usd' not in receipt
    with pytest.raises(ls.LaunchUnknown):
        obj.try_launch(listing())
    with pytest.raises(SystemExit):
        launcher(tmp_path)
    assert len(posts) == 1


@pytest.mark.parametrize('price', [430, float('nan'), float('inf'), -1, 0, None])
def test_actual_snapshot_price_must_meet_cap(tmp_path, monkeypatch, price):
    monkeypatch.setattr(ls, 'api', lambda *_: pytest.fail('no paid call allowed'))
    assert not launcher(tmp_path, max_hourly_usd=4.29).try_launch(listing(price))


@pytest.mark.parametrize('cap', [0, -1, float('nan'), float('inf')])
def test_invalid_cap_fails_before_launch(tmp_path, cap):
    with pytest.raises(ValueError):
        launcher(tmp_path, max_hourly_usd=cap)


def test_before_post_sees_durable_pending_and_accepted_price(tmp_path, monkeypatch):
    seen = []
    def before():
        r = ls.Session(str(tmp_path / 'state')).r
        assert r['launch_pending'] and r['billing_unknown']
        seen.append('guard')
    def api(*args):
        seen.append('post')
        return {'data': {'instance_ids': ['owned']}}
    monkeypatch.setattr(ls, 'api', api)
    obj = launcher(tmp_path, max_hourly_usd=4.29, before_post=before)
    assert obj.try_launch(listing())
    assert seen == ['guard', 'post']
    assert not obj.s.r['launch_pending'] and not obj.s.r['billing_unknown']


def test_guard_failure_prevents_post(tmp_path, monkeypatch):
    monkeypatch.setattr(ls, 'api', lambda *_: pytest.fail('guard failed'))
    def fail():
        raise RuntimeError('guard not ready')
    obj = launcher(tmp_path, before_post=fail)
    with pytest.raises(RuntimeError):
        obj.try_launch(listing())
    assert not obj.s.r['launch_pending']


def test_late_instance_after_deadline_is_terminated_at_original_clock(tmp_path, monkeypatch):
    state = str(tmp_path / 'state')
    s = ls.Session(state)
    s.r = dict(name='owned-name', launch_pending=True, launch_unknown='timeout', billing_unknown=True,
               launch_requested_unix=100, deadline_unix=1900, hourly_usd=4.29, termination_verified=False)
    s.save()
    lists = iter([[], [{'id': 'owned', 'name': 'owned-name', 'status': 'active'}]])
    monkeypatch.setattr(ls, 'api', lambda *a: {'data': next(lists)})
    monkeypatch.setattr(ls.time, 'time', lambda: 2000)
    monkeypatch.setattr(ls.time, 'sleep', lambda _: None)
    terminated = []
    def terminate(self, why):
        terminated.append((self.r['instance_id'], self.r['launch_requested_unix'], self.r['deadline_unix']))
        self.update(termination_verified=True)
    monkeypatch.setattr(ls.Session, 'terminate', terminate)
    ready = tmp_path / 'ready.json'
    ls.watchdog(argparse.Namespace(state=state, ready_file=str(ready)))
    assert json.loads(ready.read_text())['ready']
    assert terminated == [('owned', 100, 1900)]
    assert not ls.Session(state).r['billing_unknown']


def test_stale_controller_does_not_erase_watchdog_termination(tmp_path):
    s = ls.Session(str(tmp_path))
    s.r = dict(name='one', launch_pending=True, termination_verified=False)
    s.save()
    stale = ls.Session(str(tmp_path))
    s.update(instance_id='owned', launch_pending=False, termination_verified=True)
    stale.r['controller_status'] = 'late update'
    stale.save()
    assert stale.r['instance_id'] == 'owned' and stale.r['termination_verified']
    assert not stale.r['launch_pending']
    assert not stale.update_for_attempt('other-name', instance_id='wrong')
    assert ls.Session(str(tmp_path)).r['instance_id'] == 'owned'


def known_session(tmp_path):
    s = ls.Session(str(tmp_path))
    s.r = dict(name='owned-name', instance_id='owned', launch_pending=False,
               launch_requested_unix=100, deadline_unix=1900, hourly_usd=4.29,
               termination_verified=False)
    s.save()
    return s


def test_absent_known_id_requires_accepted_terminate_post(tmp_path, monkeypatch):
    s = known_session(tmp_path)
    calls = []
    def api(method, path, body=None):
        calls.append((method, path, body))
        return {'data': []}
    monkeypatch.setattr(ls, 'api', api)
    monkeypatch.setattr(ls.time, 'time', lambda: 2000)
    monkeypatch.setattr(ls.time, 'sleep', lambda _: None)
    s.terminate('test')
    assert [c[0] for c in calls] == ['GET', 'POST', 'GET']
    assert calls[1][2] == {'instance_ids': ['owned']}
    assert s.r['termination_verified'] and s.r['terminate_accepted']
    assert s.r['cost_upper_bound_usd'] == round(1900 / 3600 * 4.29, 4)


def test_absent_id_and_rejected_termination_stay_unresolved(tmp_path, monkeypatch):
    s = known_session(tmp_path)
    posts = []
    def api(method, path, body=None):
        if method == 'POST':
            posts.append(body)
            raise urllib.error.HTTPError('x', 404, 'not visible', {}, io.BytesIO(b'{}'))
        return {'data': []}
    monkeypatch.setattr(ls, 'api', api)
    monkeypatch.setattr(ls.time, 'sleep', lambda _: None)
    s.terminate('test')
    assert len(posts) == 8
    assert not s.r['termination_verified']
    assert s.r['termination_unresolved'] and s.r['billing_unknown']
    assert 'cost_upper_bound_usd' not in s.r


def test_known_id_becomes_visible_after_initial_rejected_cleanup(tmp_path, monkeypatch):
    s = known_session(tmp_path)
    calls = []
    lists = iter([[], [{'id': 'owned', 'status': 'active'}], []])
    def api(method, path, body=None):
        if method == 'GET':
            return {'data': next(lists)}
        calls.append(body)
        if len(calls) == 1:
            raise urllib.error.HTTPError('x', 404, 'not visible', {}, io.BytesIO(b'{}'))
        return {'data': {'terminated_instances': ['owned']}}
    monkeypatch.setattr(ls, 'api', api)
    monkeypatch.setattr(ls.time, 'sleep', lambda _: None)
    s.terminate('test')
    assert calls == [{'instance_ids': ['owned']}] * 2
    assert s.r['termination_verified']


def test_nested_phase_updates_survive_delta_merge(tmp_path):
    s = known_session(tmp_path)
    s.r['phases'] = ['setup']
    s.save()
    s.r['phases'].append('running')
    s.save()
    assert ls.Session(str(tmp_path)).r['phases'] == ['setup', 'running']


def test_watchdog_retries_unresolved_cleanup_until_late_instance_is_closed(tmp_path, monkeypatch):
    s = known_session(tmp_path)
    posts = []
    def api(method, path, body=None):
        if method == 'POST':
            posts.append(body)
            if len(posts) <= 8:
                raise urllib.error.HTTPError('x', 404, 'not visible', {}, io.BytesIO(b'{}'))
            return {'data': {}}
        return {'data': []}
    monkeypatch.setattr(ls, 'api', api)
    monkeypatch.setattr(ls.time, 'time', lambda: 2000)
    monkeypatch.setattr(ls.time, 'sleep', lambda _: None)
    ls.watchdog(argparse.Namespace(state=s.state, ready_file=None))
    closed = ls.Session(s.state).r
    assert len(posts) == 9 and all(p == {'instance_ids': ['owned']} for p in posts)
    assert closed['termination_verified'] and not closed['termination_unresolved']
    assert not closed['billing_unknown'] and closed['deadline_unix'] == 1900


def test_refused_pass_leaves_no_memory_of_its_receipt(tmp_path, monkeypatch):
    # A pass where every region refuses removes the receipt; the next attempt must write every field again.
    L = launcher(tmp_path)
    outcomes = iter([400, 400, 'ok'])
    def api(method, path, body=None, timeout=60):
        out = next(outcomes)
        if out != 'ok':
            raise urllib.error.HTTPError('x', out, 'refused', {}, io.BytesIO(b'{}'))
        return {'data': {'instance_ids': ['iid']}}
    monkeypatch.setattr(ls, 'api', api)
    assert not L.try_launch(listing())
    assert not (tmp_path / 'state' / 'receipt.json').exists() and L.s.r == {} and L.s._saved == {}
    assert L.try_launch(listing())
    r = ls.Session(str(tmp_path / 'state')).r
    assert (r['instance_id'], r['type'], r['region'], r['hourly_usd']) == ('iid', 'gpu', 'a', 4.29)
    assert r['termination_verified'] is False and r['launch_requested_unix'] == 100


def test_close_without_price_still_records_termination(tmp_path, monkeypatch, capsys):
    # A receipt without hourly_usd: every verify raised KeyError, so termination_verified was never written and
    # the driver waited up to an hour on a host that was already gone.
    s = known_session(tmp_path)
    s.r.pop('hourly_usd')
    s.save()
    monkeypatch.setattr(ls, 'api', lambda method, path, body=None: {'data': []})
    monkeypatch.setattr(ls.time, 'time', lambda: 2000)
    monkeypatch.setattr(ls.time, 'sleep', lambda _: None)
    s.terminate('completed')
    r = ls.Session(s.state).r
    assert r['termination_verified'] and r['terminated_observed_unix'] == 2000
    assert not r['termination_unresolved'] and not r['billing_unknown']
    assert r['cost_upper_bound_usd'] is None and r['cost_unknown']
    assert 'hourly_usd' in r['cost_unknown_reason']
    assert 'cost is UNKNOWN' in capsys.readouterr().out


def test_verify_errors_log_their_message(tmp_path, monkeypatch, capsys):
    s = known_session(tmp_path)
    gets = iter([[], RuntimeError('listing broke'), RuntimeError('listing broke'), []])
    def api(method, path, body=None):
        if method == 'POST':
            return {'data': {}}
        out = next(gets)
        if isinstance(out, Exception):
            raise out
        return {'data': out}
    monkeypatch.setattr(ls, 'api', api)
    monkeypatch.setattr(ls.time, 'sleep', lambda _: None)
    s.terminate('test')
    assert 'verify error RuntimeError listing broke' in capsys.readouterr().out
    assert ls.Session(s.state).r['termination_verified']


class Clock:
    """A fake clock that only moves when the code sleeps."""
    def __init__(self, t):
        self.t = t

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_slow_terminating_listing_verifies_at_first_seen_gone(tmp_path, monkeypatch, capsys):
    # Lambda once listed the instance as "terminating" for longer than the old 6-minute check, so the
    # close was left to the watchdog at the hard deadline. Here it stays "terminating" for 10 minutes, then drops out.
    s = known_session(tmp_path)
    clock = Clock(1000.0)
    gone_at = 1600.0
    gets = []
    def api(method, path, body=None):
        if method == 'POST':
            return {'data': {}}
        gets.append(clock.t)
        return {'data': [] if clock.t >= gone_at else [{'id': 'owned', 'status': 'terminating'}]}
    monkeypatch.setattr(ls, 'api', api)
    monkeypatch.setattr(ls.time, 'time', clock.time)
    monkeypatch.setattr(ls.time, 'sleep', clock.sleep)
    s.terminate('completed')
    r = ls.Session(s.state).r
    first_gone = next(t for t in gets if t >= gone_at)
    assert r['termination_verified'] and not r['termination_unresolved'] and not r['billing_unknown']
    assert r['first_seen_gone_unix'] == r['terminated_observed_unix'] == first_gone
    assert first_gone - gone_at <= 30                       # checks back off to at most 30 s apart
    assert r['cost_upper_bound_usd'] == round((first_gone - 100) / 3600 * 4.29, 4)
    assert r['terminate_requested_unix'] == 1000.0
    out = capsys.readouterr().out
    assert 'verify: instance terminating' in out and 'not verified yet' not in out


def test_accepted_terminate_checks_about_25_minutes_before_giving_up(tmp_path, monkeypatch, capsys):
    s = known_session(tmp_path)
    clock = Clock(1000.0)
    def api(method, path, body=None):
        return {'data': {}} if method == 'POST' else {'data': [{'id': 'owned', 'status': 'terminating'}]}
    monkeypatch.setattr(ls, 'api', api)
    monkeypatch.setattr(ls.time, 'time', clock.time)
    monkeypatch.setattr(ls.time, 'sleep', clock.sleep)
    s.terminate('completed')
    r = ls.Session(s.state).r
    assert r['termination_unresolved'] and r['billing_unknown'] and not r['termination_verified']
    assert ls.VERIFY_ACCEPTED_S <= clock.t - 1000 <= ls.VERIFY_ACCEPTED_S + 30
    assert 'termination not verified yet' in capsys.readouterr().out
    assert ls.verify_sleeps(False) == [10] * 36             # an unaccepted terminate keeps the short check


def test_late_check_does_not_move_an_earlier_first_seen_gone(tmp_path, monkeypatch):
    s = known_session(tmp_path)
    s.update(terminate_accepted=True, terminate_requested_unix=1000, first_seen_gone_unix=1500)
    monkeypatch.setattr(ls, 'api', lambda method, path, body=None: {'data': []})
    monkeypatch.setattr(ls.time, 'time', lambda: 3000)
    assert ls.Session(s.state).verify_closed('late')
    r = ls.Session(s.state).r
    assert r['terminated_observed_unix'] == 1500 and r['first_seen_gone_unix'] == 1500
    assert r['cost_upper_bound_usd'] == round((1500 - 100) / 3600 * 4.29, 4)


def test_concurrent_late_close_keeps_the_first_record(tmp_path, monkeypatch):
    # The driver's close wait records the close at 1500; the controller's own loop sees it gone later and must not
    # overwrite the end time or the cost.
    s = known_session(tmp_path)
    s.update(terminate_accepted=True, terminate_requested_unix=1000)
    stale = ls.Session(s.state)
    monkeypatch.setattr(ls, 'api', lambda method, path, body=None: {'data': []})
    monkeypatch.setattr(ls.time, 'time', lambda: 1500)
    assert ls.Session(s.state).verify_closed('close_wait_verify')
    monkeypatch.setattr(ls.time, 'time', lambda: 2500)
    stale.record_closed('completed')
    r = ls.Session(s.state).r
    assert r['terminated_observed_unix'] == 1500 and r['terminate_reason'] == 'close_wait_verify'
    assert r['cost_upper_bound_usd'] == round((1500 - 100) / 3600 * 4.29, 4)
    assert stale.r['termination_verified']


def test_verify_closed_needs_an_accepted_terminate(tmp_path, monkeypatch):
    s = known_session(tmp_path)
    calls = []
    def api(method, path, body=None):
        calls.append(method)
        return {'data': []}
    monkeypatch.setattr(ls, 'api', api)
    assert not ls.Session(s.state).verify_closed('check')     # unlisted, but no accepted terminate: not closed
    assert calls == ['GET']                                    # a lookup only, never a terminate request
    r = ls.Session(s.state).r
    assert not r['termination_verified'] and 'first_seen_gone_unix' not in r


def test_verify_closed_never_raises(tmp_path, monkeypatch, capsys):
    s = known_session(tmp_path)
    s.update(terminate_accepted=True)
    def api(method, path, body=None):
        raise RuntimeError('listing broke')
    monkeypatch.setattr(ls, 'api', api)
    assert not ls.Session(s.state).verify_closed('check')
    assert 'verify error RuntimeError listing broke' in capsys.readouterr().out
