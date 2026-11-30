import json
import urllib.error

import pytest

from studygate.infra import gpu_access as G

ID = 'a' * 32
OTHER = 'b' * 32
SECRET = 'secret-should-never-appear'


def instance(**changes):
    return dict(id=ID, status='active', ip='1.2.3.4',
                jupyter_url='https://example.invalid/?token=' + SECRET,
                jupyter_token=SECRET, **changes)


def run(row, detail=None, failure=None):
    calls = []
    def api(method, path, **kw):
        calls.append((method, path))
        return {'data': [row] if path == '/instances' else detail or row}
    def http(method, url, **kw):
        calls.append((method, 'jupyter'))
        if failure:
            raise failure
        assert kw['headers']['Authorization'] == 'token ' + SECRET
        return {'path': '/private/not/saved'}
    result = G.diagnose(ID, api=api, http=http)
    assert SECRET not in json.dumps(result)
    assert '1.2.3.4' not in json.dumps(result)
    assert all(method == 'GET' for method, path in calls)
    return result, calls


def test_no_instances_is_not_ready():
    result = G.diagnose(api=lambda *a, **k: {'data': []})
    assert result['state'] == 'no_instances'


def test_does_not_probe_another_sessions_instance():
    result = G.diagnose(ID, api=lambda *a, **k: {'data': [{'id': OTHER}]},
                        http=lambda *a, **k: pytest.fail('unexpected host probe'))
    assert result['state'] == 'instance_absent'


@pytest.mark.parametrize('changes,state', [
    ({'status': 'booting'}, 'provider_not_active'),
    ({'jupyter_url': None}, 'missing_jupyter_url'),
    ({'jupyter_token': None}, 'missing_jupyter_token'),
    ({'jupyter_url': 'http://example.invalid'}, 'invalid_jupyter_endpoint'),
    ({'jupyter_url': 'https://[broken-ipv6'}, 'invalid_jupyter_endpoint'),
])
def test_missing_or_invalid_connection_never_probes_host(changes, state):
    row = instance(); row.update(changes)
    result, calls = run(row)
    assert result['state'] == state and len(calls) == 2


def test_detail_can_supply_endpoint_missing_from_inventory():
    row = instance(); row['jupyter_url'] = None
    result, _ = run(row, detail=instance())
    assert result['state'] == 'authenticated_jupyter_ready'
    assert not result['inventory']['has_jupyter_url'] and result['detail']['has_jupyter_url']


def test_wrong_detail_identity_prevents_authentication():
    detail = instance(); detail['id'] = OTHER
    result, calls = run(instance(), detail=detail)
    assert result['state'] == 'instance_identity_mismatch' and len(calls) == 2


@pytest.mark.parametrize('code,state', [(401, 'jupyter_auth_failed'), (403, 'jupyter_auth_failed'), (503, 'jupyter_http_error')])
def test_http_failure_redacts_connection_details(code, state):
    exc = urllib.error.HTTPError('https://example.invalid/?' + SECRET, code, SECRET, {}, None)
    result, _ = run(instance(), failure=exc)
    assert result['state'] == state and result['error']['http_status'] == code


def test_network_failure_redacts_exception_text():
    result, _ = run(instance(), failure=TimeoutError(SECRET))
    assert result['state'] == 'jupyter_connection_error'


def test_provider_auth_failure_is_not_a_host_failure():
    def api(*args, **kwargs):
        raise urllib.error.HTTPError(SECRET, 401, SECRET, {}, None)
    result = G.diagnose(api=api)
    assert result['state'] == 'provider_api_error' and SECRET not in json.dumps(result)


def test_instance_id_not_a_path():
    with pytest.raises(ValueError):
        G.diagnose('../instance-operations/launch')
