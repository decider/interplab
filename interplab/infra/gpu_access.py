"""Read-only Lambda account and authenticated Jupyter access check.

Never launches, terminates, uploads, runs a remote command, or saves connection secrets.
  python -m interplab.infra.gpu_access --out runs/access.json [--instance ID]
"""
import argparse
import json
import re
import time
import urllib.error

from interplab.common import io as cio
from interplab.infra import lambda_session as ls


def error_record(exc):
    # Exception messages can contain URLs/tokens. Preserve only fixed classifications.
    return dict(kind=type(exc).__name__, http_status=getattr(exc, 'code', None))


def summarize(instance):
    return dict(instance_id=instance.get('id'), provider_status=instance.get('status'),
                has_ip=bool(instance.get('ip')), has_jupyter_url=bool(instance.get('jupyter_url')),
                has_jupyter_token=bool(instance.get('jupyter_token')))


def diagnose(instance_id=None, api=None, http=None):
    if instance_id is not None and not re.fullmatch(r'[a-fA-F0-9]{32}', instance_id):
        raise ValueError('instance ID must be 32 hexadecimal characters')
    api, http = api or ls.api, http or ls.http
    report = dict(schema='gpu_access_v1', observed_unix=time.time(), state='unknown',
                  remote_commands=0, provider_mutations=0)
    try:
        rows = api('GET', '/instances', timeout=20)['data']
    except Exception as exc:
        return dict(report, state='provider_api_error', error=error_record(exc))
    report['instances'] = [summarize(row) for row in rows]
    if instance_id is None:
        return dict(report, state='no_instances' if not rows else 'select_instance')
    row = next((r for r in rows if r.get('id') == instance_id), None)
    if row is None:
        return dict(report, state='instance_absent', instance_id=instance_id)
    # Keep both observations: inventory can lag behind the exact-instance endpoint.
    report['inventory'] = summarize(row)
    try:
        detail = api('GET', '/instances/' + instance_id, timeout=20)['data']
        if detail.get('id') != instance_id:
            return dict(report, state='instance_identity_mismatch')
        row = detail
        report['detail'] = summarize(detail)
    except Exception as exc:
        report['detail_error'] = error_record(exc)
    report['instance'] = summarize(row)
    if row.get('status') != 'active':
        return dict(report, state='provider_not_active')
    if not row.get('jupyter_url'):
        return dict(report, state='missing_jupyter_url')
    if not row.get('jupyter_token'):
        return dict(report, state='missing_jupyter_token')
    try:
        endpoint = ls.jupyter(row)
    except ValueError:
        return dict(report, state='invalid_jupyter_endpoint')
    if endpoint is None:
        return dict(report, state='invalid_jupyter_endpoint')
    try:
        # A small authenticated metadata read; no job files or directory names are saved.
        http('GET', endpoint[0] + '/api/contents?content=0', headers=endpoint[1], timeout=10)
    except urllib.error.HTTPError as exc:
        state = 'jupyter_auth_failed' if exc.code in (401, 403) else 'jupyter_http_error'
        return dict(report, state=state, error=error_record(exc))
    except Exception as exc:
        return dict(report, state='jupyter_connection_error', error=error_record(exc))
    return dict(report, state='authenticated_jupyter_ready')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instance')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    report = diagnose(args.instance)
    cio.write_json(args.out, report)
    print(json.dumps(dict(state=report['state'], out=args.out)))
    return 0 if report['state'] == 'authenticated_jupyter_ready' else 1


if __name__ == '__main__':
    raise SystemExit(main())
