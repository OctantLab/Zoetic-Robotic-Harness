"""Offline tests for the gateway's session-routing header pass-through (hand-off task T4). No network, no credentials.

Run: cd work/ora-codex-cli && <env python> -m pytest -q test_gateway_headers.py
"""
import email.message
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'runtime'))
import native_codex as N


class _Audit:
    def __init__(self): self.rows = []; self.root = Path('/nonexistent')
    def record(self, kind, payload, context): self.rows.append((kind, payload)); return {}


def _headers(**values):
    message = email.message.Message()
    for name, value in values.items(): message[name.replace('_dash_', '-')] = value
    return message


def test_only_allow_listed_plain_values_pass():
    source = _headers(session_id='sess-1', Authorization='Bearer SECRET', Cookie='a=b', x_dash_codex_dash_turn_dash_state='abc',
                      x_dash_codex_dash_routing_dash_hint='bad\x01value', x_dash_codex_dash_turn_dash_metadata='{"cwd":"/workspace"}')
    chosen = N.select_headers(source, N.FORWARD_REQUEST_HEADERS)
    assert chosen == {'session_id': 'sess-1', 'x-codex-turn-state': 'abc'}
    hyphen = _headers(session_dash_id='s-2', thread_dash_id='t-2', originator='codex_exec')
    assert N.select_headers(hyphen, N.FORWARD_REQUEST_HEADERS) == {'session-id': 's-2', 'thread-id': 't-2'}
    assert N.select_headers(hyphen, N.AUDIT_ONLY_REQUEST_HEADERS) == {'originator': 'codex_exec'} and N.other_header_names(hyphen) == []
    assert N.select_headers(source, ('Authorization', 'Cookie', 'session_id')) == {'session_id': 'sess-1'}      # never, even if listed
    assert N.select_headers({'session_id': 'x' * 5000}, N.FORWARD_REQUEST_HEADERS) == {}
    names = N.other_header_names(source)
    assert 'authorization' in names and 'cookie' in names and 'session_id' not in names and 'x-codex-turn-metadata' not in names


def _gateway(transport, monkeypatch, tmp_path):
    audit = _Audit(); audit.root = tmp_path
    monkeypatch.setattr(N, 'validate_provider_request', lambda method, path, body, model, seen: N.UPSTREAM_PREFIX + '/models')
    return N.AuditedGateway(audit, 'gpt-6-astra', 'gateway-token', transport=transport, auth_loader=lambda: ('upstream-token', 'acct')), audit


def test_exchange_forwards_and_returns_headers_and_audits_them(monkeypatch, tmp_path):
    seen = {}
    def transport(method, route, body, auth, headers=None):
        seen.update(headers=headers, auth=auth)
        return 200, 'application/json', iter([b'{}']), {'x-codex-turn-state': 'state-2', 'set-cookie': 'no'}
    transport.accepts_headers = True
    gateway, audit = _gateway(transport, monkeypatch, tmp_path); emitted = []
    gateway.exchange('GET', N.UPSTREAM_PREFIX + '/models', 'Bearer gateway-token', b'', lambda *a: emitted.append(a), lambda chunk: None,
                     request_headers={'session_id': 'sess-1', 'x-codex-turn-state': 'state-1', 'Authorization': 'Bearer CLI'},
                     other_names=['authorization', 'user-agent'], audit_only={'originator': 'codex_exec', 'x-codex-turn-metadata': '{"a":1}'})
    assert seen['headers'] == {'session_id': 'sess-1', 'x-codex-turn-state': 'state-1'} and seen['auth'] == ('upstream-token', 'acct')
    assert emitted == [(200, 'application/json', {'x-codex-turn-state': 'state-2'})]
    kinds = [k for k, _ in audit.rows]; assert 'native_gateway_request_headers' in kinds
    recorded = json.loads(dict(audit.rows)['native_gateway_request_headers'])
    assert recorded['forwarded'] == seen['headers'] and recorded['not_forwarded_names'] == ['authorization', 'user-agent']
    assert recorded['not_forwarded_recorded_for_audit'] == {'originator': 'codex_exec', 'x-codex-turn-metadata': '{"a":1}'} and 'originator' not in seen['headers']
    everything = b' '.join(p if isinstance(p, bytes) else str(p).encode() for _, p in audit.rows)
    assert b'upstream-token' not in everything and b'Bearer CLI' not in everything and b'gateway-token' not in everything


def test_transport_without_header_support_gets_none(monkeypatch, tmp_path):
    calls = []
    def old_transport(method, route, body, auth):
        calls.append((method, route)); return 200, 'application/json', iter([b'{}'])
    gateway, audit = _gateway(old_transport, monkeypatch, tmp_path); emitted = []
    gateway.exchange('GET', N.UPSTREAM_PREFIX + '/models', 'Bearer gateway-token', b'', lambda *a: emitted.append(a), lambda chunk: None,
                     request_headers={'session_id': 'sess-1'})
    assert calls and emitted == [(200, 'application/json')]
    assert json.loads(dict(audit.rows)['native_gateway_request_headers'])['forwarded'] == {}
    assert not getattr(N.deepseek_transport, 'accepts_headers', False)       # ids of a Codex session are not sent to another provider


def test_gateway_credentials_cannot_be_overridden(monkeypatch):
    captured = {}
    class _Response:
        status = 200; headers = _headers(x_dash_codex_dash_turn_dash_state='s', Set_dash_Cookie='c')
        def getheader(self, name, default=None): return 'application/json'
        def read1(self, n): return b''
        def close(self): pass
    class _Connection:
        def __init__(self, *a, **k): pass
        def request(self, method, path, body=None, headers=None): captured.update(headers)
        def getresponse(self): return _Response()
        def close(self): pass
    monkeypatch.setattr(N.http.client, 'HTTPSConnection', _Connection)
    status, content_type, chunks, returned = N.upstream_transport('POST', '/x', b'{}', ('real-token', 'acct'),
        headers={'session_id': 's1', 'Authorization': 'Bearer evil', 'ChatGPT-Account-ID': 'other', 'User-Agent': 'x'})
    assert captured['Authorization'] == 'Bearer real-token' and captured['ChatGPT-Account-ID'] == 'acct' and captured['session_id'] == 's1'
    assert captured['User-Agent'] == 'codex-cli/0.160.0' and returned == {'x-codex-turn-state': 's'}
