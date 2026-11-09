import base64
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import AuditLog
from native_codex import (AuditedGateway, NativeCodexSession, NativeError, canonical,
                          validate_generate, validate_provider_request, sandbox_command)
from native_codex import read_regular_file
from native_codex import token_usage_summary


def request(**extra):
    return dict(model='gpt-6-astra', instructions='Use only approved sensor data.',
                input=[{'role': 'user', 'content': [{'type': 'input_text', 'text': 'Describe the image.'}]}],
                store=False, stream=True, tools=[], **extra)


class NativeGatewayTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='b601-native-test-')
        self.root = Path(self.temporary.name)
        self.audit = AuditLog(self.root / 'audit')

    def tearDown(self):
        self.temporary.cleanup()

    def test_exact_body_and_each_chunk_logged_before_delivery_no_secrets(self):
        body = json.dumps(request(), indent=2).encode()
        seen = []
        def transport(method, path, sent, auth):
            seen.append((method, path, sent, auth))
            self.assertEqual(self.audit.verify()['events'], 2)
            return 200, 'text/event-stream', iter(fake_stream())
        gateway = AuditedGateway(self.audit, 'gpt-6-astra', 'local-only', transport=transport,
                                 auth_loader=lambda: ('REAL-TEST-SECRET', 'ACCOUNT-SECRET'))
        received = []
        def deliver(chunk):
            lines = self.audit.events.read_bytes().splitlines()
            latest = json.loads(lines[-1])
            self.assertEqual(latest['kind'], 'native_response_chunk')
            self.assertEqual((self.audit.blobs / latest['blob']['sha256']).read_bytes(), chunk)
            received.append(chunk)
        gateway.exchange('POST', '/backend-api/codex/responses', 'Bearer local-only', body,
                         lambda status, mime: self.assertEqual(status, 200), deliver)
        self.assertEqual(seen[0][2], body)
        self.assertEqual(b''.join(received), b''.join(fake_stream()))
        self.assertTrue(gateway.final_response_completed())
        all_bytes = b''.join(p.read_bytes() for p in self.audit.blobs.iterdir()) + self.audit.events.read_bytes()
        self.assertNotIn(b'REAL-TEST-SECRET', all_bytes)
        self.assertNotIn(b'ACCOUNT-SECRET', all_bytes)

    def test_disk_failure_prevents_auth_loading_and_network(self):
        def fail(*args):
            raise OSError('disk unavailable')
        self.audit.record = fail
        gateway = AuditedGateway(self.audit, 'gpt-6-astra', 'local',
                                 transport=lambda *args: self.fail('Network must not run'),
                                 auth_loader=lambda: self.fail('Auth must not be read'))
        with self.assertRaises(OSError):
            gateway.exchange('POST', '/responses', 'Bearer local', canonical(request()), lambda *x: None, lambda *x: None)

    def test_effort_mismatch_never_reaches_provider(self):
        gateway = AuditedGateway(self.audit, 'gpt-6-astra', 'local', reasoning_effort='high',
                                 auth_loader=lambda: self.fail('Credentials should not be read'))
        with self.assertRaisesRegex(NativeError, 'reasoning_effort_mismatch'):
            gateway.exchange('POST', '/responses', 'Bearer local', canonical(request(reasoning={'effort':'low'})), lambda *x: None, lambda *x: None)

    def test_token_counts_saved_once_with_missing_details_unknown(self):
        gateway = AuditedGateway(self.audit, 'gpt-6-astra', 'local', reasoning_effort='high',
                                 auth_loader=lambda: ('fake',None),
                                 transport=lambda *x: (200,'text/event-stream',iter(fake_stream())))
        gateway.exchange('POST','/responses','Bearer local',canonical(request(reasoning={'effort':'high'})),lambda *x: None,lambda *x: None)
        summary=json.loads((self.audit.root/'token_usage.json').read_text())
        self.assertEqual(summary['requests_attempted'],1)
        self.assertEqual(summary['known_totals']['total_tokens'],15)
        self.assertIsNone(summary['known_totals']['reasoning_tokens'])
        self.assertFalse(summary['complete_by_field']['reasoning_tokens'])
        self.assertEqual(summary['requests'][0]['reasoning_effort'],'high')

    def test_network_failure_keeps_unknown_request_in_accounting(self):
        def failure(*args): raise OSError('network')
        gateway=AuditedGateway(self.audit,'gpt-6-astra','local',transport=failure,auth_loader=lambda:('fake',None))
        with self.assertRaises(OSError):
            gateway.exchange('POST','/responses','Bearer local',canonical(request()),lambda *x:None,lambda *x:None)
        summary=json.loads((self.audit.root/'token_usage.json').read_text())
        self.assertEqual(summary['requests_attempted'],1)
        self.assertIsNone(summary['known_totals']['total_tokens'])
        self.assertFalse(summary['complete_by_field']['total_tokens'])

    def test_subtotals_not_added_twice(self):
        result=token_usage_summary([{'input_tokens':100,'cached_input_tokens':80,'output_tokens':30,'reasoning_tokens':20,'total_tokens':130},{}])
        self.assertEqual(result['known_totals']['total_tokens'],130)
        self.assertFalse(result['complete_by_field']['total_tokens'])

    def test_denied_request_does_not_read_credentials(self):
        gateway = AuditedGateway(self.audit, 'gpt-6-astra', 'local',
                                 auth_loader=lambda: self.fail('Auth must not be read'))
        value = request(); value['tools'] = [{'type': 'web_search'}]
        with self.assertRaisesRegex(NativeError, 'hosted_tool'):
            gateway.exchange('POST', '/responses', 'Bearer local', canonical(value), lambda *x: None, lambda *x: None)
        self.assertEqual(self.audit.verify()['events'], 2)

    def test_remote_context_and_resources_rejected(self):
        alterations = [dict(previous_response_id='resp_prior'), dict(prompt={'id': 'stored_prompt'}),
                       dict(tools=[{'type': 'mcp', 'server_url': 'https://other'}]),
                       dict(input=[{'type': 'input_image', 'image_url': 'https://other/image.png'}]),
                       dict(input=[{'type': 'input_file', 'file_id': 'file_prior'}]),
                       dict(input=[{'type': 'item_reference', 'id': 'msg_prior_secret'}]),
                       dict(input=[{'type': 'reasoning', 'encrypted_content': 'not-observed'}]),
                       dict(model='gpt-6.1-sol'), dict(store=True)]
        for change in alterations:
            value = request(); value.update(change)
            with self.subTest(change=change), self.assertRaises(NativeError):
                validate_provider_request('POST', '/responses', canonical(value), 'gpt-6-astra')

    def test_local_custom_and_namespace_tools_allowed(self):
        value = request()
        value['tools'] = [{'type': 'function', 'name': 'exec_command', 'parameters': {'type': 'object'}},
                          {'type': 'custom', 'name': 'apply_patch', 'format': {'type': 'text'}},
                          {'type': 'namespace', 'name': 'functions', 'tools': [{'type': 'function', 'name': 'local'}]}]
        self.assertEqual(validate_provider_request('POST', '/responses', canonical(value), 'gpt-6-astra'), '/backend-api/codex/responses')

    def test_only_expected_endpoints_allowed(self):
        self.assertEqual(validate_provider_request('GET', '/models?client_version=0.160.0', b'', 'gpt-6-astra'),
                         '/backend-api/codex/models?client_version=0.160.0')
        for path in ('https://example.com/responses', '/files', '/responses?remote=1', '/models?url=https://example.com'):
            with self.subTest(path=path), self.assertRaises(NativeError):
                validate_provider_request('POST', path, canonical(request()), 'gpt-6-astra')

    def test_request_budget_prevents_additional_network(self):
        calls = []
        gateway = AuditedGateway(self.audit, 'gpt-6-astra', 'local', max_requests=1,
                                 auth_loader=lambda: ('secret', None),
                                 transport=lambda *args: (calls.append(args) or (200, 'text/event-stream', iter(fake_stream()))))
        gateway.exchange('POST', '/responses', 'Bearer local', canonical(request()), lambda *x: None, lambda *x: None)
        with self.assertRaisesRegex(NativeError, 'budget'):
            gateway.exchange('POST', '/responses', 'Bearer local', canonical(request()), lambda *x: None, lambda *x: None)
        self.assertEqual(len(calls), 1)

    def test_truncated_or_failed_stream_cannot_claim_completed(self):
        for events in (fake_stream()[:-1], [b'data: {"type":"response.failed"}\n\n'], fake_stream() + [b'data: {"type":']):
            gateway = AuditedGateway(self.audit, 'gpt-6-astra', 'local', auth_loader=lambda: ('fake', None),
                                     transport=lambda *args: (200, 'text/event-stream', iter(events)))
            with self.assertRaisesRegex(NativeError, 'incomplete_model_stream'):
                gateway.exchange('POST', '/responses', 'Bearer local', canonical(request()), lambda *x: None, lambda *x: None)
            self.assertFalse(gateway.final_response_completed())

    def test_compaction_ciphertext_allowed_only_after_audited_current_response(self):
        ciphertext = 'provider-issued-this-session'
        compact = canonical({'output': [{'type': 'compaction', 'encrypted_content': ciphertext}]})
        gateway = AuditedGateway(self.audit, 'gpt-6-astra', 'local', auth_loader=lambda: ('fake', None),
                                 transport=lambda *args: (200, 'application/json', iter([compact[:20], compact[20:]])))
        followup = request(); followup['input'] = [{'type': 'compaction', 'encrypted_content': ciphertext}]
        with self.assertRaisesRegex(NativeError, 'not_observed'):
            validate_provider_request('POST', '/responses', canonical(followup), 'gpt-6-astra', gateway.observed_encrypted)
        gateway.exchange('POST', '/responses/compact', 'Bearer local', canonical(request()), lambda *x: None, lambda *x: None)
        validate_provider_request('POST', '/responses', canonical(followup), 'gpt-6-astra', gateway.observed_encrypted)
        self.assertFalse(gateway.final_response_completed())

    def test_sandbox_has_no_host_home_credentials_or_shared_network(self):
        command = sandbox_command('/tmp/approved-workspace', '/tmp/gateway.sock', 'dummy')
        self.assertIn('--unshare-all', command)
        self.assertNotIn('--share-net', command)
        self.assertNotIn('/home', command)
        self.assertNotIn('/run/media', command)
        self.assertNotIn('/home/example/.codex/auth.json', command)
        self.assertIn('--clearenv', command)

    def test_host_rejects_child_symlink_fifo_and_oversized_output(self):
        source = self.root / 'secret'
        source.write_bytes(b'should-not-be-followed')
        link = self.root / 'cli-events.jsonl'
        link.symlink_to(source)
        with self.assertRaises(NativeError):
            read_regular_file(link, 1000)
        fifo = self.root / 'fifo'
        os.mkfifo(fifo)
        with self.assertRaises(NativeError):
            read_regular_file(fifo, 1000)
        with self.assertRaises(NativeError):
            read_regular_file(source, 4)
        self.assertEqual(read_regular_file(source, 1000), source.read_bytes())


def fake_stream():
    message = {'id': 'msg_test', 'type': 'message', 'role': 'assistant', 'status': 'completed',
               'content': [{'type': 'output_text', 'text': '{"kind":"observation","ready":false}', 'annotations': []}]}
    response = {'id': 'resp_test', 'object': 'response', 'created_at': 1, 'status': 'completed',
                'model': 'gpt-6-astra', 'output': [message],
                'usage': {'input_tokens': 10, 'output_tokens': 5, 'total_tokens': 15}}
    events = [
        {'type': 'response.created', 'response': dict(response, status='in_progress', output=[])},
        {'type': 'response.output_item.added', 'output_index': 0, 'item': dict(message, content=[], status='in_progress')},
        {'type': 'response.content_part.added', 'item_id': 'msg_test', 'output_index': 0, 'content_index': 0,
         'part': {'type': 'output_text', 'text': '', 'annotations': []}},
        {'type': 'response.output_text.delta', 'item_id': 'msg_test', 'output_index': 0, 'content_index': 0,
         'delta': message['content'][0]['text']},
        {'type': 'response.output_item.done', 'output_index': 0, 'item': message},
        {'type': 'response.completed', 'response': response},
    ]
    return [b'data: ' + canonical(event) + b'\n\n' for event in events]


@unittest.skipUnless(os.environ.get('B601_TEST_NATIVE') == '1', 'Explicit native sandbox CPU test only')
class NativeCLIIntegration(unittest.TestCase):
    def test_actual_cli_isolated_against_mock_gateway(self):
        with tempfile.TemporaryDirectory(prefix='b601-native-cli-test-') as temporary:
            calls = []
            def transport(method, path, body, auth):
                calls.append(json.loads(body) if body else {})
                def delayed():
                    time.sleep(float(os.environ.get('B601_TEST_NATIVE_DELAY_SECONDS', '0')))
                    yield from fake_stream()
                return 200, 'text/event-stream', delayed()
            session = NativeCodexSession(temporary, transport=transport,
                                         auth_loader=lambda: ('FAKE_TOKEN_NEVER_SENT', None))
            try:
                result = session.run({'model': 'gpt-6-astra', 'system': 'Return the provided JSON only.',
                                      'prompt': 'Describe readiness.', 'images': [], 'episode_id': 'offline-native', 'context': None,
                                      'reasoning_effort': 'high'})
            except Exception:
                for directory in Path(temporary).iterdir():
                    for line in (directory / 'events.jsonl').read_text().splitlines():
                        event = json.loads(line)
                        if event['kind'] == 'native_gateway_received':
                            body = json.loads((directory / 'blobs' / event['blob']['sha256']).read_bytes())
                            print('native request keys', sorted(body))
                            break
                    for line in (directory / 'events.jsonl').read_text().splitlines():
                        event = json.loads(line)
                        if event['kind'] in {'native_gateway_denied', 'native_cli-stderr_txt', 'native_bootstrap_error', 'native_process_exit'}:
                            print(event['kind'], (directory / 'blobs' / event['blob']['sha256']).read_text()[:4000])
                raise
            timing = json.loads(next(Path(temporary).glob('*/call_timing.json')).read_text())
            self.assertEqual(timing['status'], 'completed')
            self.assertIsNone(timing['timeout_seconds'])
            self.assertGreaterEqual(timing['elapsed_seconds'], float(os.environ.get('B601_TEST_NATIVE_DELAY_SECONDS', '0')))
            print('NATIVE_CALL_TIMING', json.dumps(timing), flush=True)
            self.assertEqual(result.output['kind'], 'observation')
            self.assertFalse(result.output['ready'])
            self.assertTrue(calls)
            self.assertEqual(calls[0]['model'], 'gpt-6-astra')
            self.assertEqual(calls[0]['reasoning']['effort'],'high')
            self.assertEqual(result.message['usage']['known_totals']['total_tokens'],15)


if __name__ == '__main__':
    unittest.main(verbosity=2)
