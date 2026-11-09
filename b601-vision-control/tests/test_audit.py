import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from audit import AuditLog

class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.log = AuditLog(self.temp.name)
        self.ctx = dict(provider='mock', model='mock', operation='decision', episode_id='offline-test')

    def test_exact_bytes_and_write_before_send(self):
        body = b'{"prompt":"test","binary":"\\u0000"}'
        def transport(value):
            self.assertEqual(value, body)
            self.assertEqual(self.log.verify()['events'], 1)
            return b'{"decision":"unknown"}'
        self.log.exchange(body, transport, **self.ctx)
        self.assertEqual(self.log.verify()['events'], 2)

    def test_no_send_if_audit_fails(self):
        with patch.object(self.log, 'record', side_effect=OSError('disk full')):
            calls = []
            with self.assertRaises(OSError):
                self.log.exchange(b'input', lambda b: calls.append(b), **self.ctx)
            self.assertEqual(calls, [])

    def test_blob_corruption_detected(self):
        event = self.log.record('image', b'\x00\xff\x10', {})
        (self.log.blobs / event['blob']['sha256']).write_bytes(b'bad')
        with self.assertRaises(ValueError): self.log.verify()

    def test_event_corruption_detected(self):
        self.log.record('request', b'x', {})
        row = json.loads(self.log.events.read_text()); row['kind'] = 'modified'
        self.log.events.write_text(json.dumps(row) + '\n')
        with self.assertRaises(ValueError): self.log.verify()

    def test_unknown_delivery_on_timeout(self):
        def transport(body): raise TimeoutError()
        with self.assertRaises(TimeoutError): self.log.exchange(b'input', transport, **self.ctx)
        self.assertEqual(self.log.verify()['events'], 2)
        row = json.loads(self.log.events.read_text().splitlines()[-1])
        payload = json.loads((self.log.blobs / row['blob']['sha256']).read_bytes())
        self.assertEqual(payload['delivery'], 'unknown')

if __name__ == '__main__': unittest.main()
