import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from native_codex import NativeCodexSession, NativeCodexClient, kept_alive_sse

class UnlimitedCallTests(unittest.TestCase):
    def test_timing_success_failure_and_cancel(self):
        for failure in (None, RuntimeError('test'), KeyboardInterrupt()):
            with self.subTest(failure=type(failure).__name__), tempfile.TemporaryDirectory() as root:
                session = NativeCodexSession(root)
                def run(value, session_id, audit):
                    self.assertEqual(json.loads((audit.root/'call_timing.json').read_text())['status'], 'running')
                    if failure is not None:
                        raise failure
                    return SimpleNamespace(message={})
                with patch.object(session, '_run', side_effect=run), patch('native_codex.time.monotonic', side_effect=[10., 10010.]):
                    if failure is None:
                        result = session.run({})
                        self.assertEqual(result.message['call_timing']['elapsed_seconds'],10000.)
                    else:
                        with self.assertRaises(type(failure)):
                            session.run({})
                timing=json.loads(next(Path(root).glob('*/call_timing.json')).read_text())
                self.assertEqual(timing['elapsed_seconds'],10000.)
                self.assertEqual(timing['status'],'completed' if failure is None else ('cancelled' if isinstance(failure,KeyboardInterrupt) else 'failed'))
                self.assertIsNone(timing['timeout_seconds'])
                self.assertIsNotNone(timing['finished_at'])
    def test_no_finite_native_configuration(self):
        self.assertIsNone(NativeCodexClient().timeout)
        with tempfile.TemporaryDirectory() as root:
            self.assertIsNone(NativeCodexSession(root).timeout)
            with self.assertRaises(ValueError): NativeCodexSession(root,timeout=165)
        with self.assertRaises(ValueError): NativeCodexClient(timeout=200)
    def test_keepalive_does_not_split_or_change_provider_events(self):
        original=b'data: {"type":"response.completed"}\r\n\r\n'
        class Slow:
            def __init__(self): self.chunks=iter([original[:12],original[12:],b''])
            def read1(self,n):
                time.sleep(.035)
                return next(self.chunks)
        values=list(kept_alive_sse(Slow(),interval=.01))
        self.assertGreater(len(values),1)
        self.assertEqual(b''.join(v for v in values if not v.startswith(b'event: b601.transport.keepalive')),original)
        self.assertEqual(sum(b'response.completed' in v for v in values),1)

if __name__=='__main__': unittest.main()
