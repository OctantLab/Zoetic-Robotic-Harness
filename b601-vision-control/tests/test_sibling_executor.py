from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
import tempfile
import time
import unittest
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sibling_executor import RemoteExecutor, _send, _receive
from executor import SandboxUnavailable


@unittest.skipUnless(os.environ.get("B601_TEST_SANDBOX") == "1", "requires host bubblewrap namespace")
class SiblingExecutorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="b601-factory-test-")
        self.path = Path(self.temp.name) / "executor.sock"
        source = Path(__file__).resolve().parents[1] / "sibling_executor.py"
        self.server = subprocess.Popen(["/usr/bin/python3", str(source), "--socket", str(self.path)],
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
                                       start_new_session=True)
        deadline = time.monotonic() + 5
        while not self.path.exists() and time.monotonic() < deadline and self.server.poll() is None:
            time.sleep(.01)
        self.assertTrue(self.path.exists(), "factory did not create its socket")
        self.client = RemoteExecutor(str(self.path))
        self.calls = []

    def tearDown(self):
        self.client.close()
        if self.server.poll() is None:
            self.server.terminate()
        try:
            self.server.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            self.server.kill()
            self.server.communicate(timeout=2)
        self.temp.cleanup()

    def handler(self, op, args):
        self.calls.append((op, args))
        return {"approved": True}

    def test_private_socket_reusable_lifecycle_and_callback(self):
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.path.parent.stat().st_mode), 0o700)
        result = self.client.run("from sdk import observe; assert observe()['approved']; print('done')", self.handler)
        self.assertTrue(result.ok, result)
        self.assertIn("done", result.stdout)
        self.assertEqual(self.calls[0][0], "observe")
        result = self.client.run("", self.handler, command=["/bin/sh", "-c", "printf sibling-ok"])
        self.assertTrue(result.ok, result)
        self.assertEqual(result.stdout.strip(), "sibling-ok")
        self.client.close()
        self.server.wait(timeout=3)
        self.assertFalse(self.path.exists())

    def test_child_only_sees_approved_bytes_and_no_host_or_network(self):
        secret = self.path.parent / "host-secret.txt"
        secret.write_text("hidden scene")
        result = self.client.run(
            "from pathlib import Path\nimport socket,os\n"
            "assert Path('calibration.json').read_text() == '{\"focal\": 10}'\n"
            f"assert not Path({str(secret)!r}).exists()\n"
            "assert not Path('/executor.sock').exists()\n"
            "assert not Path('/home').exists()\n"
            "assert not Path('/config').exists()\n"
            "assert all(name == 'lo' for _,name in socket.if_nameindex())\n"
            "assert 'B601_EXECUTOR_SOCKET' not in os.environ\n"
            "print('isolated')\n", self.handler, approved_files={"calibration.json": b'{"focal": 10}'})
        self.assertTrue(result.ok, result)

    def test_timeout_returns_and_revokes_via_callback(self):
        start = time.monotonic()
        result = self.client.run("import time; time.sleep(60)", self.handler, timeout_s=.3)
        self.assertEqual(result.status, "timeout")
        self.assertLess(time.monotonic() - start, 4)
        self.assertIn("stop", [op for op, _ in self.calls])

    def test_callback_error_is_delivered_without_disconnect(self):
        def rejected(op,args):raise ValueError('private host detail must not escape')
        result=self.client.run("from sdk import observe,BrokerError\ntry: observe()\nexcept BrokerError: print('handled')\nelse: raise AssertionError('no error')",rejected)
        self.assertTrue(result.ok,result)
        self.assertEqual(result.stdout.strip(),'handled')
        self.assertNotIn('private host detail',result.stdout+result.stderr)

    def test_slow_callback_survives_previous_30_second_limit(self):
        def slow_handler(op, args):
            if op == 'observe':
                time.sleep(31)
            return {'approved': True}
        result = self.client.run("from sdk import observe; assert observe()['approved']",
                                 slow_handler, timeout_s=45)
        self.assertTrue(result.ok, result)

    def test_unapproved_host_paths_are_not_mounted(self):
        with self.assertRaises(SandboxUnavailable):
            self.client.run("print('must not run')", self.handler,
                            approved_files={"/home/fake": b"blocked"})

    def test_disconnect_kills_active_generated_process(self):
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.connect(str(self.path))
        token = "b601-disconnect-" + uuid.uuid4().hex
        code = f"import time; time.sleep(60) # {token}"
        _send(conn, {"type": "run", "code": "", "approved_files": {}, "timeout_s": 60,
                     "command": ["/usr/bin/python3", "-c", code]})
        def matching():
            found = []
            for entry in Path('/proc').iterdir():
                if not entry.name.isdigit():
                    continue
                try:
                    if token.encode() in (entry/'cmdline').read_bytes():
                        found.append(entry.name)
                except (OSError, PermissionError):
                    pass
            return found
        deadline = time.monotonic() + 3
        pids = []
        while time.monotonic() < deadline:
            pids = matching()
            if pids:
                break
            time.sleep(.01)
        self.assertTrue(pids, "generated child did not start")
        conn.close()
        self.server.wait(timeout=3)
        deadline = time.monotonic() + 2
        while matching() and time.monotonic() < deadline:
            time.sleep(.02)
        self.assertEqual(matching(), [], "generated child survived controller disconnect")

    def test_unknown_factory_fields_close_without_execution(self):
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.settimeout(2)
        conn.connect(str(self.path))
        _send(conn, {"type": "run", "code": "", "approved_files": {}, "timeout_s": 1,
                     "command": None, "host_mount": "/home"})
        with self.assertRaises(EOFError):
            _receive(conn)
        conn.close()
        self.server.wait(timeout=3)

    def test_disconnect_during_callback_does_not_leave_worker_blocked(self):
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.settimeout(3)
        conn.connect(str(self.path))
        _send(conn, {"type": "run", "code": "from sdk import observe; observe()",
                     "approved_files": {}, "timeout_s": 60, "command": None})
        request = _receive(conn)
        self.assertEqual(request["type"], "rpc")
        self.assertEqual(request["operation"], "observe")
        children_file = Path(f"/proc/{self.server.pid}/task/{self.server.pid}/children")
        worker_pids = children_file.read_text().split()
        self.assertTrue(worker_pids)
        conn.close()
        self.server.wait(timeout=3)
        for pid in worker_pids:
            self.assertFalse(Path(f"/proc/{pid}").exists(), "callback worker was not reaped")


if __name__ == "__main__":
    unittest.main()
