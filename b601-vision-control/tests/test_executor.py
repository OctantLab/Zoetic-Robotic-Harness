"""Run with B601_TEST_SANDBOX=1 on the host to exercise the OS boundary."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from executor import SandboxExecutor, SandboxUnavailable


class ConfigurationTests(unittest.TestCase):
    def test_unavailable_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "executed"
            with self.assertRaises(SandboxUnavailable):
                SandboxExecutor(bwrap="/not-installed/bwrap").run(
                    f"open({str(marker)!r}, 'w').write('bad')", lambda op, args: {})
            self.assertFalse(marker.exists())

    def test_no_path_or_reserved_file_injection(self):
        for name in ("../secret", "/etc/passwd", "a/../b", "sdk.py", "robot_tools.py", "geometry.py", "_bootstrap.py"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                SandboxExecutor().run("", lambda op, args: {}, approved_files={name: b"x"})

    def test_approved_files_must_be_bytes(self):
        with self.assertRaises(TypeError):
            SandboxExecutor().run("", lambda op, args: {}, approved_files={"fake": "/etc/passwd"})


@unittest.skipUnless(os.environ.get("B601_TEST_SANDBOX") == "1", "requires host namespace test opt-in")
class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.executor = SandboxExecutor()

    def handler(self, op, args):
        self.calls.append((op, args))
        if op == "move_joints" and len(args.get("positions", [])) != 6:
            raise ValueError("invalid joint count")
        return {"accepted": True, "operation": op}

    def test_sdk_roundtrip_and_arbitrary_shell(self):
        result = self.executor.run(
            "from sdk import observe, move_joints, gripper, depth_roi, progress, stop\n"
            "assert observe()['accepted']\n"
            "move_joints([0]*6, .2)\n"
            "gripper(.02, .1)\n"
            "depth_roi('fixed', [0,0,1,1], 'obs-1')\n"
            "progress('done', fraction=1)\n"
            "stop('finished')\n"
            "print('roundtrip passed')\n", self.handler)
        self.assertTrue(result.ok, result)
        self.assertIn("roundtrip passed", result.stdout)
        self.assertEqual([op for op, _ in self.calls],
                         ["observe", "move_joints", "gripper", "depth_roi", "progress", "stop"])
        result = self.executor.run("", self.handler, command=["/bin/sh", "-c", "printf 'shell works\\n'"])
        self.assertTrue(result.ok, result)
        self.assertEqual(result.stdout, "shell works\n")

    def test_files_environment_process_and_network_are_isolated(self):
        with tempfile.TemporaryDirectory(prefix="host-scene-") as tmp, socket.socket() as server:
            secret = Path(tmp) / "scene.usda"
            secret.write_text("private-scene-position")
            server.bind(("127.0.0.1", 0))
            server.listen()
            host_namespace = os.readlink("/proc/self/ns/net")
            host_pid = os.getpid()
            code = f"""
import json, os, socket
from pathlib import Path
assert Path('allowed/calibration.json').read_text() == '{{"focal": 120}}'
assert not Path({str(secret)!r}).exists()
assert not Path('/home').exists()
assert not Path('/run/media').exists()
assert not Path('/etc/passwd').exists()
assert not Path('/sys').exists()
assert not Path('/proc/{host_pid}').exists()
assert os.readlink('/proc/self/ns/net') != {host_namespace!r}
assert os.environ['HOME'] == '/tmp'
assert 'CODEX_HOME' not in os.environ
Path('/tmp/scratch').write_text('permitted scratch')
try:
    Path('/workspace/program.py').write_text('overwrite')
    raise AssertionError('workspace is writable')
except OSError:
    pass
s = socket.socket()
s.settimeout(.2)
assert s.connect_ex(('127.0.0.1', {server.getsockname()[1]})) != 0
print('isolated')
"""
            result = self.executor.run(code, self.handler,
                                       approved_files={"allowed/calibration.json": b'{"focal": 120}'})
            self.assertTrue(result.ok, result)
            self.assertEqual(result.stdout, "isolated\n")

    def test_timeout_kills_process_and_calls_stop(self):
        result = self.executor.run("import time; time.sleep(60)", self.handler, timeout_s=.5)
        self.assertEqual(result.status, "timeout", result)
        self.assertLess(result.duration_s, 4)
        self.assertEqual(self.calls[-1][0], "stop")
        self.assertTrue(result.events[-1]["acknowledged"])

    def test_trusted_sensor_wait_does_not_consume_compute_budget(self):
        def slow(op,args):
            if op=='observe':time.sleep(.8)
            return {'ok':True}
        result=self.executor.run("from sdk import observe; assert observe()['ok']",slow,timeout_s=.5)
        self.assertTrue(result.ok,result)
        self.assertGreater(result.io_wait_s,.7)
        self.assertLess(result.compute_elapsed_s,.5)

    def test_large_plain_output_is_not_a_request_and_rpc_still_works(self):
        result=self.executor.run("print('x'*1200000)\nfrom sdk import observe\nassert observe()['accepted']\nprint('done')",self.handler)
        self.assertTrue(result.ok,result.status)
        self.assertTrue(result.stdout.endswith('done\n'))
        self.assertGreater(len(result.stdout),1200000)

    def test_callback_deadline_calls_stop(self):
        def slow(op, args):
            if op == "observe":
                time.sleep(.5)
            return self.handler(op, args)
        result = SandboxExecutor(rpc_timeout_s=.1).run("from sdk import observe; observe()", slow)
        self.assertEqual(result.status, "rpc_timeout", result)
        self.assertIn("stop", [op for op, _ in self.calls])

    def test_unknown_operation_never_reaches_callback(self):
        result = self.executor.run(
            "from sdk import _call, BrokerError\n"
            "try:\n"
            "    _call('query_scene', path='/World/Vial')\n"
            "except BrokerError as e:\n"
            "    assert str(e) == 'OperationNotAllowed'\n"
            "else:\n"
            "    raise AssertionError('query allowed')\n", self.handler)
        self.assertTrue(result.ok, result)
        self.assertEqual(self.calls, [])
        self.assertTrue(any(e["kind"] == "denied" for e in result.events))

    def test_callback_rejects_invalid_arguments(self):
        result = self.executor.run(
            "from sdk import move_joints, BrokerError\n"
            "try:\n"
            "    move_joints([0], .2)\n"
            "except BrokerError as e:\n"
            "    assert e.detail['code'] == 'invalid_arguments'\n"
            "else:\n"
            "    raise AssertionError('invalid motion allowed')\n", self.handler)
        self.assertTrue(result.ok, result)

    def test_malformed_protocol_and_output_flood_fail_closed(self):
        result = self.executor.run("print('@@B601_RPC@@not-json')", self.handler)
        self.assertEqual(result.status, "protocol_error", result)
        self.assertEqual(self.calls[-1][0], "stop")
        result = SandboxExecutor(max_output_bytes=100).run("print('x'*200)", self.handler)
        self.assertEqual(result.status, "output_limit", result)
        self.assertLessEqual(len(result.stdout), 100)


if __name__ == "__main__":
    unittest.main()
