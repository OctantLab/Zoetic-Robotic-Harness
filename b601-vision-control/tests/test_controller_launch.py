from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from controller_launch import (LaunchError, LaunchSpec, PACKAGE_DIRS, SOURCE_FILES,
                               build_command, child_environment, launch)


class ControllerLaunchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        source = self.root / "selected_code"
        source.mkdir()
        for name in SOURCE_FILES:
            (source / name).write_text("# selected trusted file\n")
        runtime = self.root / "runtime"
        (runtime / "bin").mkdir(parents=True)
        (runtime / "bin/python3.11").write_text("runtime fixture")
        packages = self.root / "packages"
        packages.mkdir()
        for name in PACKAGE_DIRS:
            (packages / name).mkdir()
        configs = {}
        for name in ("config", "task", "robot", "checklist"):
            configs[name] = self.root / (name + ".json")
            configs[name].write_text(json.dumps({"api_key_env": "MY_TEST_MODEL_KEY"}))
        for name in ("sensors", "output", "bridge"):
            (self.root / name).mkdir()
        bwrap = self.root / "bwrap"
        bwrap.write_text("fixture executable")
        bwrap.chmod(0o700)
        # Unit tests never create sockets or launch processes. The separate
        # host --probe exercises the real namespace/socket boundary.
        self.socket_check = patch("pathlib.Path.is_socket", return_value=True)
        self.socket_check.start()
        self.spec = LaunchSpec(sensor_dir=self.root / "sensors", output_dir=self.root / "output",
                               bridge_dir=self.root / "bridge", source_dir=source,
                               runtime_dir=runtime, packages_dir=packages, bwrap=bwrap,
                               executor_socket=self.root / "executor.sock", **configs)

    def tearDown(self):
        self.socket_check.stop()
        self.temp.cleanup()

    def test_only_selected_files_are_mounted_not_code_directory(self):
        argv = build_command(self.spec)
        ro_sources = [argv[i + 1] for i, val in enumerate(argv) if val == "--ro-bind"]
        self.assertNotIn(str(self.spec.source_dir), ro_sources)
        for name in SOURCE_FILES:
            self.assertIn(str(self.spec.source_dir / name), ro_sources)
        self.assertNotIn("--disable-userns", argv)
        self.assertIn("--unshare-all", argv)
        self.assertIn("--share-net", argv)
        self.assertNotIn("--dev-bind", argv)
        self.assertNotIn("--setenv", argv)
        self.assertNotIn("--clearenv", argv)
        self.assertIn("/app/runner.py", argv)
        self.assertNotIn(str(Path.home()), ro_sources)

    def test_calibration_is_explicit_read_only_single_file_mount(self):
        calibration = self.root/'measured-calibration.json'
        calibration.write_text('{}')
        argv = build_command(replace(self.spec,calibration=calibration))
        index = argv.index(str(calibration.resolve()))
        self.assertEqual(argv[index-1],'--ro-bind')
        self.assertEqual(argv[index+1],'/config/calibration.json')
        self.assertIn('--calibration',argv[argv.index('--')+1:])
        self.assertNotIn('/config/calibration.json',build_command(self.spec))
        calibration.unlink(); calibration.symlink_to(self.spec.robot)
        with self.assertRaises(LaunchError): build_command(replace(self.spec,calibration=calibration))

    def test_credential_only_in_child_environment_for_explicit_run(self):
        env = child_environment(replace(self.spec, mode="run"), {
            "MY_TEST_MODEL_KEY": "secret-for-test", "OTHER_KEY": "forbidden",
            "PYTHONPATH": "/host", "HTTP_PROXY": "https://untrusted"})
        self.assertEqual(env["MY_TEST_MODEL_KEY"], "secret-for-test")
        self.assertNotIn("OTHER_KEY", env)
        self.assertNotIn("HTTP_PROXY", env)
        self.assertEqual(env["PYTHONPATH"], "/app:/opt/packages")
        self.assertNotIn("secret-for-test", " ".join(build_command(self.spec)))

    def test_inspect_and_probe_never_access_credential_mapping(self):
        class NoRead(dict):
            def get(self, *args):
                raise AssertionError("must not read credentials")
        for spec in (self.spec, replace(self.spec, mode="run", probe=True)):
            env = child_environment(spec, NoRead())
            self.assertFalse(any("KEY" in key or "TOKEN" in key for key in env))

    def test_credential_cannot_replace_runtime_environment(self):
        self.spec.config.write_text('{"api_key_env":"PYTHONPATH"}')
        with self.assertRaises(LaunchError):
            child_environment(replace(self.spec, mode="run"), {"PYTHONPATH": "evil"})

    def test_native_model_uses_socket_without_credential_environment(self):
        self.spec.config.write_text('{"provider":"codex","model":"gpt-6-astra"}')
        native = replace(self.spec, mode="run", codex_socket=self.root / "codex.sock")
        env = child_environment(native, {"OPENAI_API_KEY": "never-pass", "CODEX_TOKEN": "never-pass"})
        self.assertEqual(env["B601_CODEX_SOCKET"], "/codex.sock")
        self.assertFalse(any("KEY" in name or "TOKEN" in name for name in env))
        argv = build_command(native)
        self.assertIn("/codex.sock", argv)
        self.assertNotIn("never-pass", str(argv))

    def test_run_requires_live_executor_socket(self):
        with patch("pathlib.Path.is_socket", return_value=False):
            with self.assertRaisesRegex(LaunchError, "factory socket"):
                build_command(replace(self.spec, mode="run"))

    def test_nonempty_output_and_overlapping_mounts_rejected(self):
        (self.spec.output_dir / "old_scene.json").write_text("{}")
        with self.assertRaisesRegex(LaunchError, "fresh empty"):
            build_command(self.spec)
        (self.spec.output_dir / "old_scene.json").unlink()
        with self.assertRaisesRegex(LaunchError, "overlap"):
            build_command(replace(self.spec, output_dir=self.spec.sensor_dir))
        with self.assertRaisesRegex(LaunchError, "overlap"):
            build_command(replace(self.spec, bridge_dir=self.spec.sensor_dir))

    def test_missing_or_symlink_source_fails_closed(self):
        target = self.spec.source_dir / "runner.py"
        target.unlink()
        with self.assertRaises(LaunchError):
            build_command(self.spec)
        target.symlink_to(self.spec.source_dir / "audit.py")
        with self.assertRaises(LaunchError):
            build_command(self.spec)

    def test_no_execution_fallback(self):
        with patch("controller_launch.subprocess.run", side_effect=OSError("namespace unavailable")) as run:
            with self.assertRaises(LaunchError):
                launch(self.spec)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[0][0], str(self.spec.bwrap))
        self.assertNotIn("MY_TEST_MODEL_KEY", run.call_args.kwargs["env"])

    def test_probe_uses_only_fixed_check_code_not_runner(self):
        argv = build_command(replace(self.spec, probe=True))
        self.assertNotIn("/app/runner.py", argv[argv.index("--") + 1:])
        self.assertIn("-c", argv)
        self.assertIn("sibling_executor", argv[-1])

    def test_run_requires_command_bridge(self):
        with self.assertRaisesRegex(LaunchError, "bridge"):
            build_command(replace(self.spec, mode="run", bridge_dir=None))

    def test_native_run_without_actual_cli_attestation_stops_before_subprocess(self):
        self.spec.config.write_text(json.dumps({'provider':'codex','model':'gpt-6-astra','reasoning_effort':'high'}))
        with patch('controller_launch.subprocess.run') as run:
            with self.assertRaisesRegex(LaunchError,'attestation'):
                launch(replace(self.spec,mode='run',capability_attestation=self.root/'missing.json'))
        run.assert_not_called()

    def test_changed_native_build_invalidates_attestation(self):
        from capability_preflight import verify_attestation
        path=self.root/'proof.json';path.write_text(json.dumps({'passed':True,'fingerprint':{'build':'old'}}))
        with patch('capability_preflight.fingerprint',return_value={'build':'new'}):
            with self.assertRaisesRegex(RuntimeError,'preflight required'):verify_attestation(path)


if __name__ == "__main__":
    unittest.main()
