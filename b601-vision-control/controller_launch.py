#!/usr/bin/env python3
"""Launch the trusted controller in a restricted outer mount/PID namespace.

The outer trusted API adapter shares networking for the configured HTTPS model
endpoint. Generated programs run in a separate sibling namespace with no
network or credentials. This launcher never claims the outer network is filtered.
Only selected source/config files, approved sensor packets, command queue and a
fresh episode output directory are mounted; no home, workspace or scene mount.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import tempfile
import time


SOURCE_FILES = ("execution_budget.py","robot_tools.py","robot_feedback.py","depth_codec.py", "gripper_profile.py", "control_protocol.py", "queue_client.py","run_access.py", "audit.py", "observations.py", "geometry.py", "broker.py", "runner.py", "providers.py",
                "native_codex.py", "executor.py", "sibling_executor.py", "sdk.py", "media.py", "evaluation.py")
PACKAGE_DIRS = ("numpy", "numpy.libs", "PIL", "pillow.libs", "imageio_ffmpeg")
SOURCE_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = SOURCE_ROOT.parents[1]
DEFAULT_RUNTIME = WORKSPACE_ROOT / "ora-runtime/robodojo-runtime/python/cpython-3.11.15-linux-x86_64-gnu"
DEFAULT_PACKAGES = WORKSPACE_ROOT / "ora-runtime/robodojo-runtime/env/lib/python3.11/site-packages"


class LaunchError(RuntimeError):
    pass


PROBE_CODE = r'''
import importlib, json, os, pathlib, ssl
import numpy, PIL, imageio_ffmpeg
for name in ("audit", "observations", "geometry", "broker", "runner", "providers", "native_codex", "executor", "sibling_executor", "sdk", "media", "evaluation"):
    importlib.import_module(name)
assert not pathlib.Path("/home").exists(), "host home exposed"
assert not pathlib.Path("/run/media").exists(), "asset mount exposed"
assert not pathlib.Path("/app/tests").exists(), "whole source tree exposed"
assert not pathlib.Path("/opt/packages/pxr").exists(), "simulation bindings exposed"
assert all("KEY" not in name and "TOKEN" not in name for name in os.environ), "credential present during probe"
assert len(ssl.create_default_context().get_ca_certs()) > 0, "TLS trust unavailable"
from sibling_executor import RemoteExecutor
child = RemoteExecutor().run("import os, pathlib, json, socket\n"
    "assert not pathlib.Path('/sensors').exists()\n"
    "assert not pathlib.Path('/config').exists()\n"
    "assert not pathlib.Path('/output').exists()\n"
    "assert not pathlib.Path('/app').exists()\n"
    "assert not pathlib.Path('/home').exists()\n"
    "assert not any('KEY' in k or 'TOKEN' in k for k in os.environ)\n"
    "assert all(name == 'lo' for _, name in socket.if_nameindex())\n"
    "print(json.dumps({'isolated': True, 'interfaces': socket.if_nameindex()}))\n",
    lambda operation, arguments: {"error": "no actions in probe"}, timeout_s=15)
assert child.ok, "isolated sibling executor failed: " + child.status + " " + child.stderr
print(json.dumps({"outer_imports": "passed", "home_and_scene_hidden": True,
    "tls_certificates": "available", "network_policy": "trusted API process shares network; generated code isolated",
    "sibling_executor": json.loads(child.stdout), "credentials_loaded": False,
    "numpy_version": numpy.__version__, "python_version": __import__('sys').version.split()[0]}))
'''


@dataclass(frozen=True)
class LaunchSpec:
    sensor_dir: Path
    output_dir: Path
    config: Path
    task: Path
    robot: Path
    checklist: Path
    bridge_dir: Path | None = None
    source_dir: Path = SOURCE_ROOT
    runtime_dir: Path = DEFAULT_RUNTIME
    packages_dir: Path = DEFAULT_PACKAGES
    mode: str = "inspect"
    rounds: int = 1
    codec: str = "hevc"
    probe: bool = False
    bwrap: Path = Path("/usr/bin/bwrap")
    executor_socket: Path | None = None
    codex_socket: Path | None = None
    # Internal only: a successful fresh-output preflight has already run before
    # a trusted native gateway may initialize its own audit subdirectory.
    output_checked: bool = False
    run_root: Path | None = None
    calibration: Path | None = None
    capability_attestation: Path = SOURCE_ROOT / 'host-attestations/native-tools.json'


def _file(path: Path, label: str) -> Path:
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise LaunchError(f"{label} must be a regular, non-symlink file")
    return path.resolve()


def _directory(path: Path, label: str) -> Path:
    path = Path(path)
    if not path.is_dir() or path.is_symlink():
        raise LaunchError(f"{label} must be an existing, non-symlink directory")
    resolved = path.resolve()
    if resolved in {Path("/"), Path("/home"), Path.home(), WORKSPACE_ROOT, SOURCE_ROOT}:
        raise LaunchError(f"{label} must be a dedicated directory, never a home/workspace root")
    return resolved


def validate(spec: LaunchSpec) -> dict[str, Path]:
    if spec.mode not in {"inspect", "run"} or spec.codec not in {"hevc"}:
        raise LaunchError("Unsupported mode or codec")
    if type(spec.rounds) is not int or not 1 <= spec.rounds <= 1000:
        raise LaunchError("rounds must be an integer in [1, 1000]")
    _file(spec.bwrap, "bubblewrap")
    if not os.access(spec.bwrap, os.X_OK):
        raise LaunchError("bubblewrap is not executable; no host fallback exists")
    if not (spec.runtime_dir / "bin/python3.11").is_file():
        raise LaunchError("Selected standalone Python runtime is unavailable")
    for name in SOURCE_FILES:
        _file(spec.source_dir / name, "selected source " + name)
    for name in PACKAGE_DIRS:
        _directory(spec.packages_dir / name, "selected runtime package " + name)
    selected = {name: _file(getattr(spec, name), name + " JSON")
                for name in ("config", "task", "robot", "checklist")}
    if spec.calibration is not None:
        selected['calibration'] = _file(spec.calibration, 'independent calibration JSON')
    # Validate JSON now, not by searching directories or resolving extra references.
    for path in selected.values():
        try:
            json.loads(path.read_bytes())
        except (ValueError, OSError):
            raise LaunchError("Each selected configuration must contain valid JSON") from None
    selected["sensors"] = _directory(spec.sensor_dir, "sensor packet directory")
    selected["output"] = _directory(spec.output_dir, "episode output directory")
    if not spec.output_checked and any(selected["output"].iterdir()):
        raise LaunchError("Use a fresh empty episode output directory; old logs are not controller inputs")
    if spec.bridge_dir is not None:
        selected["bridge"] = _directory(spec.bridge_dir, "command queue directory")
        if (selected["bridge"] == selected["sensors"]
                or selected["bridge"] in selected["sensors"].parents
                or selected["sensors"] in selected["bridge"].parents):
            raise LaunchError("Sensor and command queue mounts must not overlap")
    for key in ("sensors", "bridge"):
        if key in selected and (selected[key] == selected["output"]
                                or selected[key] in selected["output"].parents
                                or selected["output"] in selected[key].parents):
            raise LaunchError("Sensor/bridge and output mounts must not overlap")
    if spec.mode == "run" and not spec.probe and spec.bridge_dir is None:
        raise LaunchError("run mode requires an explicit command bridge directory")
    if spec.mode == "run" or spec.probe:
        if spec.executor_socket is None or not spec.executor_socket.is_socket():
            raise LaunchError("A live isolated executor factory socket is required")
    return selected


def build_command(spec: LaunchSpec) -> list[str]:
    selected = validate(spec)
    argv = [str(spec.bwrap), "--unshare-all", "--share-net", "--die-with-parent",
            "--new-session", "--cap-drop", "ALL", "--hostname", "b601-trusted-controller",
            "--ro-bind", "/usr", "/usr"]
    # Do not disable user namespaces for trusted tooling. On this host AppArmor
    # requires generated programs to use the separate host factory; no nested
    # namespace or unsandboxed fallback is relied upon.
    for link, target in (("/bin", "usr/bin"), ("/sbin", "usr/sbin"),
                         ("/lib", "usr/lib"), ("/lib64", "usr/lib64")):
        if Path("/" + target).exists():
            argv += ["--symlink", target, link]
    argv += ["--proc", "/proc", "--dev", "/dev", "--size", "1073741824", "--tmpfs", "/tmp",
             "--dir", "/app", "--dir", "/config", "--dir", "/opt/packages",
             "--ro-bind", str(spec.runtime_dir.resolve()), "/opt/python",
             "--ro-bind", "/etc/ssl/certs", "/etc/ssl/certs",
             "--ro-bind", str(Path("/etc/resolv.conf").resolve()), "/etc/resolv.conf"]
    for name in SOURCE_FILES:
        argv += ["--ro-bind", str((spec.source_dir / name).resolve()), "/app/" + name]
    for name in PACKAGE_DIRS:
        argv += ["--ro-bind", str((spec.packages_dir / name).resolve()), "/opt/packages/" + name]
    for source, destination in (("config", "provider.json"), ("task", "task.json"),
                                ("robot", "robot.json"), ("checklist", "checklist.json")):
        argv += ["--ro-bind", str(selected[source]), "/config/" + destination]
    if 'calibration' in selected:
        argv += ['--ro-bind', str(selected['calibration']), '/config/calibration.json']
    argv += ["--ro-bind", str(selected["sensors"]), "/sensors",
             "--bind", str(selected["output"]), "/output", "--chdir", "/app"]
    if spec.run_root is not None:
        argv += ["--bind", str(spec.run_root.resolve()), "/run-data"]
    if "bridge" in selected:
        argv += ["--bind", str(selected["bridge"]), "/bridge"]
    if spec.executor_socket is not None:
        argv += ["--ro-bind", str(spec.executor_socket.resolve()), "/executor.sock"]
    if spec.codex_socket is not None:
        if not spec.codex_socket.is_socket():
            raise LaunchError("Native Codex gateway socket is unavailable")
        argv += ["--ro-bind", str(spec.codex_socket.resolve()), "/codex.sock"]
    argv += ["--", "/opt/python/bin/python3.11", "-B", "-u"]
    if spec.probe:
        argv += ["-c", PROBE_CODE]
    else:
        argv += ["/app/runner.py", "--sensor-dir", "/sensors", "--output", "/output",
                 "--config", "/config/provider.json", "--mode", spec.mode,
                 "--rounds", str(spec.rounds), "--codec", spec.codec]
        if "bridge" in selected:
            argv += ["--bridge", "/bridge"]
        if 'calibration' in selected:
            argv += ['--calibration', '/config/calibration.json']
    return argv


def child_environment(spec: LaunchSpec, source: dict | None = None) -> dict[str, str]:
    """No credential access for inspect/probe; one named key for a real run.

    Pass via subprocess env, NEVER --setenv/argv. Since the launcher constructs
    this environment from scratch, outer bubblewrap need not use --clearenv.
    """
    result = {"PATH": "/opt/python/bin:/usr/bin:/bin", "PYTHONPATH": "/app:/opt/packages",
              "HOME": "/tmp", "TMPDIR": "/tmp", "LANG": "C.UTF-8",
              "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
              "SSL_CERT_FILE": "/etc/ssl/certs/ca-certificates.crt",
              "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    if spec.executor_socket is not None:
        result["B601_EXECUTOR_SOCKET"] = "/executor.sock"
    if spec.codex_socket is not None:
        result["B601_CODEX_SOCKET"] = "/codex.sock"
    if spec.probe or spec.mode != "run":
        return result
    config = json.loads(spec.config.read_bytes())
    if config.get("provider") in {"codex", "claude"}:
        # Native authentication belongs to its host gateway, never the outer
        # controller or the generated-code process. Claude remains disabled.
        return result
    name = config.get("api_key_env")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise LaunchError("run mode requires an explicit api_key_env in provider configuration")
    if name in result or name.startswith(("LD_", "PYTHON")) or name in {"BASH_ENV", "ENV"}:
        raise LaunchError("Credential environment name collides with runtime configuration")
    source = os.environ if source is None else source
    value = source.get(name)
    if not isinstance(value, str) or not value:
        raise LaunchError("Configured API credential is unavailable")
    result[name] = value
    return result


def _run_outer(spec: LaunchSpec) -> int:
    argv = build_command(spec)
    env = child_environment(spec)
    try:
        result = subprocess.run(argv, env=env, close_fds=True, check=False,
                                timeout=45 if spec.probe else None)
    except (OSError, subprocess.TimeoutExpired):
        raise LaunchError("Restricted controller could not start or probe timed out; no host fallback") from None
    return result.returncode


@contextmanager
def executor_factory(spec: LaunchSpec):
    """A trusted host factory launches sibling sandboxes under host AppArmor.

    Only its Unix socket enters the controller namespace. It receives approved
    bytes and narrow robot RPC, never instructions to bind arbitrary host paths.
    No API credentials or inherited environment are passed to the factory.
    """
    script = _file(spec.source_dir / "sibling_executor.py", "executor factory")
    with tempfile.TemporaryDirectory(prefix="b601-executor-factory-") as directory:
        socket = Path(directory) / "executor.sock"
        proc = subprocess.Popen(["/usr/bin/python3", "-B", "-u", str(script),
                                 "--socket", str(socket)] + (["--run-root", str(spec.run_root)] if spec.run_root else []),
                                env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, close_fds=True, start_new_session=True)
        try:
            deadline = time.monotonic() + 10
            while not socket.is_socket():
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise LaunchError("Isolated executor factory did not become ready")
                time.sleep(.02)
            if stat.S_IMODE(socket.stat().st_mode) & 0o077:
                raise LaunchError("Executor factory socket must be private to this user")
            yield replace(spec, executor_socket=socket)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=3)
            if proc.stderr:
                proc.stderr.close()


@contextmanager
def native_codex_factory(spec: LaunchSpec):
    """Private native-model RPC endpoint; actual auth remains in host gateway."""
    script = _file(spec.source_dir / "native_codex.py", "native Codex gateway")
    with tempfile.TemporaryDirectory(prefix="b601-native-codex-") as directory:
        socket = Path(directory) / "codex.sock"
        proc = subprocess.Popen(["/usr/bin/python3", "-B", "-u", str(script),
                                 "--socket", str(socket), "--audit-dir",
                                 str(spec.output_dir.resolve() / "native-audit")] + (["--run-root", str(spec.run_root)] if spec.run_root else []),
                                env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, close_fds=True, start_new_session=True)
        try:
            deadline = time.monotonic() + 10
            while not socket.is_socket():
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise LaunchError("Native Codex gateway did not become ready")
                time.sleep(.02)
            if stat.S_IMODE(socket.stat().st_mode) & 0o077:
                raise LaunchError("Native Codex gateway socket must be private")
            yield replace(spec, codex_socket=socket, output_checked=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=3)
            if proc.stderr:
                proc.stderr.close()


def launch(spec: LaunchSpec) -> int:
    if spec.mode == "run" and not spec.probe:
        if spec.calibration is not None:
            from calibration_binding import validate_bound_calibration
            try:validate_bound_calibration(spec.calibration,spec.source_dir)
            except (OSError,ValueError) as exc:
                raise LaunchError('Independent calibration or collection-time camera mount binding invalid') from exc
        if json.loads(spec.config.read_bytes()).get('provider') == 'codex':
            from capability_preflight import verify_attestation
            try:
                verify_attestation(spec.capability_attestation,json.loads(spec.config.read_bytes())['model'])
            except (OSError, ValueError, RuntimeError) as exc:
                raise LaunchError('Real native CLI capability/isolation attestation missing or stale; run capability_preflight.py first') from exc
        # Prove generated-code isolation before loading credentials or sending
        # any image to a model. The factory accepts one controller connection,
        # so the real run gets a fresh factory after the probe completes.
        with executor_factory(replace(spec, probe=True)) as preflight:
            if _run_outer(preflight) != 0:
                raise LaunchError("Isolation preflight failed; no model request or motion was sent")
    if spec.mode == "run" and not spec.probe:
        from run_access import initialize
        root = initialize(spec.output_dir.resolve()/'agent-run', spec.task, spec.robot, spec.calibration)
        spec = replace(spec, run_root=root, output_checked=True)
    if spec.probe or spec.mode == "run":
        with executor_factory(spec) as prepared:
            config = json.loads(spec.config.read_bytes())
            if not spec.probe and config.get("provider") == "codex":
                with native_codex_factory(prepared) as native:
                    return _run_outer(native)
            return _run_outer(prepared)
    return _run_outer(spec)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New empty episode directory")
    parser.add_argument("--config", type=Path, required=True, help="Selected provider JSON")
    parser.add_argument("--task", type=Path, default=SOURCE_ROOT / "task.json")
    parser.add_argument("--robot", type=Path, default=SOURCE_ROOT / "robot.json")
    parser.add_argument("--checklist", type=Path, default=SOURCE_ROOT / "checklist.json")
    parser.add_argument("--calibration", type=Path, help="Explicit independently measured calibration JSON")
    parser.add_argument('--capability-attestation', type=Path, default=LaunchSpec.capability_attestation,
                        help='Host-only real CLI tool/isolation proof matching this build')
    parser.add_argument("--bridge", type=Path)
    parser.add_argument("--mode", choices=("inspect", "run"), default="inspect")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--codec", choices=("hevc",), default="hevc")
    parser.add_argument("--probe", action="store_true", help="Import/isolation/sibling-executor checks; no network calls or credentials")
    args = parser.parse_args(argv)
    try:
        args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
        return launch(LaunchSpec(sensor_dir=args.sensor_dir, output_dir=args.output,
                    config=args.config, task=args.task, robot=args.robot, checklist=args.checklist,
                    bridge_dir=args.bridge, mode=args.mode, rounds=args.rounds,
                    codec=args.codec, probe=args.probe, calibration=args.calibration,
                    capability_attestation=args.capability_attestation))
    except LaunchError as exc:
        print(json.dumps({"error": "LaunchError", "message": str(exc)}), file=sys.stderr)
        return 2
    except (OSError, ValueError):
        print(json.dumps({"error": "LaunchError", "message": "Invalid or inaccessible launch inputs"}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
