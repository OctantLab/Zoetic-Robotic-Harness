"""Run arbitrary model-generated programs behind a Linux bubblewrap boundary.

The trusted caller supplies approved bytes and a narrow sensor/motion callback.
No fallback to execution in the host namespace exists. This is process isolation,
not a Python import filter; generated code may use any installed /usr tooling.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
from pathlib import Path, PurePosixPath
import queue
import selectors
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

MAX_IO_WAIT_SECONDS = 600.0
WAIT_OPERATIONS = frozenset({'observe', 'move_joints', 'gripper', 'wait_command', 'cancel_command'})


def wall_budget(seconds):
    return float(seconds) + MAX_IO_WAIT_SECONDS


def public_error(exc):
    detail = getattr(exc, 'detail', None)
    if isinstance(detail, dict):
        return detail
    # Intentionally exclude str(exc): an arbitrary dependency can include private paths.
    return {
        'code': 'invalid_arguments' if isinstance(exc, (ValueError, TypeError, KeyError)) else
                'timeout' if isinstance(exc, TimeoutError) else 'internal_error',
        'retryable': isinstance(exc, (ValueError, TypeError, KeyError)),
        'message': 'Check approved arguments' if isinstance(exc, (ValueError, TypeError, KeyError)) else 'Reobserve and query command status',
    }


PREFIX = b"@@B601_RPC@@"
READY = b"@@B601_SANDBOX_READY@@"
OPERATIONS = frozenset({"observe", "move_joints", "gripper", "stop", "progress", "depth_roi",
                        "geometry_query", "mark_point", "placement_query", "command_status", "cancel_command", "wait_command"})
NUMERIC_ROOT = Path(__file__).resolve().parents[3] / 'ora-runtime/robodojo-runtime'
NUMERIC_PACKAGES = ('numpy','numpy.libs','PIL','pillow.libs','scipy','scipy.libs','cv2','opencv_python_headless.libs')


class SandboxUnavailable(RuntimeError):
    """Required OS isolation could not be established; nothing ran on the host."""


@dataclasses.dataclass
class ExecutionResult:
    status: str
    returncode: int | None
    stdout: str
    stderr: str
    events: list[dict[str, Any]]
    duration_s: float
    io_wait_s: float = 0.
    compute_elapsed_s: float = 0.

    @property
    def ok(self) -> bool:
        return self.status == "completed" and self.returncode == 0


def _strict_json(data):
    def reject_constant(value):
        raise ValueError("Non-finite JSON number")
    return json.loads(data, parse_constant=reject_constant)


class SandboxExecutor:
    def __init__(self, *, bwrap: str = "/usr/bin/bwrap", max_output_bytes: int = 16777216,
                 max_request_bytes: int = 1048576, max_response_bytes: int = 67108864,
                 rpc_timeout_s: float = 600.0, max_requests: int = 2048, run_root=None):
        self.run_root = run_root
        self.bwrap = bwrap
        self.max_output_bytes = max_output_bytes
        self.max_request_bytes = max_request_bytes
        self.max_response_bytes = max_response_bytes
        self.rpc_timeout_s = rpc_timeout_s
        self.max_requests = max_requests

    def _argv(self, root: Path) -> list[str]:
        if not Path(self.bwrap).is_file() or not os.access(self.bwrap, os.X_OK):
            raise SandboxUnavailable("bubblewrap is not installed; host execution is forbidden")
        argv = [self.bwrap, "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent",
                "--new-session", "--cap-drop", "ALL", "--clearenv",
                "--hostname", "b601-generated-code", "--ro-bind", "/usr", "/usr"]
        # No /etc, host /tmp, /home, /run, /sys, scene directory, or host /proc bind.
        for link, target in (("/bin", "usr/bin"), ("/sbin", "usr/sbin"),
                             ("/lib", "usr/lib"), ("/lib64", "usr/lib64")):
            if Path("/" + target).exists():
                argv += ["--symlink", target, link]
        runtime = NUMERIC_ROOT / 'python/cpython-3.11.15-linux-x86_64-gnu'
        packages = NUMERIC_ROOT / 'env/lib/python3.11/site-packages'
        if not (runtime/'bin/python3.11').is_file() or any(not (packages/name).is_dir() for name in NUMERIC_PACKAGES):
            raise SandboxUnavailable('Selected numerical runtime unavailable')
        argv += ['--dir','/opt/packages','--ro-bind',str(runtime.resolve()),'/opt/python']
        for name in NUMERIC_PACKAGES:
            argv += ['--ro-bind',str((packages/name).resolve()),'/opt/packages/'+name]
        argv += ["--proc", "/proc", "--dev", "/dev", "--size", "268435456", "--tmpfs", "/tmp",
                 "--ro-bind", str(root), "/workspace", "--chdir", "/workspace",
                 "--setenv", "PATH", "/opt/python/bin:/usr/bin:/bin", "--setenv", "HOME", "/tmp",
                 '--setenv','PYTHONPATH','/workspace:/opt/packages','--setenv','OPENBLAS_NUM_THREADS','1',
                 '--setenv','OMP_NUM_THREADS','1',
                 "--setenv", "TMPDIR", "/tmp", "--setenv", "LANG", "C.UTF-8",
                 "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--",
                 "/usr/bin/python3", "-B", "-u", "/workspace/_bootstrap.py"]
        try:
            from .run_access import mount_args
        except ImportError:
            from run_access import mount_args
        pos=argv.index("--")
        argv[pos:pos]=mount_args(self.run_root)
        return argv

    @staticmethod
    def _write_approved(root: Path, approved_files: Mapping[str, bytes]) -> None:
        for name, content in approved_files.items():
            path = PurePosixPath(name)
            if (not name or path.is_absolute() or any(p in {"..", "."} for p in name.split("/"))
                    or "\\" in name or "\x00" in name):
                raise ValueError("Approved filenames must be relative normalized paths")
            if path.parts[0] in {"sdk.py", "robot_tools.py", "geometry.py", "audit.py", "program.py", "_bootstrap.py", "_command.json"}:
                raise ValueError("Approved file collides with trusted runner files")
            if not isinstance(content, bytes):
                raise TypeError("Approved files must contain bytes, not host paths")
            dest = root.joinpath(*path.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)

    def run(self, code: str, handler: Callable[[str, dict], Any], *,
            approved_files: Mapping[str, bytes] | None = None, timeout_s: float = 30.0,
            command: Sequence[str] | None = None) -> ExecutionResult:
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive and finite")
        command = list(command) if command is not None else ["/opt/python/bin/python3.11", "-B", "-u", "/workspace/program.py"]
        if not command or not all(isinstance(v, str) and v and "\x00" not in v for v in command):
            raise ValueError("command must contain a nonempty argv of strings")
        with tempfile.TemporaryDirectory(prefix="b601-code-") as temp:
            root = Path(temp)
            self._write_approved(root, approved_files or {})
            (root / "program.py").write_text(code, encoding="utf-8")
            for name in ('sdk.py','robot_tools.py','geometry.py','audit.py'):
                src = Path(__file__).with_name(name)
                if src.is_file():
                    shutil.copyfile(src, root/name)
            (root / "_command.json").write_text(json.dumps(command), encoding="utf-8")
            # Limits are applied inside the namespace before arbitrary programs execute.
            (root / "_bootstrap.py").write_text(
                "import json, os, resource\n"
                "resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n"
                "resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))\n"
                "resource.setrlimit(resource.RLIMIT_FSIZE, (268435456, 268435456))\n"
                "resource.setrlimit(resource.RLIMIT_AS, (4294967296, 4294967296))\n"
                f"resource.setrlimit(resource.RLIMIT_CPU, ({max(1, math.ceil(timeout_s))}, {max(2, math.ceil(timeout_s)+1)}))\n"
                "command = json.load(open('/workspace/_command.json'))\n"
                "print('@@B601_SANDBOX_READY@@', flush=True)\n"
                "os.execvpe(command[0], command, os.environ)\n", encoding="utf-8")
            return self._execute(self._argv(root), handler, timeout_s)

    def _execute(self, argv, handler, timeout_s):
        started = time.monotonic()
        deadline = started + timeout_s
        wall_deadline=started+wall_budget(timeout_s)
        io_wait=0.
        clock_sample=started
        proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, start_new_session=True, close_fds=True,
                                env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"})
        selector = selectors.DefaultSelector()
        selector.register(proc.stdout, selectors.EVENT_READ, "stdout")
        selector.register(proc.stderr, selectors.EVENT_READ, "stderr")
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            os.set_blocking(stream.fileno(), False)
        out = bytearray()
        err = bytearray()
        line_buffer = bytearray()
        pending_reply = bytearray()
        events = []
        ready = False
        status = "completed"
        seen = set()
        callback = None
        callback_started = 0.0
        results = queue.Queue()
        stdout_size = 0
        stderr_size = 0

        def plain(data):
            nonlocal stdout_size,status
            stdout_size+=len(data)
            out.extend(data[:max(0,self.max_output_bytes-len(out))])
            if stdout_size>self.max_output_bytes:status='output_limit'

        def worker(request):
            try:
                result = handler(request["operation"], request["arguments"])
                result = _strict_json(json.dumps(result, allow_nan=False))
                results.put({"id": request["id"], "ok": True, "result": result})
            except Exception as exc:
                # Do not leak callback tracebacks, host paths, or hidden data via exceptions.
                results.put({"id": request["id"], "ok": False, "error": public_error(exc)})

        def consume(line):
            nonlocal ready, callback, callback_started, status, pending_reply, stdout_size
            if not ready and line == READY:
                ready = True
                return
            if not line.startswith(PREFIX):
                plain(line+b'\n')
                return
            if callback is not None or pending_reply:
                status = "protocol_error"
                return
            try:
                request = _strict_json(line[len(PREFIX):])
                if not isinstance(request, dict) or set(request) != {"id", "operation", "arguments"}:
                    raise ValueError("invalid request envelope")
                rid = request["id"]
                if isinstance(rid, bool) or not isinstance(rid, int) or rid <= 0 or rid in seen:
                    raise ValueError("invalid or duplicate request id")
                if not isinstance(request["arguments"], dict) or not isinstance(request["operation"], str):
                    raise ValueError("invalid operation/arguments")
                seen.add(rid)
                if len(seen) > self.max_requests:
                    status = "request_limit"
                    return
                events.append({"kind": "request", "elapsed_s": time.monotonic() - started, **request})
                if request["operation"] not in OPERATIONS:
                    pending_reply.extend(PREFIX + json.dumps({"id": rid, "ok": False, "error": "OperationNotAllowed"}).encode() + b"\n")
                    events.append({"kind": "denied", "id": rid, "reason": "operation not allowlisted"})
                    return
                callback = request
                callback_started = time.monotonic()
                threading.Thread(target=worker, args=(request,), daemon=True).start()
            except (ValueError, TypeError, KeyError):
                status = "protocol_error"

        try:
            while selector.get_map() or proc.poll() is None:
                now = time.monotonic()
                if callback is not None and callback['operation'] in WAIT_OPERATIONS:
                    credit=min(now-clock_sample,max(0,MAX_IO_WAIT_SECONDS-io_wait))
                    io_wait+=credit;deadline+=credit
                clock_sample=now
                if now >= deadline:
                    status = "timeout"
                if now >= wall_deadline:status='timeout'
                if callback is not None and now - callback_started > self.rpc_timeout_s:
                    status = "rpc_timeout"
                if status != "completed":
                    break
                try:
                    response = results.get_nowait()
                    encoded = PREFIX + json.dumps(response, allow_nan=False, separators=(",", ":")).encode() + b"\n"
                    if len(encoded) > self.max_response_bytes:
                        status = "response_limit"
                        break
                    events.append({"kind": "response", "elapsed_s": now - started, **response})
                    pending_reply.extend(encoded)
                    callback = None
                except queue.Empty:
                    pass
                if pending_reply:
                    try:
                        count = os.write(proc.stdin.fileno(), pending_reply)
                        del pending_reply[:count]
                    except BlockingIOError:
                        pass
                    except BrokenPipeError:
                        status = "process_error"
                        break
                for key, _ in selector.select(timeout=min(0.02, max(0, deadline - now))):
                    chunk = os.read(key.fileobj.fileno(), 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    if key.data == "stderr":
                        stderr_size += len(chunk)
                        err.extend(chunk[:max(0, self.max_output_bytes - len(err))])
                        if stderr_size > self.max_output_bytes:
                            status = "output_limit"
                    else:
                        line_buffer.extend(chunk)
                        while b"\n" in line_buffer:
                            line, _, remainder = line_buffer.partition(b"\n")
                            line_buffer[:] = remainder
                            if line.startswith(PREFIX) and len(line) > self.max_request_bytes:
                                status = "request_limit"
                                break
                            consume(bytes(line))
                            if status != "completed":
                                break
                        if not line_buffer.startswith(PREFIX) and len(line_buffer)>65536:
                            plain(bytes(line_buffer));line_buffer.clear()
                        elif len(line_buffer) > self.max_request_bytes:
                            status = "request_limit"
            if line_buffer and status == "completed":
                consume(bytes(line_buffer))
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=3)
            if status == "completed" and proc.returncode != 0:
                status = "process_error"
            if callback is not None and status == "completed":
                status = "protocol_error"
        except BaseException:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=3)
            self._stop(handler, "executor interrupted", events)
            raise
        finally:
            selector.close()
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                stream.close()
        if not ready:
            raise SandboxUnavailable("Isolated process did not start: " + err.decode("utf-8", "replace")[:1000])
        if status != "completed":
            self._stop(handler, "executor " + status, events)
        return ExecutionResult(status, proc.returncode, out.decode("utf-8", "replace"),
                               err.decode("utf-8", "replace"), events, time.monotonic() - started,
                               io_wait,max(0.,time.monotonic()-started-io_wait))

    @staticmethod
    def _stop(handler, reason, events):
        done = queue.Queue()
        def stop_worker():
            try:
                handler("stop", {"reason": reason})
                done.put(True)
            except Exception:
                done.put(False)
        threading.Thread(target=stop_worker, daemon=True).start()
        try:
            acknowledged = done.get(timeout=2.0)
        except queue.Empty:
            acknowledged = False
        events.append({"kind": "emergency_stop", "reason": reason, "acknowledged": acknowledged})
