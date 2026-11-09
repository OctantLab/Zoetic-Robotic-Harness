"""Host-side sibling sandbox factory and restricted-controller RPC client.

Some AppArmor profiles permit bubblewrap from the host but forbid nesting it.
This service creates the SAME SandboxExecutor boundary as a sibling, never an
unsandboxed fallback. Only explicitly supplied byte payloads cross the socket.
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import json
import math
import multiprocessing
import os
from pathlib import Path
import queue
import selectors
import signal
import socket
import stat
import struct
import threading
import time

from control_protocol import public_error, PublicControlError
from executor import ExecutionResult, SandboxExecutor, SandboxUnavailable
from execution_budget import wall_budget

MAX_MESSAGE = 64 * 1024 * 1024


def _send(conn, value):
    data = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > MAX_MESSAGE:
        raise ValueError("Executor message exceeds 64 MiB")
    conn.sendall(struct.pack("!I", len(data)) + data)


def _receive(conn):
    def exact(count):
        chunks = bytearray()
        while len(chunks) < count:
            part = conn.recv(count - len(chunks))
            if not part:
                raise EOFError("Executor socket disconnected")
            chunks.extend(part)
        return bytes(chunks)
    length = struct.unpack("!I", exact(4))[0]
    if not 1 <= length <= MAX_MESSAGE:
        raise ValueError("Invalid executor message length")
    return json.loads(exact(length), parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))


def _run_worker(pipe, request, run_root=None):
    os.setsid()
    # Do not inherit the factory's graceful-shutdown handler after fork: the
    # supervisor must be able to terminate this worker immediately.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    sequence = 0
    lock = threading.Lock()
    deadline = time.monotonic() + wall_budget(request["timeout_s"]) + 3
    def handler(operation, arguments):
        nonlocal sequence
        with lock:
            sequence += 1
            rid = sequence
            pipe.send({"type": "rpc", "id": rid, "operation": operation, "arguments": arguments})
            remaining = max(.01, deadline - time.monotonic())
            if not pipe.poll(remaining):
                raise TimeoutError("Controller callback deadline")
            reply = pipe.recv()
            if reply.get("id") != rid or reply.get("type") != "rpc_result":
                raise ValueError("Invalid controller callback response")
            if not reply.get("ok"):
                raise PublicControlError(reply.get("error", {"code":"internal_error"}))
            return reply.get("result")
    try:
        files = {name: base64.b64decode(data, validate=True)
                 for name, data in request["approved_files"].items()}
        result = SandboxExecutor(run_root=run_root, rpc_timeout_s=600).run(
            request["code"], handler, approved_files=files, timeout_s=request["timeout_s"],
            command=request["command"])
        pipe.send({"type": "result", "result": dataclasses.asdict(result)})
    except Exception as exc:
        # Error type is sufficient; host tracebacks and paths never enter control input.
        pipe.send({"type": "error", "error": type(exc).__name__})
    finally:
        pipe.close()


class RemoteExecutor:
    """SandboxExecutor-compatible client used by the isolated trusted controller."""
    def __init__(self, socket_path=None, **_compatibility_options):
        self.socket_path = socket_path or os.environ.get("B601_EXECUTOR_SOCKET")
        if not self.socket_path:
            raise SandboxUnavailable("B601_EXECUTOR_SOCKET is not configured")
        self.connection = None
        self.lock = threading.Lock()

    def _connect(self):
        if self.connection is None:
            conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            conn.settimeout(5)
            try:
                conn.connect(self.socket_path)
            except OSError as exc:
                conn.close()
                raise SandboxUnavailable("Sibling sandbox factory unavailable") from exc
            self.connection = conn
        return self.connection

    def run(self, code, handler, *, approved_files=None, timeout_s=30., command=None):
        if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or not 0 < timeout_s <= 120:
            raise ValueError("timeout_s must be positive and at most 120 seconds")
        files = approved_files or {}
        if not all(isinstance(name, str) and isinstance(data, bytes) for name, data in files.items()):
            raise TypeError("Approved files must be named byte payloads")
        request = {"type": "run", "code": code, "timeout_s": timeout_s,
                   "approved_files": {name: base64.b64encode(data).decode("ascii") for name, data in files.items()},
                   "command": list(command) if command is not None else None}
        with self.lock:
            conn = self._connect()
            deadline = time.monotonic() + wall_budget(timeout_s) + 5
            results = queue.Queue()
            def callback(message):
                try:
                    result = handler(message["operation"], message["arguments"])
                    response = {"type": "rpc_result", "id": message["id"], "ok": True, "result": result}
                    json.dumps(response, allow_nan=False)
                except Exception as exc:
                    response = {"type": "rpc_result", "id": message["id"], "ok": False, "result": None, "error":public_error(exc)}
                results.put(response)
            try:
                _send(conn, request)
                selector = selectors.DefaultSelector()
                selector.register(conn, selectors.EVENT_READ)
                try:
                    while time.monotonic() < deadline:
                        try:
                            _send(conn, results.get_nowait())
                        except queue.Empty:
                            pass
                        if not selector.select(.02):
                            continue
                        conn.settimeout(min(2., max(.1, deadline - time.monotonic())))
                        message = _receive(conn)
                        if message.get("type") == "rpc":
                            if set(message) != {"type", "id", "operation", "arguments"}:
                                raise ValueError("Invalid factory callback")
                            threading.Thread(target=callback, args=(message,), daemon=True).start()
                        elif message.get("type") == "result":
                            result = ExecutionResult(**message["result"])
                            if not result.ok:
                                self._stop(handler, "sibling executor " + result.status)
                            return result
                        elif message.get("type") == "error":
                            raise SandboxUnavailable("Sibling execution failed: " + str(message.get("error")))
                        else:
                            raise ValueError("Invalid sibling protocol response")
                    raise TimeoutError("Sibling executor deadline")
                finally:
                    selector.close()
            except BaseException:
                self._stop(handler, "sibling executor disconnected or failed")
                self.close()
                raise

    @staticmethod
    def _stop(handler, reason):
        thread = threading.Thread(target=lambda: _safe_stop(handler, reason), daemon=True)
        thread.start()
        thread.join(timeout=2)

    def close(self):
        if self.connection is not None:
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.connection.close()
            self.connection = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _safe_stop(handler, reason):
    try:
        handler("stop", {"reason": reason})
    except Exception:
        pass


def _terminate_worker(worker):
    if worker is None:
        return
    if worker.is_alive():
        worker.terminate()
    worker.join(timeout=1)
    if worker.is_alive():
        worker.kill()
        worker.join(timeout=1)
    # SandboxExecutor uses --die-with-parent. The killed worker is bwrap's parent,
    # so generated children are killed even though bwrap starts its own session.


def _validate_run(request):
    if not isinstance(request, dict) or set(request) != {"type", "code", "timeout_s", "approved_files", "command"}:
        raise ValueError("Unknown factory request fields")
    if request["type"] != "run" or not isinstance(request["code"], str) or len(request["code"]) > 1_000_000:
        raise ValueError("Invalid generated program")
    timeout = request["timeout_s"]
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 120:
        raise ValueError("Invalid factory timeout")
    if not isinstance(request["approved_files"], dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in request["approved_files"].items()):
        raise ValueError("Approved files must be inline base64 bytes")
    if request["command"] is not None and (not isinstance(request["command"], list) or
            not request["command"] or not all(isinstance(v, str) and v for v in request["command"])):
        raise ValueError("Invalid command argv")


def serve(socket_path, run_root=None):
    path = Path(socket_path)
    if not path.is_absolute() or path.exists() or path.is_symlink():
        raise ValueError("Factory socket must be a new absolute pathname")
    parent = path.parent.stat()
    if parent.st_uid != os.getuid() or stat.S_IMODE(parent.st_mode) != 0o700:
        raise ValueError("Factory socket directory must be owned by caller and mode 0700")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(path))
    os.chmod(path, 0o600)
    listener.listen(1)
    listener.settimeout(.2)
    stopped = threading.Event()
    def stop_signal(*_):
        stopped.set()
    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)
    conn = None
    worker = None
    worker_pipe = None
    try:
        # Exactly one controller connection for the factory's lifetime.
        while not stopped.is_set():
            try:
                conn, _ = listener.accept()
                break
            except socket.timeout:
                continue
        if conn is None:
            return
        _, uid, _ = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
        if uid != os.getuid():
            raise PermissionError("Factory peer UID mismatch")
        listener.close()
        conn.settimeout(2)
        selector = selectors.DefaultSelector()
        selector.register(conn, selectors.EVENT_READ, "client")
        deadline = None
        outstanding = set()
        try:
            while not stopped.is_set():
                if deadline is not None and time.monotonic() >= deadline:
                    try:
                        _send(conn, {"type": "rpc", "id": "factory-stop", "operation": "stop",
                                     "arguments": {"reason": "factory deadline"}})
                    except OSError:
                        pass
                    _terminate_worker(worker)
                    raise TimeoutError("Factory execution deadline")
                for key, _ in selector.select(.02):
                    if key.data == "client":
                        message = _receive(conn)
                        if worker is None:
                            _validate_run(message)
                            parent_pipe, child_pipe = multiprocessing.get_context("fork").Pipe()
                            worker = multiprocessing.get_context("fork").Process(target=_run_worker, args=(child_pipe, message, run_root))
                            worker.start()
                            child_pipe.close()
                            worker_pipe = parent_pipe
                            selector.register(worker_pipe, selectors.EVENT_READ, "worker")
                            deadline = time.monotonic() + wall_budget(message["timeout_s"]) + 3
                            outstanding.clear()
                        else:
                            if not {'type','id','ok','result'}<=set(message) or set(message)-{'type','id','ok','result','error'} or message["type"] != "rpc_result" or type(message["ok"]) is not bool:
                                raise ValueError("Invalid controller RPC response")
                            if message["id"] not in outstanding:
                                raise ValueError("Unsolicited controller RPC response")
                            outstanding.remove(message["id"])
                            worker_pipe.send(message)
                    else:
                        message = worker_pipe.recv()
                        if message["type"] == "rpc":
                            outstanding.add(message["id"])
                            _send(conn, message)
                        else:
                            selector.unregister(worker_pipe)
                            worker_pipe.close()
                            worker_pipe = None
                            worker.join(timeout=1)
                            _terminate_worker(worker)
                            worker = None
                            deadline = None
                            outstanding.clear()
                            _send(conn, message)
        finally:
            selector.close()
    except (EOFError, BrokenPipeError, ConnectionError, socket.timeout, ValueError, TimeoutError):
        # Disconnects/invalid envelopes terminate the whole connection and active
        # worker. No continuation with stale callbacks or partially decoded data.
        pass
    finally:
        _terminate_worker(worker)
        if worker_pipe is not None:
            worker_pipe.close()
        if conn is not None:
            conn.close()
        listener.close()
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--run-root")
    args = parser.parse_args()
    serve(args.socket, args.run_root)
