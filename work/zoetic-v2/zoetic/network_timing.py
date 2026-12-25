"""M02/M13. A per-turn ledger. Never log request bodies, credentials or URLs."""

import contextlib
import contextvars
import http.client
import json
import queue
import select
import socket
import ssl
import threading
import time

_current = contextvars.ContextVar("network_clock", default=None)
CONNECT_SECONDS = 12.0


class Timing:
    def __init__(self, runtime, idx, now=time.monotonic):
        self.now = now
        self.idx = idx
        self.path = runtime / "network-timing.jsonl"
        self.lock = threading.RLock()
        self.intervals = []
        self.pool = {}
        self.closed = False
        self.uncertain = False

    def record(self, phase, start, *, exclude=False, **fields):
        end = self.now()
        with self.lock:
            if exclude and end > start:
                self.intervals.append((start, end))
            with self.path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        dict(
                            round=self.idx,
                            phase=phase,
                            start_mono=start,
                            elapsed_s=max(0, end - start),
                            excluded=exclude,
                            **fields,
                        )
                    )
                    + "\n"
                )

    def total(self):
        with self.lock:
            end = float("-inf")
            result = 0.0
            for a, b in sorted(self.intervals):
                result += max(0.0, b - max(a, end))
                end = max(end, b)
            return result

    def close(self):
        with self.lock:
            self.closed = True
            for _, conn in self.pool.values():
                conn.close()
            self.pool.clear()


@contextlib.contextmanager
def bind(gateway):
    clock = getattr(gateway, "timing", None)
    token = _current.set(clock)
    try:
        if clock:
            gateway.last_request_start = clock.now()
        yield
    finally:
        _current.reset(token)


def mark(phase, start, **fields):
    clock = _current.get()
    if clock:
        clock.record(phase, start, **fields)


def credit(reason, start):
    mark(reason, start, exclude=True)


def _resolve(host, port, limit, ipv4):
    # libc resolver calls have no portable per-call timeout.
    result = queue.Queue(1)

    def lookup():
        try:
            result.put(
                socket.getaddrinfo(
                    host,
                    port,
                    socket.AF_INET if ipv4 else socket.AF_UNSPEC,
                    socket.SOCK_STREAM,
                )
            )
        except OSError as exc:
            result.put(exc)

    threading.Thread(target=lookup, daemon=True).start()
    try:
        addresses = result.get(timeout=limit)
    except queue.Empty:
        raise TimeoutError("DNS deadline") from None
    if isinstance(addresses, Exception):
        raise addresses
    return addresses


def _connect(host, ipv4):
    start = time.monotonic()

    def remaining():
        left = CONNECT_SECONDS - (time.monotonic() - start)
        if left <= 0:
            raise TimeoutError("connect deadline")
        return left

    conn = http.client.HTTPSConnection(
        host, timeout=CONNECT_SECONDS, context=ssl.create_default_context()
    )

    def dial(address, timeout, source_address):
        t = time.monotonic()
        try:
            addresses = _resolve(*address, remaining(), ipv4)
            if host == "api.minimax.io":
                addresses.sort(key=lambda item: item[0] != socket.AF_INET)
        finally:
            mark("dns", t, host=host)
        last = OSError("no address")
        for i, (family, kind, proto, _, addr) in enumerate(addresses):
            t = time.monotonic()
            sock = socket.socket(family, kind, proto)
            try:
                sock.settimeout(remaining() / min(2, len(addresses) - i))
                sock.connect(addr)
                sock.settimeout(remaining())
                return sock
            except OSError as exc:
                sock.close()
                credit("tcp_failed", t)
                last = exc
            finally:
                mark("tcp", t, host=host, family=int(family))
        raise last

    conn._create_connection = dial
    try:
        http.client.HTTPConnection.connect(conn)
        t = time.monotonic()
        try:
            conn.sock.settimeout(remaining())
            conn.sock = conn._context.wrap_socket(conn.sock, server_hostname=host)
        finally:
            mark("tls", t, host=host)
        conn.sock.settimeout(None)
        conn.timeout = None
        conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        for name, value in (
            ("TCP_KEEPIDLE", 30),
            ("TCP_KEEPINTVL", 10),
            ("TCP_KEEPCNT", 3),
            ("TCP_USER_TIMEOUT", 60000),
        ):
            if hasattr(socket, name):
                conn.sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, name), value)
        conn.auto_open = False
        return conn
    except BaseException:
        conn.close()
        raise


def acquire(host, *, ipv4=False):
    clock = _current.get()
    if clock:
        with clock.lock:
            if clock.uncertain:
                raise RuntimeError("previous_delivery_unknown")
            entry = clock.pool.pop(host, None)
        if entry:
            when, conn = entry
            if (
                time.monotonic() - when < 20
                and conn.sock
                and not conn.sock.pending()
                and not select.select([conn.sock], [], [], 0)[0]
            ):
                mark("connection_reused", time.monotonic(), host=host)
                return conn
            conn.close()
    for i in range(3):
        start = time.monotonic()
        try:
            return _connect(host, ipv4)
        except OSError as e:
            mark(
                "connect_failed",
                start,
                exclude=True,
                host=host,
                error=type(e).__name__,
                attempt=i + 1,
            )
            if i == 2 or isinstance(e, ssl.SSLCertVerificationError):
                raise
            start = time.monotonic()
            time.sleep(2**i)
            credit("connect_backoff", start)


def release(conn, resp):
    clock = _current.get()
    if clock and resp and resp.isclosed() and conn.sock and not resp.will_close:
        with clock.lock:
            if not clock.closed and conn.host not in clock.pool:
                clock.pool[conn.host] = (time.monotonic(), conn)
                return
    conn.close()


def send(conn, method, path, body, headers):
    t = time.monotonic()
    try:
        conn.request(method, path, body=body, headers=headers)
        mark("send", t)
        t = time.monotonic()
        resp = conn.getresponse()
        mark("response_headers", t, status=resp.status)
        return resp
    except (OSError, http.client.HTTPException):
        uncertain(t)
        conn.close()
        raise


def uncertain(t):
    clock = _current.get()
    if clock:
        clock.uncertain = True
    mark("delivery_unknown", t)


def stream(resp, *, lines=False):
    t = time.monotonic()
    first = True
    try:
        while True:
            chunk = resp.readline(65536) if lines else resp.read1(8192)
            if not chunk:
                if resp.length:
                    raise http.client.IncompleteRead(b"", resp.length)
                break
            if first:
                mark("first_body", t)
                t = time.monotonic()
                first = False
            yield chunk
        if not first:
            mark("body_stream", t)
    except (OSError, http.client.HTTPException):
        uncertain(t)
        raise


def transport(host, method, path, body, headers):
    conn = acquire(host)
    resp = send(conn, method, path, body, headers)

    def chunks():
        try:
            yield from stream(resp)
        finally:
            release(conn, resp)
            resp.close()

    return resp, chunks()


def summarize(db):
    """Use the recorded per-round difference, never sum overlapping phase logs."""
    rows = db.conn.execute("SELECT model_own_s, reply_wait_s FROM rounds").fetchall()
    if any(own is None or wait is None for own, wait in rows):
        return {"reply_wait_s": None, "credited_wait_s": None}
    return {
        "reply_wait_s": round(sum(wait for own, wait in rows), 6),
        "credited_wait_s": round(sum(max(0.0, wait - own) for own, wait in rows), 6),
    }
