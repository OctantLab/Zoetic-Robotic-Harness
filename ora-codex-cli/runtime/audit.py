"""Offline audit building block, NOT a network interceptor or isolation boundary.
Provider adapters must route each request/upload/tool result through exchange().
Credential headers stay outside model input and outside this recorder.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import uuid

DEFERRED_SYNC_KINDS = frozenset({'stream_chunk', 'native_response_chunk'})


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


def _read_tail_state(f, size):
    """Read only the last non-empty JSON line to recover (next_seq, prev_sha256) in O(1)."""
    if size == 0:
        return 0, '0' * 64
    pos = size
    chunk_size = 4096
    tail = b''
    while pos > 0:
        read_start = max(0, pos - chunk_size)
        f.seek(read_start)
        buf = f.read(pos - read_start)
        tail = buf + tail
        pos = read_start
        stripped = tail.rstrip(b'\r\n')
        if stripped:
            nl = stripped.rfind(b'\n')
            if nl != -1:
                last = json.loads(stripped[nl + 1:])
                return int(last['seq']) + 1, str(last['sha256'])
    stripped = tail.strip()
    if not stripped:
        return 0, '0' * 64
    last = json.loads(stripped.splitlines()[-1])
    return int(last['seq']) + 1, str(last['sha256'])


class AuditLog:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.blobs = self.root / 'blobs'
        self.blobs.mkdir(mode=0o700, exist_ok=True)
        self.events = self.root / 'events.jsonl'
        self._lock = threading.Lock()
        self._blob_lock = threading.Lock()
        self._seq = None
        self._previous = None
        self._expected_size = None
        self._unsynced_blobs = set()
        self._events_dirty = False

    def _flush_unsynced_blobs(self):
        with self._blob_lock:
            pending = list(self._unsynced_blobs)
        if not pending:
            return
        for blob_path in pending:
            try:
                fd = os.open(blob_path, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            except FileNotFoundError:
                pass
            with self._blob_lock:
                self._unsynced_blobs.discard(blob_path)

    def sync(self):
        """Flush any deferred blob/event fsyncs (used after streamed chunks complete)."""
        self._flush_unsynced_blobs()
        with self._lock:
            if not self._events_dirty or not self.events.exists():
                return
            fd = os.open(self.events, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            self._events_dirty = False

    def store_bytes(self, value, *, sync=True):
        if not isinstance(value, bytes):
            raise TypeError('Capture the exact serialized bytes, not an informal summary')
        digest = hashlib.sha256(value).hexdigest()
        path = self.blobs / digest
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            if path.read_bytes() != value:
                raise ValueError('Existing evidence blob is corrupted')
            if sync:
                with self._blob_lock:
                    needs_sync = path in self._unsynced_blobs
                if needs_sync:
                    sfd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
                    try:
                        os.fsync(sfd)
                    finally:
                        os.close(sfd)
                    with self._blob_lock:
                        self._unsynced_blobs.discard(path)
        else:
            with os.fdopen(fd, 'wb') as f:
                f.write(value)
                f.flush()
                if sync:
                    os.fsync(f.fileno())
                else:
                    with self._blob_lock:
                        self._unsynced_blobs.add(path)
        return {'sha256': digest, 'bytes': len(value)}

    def record(self, kind, payload, context, *, sync=None):
        if sync is None:
            sync = kind not in DEFERRED_SYNC_KINDS
        blob = self.store_bytes(payload, sync=sync)
        with self._lock:
            if sync:
                self._flush_unsynced_blobs()
            fd = os.open(self.events, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600)
            with os.fdopen(fd, 'a+b') as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                size = os.fstat(f.fileno()).st_size
                if self._seq is None or self._expected_size != size:
                    self._seq, self._previous = _read_tail_state(f, size)
                item = {'seq': self._seq, 'time_ns': time.time_ns(), 'kind': kind,
                        'context': context, 'blob': blob, 'previous': self._previous}
                item['sha256'] = hashlib.sha256(canonical(item)).hexdigest()
                line = canonical(item) + b'\n'
                f.write(line)
                f.flush()
                if sync:
                    os.fsync(f.fileno())
                    self._events_dirty = False
                else:
                    self._events_dirty = True
                self._seq += 1
                self._previous = item['sha256']
                self._expected_size = size + len(line)
        return item

    def exchange(self, body, transport, *, provider, model, operation, episode_id):
        """Write before transport. No logging success => no network call.
        transport accepts exact body bytes and returns exact response bytes.
        Streaming adapters must separately log every stream chunk/tool message.
        """
        context = {'call_id': str(uuid.uuid4()), 'provider': provider, 'model': model,
                   'operation': operation, 'episode_id': episode_id}
        self.record('egress_intent', body, context)
        try:
            response = transport(body)
        except Exception as exc:
            # A failed call may still have reached the provider: delivery is unknown.
            self.record('transport_error', canonical({'type': type(exc).__name__,
                        'delivery': 'unknown'}), context)
            raise
        else:
            self.record('response', response, context)
            return response
        finally:
            self.sync()

    def verify(self):
        """Checks chain and payload hashes; cannot detect removal of an unanchored tail."""
        self.sync()
        previous = '0' * 64
        lines = self.events.read_bytes().splitlines() if self.events.exists() else []
        for seq, line in enumerate(lines):
            item = json.loads(line)
            digest = item.pop('sha256')
            if item['seq'] != seq or item['previous'] != previous:
                raise ValueError('Broken event chain')
            if hashlib.sha256(canonical(item)).hexdigest() != digest:
                raise ValueError('Modified event')
            data = (self.blobs / item['blob']['sha256']).read_bytes()
            if len(data) != item['blob']['bytes'] or hashlib.sha256(data).hexdigest() != item['blob']['sha256']:
                raise ValueError('Modified evidence blob')
            previous = digest
        return {'events': len(lines), 'head_sha256': previous}
