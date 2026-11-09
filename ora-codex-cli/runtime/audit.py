"""Offline audit building block, NOT a network interceptor or isolation boundary.
Provider adapters must route each request/upload/tool result through exchange().
Credential headers stay outside model input and outside this recorder.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import uuid


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


class AuditLog:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.blobs = self.root / 'blobs'
        self.blobs.mkdir(mode=0o700, exist_ok=True)
        self.events = self.root / 'events.jsonl'

    def store_bytes(self, value):
        if not isinstance(value, bytes):
            raise TypeError('Capture the exact serialized bytes, not an informal summary')
        digest = hashlib.sha256(value).hexdigest()
        path = self.blobs / digest
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            if path.read_bytes() != value:
                raise ValueError('Existing evidence blob is corrupted')
        else:
            with os.fdopen(fd, 'wb') as f:
                f.write(value)
                f.flush()
                os.fsync(f.fileno())
        return {'sha256': digest, 'bytes': len(value)}

    def record(self, kind, payload, context):
        blob = self.store_bytes(payload)
        fd = os.open(self.events, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, 'a+b') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            lines = f.read().splitlines()
            previous = json.loads(lines[-1])['sha256'] if lines else '0' * 64
            item = {'seq': len(lines), 'time_ns': time.time_ns(), 'kind': kind,
                    'context': context, 'blob': blob, 'previous': previous}
            item['sha256'] = hashlib.sha256(canonical(item)).hexdigest()
            f.write(canonical(item) + b'\n')
            f.flush()
            os.fsync(f.fileno())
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
        self.record('response', response, context)
        return response

    def verify(self):
        """Checks chain and payload hashes; cannot detect removal of an unanchored tail."""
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
