"""M11 bounded native-report capture. Each committed file is an independent gzip member."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
import gzip
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time


def _json_line(row):
    # Preserve non-finite native values on the writer side only when present.
    try:
        return json.dumps(row, allow_nan=False, separators=(',', ':'))
    except ValueError:
        def safe(value):
            if isinstance(value, dict):
                return {k: safe(v) for k, v in value.items()}
            if isinstance(value, (tuple, list)):
                return [safe(v) for v in value]
            if isinstance(value, float) and not math.isfinite(value):
                return str(value)
            return value
        return json.dumps(safe(row), allow_nan=False, separators=(',', ':'))


def native_header(header, data, path, friction=None, *, copy_vector=tuple):
    """Detach native buffers while the PhysX read is valid, retaining native ordering."""
    ids = {name: int(getattr(header, name)) for name in ('actor0', 'actor1', 'collider0', 'collider1')}
    start, count = int(header.contact_data_offset), int(header.num_contact_data)
    if start < 0 or count < 0 or start + count > len(data):
        raise ValueError('invalid contact-data interval')
    points = []
    for i in range(start, start + count):
        p = data[i]
        points.append({'position': copy_vector(p.position), 'normal': copy_vector(p.normal),
                       'impulse': copy_vector(p.impulse),
                       'separation': float(p.separation) if getattr(p, 'separation', None) is not None else None,
                       'face_index0': getattr(p, 'face_index0', None), 'face_index1': getattr(p, 'face_index1', None),
                       'material0': getattr(p, 'material0', None), 'material1': getattr(p, 'material1', None)})
    anchor_start = getattr(header, 'friction_anchors_offset', None)
    anchor_count = getattr(header, 'num_friction_anchors_data', None)
    anchors = None
    if friction is not None and anchor_count is not None:
        anchors = []
        if anchor_count:
            if anchor_start is None or anchor_start < 0 or anchor_start + anchor_count > len(friction):
                raise ValueError('invalid native friction-anchor interval')
            for i in range(anchor_start, anchor_start + anchor_count):
                f = friction[i]
                anchors.append({'position': copy_vector(f.position), 'impulse': copy_vector(f.impulse)})
    return {'ids': ids, 'stage_id': getattr(header, 'stage_id', None),
            'proto_index0': getattr(header, 'proto_index0', None), 'proto_index1': getattr(header, 'proto_index1', None),
            'friction_anchors_offset': anchor_start, 'num_friction_anchors_data': anchor_count,
            'friction_anchors': anchors, 'paths': {k: path(v) for k, v in ids.items()},
            'type': str(getattr(header, 'type', 'unknown')), 'contact_data_offset': start,
            'num_contact_data': count, 'contacts': points}


def _worker(root):
    for index in range(1, sys.maxsize):
        try:
            batch = pickle.load(sys.stdin.buffer)
        except EOFError:
            return
        final = root / f'contacts-{index:06d}.jsonl.gz'
        tmp = final.with_suffix('.pending')
        try:
            started = time.perf_counter()
            with tmp.open('xb') as file:
                with gzip.GzipFile(fileobj=file, mode='wb', compresslevel=1, mtime=0) as zipfile:
                    for row in batch:
                        zipfile.write((_json_line(row) + '\n').encode())
                file.flush()
                os.fsync(file.fileno())
            os.rename(tmp, final)
            print(json.dumps({'writer_seconds': time.perf_counter() - started}), flush=True)
        except Exception as exc:
            print(json.dumps({'error': repr(exc)}), flush=True)
            return


class RawContacts:
    def __init__(self, run, device, *, batch_rows=256, max_batches=4, batch_points=16384):
        if min(batch_rows, max_batches, batch_points) < 1:
            raise ValueError('invalid limits')
        self.root = Path(run) / 'private-native-contacts'
        self.root.mkdir(mode=0o700)
        self.batch_rows, self.max_batches = batch_rows, max_batches
        self.batch_points, self.point_count = batch_points, 0
        self.rows, self.futures = [], deque()
        self.closed = False
        self.device = device
        self.active_action = None
        self.timings = {'detach_native_s': 0., 'aggregate_s': 0., 'queue_wait_s': 0.,
                        'send_pickle_s': 0., 'writer_encode_fsync_s': 0., 'committed_batches': 0}
        self.worker = subprocess.Popen([sys.executable, '-I', str(Path(__file__).resolve()), str(self.root)],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.sender = ThreadPoolExecutor(max_workers=1)

    def _send(self, rows):
        started = time.perf_counter()
        pickle.dump(rows, self.worker.stdin, protocol=4)
        self.worker.stdin.flush()
        self.timings["send_pickle_s"] += time.perf_counter() - started
        line = self.worker.stdout.readline()
        if not line:
            raise OSError('native-contact writer stopped without acknowledging batch')
        ack = json.loads(line)
        if ack.get('error'):
            raise OSError(ack['error'])
        self.timings['writer_encode_fsync_s'] += ack['writer_seconds']
        self.timings['committed_batches'] += 1

    def _submit(self):
        if len(self.futures) >= self.max_batches:
            started = time.perf_counter()
            self.futures[0].result()
            self.timings["queue_wait_s"] += time.perf_counter() - started
            self.futures.popleft()
        self.futures.append(self.sender.submit(self._send, self.rows))
        self.rows = []
        self.point_count = 0

    def append(self, row):
        if self.closed:
            raise ValueError('closed native-contact archive')
        points = sum(len(h.get("contacts", ())) for h in row.get("headers", ()))
        if self.rows and (len(self.rows) >= self.batch_rows or self.point_count + points > self.batch_points):
            self._submit()
        row["action_id"] = self.active_action
        self.point_count += points
        self.rows.append(row)
        if len(self.rows) >= self.batch_rows or self.point_count >= self.batch_points:
            self._submit()

    def flush(self):
        if self.rows:
            self._submit()
        while self.futures:
            self.futures[0].result()
            self.futures.popleft()

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.flush()
        finally:
            self.sender.shutdown()
            try:
                self.worker.stdin.close()
            finally:
                self.worker.stdout.close()
                self.worker.wait()


def action_scope(method):
    @wraps(method)
    def scoped(backend, *args, **kwargs):
        raw = getattr(backend, '_raw_contacts', None)
        if raw is None:
            return method(backend, *args, **kwargs)
        previous = raw.active_action
        raw.active_action = f'act-{backend._action_seq + 1:04d}'
        try:
            return method(backend, *args, **kwargs)
        finally:
            raw.active_action = previous
    return scoped


if __name__ == '__main__':
    _worker(Path(sys.argv[1]))
