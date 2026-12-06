"""M11 bounded native-report capture. Each indexed byte range is an independent gzip member."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import contextlib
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


def copy_native_vector(value, native_type):
    return native_type.__getstate__(value) if type(value) is native_type else tuple(value)


def verified_native_read(device, header_count):
    return header_count > 0 or not device.startswith('cuda')


def native_header(header, data, path, friction=None, *, copy_vector=tuple, compact_zero_impulse=False, pre_points=None):
    """Detach native buffers while the PhysX read is valid, retaining native ordering."""
    ids = {name: int(getattr(header, name)) for name in ('actor0', 'actor1', 'collider0', 'collider1')}
    start, count = int(header.contact_data_offset), int(header.num_contact_data)
    if start < 0 or count < 0 or start + count > len(data):
        raise ValueError('invalid contact-data interval')
    points = []
    omitted = 0
    if compact_zero_impulse and count > 1:
        # Keep 100% of non-zero-impulse points, touching/penetrating/non-finite points,
        # plus the minimum-separation positive-gap witness so all impulse sums and min-gaps are bit-identical.
        min_pos_sep = math.inf
        min_pos_idx = -1
        keep_indices = []
        if pre_points is not None:
            for offset_idx, (imp, sep) in enumerate(pre_points):
                i = start + offset_idx
                ix, iy, iz = imp
                if ix != 0.0 or iy != 0.0 or iz != 0.0 or sep is None or not math.isfinite(sep) or sep <= 0.0:
                    keep_indices.append((i, imp, sep))
                elif sep < min_pos_sep:
                    min_pos_sep = sep
                    min_pos_idx = (i, imp, sep)
        else:
            for i in range(start, start + count):
                p = data[i]
                imp = copy_vector(p.impulse)
                raw_sep = getattr(p, 'separation', None)
                sep = float(raw_sep) if raw_sep is not None else None
                ix, iy, iz = imp
                if ix != 0.0 or iy != 0.0 or iz != 0.0 or sep is None or not math.isfinite(sep) or sep <= 0.0:
                    keep_indices.append((i, imp, sep))
                elif sep < min_pos_sep:
                    min_pos_sep = sep
                    min_pos_idx = (i, imp, sep)
        if min_pos_idx != -1:
            # Insert in native index order so ordering stays deterministic.
            ins_i = min_pos_idx[0]
            pos = 0
            while pos < len(keep_indices) and keep_indices[pos][0] < ins_i:
                pos += 1
            keep_indices.insert(pos, min_pos_idx)
        omitted = count - len(keep_indices)
        for i, imp, sep in keep_indices:
            p = data[i]
            points.append({'position': copy_vector(p.position), 'normal': copy_vector(p.normal),
                           'impulse': imp, 'separation': sep,
                           'face_index0': getattr(p, 'face_index0', None), 'face_index1': getattr(p, 'face_index1', None),
                           'material0': getattr(p, 'material0', None), 'material1': getattr(p, 'material1', None)})
    else:
        for idx_offset, i in enumerate(range(start, start + count)):
            p = data[i]
            if pre_points is not None:
                imp, sep = pre_points[idx_offset]
            else:
                imp = copy_vector(p.impulse)
                raw_sep = getattr(p, 'separation', None)
                sep = float(raw_sep) if raw_sep is not None else None
            points.append({'position': copy_vector(p.position), 'normal': copy_vector(p.normal),
                           'impulse': imp, 'separation': sep,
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
    out = {'ids': ids, 'stage_id': getattr(header, 'stage_id', None),
           'proto_index0': getattr(header, 'proto_index0', None), 'proto_index1': getattr(header, 'proto_index1', None),
           'friction_anchors_offset': anchor_start, 'num_friction_anchors_data': anchor_count,
           'friction_anchors': anchors, 'paths': {k: path(v) for k, v in ids.items()},
           'type': str(getattr(header, 'type', 'unknown')), 'contact_data_offset': start,
           'num_contact_data': count, 'contacts': points}
    if omitted:
        out['omitted_zero_impulse_points'] = omitted
    return out


def speculative_only(header):
    """Exclude only persistent, unloaded points all more than 1.5 mm apart."""
    points = header['contacts']
    return (bool(points) and 'PERSIST' in header['type'].upper()
            and not header.get('num_friction_anchors_data')
            and all(p['separation'] is not None and math.isfinite(p['separation'])
                    and p['separation'] > .0015 and all(v == 0. for v in p['impulse'])
                    for p in points))


def _worker(root):
    with (root/'contacts.jsonl.gz').open('xb') as f, (root/'members.jsonl').open('x') as index:
        while True:
            try:
                batch = pickle.load(sys.stdin.buffer)
            except EOFError:
                os.fsync(f.fileno())
                os.fsync(index.fileno())
                return
            try:
                started = time.perf_counter()
                offset = f.tell()
                references = {}
                with gzip.GzipFile(filename='', fileobj=f, mode='wb', compresslevel=1, mtime=0) as member:
                    for i, row in enumerate(batch):
                        row = dict(row)
                        row['headers'] = [dict(h) for h in row.get('headers', ())]
                        for j, header in enumerate(row['headers']):
                            # Compare complete serialized point lists. Native offsets, anchor
                            # payloads, channel identity and clocks stay attached to each header.
                            contacts = header['contacts']
                            if contacts:
                                key = _json_line(contacts)
                                if key in references:
                                    del header['contacts']
                                    header['contacts_ref'] = references[key]
                                else:
                                    references[key] = (i, j)
                        member.write((_json_line(row) + '\n').encode())
                f.flush()
                index.write(_json_line(dict(offset=offset, length=f.tell()-offset, rows=len(batch))) + '\n')
                index.flush()
                print(json.dumps({'writer_seconds': time.perf_counter() - started}), flush=True)
            except Exception as exc:
                print(json.dumps({'error': repr(exc)}), flush=True)
                return


def iter_records(root):
    """Read the indexed prefix, ignoring unfinished members after a writer interruption."""
    root = Path(root)
    if not (root / 'members.jsonl').exists() and not (root / 'contacts.jsonl.gz').exists():
        legacy = sorted(root.glob('contacts-*.jsonl.gz'))
        if not legacy:
            raise FileNotFoundError(f'no native-contact archive in {root}')
        for path in legacy:
            with gzip.open(path) as member:
                yield from (json.loads(line) for line in member)
        return
    with (root/'contacts.jsonl.gz').open('rb') as f, (root/'members.jsonl').open('rb') as index:
        for line in index:
            if not line.endswith(b'\n'):
                break
            entry = json.loads(line)
            f.seek(entry['offset'])
            rows = [json.loads(row) for row in gzip.decompress(f.read(entry['length'])).splitlines()]
            if len(rows) != entry['rows']:
                raise ValueError('contact index row count mismatch')
            for i, row in enumerate(rows):
                for j, header in enumerate(row.get('headers', ())):
                    if 'contacts_ref' in header:
                        a, b = header.pop('contacts_ref')
                        if not (0 <= a <= i and 0 <= b < len(rows[a]['headers']) and (a,b) < (i,j)):
                            raise ValueError('invalid contact payload reference')
                        header['contacts'] = rows[a]['headers'][b]['contacts']
                yield row


class RawContacts:
    def __init__(self, run, device, *, batch_rows=256, max_batches=4, batch_points=16384, writer_timeout=30.):
        if min(batch_rows, max_batches, batch_points) < 1:
            raise ValueError('invalid limits')
        self.root = Path(run) / 'private-native-contacts'
        self.root.mkdir(mode=0o700)
        self.batch_rows, self.max_batches = batch_rows, max_batches
        self.batch_points, self.point_count = batch_points, 0
        self.rows, self.futures = [], deque()
        self.closed = False
        self.writer_timeout = writer_timeout
        self.device = device
        self.active_action = None
        self.timings = {'detach_native_s': 0., 'aggregate_s': 0., 'queue_wait_s': 0.,
                        'send_pickle_s': 0., 'writer_encode_flush_s': 0., 'committed_batches': 0}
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
        self.timings['writer_encode_flush_s'] += ack['writer_seconds']
        self.timings['committed_batches'] += 1

    def _wait_batch(self):
        try:
            self.futures[0].result(timeout=self.writer_timeout)
        except TimeoutError as exc:
            self.worker.kill()
            raise OSError('native-contact writer acknowledgement timed out') from exc

    def _submit(self):
        if len(self.futures) >= self.max_batches:
            started = time.perf_counter()
            self._wait_batch()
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
            self._wait_batch()
            self.futures.popleft()

    def close(self):
        if self.closed:
            return
        self.closed = True
        failure = None
        try:
            self.flush()
        except Exception as exc:
            failure = exc
            raise
        finally:
            self.sender.shutdown(wait=False, cancel_futures=True)
            try:
                if self.futures and self.worker.poll() is None:
                    self.worker.kill()
                else:
                    self.worker.stdin.close()
                status = self.worker.wait(timeout=self.writer_timeout)
            except subprocess.TimeoutExpired as exc:
                self.worker.kill()
                with contextlib.suppress(Exception):
                    self.worker.wait(timeout=5)
                raise OSError('native-contact writer exit timed out') from exc
            with contextlib.suppress(BrokenPipeError, OSError):
                self.worker.stdout.close()
            with contextlib.suppress(BrokenPipeError, OSError):
                self.worker.stdin.close()
            if status and failure is None:
                raise OSError(f'native-contact writer exit status {status}')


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
