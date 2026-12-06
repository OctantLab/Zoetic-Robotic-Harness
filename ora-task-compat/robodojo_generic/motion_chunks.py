"""Host-only motion RGB journal, lossless chunk writer and legacy frame reader."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import struct
import uuid
from zipfile import ZipFile

from PIL import Image, ImageDraw


CAMERAS = ('head', 'left_wrist', 'right_wrist')
FRAMES_PER_CHUNK = 8
MAX_PENDING_CHUNKS = 8
PACK_WORKERS = 4


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


HEADER = struct.Struct(">4sI32s")


def journals(folder):
    return sorted((*folder.glob("chunk-*.sqlite"), *folder.glob("chunk-*.rgbjournal")))


def samples(journal, *, recover_tail=False):
    if journal.suffix == ".sqlite":
        with closing(sqlite3.connect(f"{journal.as_uri()}?mode=ro", uri=True)) as db:
            yield from db.execute("SELECT metadata,head,left_wrist,right_wrist FROM samples ORDER BY id")
        return
    with journal.open("rb") as src:
        while header := src.read(HEADER.size):
            if len(header) != HEADER.size:
                if recover_tail:
                    return
                raise EOFError("partial motion sample header")
            magic, length, checksum = HEADER.unpack(header)
            if magic != b"RGB1" or not 0 < length <= 1024 * 1024:
                raise ValueError("invalid motion sample header")
            metadata = src.read(length)
            if len(metadata) < length and recover_tail:
                return
            if hashlib.sha256(metadata).digest() != checksum:
                raise ValueError("motion sample metadata checksum failed")
            row = json.loads(metadata)
            pixels = []
            for camera in CAMERAS:
                w, h = row["sizes"][camera]
                raw = src.read(w * h * 3)
                if len(raw) < w * h * 3:
                    if recover_tail:
                        return
                    raise EOFError("partial motion sample pixels")
                pixels.append(raw)
            yield metadata, *pixels


def pack(run, journal, *, recover_tail=False):
    archive = journal.with_suffix('.zip')
    tmp = archive.with_name(f'.{archive.name}.{uuid.uuid4().hex}.tmp')
    rows = []
    with ZipFile(tmp, 'w') as z:
        for metadata, head, left, right in samples(journal, recover_tail=recover_tail):
            row = json.loads(metadata)
            row['paths'], row['frame_hashes'] = {}, {}
            for camera, raw in zip(CAMERAS, (head, left, right)):
                w, h = row['sizes'][camera]
                if digest(raw) != row['rgb_sha256'][camera]:
                    raise ValueError(f'RGB journal checksum failed at {journal}/{row["index"]}/{camera}')
                im = Image.new('RGB', (w, h + 56))
                im.paste(Image.frombytes('RGB', (w, h), raw))
                ImageDraw.Draw(im).text((8, h+8), f'{camera} | project {row["project_wall_seconds"]:.3f}s | sim {row["simulation_seconds"]:.3f}s', fill='white')
                buf = io.BytesIO()
                im.save(buf, format='WEBP', lossless=True, method=0)
                payload = buf.getvalue()
                with Image.open(io.BytesIO(payload)) as decoded:
                    if decoded.size != im.size or decoded.convert('RGB').tobytes() != im.tobytes():
                        raise ValueError(f'Lossless verification failed at {journal}/{camera}')
                name = f'{row["index"]:05d}-{camera}.webp'
                z.writestr(name, payload)
                row['paths'][camera] = str(archive.relative_to(run) / name)
                row['frame_hashes'][camera] = digest(payload)
            rows.append(row)
        z.writestr('timeline.json', json.dumps(rows))
    os.replace(tmp, archive)
    return rows


@contextmanager
def open_frame(path, expected_sha256=None):
    path = Path(path)
    if path.parent.suffix == '.zip':
        with ZipFile(path.parent) as z:
            payload = z.read(path.name)
        if expected_sha256 and digest(payload) != expected_sha256:
            raise ValueError(f'Motion frame SHA-256 mismatch at {path}')
        with io.BytesIO(payload) as stream:
            yield stream
    else:
        with path.open('rb') as stream:
            yield stream


def writer_lock(folder):
    # Lock the existing directory inode, without creating a persistent lock file.
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        os.close(fd)
        raise
    return fd


class MotionWriter:
    def __init__(self, run):
        self.run = run.resolve()
        self.folder = self.run / 'motion-frames'
        self.folder.mkdir()
        self.lock = writer_lock(self.folder)
        self.pack_pool = ThreadPoolExecutor(max_workers=PACK_WORKERS, thread_name_prefix='motion-pack')
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='motion-chunks')
        self.jobs = deque()
        self.stream = None
        self.count = 0
        self.failure = None
        self.dirty = False

    def wait_first(self):
        if self.failure is not None:
            raise self.failure
        try:
            self.jobs.popleft().result()
        except Exception as exc:
            self.failure = exc
            raise

    def append(self, row, frames):
        if self.failure is not None:
            raise self.failure
        if self.jobs and self.jobs[0].done():
            self.wait_first()
        if self.stream is None:
            if len(self.jobs) >= MAX_PENDING_CHUNKS:
                self.wait_first()
            self.journal = self.folder / f'chunk-{row["index"]:010d}.rgbjournal'
            self.stream = self.journal.open("xb")
            self.count = 0
        row['sizes'] = {cam: im.size for cam, im in frames.items()}
        pixels = {cam: frames[cam].tobytes() for cam in CAMERAS}
        row['rgb_sha256'] = {cam: digest(rgb) for cam, rgb in pixels.items()}
        metadata = json.dumps(row).encode()
        try:
            self.stream.write(HEADER.pack(b"RGB1", len(metadata), hashlib.sha256(metadata).digest()))
            self.stream.write(metadata)
            for camera in CAMERAS:
                self.stream.write(pixels[camera])
            self.stream.flush()
        except Exception as exc:
            self.failure = exc
            raise
        self.count += 1
        if self.count >= FRAMES_PER_CHUNK:
            self.submit()

    def finish_chunk(self, pack_future, journal):
        rows = pack_future.result()
        with (self.run / 'motion-timeline.jsonl').open('a') as out:
            out.write(''.join(json.dumps(row) + '\n' for row in rows))
            out.flush()
        journal.unlink()
        self.dirty = True

    def submit(self):
        if self.stream is not None:
            self.stream.flush()
            self.stream.close()
            self.stream = None
            pf = self.pack_pool.submit(pack, self.run, self.journal)
            self.jobs.append(self.pool.submit(self.finish_chunk, pf, self.journal))

    def flush(self):
        if self.failure is not None:
            raise self.failure
        self.submit()
        while self.jobs:
            self.wait_first()
        if self.dirty:
            timeline = self.run / 'motion-timeline.jsonl'
            if timeline.exists():
                with timeline.open('rb') as out:
                    os.fsync(out.fileno())
            sync_directory(self.folder)
            sync_directory(self.run)
            self.dirty = False

    def close(self):
        try:
            self.flush()
        finally:
            if self.stream is not None:
                self.stream.close()
            self.pool.shutdown(wait=True)
            self.pack_pool.shutdown(wait=True)
            os.close(self.lock)


def recover(run):
    """Recover committed samples after producer death and atomically rebuild the timeline."""
    run = run.resolve()
    folder = run / 'motion-frames'
    if not any(folder.glob('chunk-*')):
        return
    lock = writer_lock(folder)
    try:
        pending = journals(folder)
        for journal in pending:
            if journal.suffix == '.rgbjournal':
                pack(run, journal, recover_tail=True)
                continue
            # Opening read-write permits SQLite to roll back an interrupted transaction.
            with closing(sqlite3.connect(journal)) as db:
                tables = db.execute("SELECT name FROM sqlite_master WHERE name='samples'").fetchall()
            if tables:
                pack(run, journal)
            elif journal.with_suffix('.zip').exists():
                raise ValueError(f'Unexpected empty journal beside archive: {journal}')
        tmp = run / f'.motion-timeline.{uuid.uuid4().hex}.recover'
        index = 0
        with tmp.open('w') as out:
            for archive in sorted(folder.glob('chunk-*.zip')):
                with ZipFile(archive) as z:
                    for row in json.loads(z.read('timeline.json')):
                        if row['index'] != index:
                            raise ValueError(f'Missing or duplicate capture at {index}')
                        for camera in CAMERAS:
                            member = Path(row['paths'][camera])
                            if run / member.parent != archive or digest(z.read(member.name)) != row['frame_hashes'][camera]:
                                raise ValueError(f'Corrupt motion frame at {member}')
                        out.write(json.dumps(row) + '\n')
                        index += 1
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, run / 'motion-timeline.jsonl')
        sync_directory(run)
        for journal in pending:
            journal.unlink()
        sync_directory(folder)
    finally:
        os.close(lock)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Recover interrupted host motion-frame chunks')
    parser.add_argument('run', type=Path)
    recover(parser.parse_args().run)
