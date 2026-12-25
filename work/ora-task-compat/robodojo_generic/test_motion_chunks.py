import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from PIL import Image
import pytest

import motion_chunks as chunks


def append(writer, index):
    frames = {camera: Image.new('RGB', (32, 24), (index, n, 120))
              for n, camera in enumerate(chunks.CAMERAS)}
    writer.append({'index': index, 'action_id': 'fixture', 'project_wall_seconds': index * .11,
                   'simulation_seconds': index * .04}, frames)


def verify(run, count):
    rows = [json.loads(line) for line in (run / 'motion-timeline.jsonl').read_text().splitlines()]
    assert [r['index'] for r in rows] == list(range(count))
    for row in rows:
        for n, camera in enumerate(chunks.CAMERAS):
            expected = Image.new('RGB', (32, 24), (row['index'], n, 120)).tobytes()
            with chunks.open_frame(run / row['paths'][camera], row['frame_hashes'][camera]) as f, Image.open(f) as im:
                assert im.size == (32, 80)
                assert im.crop((0, 0, 32, 24)).convert('RGB').tobytes() == expected
                assert chunks.digest(expected) == row['rgb_sha256'][camera]


def test_sigkill_during_pack_and_open_journal(tmp_path):
    script = """
import os, signal, sys, threading
from pathlib import Path
import motion_chunks as chunks
from test_motion_chunks import append
gate = threading.Event()
chunks.pack = lambda *args: gate.wait()
writer = chunks.MotionWriter(Path(sys.argv[1]))
for index in range(chunks.FRAMES_PER_CHUNK + 1):
    append(writer, index)
os.kill(os.getpid(), signal.SIGKILL)
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parent))
    assert subprocess.run([sys.executable, '-c', script, str(tmp_path)], env=env).returncode == -signal.SIGKILL
    for attempt in range(2):
        chunks.recover(tmp_path)
        verify(tmp_path, chunks.FRAMES_PER_CHUNK + 1)


def test_flush_commit_and_writer_lock(tmp_path):
    writer = chunks.MotionWriter(tmp_path)
    append(writer, 0)
    with pytest.raises(BlockingIOError):
        chunks.recover(tmp_path)
    writer.flush()
    verify(tmp_path, 1)
    append(writer, 1)
    writer.close()
    verify(tmp_path, 2)


def test_failed_chunk_preserves_recovery_journal(tmp_path, monkeypatch):
    writer = chunks.MotionWriter(tmp_path)
    append(writer, 0)

    def fail(*args):
        raise OSError('injected disk failure')

    with monkeypatch.context() as m:
        m.setattr(chunks, 'pack', fail)
        with pytest.raises(OSError):
            writer.flush()
        with pytest.raises(OSError):
            append(writer, 1)
        with pytest.raises(OSError):
            writer.close()
    chunks.recover(tmp_path)
    verify(tmp_path, 1)


@pytest.mark.parametrize('packet_name,prefix', [('observation.json', ''), ('packet.json', '/observations/obs-1/')])
def test_storage_finalization_preserves_declared_bytes(tmp_path, monkeypatch, packet_name, prefix):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    import storage_maintenance as sm

    obs = tmp_path / 'observations' / 'observation-1'
    cam = obs / 'head'
    cam.mkdir(parents=True)
    for name in ('rgb.png', 'depth.npz', 'extra.png'):
        (cam / name).write_bytes(b'original')
    refs = {name: {'path': prefix + 'head/' + name, 'sha256': chunks.digest(b'original')}
            for name in ('rgb.png', 'depth.npz')}
    (obs / packet_name).write_text(json.dumps({'cameras': {'head': {'files': refs}}}))
    files = [(8, str(cam / name)) for name in ('rgb.png', 'depth.npz', 'extra.png')]
    assert all(sm.declared_attachment(path) and not sm.is_frame(path) for _, path in files[:2])
    assert not sm.declared_attachment(files[-1][1])
    submitted = []

    class Executor:
        def __init__(self, workers): pass
        def __enter__(self): return self
        def __exit__(self, *exc): pass
        def map(self, fn, items, flags, chunksize):
            submitted.extend(items)
            return []

    monkeypatch.setattr(sm.cf, 'ProcessPoolExecutor', Executor)
    sm.convert(files, None, False)
    assert submitted == [files[-1][1]]


def test_storage_resolve_verifies_member_sha(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    import storage_maintenance as sm

    writer = chunks.MotionWriter(tmp_path)
    append(writer, 0)
    writer.close()
    row = json.loads((tmp_path/'motion-timeline.jsonl').read_text())
    member = tmp_path/row['paths']['head']
    result = sm.resolve(member)
    assert result['readable'] and result['steps'][0]['sha256'] == row['frame_hashes']['head']
    assert not sm.resolve(member.with_name('missing.webp'))['readable']
    member.parent.unlink()
    assert not sm.resolve(member)['readable']


def test_partial_record_preserves_prior_acknowledgement(tmp_path):
    script = """
import os, signal, sys
from pathlib import Path
from motion_chunks import MotionWriter
from test_motion_chunks import append
writer = MotionWriter(Path(sys.argv[1]))
append(writer, 0)
writer.stream.write(b'RGB1')
writer.stream.flush()
os.kill(os.getpid(), signal.SIGKILL)
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parent))
    assert subprocess.run([sys.executable, '-c', script, str(tmp_path)], env=env).returncode == -signal.SIGKILL
    chunks.recover(tmp_path)
    verify(tmp_path, 1)


def test_legacy_sqlite_motion_journal(tmp_path):
    import sqlite3
    from contextlib import closing
    folder = tmp_path / 'motion-frames'
    folder.mkdir()
    pixels = [Image.new('RGB', (32, 24), (0, i, 120)).tobytes() for i in range(3)]
    row = {'index': 0, 'action_id': 'fixture', 'simulation_seconds': 0, 'project_wall_seconds': 0,
           'sizes': dict.fromkeys(chunks.CAMERAS, [32, 24]),
           'rgb_sha256': dict(zip(chunks.CAMERAS, map(chunks.digest, pixels)))}
    with closing(sqlite3.connect(folder / 'chunk-0000000000.sqlite')) as db:
        db.execute('CREATE TABLE samples(id INTEGER PRIMARY KEY,metadata TEXT,head BLOB,left_wrist BLOB,right_wrist BLOB)')
        with db:
            db.execute('INSERT INTO samples VALUES(?,?,?,?,?)', (0, json.dumps(row), *pixels))
    chunks.recover(tmp_path)
    verify(tmp_path, 1)
