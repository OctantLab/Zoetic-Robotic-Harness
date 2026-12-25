import json
import subprocess

from formal_cli import initialize_imports

initialize_imports()
from observation_reads import ObservationReadTrace


def test_positive_bytes_and_readonly_image_alias(tmp_path):
    public = tmp_path / 'public' / 'observations'
    camera = public / 'obs-1' / 'head'
    camera.mkdir(parents=True)
    rgb = camera / 'rgb.jpg'
    rgb.write_bytes(b'public')
    (camera / 'depth.npz').write_bytes(b'unused')
    private = tmp_path / 'excluded'
    private.write_bytes(b'excluded')
    (camera / 'calibration.json').symlink_to(private)
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'image-0.jpg').touch()
    prefix = '/observations'
    script = f"""
import os
f = open('{prefix}/obs-1/head/rgb.jpg', 'rb')
assert f.read() == b'public' and f.read() == b''
os.stat('{prefix}/obs-1/head/depth.npz')
assert open('/workspace/image-0.jpg', 'rb').read() == b'public'
"""
    cmd = ['/usr/bin/bwrap', '--unshare-all', '--die-with-parent', '--new-session', '--cap-drop', 'ALL',
           '--ro-bind', '/usr', '/usr', '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/lib64', '/lib64',
           '--proc', '/proc', '--bind', str(workspace), '/workspace', '--ro-bind', str(public), prefix,
           '--', '/usr/bin/python3', '-c', script]
    trace = ObservationReadTrace(tmp_path, 2, 'native_cli_strace', public_prefix=prefix,
                                 images=[('/workspace/image-0.jpg', rgb)])
    try:
        subprocess.run(trace.wrap(cmd), check=True)
    finally:
        trace.finish()
    evidence = tmp_path / 'collection-evidence'
    rows = [json.loads(line) for line in (evidence / 'file-reads.jsonl').read_text().splitlines()]
    assert [(r['path'], r['round'], r['bytes']) for r in rows] == [
        ('public/observations/obs-1/head/rgb.jpg', 2, 6)] * 2
    coverage = json.loads((evidence / 'file-read-coverage.jsonl').read_text())
    assert coverage['coverage'] == 'partial' and coverage['allowlisted_paths'] == 3
