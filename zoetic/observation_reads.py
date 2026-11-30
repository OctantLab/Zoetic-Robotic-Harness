"""Host-only positive read receipts for allowlisted immutable observation attachments."""
import json
import os
from pathlib import Path
import re
import tempfile
import time


STRACE = Path('/usr/bin/strace')
OBSERVATION = re.compile(r'obs-[A-Za-z0-9_-]+/(?:packet\.json|top_rgb\.jpg|[A-Za-z0-9_-]+/(?:rgb\.jpg|depth\.npz|calibration\.json))\Z')
SYSCALL = re.compile(r'^\s*\d+\s+(\d+\.\d+)\s+(read|pread64)\(\d+<([^>]+)>.*\)\s+=\s+(\d+)\s*$')


def _append(run, filename, record):
    root = Path(run) / 'collection-evidence'
    root.mkdir(mode=0o700, exist_ok=True)
    data = (json.dumps(record, separators=(',', ':')) + '\n').encode()
    fd = os.open(root / filename, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        if os.write(fd, data) != len(data):
            raise OSError('short observation read receipt write')
    finally:
        os.close(fd)


def approved_source(run, path):
    root = Path(run).resolve() / 'public' / 'observations'
    path = Path(path).absolute()
    if not path.is_relative_to(root) or not OBSERVATION.fullmatch(str(path.relative_to(root))):
        return None
    if path.resolve() != path or not path.is_file():
        return None
    return str(path.relative_to(root.parent.parent))


class ObservationReadTrace:
    def __init__(self, run, rnd, source, *, public_prefix, images=()):
        self.run, self.rnd, self.source = Path(run).resolve(), rnd, source
        self.public_prefix = public_prefix
        self.images = images
        self.paths = {}
        self.trace = None
        self.scope = dict(round=rnd, source=source, coverage='partial',
                          limitations='read/pread64 only, public attachments present at process launch; mmap and newly published files unobserved')

    def wrap(self, argv):
        if self.rnd is None:
            return argv
        obs = self.run / 'public' / 'observations'
        if not STRACE.is_file() or obs.is_symlink() or not obs.is_dir():
            self.scope['reason'] = 'tracer or public observation root unavailable'
            return argv
        directories = (p for p in obs.glob('obs-*') if not p.is_symlink() and p.is_dir())
        for directory in sorted(directories, key=lambda p:p.stat().st_mtime_ns, reverse=True):
            if directory.is_symlink() or not directory.is_dir():
                continue
            files = [directory / 'packet.json', directory / 'top_rgb.jpg']
            for camera in directory.iterdir():
                if not camera.is_symlink() and camera.is_dir():
                    files.extend(camera / name for name in ('rgb.jpg', 'depth.npz', 'calibration.json'))
            for path in files:
                source = approved_source(self.run, path)
                if source is not None:
                    self.paths[self.public_prefix + '/' + str(path.relative_to(obs))] = source
            # Bound argv size even for a very long run. Explicit image attachments below
            # remain covered independently of this cutoff.
            if len(self.paths) >= 512:
                self.scope['older_observations_omitted'] = True
                break
        mounts = []
        for guest, path in self.images:
            source = approved_source(self.run, path)
            if source and re.fullmatch(r'/workspace/(?:approved-)?image-[0-9]+\.(?:jpg|png|webp)', guest):
                mounts.extend(('--ro-bind', str(path), guest))
                self.paths[guest] = source
        if not self.paths:
            self.scope['reason'] = 'no allowlisted observation attachments at launch'
            return argv
        out = self.run / 'collection-evidence'
        out.mkdir(mode=0o700, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix='.read-trace-', dir=out)
        os.close(fd)
        self.trace = Path(name)
        argv = list(argv)
        if mounts:
            idx = argv.index('--')
            argv[idx:idx] = mounts
        cmd = [str(STRACE), '-qq', '-f', '--seccomp-bpf', '--kill-on-exit', '-ttt', '-yy', '-s', '0',
               '-e', 'trace=read,pread64', '-e', 'status=successful', '-o', str(self.trace)]
        for guest in self.paths:
            cmd.extend(('-P', guest))
        return cmd + argv

    def finish(self):
        if self.rnd is None:
            return
        matches = 0
        if self.trace is not None:
            try:
                with self.trace.open(errors='replace') as stream:
                    for line in stream:
                        m = SYSCALL.match(line)
                        if m and m[3] in self.paths and int(m[4]) > 0:
                            _append(self.run, 'file-reads.jsonl', dict(round=self.rnd, path=self.paths[m[3]],
                                    unix_s=float(m[1]), bytes=int(m[4]), source=self.source, syscall=m[2]))
                            matches += 1
            finally:
                self.trace.unlink(missing_ok=True)
        self.scope.update(allowlisted_paths=len(self.paths), positive_reads=matches, unix_s=time.time())
        _append(self.run, 'file-read-coverage.jsonl', self.scope)
