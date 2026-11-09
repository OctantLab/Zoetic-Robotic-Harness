"""Explicit native-library environment and fail-fast checks for Isaac workers."""
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
LIBRARY_NAMES = ('libGLU.so.1', 'libxml2.so.2')

def worker_environment(base=None):
    env = dict(os.environ if base is None else base)
    directory = ROOT / 'claude-work/runtime/lib-noble'
    for name in LIBRARY_NAMES:
        if not (directory / name).is_file():
            raise RuntimeError(f'Missing pinned Isaac compatibility library: {directory / name}')
    paths = [str(directory)] + [p for p in env.get('LD_LIBRARY_PATH', '').split(':') if p and p != str(directory)]
    env['LD_LIBRARY_PATH'] = ':'.join(paths)
    return env

def verify_libraries(python, env):
    # The ELF loader must receive LD_LIBRARY_PATH before process creation.
    code = 'import ctypes,json; names=' + repr(LIBRARY_NAMES) + '; [ctypes.CDLL(n) for n in names]; print(json.dumps({n:"loaded" for n in names}))'
    result = subprocess.run([str(python), '-B', '-c', code], env=env,
                            capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError('Isaac native-library preflight failed before GPU startup: ' + result.stderr[-2000:])
    return {'passed': True, 'libraries': json.loads(result.stdout),
            'LD_LIBRARY_PATH': env['LD_LIBRARY_PATH'], 'python': str(python)}
