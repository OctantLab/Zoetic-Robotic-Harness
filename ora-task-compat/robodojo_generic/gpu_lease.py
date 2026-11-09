"""One shared GPU lease, held by launcher and inherited only by its worker."""
import fcntl
import os
import subprocess
from pathlib import Path

# Generic harness: each run may own its own lease file so two seeds run in
# parallel (user decision 2026-11-03). Model loads are serialized across runs
# by MODEL_LOAD_LOCK so concurrent SAM3/CGN peaks cannot exceed device memory.
LOCK_PATH=Path(os.environ.get('B601_GPU_LOCK_PATH',f'/run/user/{os.getuid()}/ora-b601-four-task-compat-gpu.lock'))
MODEL_LOAD_LOCK=Path(f'/run/user/{os.getuid()}/ora-b601-generic-model-load.lock')


def assert_owned(run):
    if os.environ.get('B601_TASK_GPU_LOCK_OWNER') != run.name:
        raise RuntimeError('GPU lease belongs to another run or is missing')
    fd=int(os.environ.get('B601_TASK_GPU_LOCK_FD','-1'))
    if fd < 0 or os.fstat(fd).st_ino != LOCK_PATH.stat().st_ino:
        raise RuntimeError('missing inherited GPU lease descriptor')
    if os.fstat(fd).st_dev != LOCK_PATH.stat().st_dev:
        raise RuntimeError('wrong GPU lock filesystem')
    # Acquire on the inherited open-file description, not a second flock
    # that would deadlock against our own parent.
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with LOCK_PATH.open('a') as independent:
        try:fcntl.flock(independent,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return fd
        raise RuntimeError('GPU lease does not exclude an independent owner')


def memory():
    raw=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.total,memory.used,memory.free',
                                 '--format=csv,noheader,nounits'],text=True)
    total,used,free=map(int,raw.strip().split(','))
    return {'total_MiB':total,'used_MiB':used,'free_MiB':free}
