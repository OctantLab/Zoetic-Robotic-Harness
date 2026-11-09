"""One host diagnostic seed; reuse frozen experiment code without repairing it."""
from __future__ import annotations
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT/'work'), str(ROOT/'work/ora-b601-pickup')]
from isaac_storage import STORAGE_UUID, ensure_storage, IMAGE, mount_info
from launch import save, digest, inventory
from bootstrap import bind_process_paths
from runtime_dependencies import worker_environment, verify_libraries


def main():
    base = ensure_storage()/'work/ora-task-compat/swap_T'
    run = base/('single-seed-check-'+time.strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:8])
    run.mkdir()
    save(base/'latest-single-seed-check.json', {'run': str(run)})
    save(run/'operator-request.json', {
        'request': '只去测试，开一个seed，检查离正式测试的问题、障碍和待补项',
        'seed_count': 1, 'private_seed': 0, 'fresh_run': True,
        'seed_scope': 'Existing diagnostic adapter fixes evaluation/physics seed to 0; fixed synthetic layout, not a random original benchmark layout.',
        'task': 'swap_T', 'official_benchmark': False, 'test_only': True,
        'production_physics_or_controller_changed': False,
        'started_unix': time.time(), 'pid': os.getpid()})
    paths = bind_process_paths(run/'runtime')
    (run/'runtime/graphics-compat').symlink_to(ROOT/'ora-runtime/robodojo-runtime/graphics-compat', target_is_directory=True)
    save(run/'storage-binding.json', {'run_id': run.name, 'path': str(run),
         'physical_backing_file': str(IMAGE), 'storage_uuid': STORAGE_UUID,
         'mount': mount_info(run), 'process_paths': paths,
         'free_bytes_at_start': shutil.disk_usage(run).free, 'system_disk_fallback': False})
    sources = [p for folder in (HERE, ROOT/'work/ora-b601-pickup') for p in folder.glob('*.py')]
    hashes = {str(p): digest(p) for p in sources}
    save(run/'implementation-hashes.json', hashes)
    print('RUN', run, flush=True)
    inventory(run)
    ipc = Path('/run/user')/str(os.getuid())
    if mount_info(ipc)['fstype'] != 'tmpfs' or ipc.stat().st_uid != os.getuid():
        raise RuntimeError('GPU lock must be on owned tmpfs')
    lock = ipc/'ora-b601-four-task-compat-gpu.lock'
    rc = None
    with lock.open('a') as stream:
        save(run/'gpu-queue.json', {'status': 'queued', 'pid': os.getpid(), 'lock': str(lock), 'time': time.time()})
        print('GPU_QUEUE waiting', flush=True)
        fcntl.flock(stream, fcntl.LOCK_EX)
        ensure_storage()
        save(run/'gpu-queue.json', {'status': 'acquired', 'pid': os.getpid(), 'lock': str(lock), 'time': time.time()})
        def capture(name, args):
            data = subprocess.check_output(args, text=True)
            (run/name).write_text(data)
            return data
        capture('gpu-before.csv', ['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total', '--format=csv'])
        compute = capture('compute-before.csv', ['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv'])
        existing = []
        for line in compute.splitlines()[1:]:
            if not line.strip():
                continue
            pid = int(line.split(',')[0])
            proc = Path('/proc')/str(pid)
            cmd = (proc/'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
            exe = str((proc/'exe').resolve())
            role = None
            if 'ora.agent.model_services.grounding_grasp' in cmd:
                role = 'preexisting perception service; never called by diagnostic'
            elif exe == '/usr/local/libexec/sunshine-boot/sunshine-headless':
                role = 'existing remote desktop display'
            elif exe == '/usr/bin/resources':
                role = 'existing desktop resource monitor'
            existing.append({'pid': pid, 'executable': exe, 'cmdline': cmd, 'role': role})
            save(run/'existing-gpu-processes.json', existing)
            if role is None:
                raise RuntimeError('Unidentified GPU process; no concurrent scene start')
        env = worker_environment()
        env.update(CUDA_VISIBLE_DEVICES='0', PYTHONDONTWRITEBYTECODE='1')
        python = ROOT/'ora-runtime/robodojo-runtime/env/bin/python'
        save(run/'native-library-preflight.json', verify_libraries(python, env))
        save(run/'launcher-environment.json', {'paths': paths, 'LD_LIBRARY_PATH': env['LD_LIBRARY_PATH'], 'CUDA_VISIBLE_DEVICES': '0'})
        with (run/'worker.log').open('w') as log:
            process = subprocess.Popen([str(python), '-B', str(HERE/'validate.py'), '--run', str(run)],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            save(run/'worker-process.json', {'pid': process.pid, 'parent_pid': os.getpid(), 'started_unix': time.time()})
            print('WORKER_STARTED', process.pid, flush=True)
            rc = process.wait()
        capture('gpu-after.csv', ['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total', '--format=csv'])
        save(run/'launcher-result.json', {'worker_exit_code': rc, 'ended_unix': time.time(), 'run': str(run)})
        save(run/'gpu-queue.json', {'status': 'worker_exited_lock_releasing', 'pid': os.getpid(), 'lock': str(lock), 'time': time.time()})
    save(run/'source-final-verification.json', {
        'all_tested_files_unchanged': all(p.is_file() and digest(p) == hashes[str(p)] for p in sources),
        'source_hashes': hashes, 'checked_unix': time.time()})
    print('WORKER_EXIT', rc, run, flush=True)
    return rc


if __name__ == '__main__':
    sys.exit(main() or 0)
