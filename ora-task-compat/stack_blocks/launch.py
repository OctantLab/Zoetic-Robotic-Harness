"""Host-only stack_blocks compatibility run; serializes the complete GPU lifetime."""
from pathlib import Path
import fcntl
import json
import os
import stat
import subprocess
import sys
import time
import argparse
import hashlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
COMMON = ROOT / 'work/ora-b601-pickup'
sys.path[:0] = [str(ROOT / 'work'), str(COMMON)]
from isaac_storage import STORAGE_UUID, ensure_storage, new_run, mount_info
from runtime_dependencies import worker_environment, verify_libraries

LOCK = Path(f'/run/user/{os.getuid()}/ora-b601-four-task-compat-gpu.lock')


def atomic(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--layout-id',type=int,default=0)
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--correct-table-proxy',action='store_true')
    parser.add_argument('--support-base-contact',action='store_true')
    parser.add_argument('--legacy-table-proxy',action='store_true')
    parser.add_argument('--planning-only',action='store_true');args=parser.parse_args()
    ensure_storage(min_free_gib=8)
    ipc = LOCK.parent
    st = ipc.stat()
    mount = mount_info(ipc)
    if st.st_uid != os.getuid() or mount['fstype'] != 'tmpfs' or 'rw' not in mount['options'].split(','):
        raise RuntimeError('GPU lock must be in current-user writable tmpfs')
    run = new_run('ora-task-compat/stack_blocks', 'compat')
    runtime = run / 'runtime'
    runtime.mkdir(exist_ok=True)
    (runtime / 'graphics-compat').symlink_to(ROOT / 'ora-runtime/robodojo-runtime/graphics-compat', target_is_directory=True)
    if args.legacy_table_proxy and (args.support_base_contact or args.correct_table_proxy):
        raise ValueError('Choose either legacy proxy or a corrected-table profile')
    support=(not args.legacy_table_proxy and not args.correct_table_proxy) or args.support_base_contact
    config = dict(task='stack_blocks', action_codec='motion_action_v3',
        layout_id=args.layout_id, compat_quick=args.quick,
        correct_table_proxy=args.correct_table_proxy or support,
        support_base_contact=support,
        runtime_directory=str(runtime), output_root=str(run),
        robodojo_root=str(ROOT / 'ora-runtime/robodojo-runtime/source/RoboDojo'),
        asset_root=str(ROOT / 'ora-runtime/robodojo-runtime/assets/Assets'),
        physics_device='cuda:0', renderer_gpu=0, accept_eula=True, headless=True,
        required_revision='ee67a1468510da7624a089164402359f2afc72c8',
        required_asset_revision='a14409d7fae673c00499e01fd88b4457df6351b1',
        required_isaaclab_revision='afca7b09d60d8beb9c1cb28b43066499940b969b',
        required_curobo_revision='d17b54ce32cba095c0b000c4c58777075d11de0e',
        required_xpolicylab_revision='432f82b1758c5b1202e42a3dfe014546dbc50871',
        workspace_bounds_m={'x': [-1.5, 1.5], 'y': [-1.5, 1.5], 'z': [-.5, 1.5]},
        contact_approach_route='global_precontact_then_local', b601_motion_profile='adaptive',
        execution_capture={'enabled': False})
    atomic(run / 'config.json', config)
    atomic(run / 'task-source-hashes.json', {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')})
    atomic(run / 'storage-binding.json', dict(run_id=run.name, data_path=str(run),
        storage_uuid=STORAGE_UUID, backing=mount_info(run), system_disk_fallback=False))
    print('RUN', run, flush=True)
    print('Waiting for exclusive GPU lock', LOCK, flush=True)
    with LOCK.open('a+') as lock:
        if os.fstat(lock.fileno()).st_uid != os.getuid():
            raise RuntimeError('GPU lock belongs to another user')
        fcntl.flock(lock, fcntl.LOCK_EX)
        # No CUDA/Kit import has occurred in this launcher. Keep this fd held
        # until the worker exits, including failures and os._exit in Kit.
        ensure_storage(min_free_gib=8)
        gpu = subprocess.check_output(['nvidia-smi'], text=True, timeout=60)
        processes = subprocess.check_output(['ps', '-eo', 'pid,ppid,comm,args'], text=True)
        (run / 'gpu-before.txt').write_text(gpu)
        (run / 'processes-before.txt').write_text(processes)
        active = [line for line in processes.splitlines()
                  if ('run_trial.py' in line or 'worker.py' in line or 'qualify_motion.py' in line)
                  and 'stack_blocks/validate.py' not in line and 'ora-task-compat' not in line
                  and 'bash -c' not in line and 'rg ' not in line]
        while active:
            atomic(run / 'launch-status.json', {'state': 'waiting_existing_experiment', 'processes': active})
            print('Existing experiment is active; waiting 30 seconds without starting GPU work',flush=True)
            time.sleep(30)
            processes=subprocess.check_output(['ps','-eo','pid,ppid,comm,args'],text=True)
            active=[line for line in processes.splitlines()
                if ('run_trial.py' in line or 'worker.py' in line or 'qualify_motion.py' in line)
                and 'ora-task-compat' not in line and 'bash -c' not in line and 'rg ' not in line]
        ensure_storage(min_free_gib=8)
        python = ROOT / 'ora-runtime/robodojo-runtime/env/bin/python'
        raw_env = subprocess.check_output(['bash', '-c', 'source "$1" && env -0', 'zrh-env', str(ROOT / 'claude-work/runtime/no-wrapper-environment.sh')])
        base_env = dict(item.decode().split('=', 1) for item in raw_env.split(b'\0') if item)
        env = worker_environment(base_env)
        env.update(CUDA_VISIBLE_DEVICES='0', PYTHONPATH=os.pathsep.join([str(HERE), str(COMMON), str(ROOT/'ORA'), str(ROOT/'work')]),
                   PYTHONDONTWRITEBYTECODE='1', ISAAC_EXPERIMENT_RUN_ROOT=str(run),
                   TORCH_EXTENSIONS_DIR=str(runtime/'cache/torch-extensions'))
        atomic(run / 'native-library-preflight.json', verify_libraries(python, env))
        atomic(run / 'launch-status.json', {'state': 'running', 'lock': str(LOCK), 'launcher_pid': os.getpid(),
            'lock_held_entire_worker_lifetime': True, 'started_unix_s': time.time()})
        with (run / 'worker.log').open('w') as log:
            worker='planning_probe.py' if args.planning_only else 'validate.py'
            code = subprocess.call([str(python), '-B', str(HERE/worker), '--run', str(run)],
                                   env=env, stdout=log, stderr=subprocess.STDOUT)
        (run / 'gpu-after.txt').write_text(subprocess.check_output(['nvidia-smi'], text=True, timeout=60))
        atomic(run / 'launch-status.json', {'state': 'exited', 'returncode': code, 'ended_unix_s': time.time(),
            'lock': str(LOCK), 'lock_held_entire_worker_lifetime': True})
    print('EXIT', code, run, flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
