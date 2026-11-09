"""Fresh Test-backed task runs; one seed and an exclusive GPU lifetime."""
from pathlib import Path
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from formal_io import ROOT,HERE,save
sys.path[:0]=[str(ROOT/'work'),str(ROOT/'work/ora-b601-pickup')]
from isaac_storage import STORAGE_UUID, ensure_storage,new_run,mount_info,ipc_directory
from runtime_dependencies import worker_environment,verify_libraries


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=('qualification','services','mechanism','smoke','formal'),required=True)
    p.add_argument('--layout-id',type=int,default=37)
    p.add_argument('--qualification',type=Path)
    p.add_argument('--mechanism',type=Path)
    p.add_argument('--parallel',action='store_true',help='own per-run GPU lease so two seeds run concurrently; model processes serialized across runs')
    p.add_argument('--waive-admission',action='store_true',help='user-authorized start without current proofs; recorded in the run')
    args=p.parse_args()
    waived=args.waive_admission and args.mode in ('smoke','formal')
    layout=ROOT/f'ora-runtime/robodojo-runtime/assets/Assets/Eval_Layout/RoboDojo/arx_x5/0/match_and_pick_from_conveyor_{args.layout_id}.json'
    if args.layout_id<0 or not layout.is_file():raise ValueError('Unavailable layout')
    ensure_storage(min_free_gib=8)
    if args.mode in ('smoke','formal') and not waived:
        from formal_cli import fingerprint
        if not args.qualification:raise ValueError('current native qualification required')
        q=json.loads(args.qualification.read_text())
        if q.get('passed') is not True or q['fingerprint']!=fingerprint():raise ValueError('qualification missing/invalidated by source or binary changes')
    if args.mode=='formal' and not waived:
        if not args.mechanism:raise ValueError('current mechanism acceptance required')
        q=json.loads(args.mechanism.read_text())
        if q.get('passed') is not True or q['fingerprint']!=fingerprint():raise ValueError('mechanism acceptance missing/stale')
    run=new_run('ora-task-compat/match_and_pick_from_conveyor',args.mode)
    runtime=run/'runtime';runtime.mkdir(exist_ok=True)
    (runtime/'graphics-compat').symlink_to(ROOT/'ora-runtime/robodojo-runtime/graphics-compat',target_is_directory=True)
    config=dict(task='match_and_pick_from_conveyor',action_codec='motion_action_v3',layout_id=args.layout_id,
        runtime_directory=str(runtime),output_root=str(run),no_model_diagnostic=args.mode=='mechanism',
        robodojo_root=str(ROOT/'ora-runtime/robodojo-runtime/source/RoboDojo'),asset_root=str(ROOT/'ora-runtime/robodojo-runtime/assets/Assets'),
        physics_device='cpu',renderer_gpu=0,accept_eula=True,headless=True,
        required_revision='ee67a1468510da7624a089164402359f2afc72c8',required_asset_revision='a14409d7fae673c00499e01fd88b4457df6351b1',
        required_isaaclab_revision='afca7b09d60d8beb9c1cb28b43066499940b969b',required_curobo_revision='d17b54ce32cba095c0b000c4c58777075d11de0e',
        required_xpolicylab_revision='432f82b1758c5b1202e42a3dfe014546dbc50871',
        workspace_bounds_m={'x':[-1.5,1.5],'y':[-1.5,1.5],'z':[-.5,1.5]},
        contact_approach_route='global_precontact_then_local',b601_motion_profile='adaptive',execution_capture={'enabled':True,'fps':10,'queue_capacity':32})
    save(run/'config.json',config)
    save(run/'request.json',{'mode':args.mode,'seed_mapping':{'eval_seed':0,'native_environment_seed':args.layout_id},
        'model':'gpt-6-astra','effort':'high','max_model_calls':40,'max_new_call_wall_seconds':3600,
        'model_call_timeout':None,'fresh_run':True,'formal_benchmark':False})
    save(run/'storage-binding.json',{'mount':mount_info(run),'storage_uuid':STORAGE_UUID,'fallback':False})
    if args.qualification:save(run/'qualification-binding.json',json.loads(args.qualification.read_text()))
    if waived:save(run/'admission-waiver.json',{'waived_by_user':True,'instruction':'user 2026-11-03: skip admission and start immediately; run seeds in parallel'})
    print('RUN',run,flush=True)
    raw=subprocess.check_output(['bash','-c','source "$1" && env -0', 'zrh-env', str(ROOT / 'claude-work/runtime/no-wrapper-environment.sh')])
    env=worker_environment(dict(item.decode().split('=',1) for item in raw.split(b'\0') if item))
    env.update(PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='0',
        PYTHONPATH=os.pathsep.join([str(HERE),str(ROOT/'work/ora-b601-pickup'),str(ROOT/'ORA'),str(ROOT/'work')]),
        CONVEYOR_GPU_LOCK_HELD='1',ISAAC_EXPERIMENT_RUN_ROOT=str(run),TORCH_EXTENSIONS_DIR=str(runtime/'cache/torch-extensions'),
        TMPDIR=str(runtime/'tmp'))
    (runtime/'tmp').mkdir(exist_ok=True)
    python=ROOT/'ora-runtime/robodojo-runtime/env/bin/python'
    save(run/'native-library-preflight.json',verify_libraries(python,env))
    lockpath=Path(f'/run/user/{os.getuid()}/ora-b601-conveyor-{run.name}.lock' if args.parallel else f'/run/user/{os.getuid()}/ora-b601-four-task-compat-gpu.lock')
    save(run/'gpu-lease-mode.json',{'parallel':bool(args.parallel),'lock':str(lockpath),'model_process_lock':f'/run/user/{os.getuid()}/ora-b601-conveyor-model.lock'})
    ipc_directory(run.name)
    with lockpath.open('a+') as lock:
        if args.mode!='qualification':
            print('WAIT_GPU_LOCK',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
            ensure_storage(min_free_gib=8)
            raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader'],text=True)
            processes=[]
            for row in raw.splitlines():
                pid=row.split(',')[0].strip();path=Path('/proc')/pid
                command=(path/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
                executable=os.readlink(path/'exe')
                allowed='-m ora.agent.model_services.grounding_grasp ' in command or executable in ('/usr/local/libexec/sunshine-boot/sunshine-headless','/usr/bin/resources')
                processes.append({'pid':pid,'command':command,'recognized_resident':allowed})
                if not allowed and not args.parallel:raise RuntimeError('Another GPU experiment is active; left untouched')
            save(run/'resident-gpu-processes.json',processes)
        save(run/'launch-status.json',{'state':'running','mode':args.mode,'pid':os.getpid(),'started':time.time()})
        script={'qualification':'qualify_formal.py','services':'qualify_services.py'}.get(args.mode,'formal_worker.py')
        with (run/'worker.log').open('w') as log:
            code=subprocess.call([str(python),'-B',str(HERE/script),'--run',str(run),'--mode',args.mode],env=env,stdout=log,stderr=subprocess.STDOUT)
        save(run/'launch-status.json',{'state':'exited','returncode':code,'finished':time.time()})
    print('EXIT',code,run,flush=True)
    return code


if __name__=='__main__':raise SystemExit(main())
