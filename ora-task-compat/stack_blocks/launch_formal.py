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
    p.add_argument('--mode',choices=('qualification','models','mechanism','smoke','formal'),required=True)
    p.add_argument('--model-backends',choices=('disabled','isolated'),default='isolated')
    p.add_argument('--layout-id',type=int,default=21)
    p.add_argument('--seed-selection',type=Path)
    p.add_argument('--qualification',type=Path)
    p.add_argument('--mechanism',type=Path)
    p.add_argument('--models-proof',type=Path)
    args=p.parse_args()
    ensure_storage(min_free_gib=8)
    selection=None
    if args.seed_selection:
        selection=json.loads(args.seed_selection.read_text())
        if selection.get('task')!='stack_blocks' or selection.get('selection_rule')!='uniform available native layout IDs, one draw, no result-based reselection':
            raise ValueError('invalid seed selection')
        args.layout_id=int(selection['native_environment_seed'])
    if args.mode in ('smoke','formal'):
        from formal_cli import fingerprint
        if not args.qualification:raise ValueError('current native qualification required')
        q=json.loads(args.qualification.read_text())
        if q.get('passed') is not True or q['fingerprint']!=fingerprint():raise ValueError('qualification missing/invalidated by source or binary changes')
    if args.mode=='formal':
        if not args.mechanism:raise ValueError('current mechanism acceptance required')
        q=json.loads(args.mechanism.read_text())
        if q.get('passed') is not True or q['fingerprint']!=fingerprint():raise ValueError('mechanism acceptance missing/stale')
    if args.model_backends=='isolated' and args.mode in ('smoke','formal'):
        if not args.models_proof:raise ValueError('current model/boundary proof required')
        q=json.loads(args.models_proof.read_text())
        if q.get('passed') is not True or q['fingerprint']!=fingerprint():raise ValueError('model proof missing/stale')
    run=new_run('ora-task-compat/stack_blocks',args.mode)
    runtime=run/'runtime';runtime.mkdir(exist_ok=True)
    (runtime/'graphics-compat').symlink_to(ROOT/'ora-runtime/robodojo-runtime/graphics-compat',target_is_directory=True)
    config=dict(task='stack_blocks',action_codec='motion_action_v3',layout_id=args.layout_id,model_backends=args.model_backends,
        correct_table_proxy=True,support_base_contact=True,runtime_directory=str(runtime),output_root=str(run),
        robodojo_root=str(ROOT/'ora-runtime/robodojo-runtime/source/RoboDojo'),asset_root=str(ROOT/'ora-runtime/robodojo-runtime/assets/Assets'),
        physics_device='cuda:0',renderer_gpu=0,accept_eula=True,headless=True,
        required_revision='ee67a1468510da7624a089164402359f2afc72c8',required_asset_revision='a14409d7fae673c00499e01fd88b4457df6351b1',
        required_isaaclab_revision='afca7b09d60d8beb9c1cb28b43066499940b969b',required_curobo_revision='d17b54ce32cba095c0b000c4c58777075d11de0e',
        required_xpolicylab_revision='432f82b1758c5b1202e42a3dfe014546dbc50871',
        workspace_bounds_m={'x':[-1.5,1.5],'y':[-1.5,1.5],'z':[-.5,1.5]},
        contact_approach_route='global_precontact_then_local',b601_motion_profile='adaptive',execution_capture={'enabled':False})
    save(run/'config.json',config)
    save(run/'request.json',{'mode':args.mode,'seed_mapping':{'eval_seed':0,'native_environment_seed':args.layout_id},
        'model':'gpt-6-astra','effort':'high','max_model_calls':40,'max_new_call_wall_seconds':3600,
        'model_call_timeout':None,'fresh_run':True,'formal_benchmark':False})
    save(run/'storage-binding.json',{'mount':mount_info(run),'storage_uuid':STORAGE_UUID,'fallback':False})
    if args.qualification:save(run/'qualification-binding.json',json.loads(args.qualification.read_text()))
    if args.models_proof:save(run/'models-binding.json',json.loads(args.models_proof.read_text()))
    if selection:save(run/'seed-selection.json',selection)
    print('RUN',run,flush=True)
    raw=subprocess.check_output(['bash','-c','source "$1" && env -0', 'zrh-env', str(ROOT / 'claude-work/runtime/no-wrapper-environment.sh')])
    env=worker_environment(dict(item.decode().split('=',1) for item in raw.split(b'\0') if item))
    env.update(PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='0',
        PYTHONPATH=os.pathsep.join([str(HERE),str(ROOT/'work/ora-b601-pickup'),str(ROOT/'ORA'),str(ROOT/'work')]),
        ISAAC_EXPERIMENT_RUN_ROOT=str(run),TORCH_EXTENSIONS_DIR=str(runtime/'cache/torch-extensions'),
        TMPDIR=str(runtime/'tmp'))
    (runtime/'tmp').mkdir(exist_ok=True)
    python=ROOT/'ora-runtime/robodojo-runtime/env/bin/python'
    save(run/'native-library-preflight.json',verify_libraries(python,env))
    from gpu_lease import LOCK_PATH
    lockpath=LOCK_PATH
    ipc_directory(run.name)
    with lockpath.open('a+') as lock:
        if args.mode!='qualification':
            queued=time.time()
            print('WAIT_GPU_LOCK',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
            ensure_storage(min_free_gib=8)
            env.update(B601_TASK_GPU_LOCK_OWNER=run.name,B601_TASK_GPU_LOCK_FD=str(lock.fileno()))
            from gpu_lease import memory
            save(run/'gpu-admission.json',memory())
            save(run/'gpu-lease.json',{'lock':str(lockpath),'queued_at':queued,'acquired_at':time.time(),
                'worker_inherits_lock':True,'model_processes_share_worker_lifetime_lease':True})
        save(run/'launch-status.json',{'state':'running','mode':args.mode,'pid':os.getpid(),'started':time.time()})
        script={'qualification':'qualify_formal.py','models':'qualify_models.py'}.get(args.mode,'formal_worker.py')
        with (run/'worker.log').open('w') as log:
            code=subprocess.call([str(python),'-B',str(HERE/script),'--run',str(run),'--mode',args.mode],env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),) if args.mode!='qualification' else ())
        save(run/'launch-status.json',{'state':'exited','returncode':code,'finished':time.time()})
    print('EXIT',code,run,flush=True)
    return code


if __name__=='__main__':raise SystemExit(main())
