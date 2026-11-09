"""Host-only compatibility launcher. Lock lifetime encloses the entire GPU child."""
import argparse, fcntl, hashlib, json, os, subprocess, sys, time, uuid
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/'work'),str(ROOT/'work/ora-b601-pickup')]
from isaac_storage import STORAGE_UUID, ensure_storage, new_run, mount_info, IMAGE
from storage_paths import install as install_storage_paths
install_storage_paths()
from bootstrap import bind_process_paths
from runtime_dependencies import worker_environment,verify_libraries

def save(p,v):
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,indent=2,default=str)+'\n');q.replace(p)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',choices=['diagnose.py','complete_remaining.py','validate_workspace.py','validate_direct.py','readiness_probe.py','repair_probe.py','planning_probe.py','low_workspace_probe.py'],default='diagnose.py');parser.add_argument('--layout-id',type=int,default=0);args=parser.parse_args()
    layout=ROOT/f'ora-runtime/robodojo-runtime/assets/Assets/Eval_Layout/RoboDojo/arx_x5/0/stack_blocks_by_language_{args.layout_id}.json'
    if not layout.is_file():raise ValueError('Selected layout is unavailable')
    if args.layout_id and args.worker not in ('readiness_probe.py','repair_probe.py','planning_probe.py','low_workspace_probe.py'):raise ValueError('This worker does not support a nonzero layout')
    ensure_storage(min_free_gib=10)
    base=ensure_storage()/'work/ora-task-compat/stack_blocks_by_language'
    base.mkdir(parents=True,exist_ok=True)
    run=base/('compat-'+uuid.uuid4().hex[:8]);run.mkdir(mode=0o700)
    save(run/'diagnostic-request.json',{'scope':'one seed readiness diagnostic only','layout_id':args.layout_id,'seed_semantics':'original RoboDojo reset seed selects layout_id; evaluation bank is 0','layout_sha256':hashlib.sha256(layout.read_bytes()).hexdigest(),'llm_requested':False,'worker':args.worker,'created_unix':time.time()})
    save(run/'storage-binding.json',{'run_id':run.name,'data_path':str(run),'physical_backing_file':str(IMAGE),'storage_uuid':STORAGE_UUID,'system_disk_fallback':False})
    paths=bind_process_paths(run/'runtime')
    os.environ.update(worker_environment())
    py=ROOT/'ora-runtime/robodojo-runtime/env/bin/python'
    save(run/'library-preflight.json',verify_libraries(py,dict(os.environ)))
    ipc=Path(f'/run/user/{os.getuid()}')
    assert ipc.stat().st_uid==os.getuid() and mount_info(ipc)['fstype']=='tmpfs'
    lock=ipc/'ora-b601-four-task-compat-gpu.lock'
    save(run/'status.json',{'state':'queued','launcher_pid':os.getpid(),'lock':str(lock)})
    print('RUN',run,flush=True)
    with lock.open('a') as gate:
        print('WAITING_GPU_LOCK',flush=True)
        fcntl.flock(gate,fcntl.LOCK_EX)
        ensure_storage(min_free_gib=10)
        # Check real compute owners under the same cross-chat lock. Perception
        # services predate this task; never stop them or launch new ones.
        gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,name,used_memory','--format=csv'],text=True)
        processes=subprocess.check_output(['ps','-eo','pid,ppid,comm,args','--width','500'],text=True)
        relevant=[x for x in processes.splitlines() if ('python' in x or 'kit' in x) and not ('launch.py' in x)]
        save(run/'host-before.json',{'gpu':gpu,'processes':relevant,'lock_acquired_unix':time.time(),'data_backing':str(IMAGE),'paths':paths})
        # Any simulator not protected by this lock is an external formal run.
        external=[x for x in relevant if any(k in x for k in ('run_trial.py','isaacsim','diagnose.py','qualify_motion.py'))]
        if external:
            save(run/'status.json',{'state':'blocked_external_simulator','processes':external})
            raise RuntimeError('External simulator active; refusing GPU overlap')
        (run/'runtime/graphics-compat').symlink_to(ROOT/'ora-runtime/robodojo-runtime/graphics-compat',target_is_directory=True)
        env=dict(os.environ);env['PYTHONDONTWRITEBYTECODE']='1';env['CUDA_VISIBLE_DEVICES']='0'
        env['TORCH_EXTENSIONS_DIR']=str(run/'runtime/cache/torch-extensions')
        env['PYTHONPATH']=str(ROOT/'ORA')+':'+str(ROOT/'work/ora-b601-pickup')+':'+env.get('PYTHONPATH','')
        env['ORA_COMPAT_RUN']=str(run)
        save(run/'status.json',{'state':'gpu_running','launcher_pid':os.getpid(),'lock':str(lock)})
        with (run/'worker.log').open('w') as log:
            proc=subprocess.Popen([str(py),'-B',str(HERE/args.worker),'--run',str(run)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            save(run/'worker-process.json',{'pid':proc.pid,'command':[str(py),'-B',str(HERE/args.worker),'--run',str(run)]})
            code=proc.wait()
        save(run/'host-after.json',{'gpu':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,name,used_memory','--format=csv'],text=True)})
        save(run/'status.json',{'state':'finished','exit_code':code,'run':str(run)})
    print('FINISHED',code,run,flush=True)
    return code
if __name__=='__main__':sys.exit(main())
