"""Host-only conveyor compatibility diagnostic. No policy/model calls.

The parent owns the shared flock for the child's entire lifetime. All evidence
and runtime caches use isaac_storage's verified Test-backed POSIX container.
"""
from pathlib import Path
import argparse, fcntl, hashlib, json, os, subprocess, sys, time, uuid
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import STORAGE_UUID, ensure_storage, mount_info, IMAGE

def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(data,indent=2,default=str)+'\n');temp.replace(path)

def query(args):
    r=subprocess.run(args,capture_output=True,text=True,timeout=60)
    return {'command':args,'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layout-id',type=int,default=0)
    parser.add_argument('--reach-sweep',action='store_true')
    parser.add_argument('--repair-check',action='store_true')
    parser.add_argument('--single-seed-diagnostic',action='store_true')
    args=parser.parse_args()
    layout=ROOT/f'ora-runtime/robodojo-runtime/assets/Assets/Eval_Layout/RoboDojo/arx_x5/0/match_and_pick_from_conveyor_{args.layout_id}.json'
    if args.layout_id<0 or not layout.is_file():raise ValueError('Requested layout is unavailable')
    ipc=Path('/run/user')/str(os.getuid())
    info=mount_info(ipc)
    assert info['fstype']=='tmpfs' and ipc.stat().st_uid==os.getuid()
    assert 'rw' in info['options'].split(',')
    storage=ensure_storage(min_free_gib=12)
    run=storage/'work/ora-task-compat/match_and_pick_from_conveyor'/('compat-'+time.strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:8])
    run.mkdir(parents=True)
    save(run/'storage-binding.json',{'run_id':run.name,'storage_uuid':STORAGE_UUID,'backing_file':str(IMAGE),'mount':mount_info(storage),'data_path':str(run),'free_bytes':__import__('shutil').disk_usage(storage).free,'fallback':False})
    runtime=run/'runtime';runtime.mkdir()
    sys.path.insert(0,str(ROOT/'work/ora-b601-pickup'))
    from bootstrap import bind_process_paths
    paths=bind_process_paths(runtime)
    from runtime_dependencies import worker_environment,verify_libraries
    os.environ.update(worker_environment())
    save(run/'native-library-check.json',verify_libraries(sys.executable,dict(os.environ)))
    (runtime/'graphics-compat').symlink_to(ROOT/'ora-runtime/robodojo-runtime/graphics-compat',target_is_directory=True)
    save(run/'launch.json',{'host_only':True,'llm_called':False,'model_services_started':False,'runtime_paths':paths,'ipc_mount':info,'argv':sys.argv,'source':str(HERE)})
    print('RUN',run,flush=True)
    lock=ipc/'ora-b601-four-task-compat-gpu.lock'
    with lock.open('a') as gate:
        save(run/'status.json',{'state':'queued_for_gpu_lock','lock':str(lock)})
        print('WAITING_FOR_SHARED_GPU_LOCK',flush=True)
        fcntl.flock(gate,fcntl.LOCK_EX)
        try:ensure_storage(min_free_gib=12)
        except Exception as exc:
            save(run/'status.json',{'state':'blocked_storage_after_gpu_wait','error':str(exc)})
            raise
        before=query(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'])
        save(run/'gpu-before.json',{'compute':before,'gpu':query(['nvidia-smi','--query-gpu=index,name,uuid,memory.total,memory.used','--format=csv,noheader']), 'processes':query(['ps','-eo','pid,ppid,etimes,comm,args'])})
        if before['returncode']: raise RuntimeError('nvidia-smi failed; refusing launch')
        # Other compliant compatibility diagnostics hold this same flock.
        # Check non-compliant experiment processes too, never kill them.
        active=[];resident=[]
        for line in before['stdout'].splitlines():
            pid=line.split(',')[0].strip()
            if not pid.isdigit():continue
            cmd=Path('/proc')/pid/'cmdline'
            text=cmd.read_bytes().replace(b'\0',b' ').decode(errors='replace') if cmd.exists() else ''
            executable=os.readlink(Path('/proc')/pid/'exe') if cmd.exists() else ''
            role=('existing_perception_service' if '-m ora.agent.model_services.grounding_grasp ' in text else
                  'desktop_streaming' if executable=='/usr/local/libexec/sunshine-boot/sunshine-headless' else
                  'desktop_resource_monitor' if executable=='/usr/bin/resources' and text.strip()=='/usr/bin/resources' else None)
            row={'pid':pid,'command':text,'executable':executable,'role':role}
            if role:resident.append(row)
            else:active.append(row)
        save(run/'resident-gpu-processes.json',{'recognized_resident':resident,'other_gpu_experiments':active})
        if active:
            save(run/'status.json',{'state':'blocked_other_gpu_experiment','processes':active})
            print('OTHER_GPU_EXPERIMENT_PRESENT; left untouched',active,flush=True)
            return 3
        save(run/'status.json',{'state':'gpu_lock_acquired','lock':str(lock)})
        env=dict(os.environ);env['CONVEYOR_COMPAT_RUN']=str(run);env['CONVEYOR_GPU_LOCK_HELD']='1'
        env['CONVEYOR_SOURCE_DIR']=str(HERE)
        env['PYTHONPATH']=os.pathsep.join((str(HERE),str(ROOT/'ORA'),str(ROOT/'work/ora-b601-pickup'),str(ROOT/'work')))
        env['CONVEYOR_LAYOUT_ID']=str(args.layout_id)
        if args.repair_check:env['CONVEYOR_REPAIR_CHECK']='1'
        if args.reach_sweep or args.single_seed_diagnostic or args.repair_check:env['CONVEYOR_REACH_SWEEP_ONLY']='1'
        if args.single_seed_diagnostic:env['CONVEYOR_SINGLE_SEED_DIAGNOSTIC']='1'
        save(run/'private-seed-binding.json',{'eval_seed':0,'layout_id':args.layout_id,'environment_reset_seed':args.layout_id,'fresh_run':True,'single_seed_diagnostic':args.single_seed_diagnostic,'selection_note':'Original ORA fixes evaluation partition to 0; layout ID is passed to environment.reset(seed=[layout_id]).'})
        for key in list(env):
            if key.startswith(('B2_SAM','B2_GRASP','ORA_SEGMENTATION','ORA_GRASP')):env.pop(key)
        env['PYTHONDONTWRITEBYTECODE']='1'
        snapshot=run/'diagnose-snapshot.py'
        snapshot.write_bytes((HERE/'diagnose.py').read_bytes())
        save(run/'executed-source.json',{'source':str(HERE/'diagnose.py'),'snapshot':str(snapshot),'sha256':hashlib.sha256(snapshot.read_bytes()).hexdigest()})
        with (run/'worker.log').open('w') as log:
            process=subprocess.Popen([sys.executable,'-B',str(snapshot)],env=env,stdout=log,stderr=subprocess.STDOUT)
            save(run/'worker-process.json',{'pid':process.pid,'executable':sys.executable,'shared_lock_owner':os.getpid()})
            print('WORKER',process.pid,'LOG',run/'worker.log',flush=True)
            result=process.wait()
        save(run/'gpu-after.json',{'compute':query(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader']),'gpu':query(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader'])})
        save(run/'status.json',{'state':'complete' if result==0 else 'diagnostic_failed','worker_exit_code':result,'lock_released_after_worker_exit':True})
        print('DONE',result,run,flush=True)
        return result
if __name__=='__main__':sys.exit(main())
