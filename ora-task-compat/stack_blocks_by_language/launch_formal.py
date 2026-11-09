"""Explicitly authorized qualification/smoke/formal entry; no automatic launch."""
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path
from formal_io import ROOT,HERE,save
sys.path[:0]=[str(ROOT/'work'),str(ROOT/'work/ora-b601-pickup')]
from isaac_storage import STORAGE_UUID, ensure_storage,new_run,mount_info,ipc_directory,IMAGE
from storage_paths import install as install_storage_paths
install_storage_paths()
from bootstrap import bind_process_paths
from runtime_dependencies import worker_environment,verify_libraries


def validate_proof(path,current,name):
    if path is None:raise ValueError(name+' proof required')
    proof=json.loads(path.read_text())
    if proof.get('passed') is not True or proof.get('fingerprint')!=current:
        raise ValueError(name+' proof missing/failed/stale after source or binary change')
    return proof


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('qualification','smoke','formal'),required=True)
    p.add_argument('--authorization',type=Path,required=True)
    p.add_argument('--layout-id',type=int,default=23)
    p.add_argument('--model-backends',choices=('isolated','disabled'),default='isolated')
    for name in ('mechanism','qualification','smoke'):p.add_argument('--'+name,type=Path)
    args=p.parse_args()
    authorization=json.loads(args.authorization.read_text())
    if authorization.get('authorized') is not True or args.mode not in authorization.get('modes',[]):
        raise ValueError('explicit user authorization for this mode required; earlier no-LLM constraint remains in force')
    from formal_cli import fingerprint
    current=fingerprint();proofs={}
    if args.mode in ('smoke','formal'):
        proofs['mechanism']=validate_proof(args.mechanism,current,'non-model mechanism')
        proofs['qualification']=validate_proof(args.qualification,current,'real native CLI')
    if args.mode=='formal':proofs['smoke']=validate_proof(args.smoke,current,'simulated native CLI smoke')
    layout=ROOT/f'ora-runtime/robodojo-runtime/assets/Assets/Eval_Layout/RoboDojo/arx_x5/0/stack_blocks_by_language_{args.layout_id}.json'
    if args.mode!='qualification' and not layout.is_file():raise ValueError('layout unavailable')
    ensure_storage(min_free_gib=10);run=new_run('ora-task-compat/stack_blocks_by_language',args.mode)
    run.chmod(0o700)
    save(run/'explicit-model-qualification-authorization.json',authorization)
    paths=bind_process_paths(run/'runtime');os.environ.update(worker_environment())
    from compat_session import config
    cfg=config(run);cfg['layout_id']=args.layout_id
    cfg['model_backends']=args.model_backends
    if args.model_backends=='isolated' and authorization.get('grasp_models_allowed') is not True:
        raise ValueError('perception/grasp module authorization required')
    save(run/'config.json',cfg);save(run/'qualification-bindings.json',proofs)
    save(run/'request.json',{'mode':args.mode,'model':'gpt-6-astra','reasoning_effort':'high','created_unix':time.time(),
        'host_layout_id':args.layout_id if args.mode!='qualification' else None,'fresh_run':True,
        'max_new_cli_invocations':3 if args.mode=='qualification' else 4 if args.mode=='smoke' else 40,
        'new_call_wall_limit_s':3600,'model_call_timeout':None,
        'grasp_models_allowed':args.model_backends=='isolated','official_benchmark':False})
    save(run/'storage-binding.json',{'paths':paths,'mount':mount_info(run),'uuid':STORAGE_UUID,'physical_backing':str(IMAGE)})
    (run/'runtime/graphics-compat').symlink_to(ROOT/'ora-runtime/robodojo-runtime/graphics-compat',target_is_directory=True)
    env=dict(os.environ);env.update(PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='0',
        TORCH_EXTENSIONS_DIR=str(run/'runtime/cache/torch-extensions'),
        PYTHONPATH=os.pathsep.join((str(HERE),str(ROOT/'work'),str(ROOT/'work/ora-b601-pickup'),str(ROOT/'ORA'))))
    py=ROOT/'ora-runtime/robodojo-runtime/env/bin/python'
    save(run/'library-preflight.json',verify_libraries(py,env));ipc_directory(run.name)
    print('RUN',run,flush=True)
    lockpath=Path(f'/run/user/{os.getuid()}/ora-b601-four-task-compat-gpu.lock')
    with lockpath.open('a') as lock:
        if args.mode!='qualification':
            print('WAIT_GPU_LOCK',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);ensure_storage(min_free_gib=10)
            env['B601_TASK_GPU_LOCK_OWNER']=run.name
        save(run/'status.json',{'state':'running','mode':args.mode,'launcher_pid':os.getpid(),'started_unix':time.time()})
        script='qualify_native_cli.py' if args.mode=='qualification' else 'formal_worker.py'
        with (run/'worker.log').open('w') as log:
            proc=subprocess.Popen([str(py),'-B',str(HERE/script),'--run',str(run),'--mode',args.mode],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            save(run/'worker-process.json',{'pid':proc.pid,'script':script});code=proc.wait()
        save(run/'status.json',{'state':'finished','exit_code':code,'finished_unix':time.time()})
    print('FINISHED',code,run,flush=True);return code


if __name__=='__main__':raise SystemExit(main())
