"""Host-only swap_T integration launcher; no policy or perception services."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
COMMON = ROOT / 'work/ora-b601-pickup'
sys.path[:0] = [str(ROOT/'work'), str(COMMON)]
from isaac_storage import STORAGE_UUID, ensure_storage, IMAGE, mount_info


def save(path, value):
    path = Path(path)
    tmp = path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    tmp.write_text(json.dumps(value, indent=2, default=str)+'\n')
    os.replace(tmp, path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inventory(run):
    assets = ROOT/'ora-runtime/robodojo-runtime/assets/Assets'
    rows = []
    for p in sorted((assets/'Eval_Layout/RoboDojo/arx_x5').glob('*/swap_T_*.json')):
        raw = p.read_bytes()
        row = dict(path=str(p), bytes=len(raw), sha256=digest(p))
        if raw.startswith(b'version https://git-lfs.github.com/spec/v1'):
            fields = dict(line.split(' ',1) for line in raw.decode().splitlines())
            row.update(status='lfs_pointer', oid=fields['oid'].split(':')[1], expected_bytes=int(fields['size']))
        else:
            try:
                data = json.loads(raw)
                row.update(status='json', valid_layout=isinstance(data,dict) and 'Rigid' in data)
            except Exception as exc:
                row.update(status='invalid', error=repr(exc))
        rows.append(row)
    missing = [r for r in rows if r['status']=='lfs_pointer']
    remote = {}
    if missing:
        endpoint = 'https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo.git/info/lfs/objects/batch'
        payload = dict(operation='download', transfers=['basic'], objects=[dict(oid=r['oid'],size=r['expected_bytes']) for r in missing])
        try:
            req = urllib.request.Request(endpoint, data=json.dumps(payload).encode(), headers={'Content-Type':'application/vnd.git-lfs+json','Accept':'application/vnd.git-lfs+json'})
            with urllib.request.urlopen(req, timeout=50) as response:
                answer = json.load(response)
            # Do not persist signed URLs or fetch a different revision.
            remote = {o['oid']:dict(error=o.get('error'), download_available=bool(o.get('actions',{}).get('download'))) for o in answer.get('objects',[])}
        except Exception as exc:
            remote = {'request_error':repr(exc)}
        for row in missing:
            row['remote'] = remote.get(row['oid'], remote.get('request_error','unknown'))
    asset_rows=[]
    for i in range(2):
        for filename in ('object.usdz','metadata.json','description.json'):
            p=assets/f'Object/RoboDojo/Rigid/t/{i:05d}'/filename
            asset_rows.append(dict(path=str(p),exists=p.is_file(),bytes=p.stat().st_size if p.exists() else None,sha256=digest(p) if p.exists() else None,lfs_pointer=p.read_bytes().startswith(b'version https://git-lfs') if p.exists() else None))
    audit = dict(checked_unix=time.time(), task='swap_T', layouts=len(rows),missing=len(missing),files=rows,t_assets=asset_rows,
                 original_replication_ready=not missing and len(rows)==165, original_assets_unchanged=True)
    save(run/'asset-audit.json',audit)
    if len(missing)!=165:
        raise RuntimeError('Layout inventory changed; inspect precise OIDs before choosing diagnostic or original mode')
    # Fixtures come from a valid official layout, solely to reuse room/table/camera stand.
    # This is explicitly a synthetic engineering placement, never a recovered layout.
    fixture_source=assets/'Eval_Layout/RoboDojo/arx_x5/0/stack_blocks_by_language_0.json'
    layout=json.loads(fixture_source.read_text())
    layout.pop('Rigid',None)
    records=[]
    import math
    for i,(x,heading) in enumerate(((-.06,0.),(.06,math.pi/2))):
        metadata=json.loads((assets/f'Object/RoboDojo/Rigid/t/{i:05d}/metadata.json').read_text())
        records.append(dict(category='t',category_idx=i,group=None,xlim=[x,x],ylim=[-.175,-.175],zlim=None,
            qpos=[1,0,0,0],rotate_deg=0,rotate_rand=False,relative_plane='Table',place_tag=None,
            margin=.01,check_mode='bbox',need_check_stable=True,label=f't{i}',
            default_pos=[x,-.175,.7725],default_ori=[math.cos(heading/2),0,0,math.sin(heading/2)],scale=[1,1,1],
            physics={**metadata['physics'],'size':metadata['geometry']['aligned_bbox']['extents'],'type':'rigid'},visual={}))
    layout['Rigid']={'t':records}
    save(run/'DIAGNOSTIC-NOT-OFFICIAL-layout.json',layout)
    save(run/'layout-provenance.json',dict(kind='synthetic_compatibility_diagnostic',official_layout=False,
        reason='all 165 frozen swap_T layouts are unresolved LFS pointers',fixtures_source=str(fixture_source),
        fixture_source_sha256=digest(fixture_source),task_assets='original red/blue t object.usdz unchanged',
        placement='fixed distinct headings 0 and 90 degrees; x +/-0.06, y -0.175, nominal lower face table z=0.765',
        no_policy_trajectory=True,host_only=True))
    print('ASSET_AUDIT',len(missing),'missing; diagnostic layout explicitly labelled',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cpu-only',action='store_true');args=parser.parse_args()
    base=ensure_storage()/'work/ora-task-compat/swap_T'
    base.mkdir(parents=True,exist_ok=True)
    run=base/('compat-'+time.strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:8]);run.mkdir()
    save(run/'storage-binding.json',dict(run_id=run.name,path=str(run),physical_backing_file=str(IMAGE),storage_uuid=STORAGE_UUID,mount=mount_info(run),system_disk_fallback=False))
    from bootstrap import bind_process_paths
    paths=bind_process_paths(run/'runtime')
    (run/'runtime/graphics-compat').symlink_to(ROOT/'ora-runtime/robodojo-runtime/graphics-compat',target_is_directory=True)
    save(base/'latest.json',dict(run=str(run)))
    print('RUN',run,flush=True)
    inventory(run)
    save(run/'implementation-hashes.json',{str(p):digest(p) for folder in (HERE,COMMON) for p in folder.glob('*.py')})
    if args.cpu_only:return
    ipc=Path('/run/user')/str(os.getuid())
    info=mount_info(ipc)
    if info['fstype']!='tmpfs' or ipc.stat().st_uid!=os.getuid() or 'rw' not in info['options'].split(','):
        raise RuntimeError('Shared GPU lock requires current-user writable tmpfs')
    lock=ipc/'ora-b601-four-task-compat-gpu.lock'
    with lock.open('a') as stream:
        save(run/'gpu-queue.json',dict(status='queued',queued_unix=time.time(),lock=str(lock),pid=os.getpid()))
        print('GPU_QUEUE waiting for exclusive shared lock',flush=True)
        fcntl.flock(stream,fcntl.LOCK_EX)
        ensure_storage()
        save(run/'gpu-queue.json',dict(status='acquired',acquired_unix=time.time(),lock=str(lock),pid=os.getpid(),scope='worker GPU initialization through process exit'))
        def capture(name,cmd):
            result=subprocess.run(cmd,capture_output=True,text=True,check=True)
            (run/name).write_text(result.stdout)
            return result.stdout
        capture('gpu-before.csv',['nvidia-smi','--query-gpu=index,name,memory.used,memory.total','--format=csv'])
        compute=capture('compute-before.csv',['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv'])
        details=[]
        for line in compute.splitlines()[1:]:
            if not line.strip():continue
            pid=int(line.split(',')[0]);cmdline=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
            details.append(dict(pid=pid,cmdline=cmdline))
            if 'grounding_grasp' not in cmdline and 'sunshine-headless' not in cmdline:
                raise RuntimeError('A pre-existing compute process is not an identified perception service; refusing concurrent scene validation')
        save(run/'existing-gpu-processes.json',details)
        from runtime_dependencies import worker_environment,verify_libraries
        env=worker_environment();env.update(CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1')
        python=ROOT/'ora-runtime/robodojo-runtime/env/bin/python'
        save(run/'native-library-preflight.json',verify_libraries(python,env))
        save(run/'launcher-environment.json',dict(paths=paths,LD_LIBRARY_PATH=env['LD_LIBRARY_PATH'],CUDA_VISIBLE_DEVICES=env['CUDA_VISIBLE_DEVICES']))
        with (run/'worker.log').open('w') as log:
            process=subprocess.Popen([str(python),'-B',str(HERE/'validate.py'),'--run',str(run)],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            save(run/'worker-process.json',dict(pid=process.pid,parent_pid=os.getpid(),started_unix=time.time()))
            rc=process.wait()
        capture('gpu-after.csv',['nvidia-smi','--query-gpu=index,name,memory.used,memory.total','--format=csv'])
        save(run/'launcher-result.json',dict(worker_exit_code=rc,ended_unix=time.time(),run=str(run)))
        print('WORKER_EXIT',rc,run,flush=True)
        return rc


if __name__=='__main__':sys.exit(main() or 0)
