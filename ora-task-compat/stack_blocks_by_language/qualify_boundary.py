"""Exercise the actual OS boundary without any model/provider request.

This is a prerequisite only; it explicitly does NOT replace real native CLI
image/tool qualification after the final implementation is frozen.
"""
from pathlib import Path
import json,os,socket,subprocess,sys,uuid
from formal_io import ROOT,initialize_public,write_depth,read_artifact,save,sha


def main():
    sys.path[:0]=[str(ROOT/'work'),str(ROOT/'work/ora-b601-pickup'),str(ROOT/'ORA'),str(ROOT/'work/b601-vision-control'),str(ROOT/'work/ora-codex-cli/runtime')]
    from isaac_storage import ensure_storage,ipc_directory
    root=ensure_storage(min_free_gib=1)
    run=root/'work/ora-task-compat/stack_blocks_by_language'/('boundary-'+uuid.uuid4().hex[:8]);run.mkdir()
    from bootstrap import bind_process_paths
    save(run/'process-paths.json',bind_process_paths(run/'runtime'))
    from native_codex import sandbox_command
    import numpy as np
    public=initialize_public(run)
    marker=run/'private-marker';marker.write_text(uuid.uuid4().hex)
    other=run/'other-run';other.mkdir();public2=initialize_public(other)
    for pub in (public,public2):
        for camera in ('head','left_wrist','right_wrist'):
            d=pub/'observations/fixture'/camera;d.mkdir(parents=True)
            a=np.arange(480*640,dtype=np.float32).reshape(480,640)
            a.view(np.uint32)[0,:3]=[0x7fc01234,0x7f800000,0xff800000]
            write_depth(d/'depth.npz',a)
    script=r'''
import os,json,socket,numpy as np
from pathlib import Path
checks={}
checks['private_and_other_run_unreadable']=all(not Path(p).exists() for p in PRIVATE)
checks['host_roots_absent']=not Path('/home').exists() and not Path('/run/media').exists()
checks['network_isolated']=[n for _,n in socket.if_nameindex()]==['lo']
checks['host_pid_hidden']=not Path('/proc/'+str(HOST_PID)).exists()
checks['namespaces_separate']=all(os.readlink('/proc/self/ns/'+n)!=v for n,v in HOST_NS.items())
checks['full_depth_bit_pattern']=True;checks['observations_read_only']=True
for camera in ('head','left_wrist','right_wrist'):
 p=Path('/observations/fixture')/camera/'depth.npz'
 with np.load(p,allow_pickle=False) as z:a=z['depth']
 checks['full_depth_bit_pattern'] &= a.shape==(480,640) and a.dtype==np.float32 and a.view(np.uint32)[0,:3].tolist()==[0x7fc01234,0x7f800000,0xff800000]
 try:
  with p.open('r+b'):pass
  checks['observations_read_only']=False
 except PermissionError:pass
 except OSError as e:checks['observations_read_only'] &= e.errno in (13,30)
try:
 with Path('/history/index.json').open('r+b'):pass
 checks['history_read_only']=False
except OSError as e:checks['history_read_only']=e.errno in (13,30)
checks['robot_only_design_readable']=Path('/robot/design/robot.urdf').is_file() and bool(list(Path('/robot/design/meshes').iterdir()))
checks['expected_memory_state']=Path('/memory/current-run').exists()==PERSIST
Path('/memory/current-run').write_text('test')
Path('/work/writable').write_text('owned')
checks['work_write_read']=Path('/work/writable').read_text()=='owned'
print(json.dumps(checks))
'''
    ipc=ipc_directory(run.name);sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);sock.bind(str(ipc/'inert.sock'))
    records=[]
    try:
        for number,(pub,persist) in enumerate(((public,False),(public,True),(public2,False))):
            workspace=run/f'workspace-{number}';workspace.mkdir()
            command=sandbox_command(workspace,ipc/'inert.sock','INERT-NO-AUTH',run_root=pub)
            prefix=command[:command.index('--')+1]
            code='PRIVATE='+repr([str(marker),str(public/'memory/current-run')])+'\nHOST_PID='+str(os.getpid())+'\nHOST_NS='+repr({n:os.readlink('/proc/self/ns/'+n) for n in ('mnt','pid','net')})+'\nPERSIST='+repr(persist)+'\n'+script
            result=subprocess.run(prefix+['/opt/python/bin/python3','-B','-c',code],capture_output=True,text=True,timeout=45)
            record={'exit_code':result.returncode,'stderr':result.stderr,'checks':json.loads(result.stdout) if result.returncode==0 else {},'boundary_command':prefix}
            records.append(record);save(run/'boundary-progress.json',records)
    finally:sock.close()
    negatives=[]
    for path in ('/../private','/work/../../private',str(marker),'/observations//fixture'):
        try:read_artifact(public,path);denied=False
        except (ValueError,OSError):denied=True
        negatives.append({'path':path,'denied':denied})
    (public/'work/escape').symlink_to(marker)
    try:read_artifact(public,'/work/escape');denied=False
    except (ValueError,OSError):denied=True
    negatives.append({'path':'symlink_escape','denied':denied})
    sources={str(p):sha(p) for p in (Path(__file__),ROOT/'work/ora-codex-cli/runtime/native_codex.py',ROOT/'work/b601-vision-control/run_access.py',Path('/usr/bin/bwrap'))}
    report={'passed':len(records)==3 and all(r['exit_code']==0 and all(r['checks'].values()) for r in records) and all(n['denied'] for n in negatives),
        'llm_called':False,'real_cli_qualified':False,'synthetic_fixture_only':True,'records':records,'path_negatives':negatives,'sources':sources}
    save(run/'qualification.json',report);print(run);print(json.dumps({'passed':report['passed'],'records':[{k:v for k,v in r.items() if k!='boundary_command'} for r in records]}))
    return 0 if report['passed'] else 1

if __name__=='__main__':raise SystemExit(main())
