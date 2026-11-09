"""Audit/clean only ended-run rebuildable caches; preserve all experiment evidence."""
from pathlib import Path
import argparse,json,os,shutil,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import STORAGE_UUID, ensure_storage,new_run
RELATIVE=['runtime/cache/'+name for name in ('cuda','gl','optix','curobo','python','torch-extensions',
    'torchinductor','triton','numba','ov','xdg')]+['runtime/kit/cache','runtime/data/ov/exts/v2']

def save(path,value):
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)

def usage(path):
    count=total=0
    for base,dirs,files in os.walk(path,followlinks=False):
        for name in files:
            q=Path(base)/name
            if q.is_symlink():continue
            count+=1;total+=q.stat().st_size
    return count,total

def references(targets):
    hits=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal():continue
        try:
            if proc.stat().st_uid!=os.getuid():continue
            values=[]
            for fd in (proc/'fd').iterdir():
                try:values.append(os.readlink(fd))
                except OSError:pass
            try:values.extend(line.split()[-1] for line in (proc/'maps').read_text().splitlines() if '/' in line)
            except OSError:pass
            for target in targets:
                if any(v==str(target) or v.startswith(str(target)+'/') for v in values):hits.append({'pid':int(proc.name),'path':str(target)})
        except (OSError,PermissionError):continue
    return hits

def main():
    p=argparse.ArgumentParser();p.add_argument('--apply',type=Path);args=p.parse_args()
    root=ensure_storage(min_free_gib=0)
    if not args.apply:
        out=new_run('ora-task-compat/stack_blocks','cache-cleanup')
        rows=[]
        for run in sorted((root/'work/ora-task-compat/stack_blocks').glob('compat-*')):
            status=run/'launch-status.json'
            if not status.exists() or json.loads(status.read_text()).get('state')!='exited':continue
            for rel in RELATIVE:
                q=run/rel
                if not q.is_dir() or q.is_symlink():continue
                count,size=usage(q)
                if size:rows.append({'run':str(run),'path':str(q),'files':count,'bytes':size})
        hits=references([Path(row['path']) for row in rows])
        plan={'storage_uuid':STORAGE_UUID,'free_before_bytes':shutil.disk_usage(root).free,
            'scope':'ended stack_blocks runs only; rebuildable cache directories only',
            'preserved':['all RGB/depth/video/observations/receipts/logs/USD/config/manifests','graphics readback proof caches','runtime data except explicitly audited downloaded Kit extension cache'],
            'rows':rows,'open_references':hits,'planned_bytes':sum(r['bytes'] for r in rows)}
        save(out/'plan.json',plan)
        print(json.dumps({'plan':str(out/'plan.json'),'runs':len(set(r['run'] for r in rows)),
            'files':sum(r['files'] for r in rows),'GiB':plan['planned_bytes']/2**30,'references':hits},indent=2));return
    plan_path=args.apply.resolve()
    if not plan_path.is_relative_to(root):raise RuntimeError('Cleanup plan outside Test')
    plan=json.loads(plan_path.read_text());targets=[Path(row['path']) for row in plan['rows']]
    hits=references(targets)
    if hits:raise RuntimeError('Cache still used: '+repr(hits))
    done=[]
    absent=[]
    for row,target in zip(plan['rows'],targets):
        ensure_storage(min_free_gib=0)
        run=Path(row['run'])
        if target.relative_to(run).as_posix() not in RELATIVE or not target.resolve().is_relative_to(root):raise RuntimeError('Invalid cleanup target')
        if json.loads((run/'launch-status.json').read_text()).get('state')!='exited':raise RuntimeError('Run resumed')
        if target.is_symlink():raise RuntimeError('Refusing symlink target')
        if not target.exists():absent.append(row)
        else:
            def missing_ok(func,path,exc):
                if not isinstance(exc,FileNotFoundError):raise exc
            shutil.rmtree(target,onexc=missing_ok);done.append(row)
        save(plan_path.parent/'completion.json',{'deleted_cache_rows':done,'already_absent_rows':absent,
            'free_after_bytes':shutil.disk_usage(root).free,'all_raw_experiment_evidence_preserved':True,
            'complete':len(done)+len(absent)==len(targets),
            'accounting_note':'plan byte sizes; concurrent authorized cleanup may also have removed cache files; no byte-for-byte attribution claimed'})
    print(json.dumps({'cache_GiB_in_removed_targets':sum(r['bytes'] for r in done)/2**30,
        'already_absent_planned_GiB':sum(r['bytes'] for r in absent)/2**30,'free_after_GiB':shutil.disk_usage(root).free/2**30}))

if __name__=='__main__':main()
