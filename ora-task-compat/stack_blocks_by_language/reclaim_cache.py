"""Authorized recovery of reproducible caches from confirmed exited diagnostics."""
import fcntl,json,os,shutil,sys,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import ensure_storage

def save(p,v):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)
def main():
    root=ensure_storage(min_free_gib=0);base=root/'work/ora-task-compat';audit=base/'stack_blocks_by_language'/('cache-reclaim-'+uuid.uuid4().hex+'.json')
    record={'purpose':'resume unfinished stack_blocks_by_language compatibility diagnostic','scope':'only reproducible runtime/cache and runtime/kit/cache of exited diagnostics','before_free_bytes':shutil.disk_usage(root).free,'removed':[]}
    with Path(f'/run/user/{os.getuid()}/ora-b601-four-task-compat-gpu.lock').open('a') as gate:
        fcntl.flock(gate,fcntl.LOCK_EX)
        candidates=sorted((base/'stack_blocks_by_language').glob('compat-*'))+sorted((base/'swap_T').glob('compat-*'))+sorted((base/'swap_T').glob('single-seed-check-*'))+sorted((base/'stack_blocks').glob('mechanism-*'))
        for run in candidates:
            if shutil.disk_usage(root).free>=12*2**30:break
            status=next((run/n for n in ('status.json','launch-status.json','launcher-result.json') if (run/n).is_file()),None)
            if not status:continue
            state=json.loads(status.read_text())
            if state.get('state') not in ('finished','exited') and not ('worker_exit_code' in state and 'ended_unix' in state):continue
            caches=[run/'runtime/cache',run/'runtime/kit/cache']
            if not any(c.is_dir() and not c.is_symlink() for c in caches):continue
            # Check command line, cwd, open files and loaded library mappings for
            # every visible process. Any live reference vetoes this candidate.
            live=[]
            for proc in Path('/proc').iterdir():
                if not proc.name.isdigit():continue
                try:
                    refs=[(proc/'cmdline').read_bytes().decode(errors='replace'),(proc/'maps').read_text(errors='replace')]
                    for link in [proc/'cwd',*list((proc/'fd').iterdir())]:
                        try:refs.append(os.readlink(link))
                        except OSError:pass
                    if any(str(run) in x for x in refs):live.append(int(proc.name))
                except (PermissionError,FileNotFoundError,ProcessLookupError):continue
            if live:continue
            for cache in caches:
                if not cache.is_dir() or cache.is_symlink():continue
                items=list(cache.rglob('*'));size=sum(x.lstat().st_size for x in items if x.is_file() and not x.is_symlink())
                row={'run':str(run),'cache':str(cache),'terminal_status':state,'file_count':sum(x.is_file() for x in items),'bytes':size,'live_process_references':live,'removed':False}
                record['removed'].append(row);save(audit,record)
                shutil.rmtree(cache);row['removed']=True;save(audit,record)
        record.update(after_free_bytes=shutil.disk_usage(root).free,finished_unix=time.time());save(audit,record)
    print(audit);print(json.dumps({'free_GiB':record['after_free_bytes']/2**30,'cache_directories_removed':len(record['removed'])}))
if __name__=='__main__':main()
