"""Short NVRTC TMPDIR alias whose resolved bytes remain inside this Test run."""
import json,os,tempfile
from pathlib import Path


def install():
    import bootstrap
    if getattr(bootstrap.bind_process_paths,'_language_short_tmp',False):return
    original=bootstrap.bind_process_paths
    def bind(runtime):
        paths=original(runtime)
        from isaac_storage import ensure_storage
        root=ensure_storage(min_free_gib=1);runtime=Path(runtime).resolve();run=runtime.parent
        if not run.is_relative_to(root):raise RuntimeError('run is outside Test')
        target=runtime/'tmp';target.mkdir(parents=True,exist_ok=True)
        folder=root/'_tmp';folder.mkdir(exist_ok=True)
        alias=folder/run.name
        if not alias.exists() and not alias.is_symlink():alias.symlink_to(target,target_is_directory=True)
        if not alias.is_symlink() or alias.resolve()!=target:raise RuntimeError('TMPDIR alias ownership mismatch')
        if len(str(alias))>=110:raise RuntimeError('NVRTC TMPDIR still too long')
        os.environ['TMPDIR']=str(alias);tempfile.tempdir=str(alias);paths['TMPDIR']=str(alias)
        value={'alias':str(alias),'resolved':str(alias.resolve()),'physical_storage':'Test/_linux-data.ext4',
            'system_disk_fallback':False,'reason':'NVRTC temporary path length limit'}
        temp=run/'storage-tmp-binding.json.tmp';temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(run/'storage-tmp-binding.json')
        return paths
    bind._language_short_tmp=True;bootstrap.bind_process_paths=bind
