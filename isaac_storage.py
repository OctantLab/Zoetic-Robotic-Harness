"""Persistent Isaac data live in the Test-backed POSIX container, never fallback.

The home-directory mountpoint is only an AppArmor-approved access point;
all filesystem blocks are in Test/_linux-data.ext4 on UUID ZRH_STORAGE_UUID.
"""
from __future__ import annotations
import fcntl, hashlib, json, os, shutil, subprocess, sys, time, uuid
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
STORAGE_UUID = os.environ.get("ZRH_STORAGE_UUID", "").strip()
STORAGE_MOUNT = Path(os.environ.get("ZRH_STORAGE_MOUNT", f"/run/media/{Path.home().name}/STORAGE"))
TEST = STORAGE_MOUNT / "Issac Sim Storage/Test"
IMAGE=TEST/'_linux-data.ext4'
MOUNT=ROOT/'.isaac-test-data'
MOUNT_UNIT='isaac-test-data-fuse.service'

def mount_info(path):
    return json.loads(subprocess.check_output(['findmnt','-J','-T',str(path),'-o','SOURCE,TARGET,FSTYPE,UUID,OPTIONS'],text=True))['filesystems'][0]

def _start_mount():
    """Run under the user manager, outside the launching terminal's cgroup.

    Hold a descriptor to the *underlying* empty system-disk directory. Leave it
    non-writable after the mount, including on errors. chmod by path after
    mounting would instead change the root permissions of the data image.
    """
    if MOUNT.is_mount() or MOUNT.is_symlink():
        raise RuntimeError('Mountpoint changed during startup')
    fd = os.open(MOUNT, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if os.fstat(fd).st_dev != ROOT.stat().st_dev or os.fstat(fd).st_uid != os.getuid():
            raise RuntimeError('Unexpected underlying mountpoint device or owner')
        if os.listdir(fd):
            raise RuntimeError('Unmounted data entry is not empty; refusing to hide files')
        try:
            # fusermount requires write access during mount negotiation only.
            os.fchmod(fd, 0o700)
            tools = ROOT / '.tools/storage-fuse/usr'
            subprocess.run([
                'systemd-run', '--user', '--collect', '--quiet', '--service-type=exec',
                '--unit=' + MOUNT_UNIT, '--property=UMask=0077',
                f'--setenv=LD_LIBRARY_PATH={tools / "lib/x86_64-linux-gnu"}',
                str(tools / 'bin/fuse2fs'), str(IMAGE), str(MOUNT), '-f', '-o', 'rw,nosuid,nodev',
            ], check=True, timeout=30)
            deadline = time.monotonic() + 30
            while not MOUNT.is_mount():
                if time.monotonic() >= deadline or subprocess.run(
                    ['systemctl', '--user', 'is-active', '--quiet', MOUNT_UNIT], timeout=5
                ).returncode:
                    raise RuntimeError(f'{MOUNT_UNIT} did not mount Test; refusing fallback')
                time.sleep(0.1)
        finally:
            os.fchmod(fd, 0o500)
    finally:
        os.close(fd)

def ensure_storage(min_free_gib=None):
    if min_free_gib is None:
        min_free_gib = int(os.environ.get("ISAAC_TEST_FREE_FLOOR_GIB", "8"))
        if min_free_gib < 2:
            raise ValueError("A run must retain at least 2 GiB on Test")
    if not STORAGE_UUID or "/" in STORAGE_UUID or not STORAGE_MOUNT.is_absolute():
        raise RuntimeError("Set ZRH_STORAGE_UUID and an absolute ZRH_STORAGE_MOUNT before using storage")
    disk=mount_info(TEST)
    if disk.get('uuid')!=STORAGE_UUID or 'rw' not in disk['options'].split(','):
        raise RuntimeError('STORAGE missing/wrong UUID/read-only; refusing system-disk fallback')
    if not IMAGE.is_file():raise RuntimeError('Test data container missing; no fallback')
    if shutil.disk_usage(TEST).free<5*2**30:raise RuntimeError('STORAGE below 5 GiB free')
    lockroot=Path('/run/user')/str(os.getuid())/'isaac-storage';lockroot.mkdir(mode=0o700,exist_ok=True)
    with (lockroot/'mount.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        m=mount_info(MOUNT)
        if m['target']!=str(MOUNT):
            MOUNT.mkdir(mode=0o500,exist_ok=True)
            _start_mount()
            m=mount_info(MOUNT)
        if (m['target']!=str(MOUNT) or m['source']!=str(IMAGE)
                or not m['fstype'].startswith('fuse') or 'rw' not in m['options'].split(',')):
            raise RuntimeError(f'Wrong data-container mount: {m}')
    if shutil.disk_usage(MOUNT).free<min_free_gib*2**30:raise RuntimeError('Data container low on space; no fallback')
    os.environ['ISAAC_EXPERIMENT_DATA_ROOT']=str(MOUNT)
    os.environ['ISAAC_EXPERIMENT_BACKING_FILE']=str(IMAGE)
    return MOUNT

def atomic_write_bytes(path,data:bytes,*,mode:int=0o644):
    """Unique tmp (0o600) + fsync + close + chmod + os.replace. The fuse2fs 1.47.2 data mount ignores O_TRUNC (observed 2026-11-02):
    open(...,'w') on an existing file keeps the old tail, so never rewrite container files in place."""
    path=Path(path);tmp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex[:8]+'.tmp')
    fd=os.open(tmp,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    try:
        with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.chmod(tmp,mode)
        os.replace(tmp,path)
    except BaseException:
        tmp.unlink(missing_ok=True);raise
    return path

def atomic_write_text(path,text:str,*,mode:int=0o644):return atomic_write_bytes(path,text.encode(),mode=mode)

def require_data_path(path):
    root=ensure_storage();resolved=Path(path).resolve()
    if not resolved.is_relative_to(root):raise RuntimeError(f'Persistent experiment path outside Test container: {resolved}')
    return resolved

def project_data(project):
    p=ensure_storage()/'work'/project;p.mkdir(parents=True,exist_ok=True);return p

def new_run(project,prefix):
    p=project_data(project)/(prefix+'-'+uuid.uuid4().hex[:8]);p.mkdir()
    bytecode=p/'runtime/cache/python';bytecode.mkdir(parents=True)
    sys.pycache_prefix=str(bytecode)
    os.environ['PYTHONPYCACHEPREFIX']=str(bytecode)
    atomic_write_text(p/'storage-binding.json',json.dumps({'run_id':p.name,'data_path':str(p),
        'physical_backing_file':str(IMAGE),'storage_uuid':STORAGE_UUID,'system_disk_fallback':False,
        'runtime_directory':str(p/'runtime')},indent=2))
    return p

def ipc_directory(run_id):
    p=Path('/run/user')/str(os.getuid())/'isaac-ipc'/run_id
    p.mkdir(mode=0o700,parents=True,exist_ok=True);p.chmod(0o700)
    if mount_info(p)['fstype']!='tmpfs':raise RuntimeError('IPC directory must use tmpfs')
    return p

# ---- Shared reproducible caches and assets (user rule 2026-11-02; see work/STORAGE_AND_REPORTING_GUIDE.md)
# Kit/RTX/CUDA caches are host-side, reproducible and never mounted into a model CLI. One copy per
# (driver, GPU) replaces the ~1.4 GiB per-run copy. Set ISAAC_SHARED_CACHE=0 to keep per-run caches.
SHARED_CACHE_DIRS=('cache/ov','cache/cuda','cache/optix','cache/gl','cache/curobo','cache/xdg/warp',
                   'kit/cache','data/ov/exts','kit/data/Kit/Isaac-Sim/5.1/exts/3')

def shared_cache_key():
    try:
        q=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version,name','--format=csv,noheader'],text=True)
        driver,gpu=[x.strip() for x in q.splitlines()[0].split(',',1)]
    except Exception:
        driver,gpu='unknown','unknown'
    return 'driver-'+driver+'-'+''.join(c if c.isalnum() else '-' for c in gpu).strip('-')

def bind_shared_caches(runtime_directory):
    """Point this run's reproducible cache directories at the shared store via symlinks (ext4)."""
    runtime_directory=Path(runtime_directory)
    if os.environ.get('ISAAC_SHARED_CACHE','1')=='0':return None
    root=ensure_storage()/'shared-cache'/shared_cache_key()
    links={}
    for rel in SHARED_CACHE_DIRS:
        target=root/rel;target.mkdir(parents=True,exist_ok=True)
        link=runtime_directory/rel;link.parent.mkdir(parents=True,exist_ok=True)
        if link.is_symlink():
            if link.resolve()!=target.resolve():raise RuntimeError(f'cache link points elsewhere: {link}')
        elif link.exists():
            if any(link.iterdir()):continue          # pre-existing private cache stays private
            link.rmdir();link.symlink_to(target,target_is_directory=True)
        else:link.symlink_to(target,target_is_directory=True)
        links[rel]=str(target)
    atomic_write_text(runtime_directory/'shared-cache-binding.json',json.dumps(
        {'shared_cache_root':str(root),'links':links,'reproducible_only':True,
         'visible_to_model_cli':False},indent=2))
    return links

def shared_asset(source):
    """Hash-pinned read-only copy of a vendor/robot asset; callers hard-link it into each run."""
    source=Path(source).resolve();h=hashlib.sha256(source.read_bytes()).hexdigest()
    target=ensure_storage()/'shared-assets'/'sha256'/h/source.name
    if not target.exists():
        target.parent.mkdir(parents=True,exist_ok=True)
        raw=source.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=h:raise RuntimeError('shared asset read mismatch')
        atomic_write_bytes(target,raw,mode=0o444)
    elif hashlib.sha256(target.read_bytes()).hexdigest()!=h:raise RuntimeError(f'shared asset corrupted: {target}')
    return target

def link_shared_asset(source,dest):
    """Place a run-local path for a shared asset (hard link, same inode, mode 0444)."""
    dest=Path(dest)
    if dest.exists():return dest
    os.link(shared_asset(source),dest);return dest

class FrameDeduper:
    """Write-time rule: per stream, store the first KEEP identical frames, then only log references."""
    KEEP=10
    def __init__(self,log_path):
        self.seen={};self.log=Path(log_path)
    def should_write(self,stream,payload:bytes,index):
        h=hashlib.sha256(payload).hexdigest();key=(stream,h)
        n=self.seen.get(key,0);self.seen[key]=n+1
        if n<self.KEEP:return True
        with self.log.open('a') as f:f.write(json.dumps({'stream':stream,'index':index,'sha256':h,'occurrence':n+1})+'\n')
        return False

if __name__=='__main__':print(ensure_storage())
