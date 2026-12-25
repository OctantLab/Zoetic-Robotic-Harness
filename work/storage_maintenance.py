"""Storage maintenance for finished Isaac experiment records (user-authorized 2026-11-02).

Phases (each writes a JSONL manifest under Test/_storage-audit/<tag>/ before deleting):
  caches     remove reproducible Kit/RTX/CUDA/pip caches of runs without live process references
  lfs        remove ora-runtime LFS cache objects whose bytes equal a checked-out asset
  frames     identical frames per stream: keep the first KEEP_IDENTICAL (10) occurrences, delete the rest
  convert    PNG -> lossless WebP; depth .npy/.npz -> LZMA NPZ (key 'depth'); bit-exact verification
  hardlink   identical robot/scene asset copies inside the ext4 container -> hard links, read-only
  pack       legacy-outputs (exFAT, 512 KiB clusters): small deep files -> one ZIP + index per unit
  finalize-run RUN_DIR  apply caches/frames/convert to one exited run (call after every run)

Run with the RoboDojo env python (numpy + Pillow with WebP):
  ora-runtime/robodojo-runtime/env/bin/python work/storage_maintenance.py <phase> [--dry-run]
Depth arrays are never deleted here except identical duplicates and verified lossless re-encodes;
removing unique depth needs an explicit user command (AGENTS.md, 2026-11-02).
"""
from __future__ import annotations
import argparse, collections, concurrent.futures as cf, hashlib, io, json, os, re, shutil, sys, time, uuid, zipfile
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORAGE_MOUNT = Path(os.environ.get("ZRH_STORAGE_MOUNT", f"/run/media/{Path.home().name}/STORAGE"))
STORAGE = STORAGE_MOUNT / "Issac Sim Storage"
LEGACY = STORAGE / 'Test/legacy-outputs'
CONTAINER = ROOT / '.isaac-test-data'
ORA_RUNTIME = STORAGE / 'Robotics/ora-runtime'
AUDIT = STORAGE / 'Test/_storage-audit'
KEEP_IDENTICAL = 10
EXFAT_CLUSTER = 512 * 1024
PACK_MAX_BYTES = 1 << 20
WORKERS = max(4, (os.cpu_count() or 8) - 4)

CACHE_CHILDREN = {'ov', 'cuda', 'xdg', 'nv_shadercache', 'DerivedDataCache', 'shadercache', 'optix', 'gl',
                  'python', 'warp', 'curobo', 'torchinductor', 'triton', 'numba', 'ogn_generated', 'texturecache',
                  'torch', 'hf', 'pip'}
# Frames: periodic sensor/video/capture samples. Audit blobs, deliveries and truth logs are not frames.
FRAME_RE = re.compile(r'(/sensor_packets/observation-\d+/|\.evidence/\d+\.|/observations/[^/]*observation-\d+/'
                      r'|/motion-frames/|/execution-capture/frames/|/frames/\d+)')
NOT_FRAME_RE = re.compile(r'/(audit|native-audit)/|/delivery/|/private_truth/')
ASSET_CONTEXT_RE = re.compile(r'/(assets?|Material|materials|textures?|robot|meshes|design|scene-assets)/', re.I)


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


class Manifest:
    def __init__(self, tag, phase):
        self.dir = AUDIT / tag / phase
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f'manifest-{time.strftime("%Y%m%dT%H%M%S")}.jsonl'
        self.f = self.path.open('a')
        self.totals = collections.Counter()

    def write(self, **row):
        self.f.write(json.dumps(row, ensure_ascii=False) + '\n')
        self.f.flush()
        os.fsync(self.f.fileno())

    def close(self, **summary):
        self.f.close()
        summary.update(finished=now(), totals=dict(self.totals), manifest=str(self.path))
        atomic_write_text(self.dir / (self.path.stem + '.summary.json'), json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
        return summary


def unique_tmp(path):
    """Fresh sibling name: the fuse2fs 1.47.2 container mount ignores O_TRUNC (observed 2026-11-02), so a
    stale tmp or an existing target must never be reopened with 'w' and rewritten in place."""
    path = str(path)
    return os.path.join(os.path.dirname(path), '.' + os.path.basename(path) + '.' + uuid.uuid4().hex[:8] + '.tmp')


def write_new(tmp, data):
    with open(tmp, 'xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def atomic_write_text(path, text):
    tmp = unique_tmp(path)
    try:
        write_new(tmp, text.encode())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def sha256_file(p, block=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(block), b''):
            h.update(b)
    return h.hexdigest()


def own_process_chain():
    """This process and its ancestors (the shells and launchers that started it)."""
    chain = set(); pid = os.getpid()
    while pid > 1 and pid not in chain:
        chain.add(pid)
        try:
            pid = int((Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return chain


def live_references():
    """Every path referenced by any process (cwd, open fds, mapped files, cmdline).

    The command lines of this process and of the processes that started it are left out: naming a run as the
    argument of this tool is not a use of the run (a run given by absolute path used to be refused for that reason
    alone). Their working directory, open files and mapped files are still checked like everyone else's.
    """
    refs = []
    own = own_process_chain()
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if int(proc.name) not in own:
                refs.append((proc / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace'))
            refs.append((proc / 'maps').read_text(errors='replace'))
            for link in [proc / 'cwd', *(proc / 'fd').iterdir()]:
                try:
                    refs.append(os.readlink(link))
                except OSError:
                    pass
        except (PermissionError, FileNotFoundError, ProcessLookupError, NotADirectoryError):
            continue
    return '\n'.join(refs)


def referenced(path, refs):
    return str(path) in refs


def require_container():
    sys.path.insert(0, str(ROOT / 'work'))
    from isaac_storage import ensure_storage
    return ensure_storage(min_free_gib=0)


def load_inventory(tsv):
    """Rows of size, path from the 2026-11-02 survey (inventory.py output)."""
    for line in open(tsv):
        s, _a, _e, p = line.rstrip('\n').split('\t', 3)
        yield int(s), p


def walk_files(root):
    stack = [str(root)]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    if e.name.startswith('private-cli-home') or e.is_symlink():
                        continue
                    if e.is_dir(follow_symlinks=False):
                        stack.append(e.path)
                    elif e.is_file(follow_symlinks=False):
                        yield e.stat(follow_symlinks=False).st_size, e.path
        except OSError:
            continue


def experiment_roots():
    return [LEGACY, CONTAINER / 'work', CONTAINER / 'ORA-outputs']


# ---------------------------------------------------------------- caches
def is_cache_dir(d: Path):
    if d.name == 'cache':
        try:
            kids = {k.name for k in d.iterdir()}
        except OSError:
            return False
        return bool(kids & CACHE_CHILDREN)
    return d.name == 'exts' and d.parent.name == 'ov' and d.parent.parent.name == 'data'


def find_cache_dirs(roots):
    out = []
    stack = [Path(r) for r in roots]
    while stack:
        d = stack.pop()
        try:
            kids = [k for k in d.iterdir() if not k.name.startswith('private-cli-home') and k.is_dir() and not k.is_symlink()]
        except OSError:
            continue
        for k in kids:
            (out if is_cache_dir(k) else stack).append(k)
    return out


def dir_stats(d):
    n = b = 0
    for s, _ in walk_files(d):
        n += 1
        b += s
    return n, b


def cache_dirs_from_inventory(tsvs, roots):
    """Candidate cache dirs from survey paths (fast); each is re-checked on disk by is_cache_dir."""
    roots = tuple(str(r) + '/' for r in roots)
    found = set()
    pat = re.compile(r'^(.*?/cache)/(?:' + '|'.join(map(re.escape, CACHE_CHILDREN)) + r')/|^(.*?/data/ov/exts)/')
    for tsv in tsvs:
        for _s, p in load_inventory(tsv):
            if p.startswith(roots):
                mm = pat.match(p)
                if mm:
                    found.add(mm.group(1) or mm.group(2))
    # drop nested candidates (a parent cache dir covers them)
    out = []
    for d in sorted(found):
        if out and d.startswith(out[-1] + '/'):
            continue
        out.append(d)
    return [Path(d) for d in out if Path(d).is_dir() and not Path(d).is_symlink() and is_cache_dir(Path(d))]


def phase_caches(args, roots=None):
    roots = roots or experiment_roots()
    m = Manifest(args.tag, 'caches')
    refs = live_references()
    inv = getattr(args, 'inventory', None)
    dirs = cache_dirs_from_inventory(inv, roots) if inv and roots == experiment_roots() else find_cache_dirs(roots)
    for d in dirs:
        if referenced(d.parent, refs):
            m.write(path=str(d), action='skipped_live_reference')
            continue
        n, b = dir_stats(d)
        m.write(path=str(d), files=n, bytes=b, action='dry_run' if args.dry_run else 'removed', at=now())
        if not args.dry_run:
            shutil.rmtree(d)
        m.totals['dirs'] += 1
        m.totals['files'] += n
        m.totals['bytes'] += b
    return m.close(phase='caches', roots=[str(r) for r in roots], dry_run=args.dry_run)


# ---------------------------------------------------------------- lfs
def phase_lfs(args):
    m = Manifest(args.tag, 'lfs')
    assets = ORA_RUNTIME / 'robodojo-runtime/assets'
    lfs = assets / '.asset-lfs-cache/lfs/objects'
    by_size = collections.defaultdict(list)
    for s, p in walk_files(assets / 'Assets'):
        by_size[s].append(p)
    memo = {}
    for s, obj in walk_files(lfs):
        oid = Path(obj).name
        match = None
        for cand in by_size.get(s, ()):
            if cand not in memo:
                memo[cand] = sha256_file(cand)
            if memo[cand] == oid:
                match = cand
                break
        if not match:
            m.write(object=obj, action='kept_no_checked_out_copy')
            m.totals['kept'] += 1
            continue
        if sha256_file(obj) != oid:
            m.write(object=obj, action='kept_object_hash_mismatch')
            continue
        m.write(object=obj, oid=oid, bytes=s, checked_out_copy=match, action='dry_run' if args.dry_run else 'removed')
        if not args.dry_run:
            os.remove(obj)
        m.totals['removed'] += 1
        m.totals['bytes'] += s
    return m.close(phase='lfs', dry_run=args.dry_run,
                   note='Objects are reproducible from the asset repository; the checked-out copy is byte-identical.')


# ---------------------------------------------------------------- frames
def natural_key(p):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', p)]


def stream_key(p):
    """Mask only frame indexes (basename, observation-N, numbered frame dirs), never run/seed ids."""
    head, base = p.rsplit('/', 1)
    head = re.sub(r'observation-\d+', 'observation-#', head)
    head = re.sub(r'/\d+(?=/|$)', '/#', head)
    return head + '/' + re.sub(r'\d+', '#', base, count=1)


@lru_cache(maxsize=4096)
def _declared_attachments(record_dir):
    """A camera file named by a hash-bearing observation contract must keep its exact bytes."""
    names = set()
    for filename in ('packet.json', 'observation.json'):
        record = record_dir / filename
        if not record.is_file():
            continue
        with record.open() as stream:
            data = json.load(stream)
        cameras = data.get('cameras') if isinstance(data, dict) else None
        if not isinstance(cameras, dict):
            continue
        for camera, info in cameras.items():
            files = info.get('files') if isinstance(info, dict) else None
            if not isinstance(files, dict):
                # ZRH v2 cameras bind their native bytes with these public paths.
                if isinstance(info, dict):
                    for key in ('rgb_path', 'depth_path', 'calibration_path'):
                        if isinstance(info.get(key), str):
                            ref = Path(info[key])
                            if ref.parent.name == camera and ref.parent.parent.name == record_dir.name:
                                names.add((camera, ref.name))
                continue
            for entry in files.values():
                if not isinstance(entry, dict) or not entry.get('sha256'):
                    continue
                ref = Path(entry['path'])
                if ref.parent.name == camera:
                    names.add((camera, ref.name))
    return names


def declared_attachment(p):
    path = Path(p)
    if path.parent.name not in ('head', 'left_wrist', 'right_wrist'):
        return False
    return (path.parent.name, path.name) in _declared_attachments(path.parent.parent)


def is_frame(p):
    # The v0.6.1 motion recorder stores indexed multi-camera archives and recovery journals here.
    if '/motion-frames/' in p and Path(p).name.startswith(('chunk-', '.chunk-')):
        return False
    return bool(FRAME_RE.search(p)) and not NOT_FRAME_RE.search(p) and not declared_attachment(p)


def _hash_job(p):
    try:
        return p, sha256_file(p)
    except OSError:
        return p, None


def dedup_frames(files, m, dry_run):
    """files: iterable of (size, path). Groups by stream+size, then content hash."""
    groups = collections.defaultdict(list)
    for s, p in files:
        if is_frame(p):
            groups[(stream_key(p), s)].append(p)
    todo = [ps for ps in groups.values() if len(ps) > KEEP_IDENTICAL]
    paths = [p for ps in todo for p in ps]
    hashes = {}
    with cf.ThreadPoolExecutor(16) as ex:
        for p, h in ex.map(_hash_job, paths, chunksize=64):
            hashes[p] = h
    for ps in todo:
        by_hash = collections.defaultdict(list)
        for p in ps:
            if hashes.get(p):
                by_hash[hashes[p]].append(p)
        for h, same in by_hash.items():
            if len(same) <= KEEP_IDENTICAL:
                continue
            same.sort(key=natural_key)
            keep = same[:KEEP_IDENTICAL]
            for p in same[KEEP_IDENTICAL:]:
                # Re-verify right before deletion; a kept copy must still match.
                if sha256_file(p) != h or sha256_file(keep[0]) != h:
                    m.write(path=p, action='kept_hash_changed')
                    continue
                size = os.path.getsize(p)
                m.write(path=p, sha256=h, bytes=size, identical_to=keep[0], kept_copies=len(keep),
                        occurrences=len(same), action='dry_run' if dry_run else 'removed')
                if not dry_run:
                    os.remove(p)
                m.totals['removed'] += 1
                m.totals['bytes'] += size


def phase_frames(args, files=None):
    m = Manifest(args.tag, 'frames')
    if files is None:
        files = []
        for tsv in args.inventory:
            files.extend(load_inventory(tsv))
        roots = tuple(str(r) + '/' for r in experiment_roots())
        files = [(s, p) for s, p in files if p.startswith(roots) and os.path.exists(p)]
    dedup_frames(files, m, args.dry_run)
    return m.close(phase='frames', keep_identical=KEEP_IDENTICAL, dry_run=args.dry_run,
                   rule='per stream (path with digits masked), identical bytes: keep first 10 by natural order')


# ---------------------------------------------------------------- convert
def _png_job(p, dry_run):
    import numpy as np
    from PIL import Image
    try:
        src_sha = sha256_file(p)
        im = Image.open(p)
        im.load()
        if im.mode not in ('RGB', 'RGBA', 'L', 'LA'):
            return dict(path=p, action='kept_unsupported_mode', mode=im.mode)
        if getattr(im, 'n_frames', 1) != 1:
            return dict(path=p, action='kept_animated')
        a = np.asarray(im)
        out = p[:-4] + '.webp'
        if os.path.exists(out):
            return dict(path=p, action='kept_target_exists')
        buf = io.BytesIO()
        im.save(buf, 'WEBP', lossless=True, method=4, quality=100, exact=True)
        back = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert(im.mode))
        if back.shape != a.shape or not np.array_equal(back, a):
            return dict(path=p, action='kept_not_bit_exact')
        row = dict(path=p, new_path=out, mode=im.mode, shape=list(a.shape), old_sha256=src_sha,
                   pixel_sha256=hashlib.sha256(a.tobytes()).hexdigest(), old_bytes=os.path.getsize(p),
                   new_bytes=buf.tell(), new_sha256=hashlib.sha256(buf.getvalue()).hexdigest())
        if dry_run:
            row['action'] = 'dry_run'
            return row
        tmp = unique_tmp(out)
        write_new(tmp, buf.getvalue())
        if sha256_file(tmp) != row['new_sha256']:
            os.remove(tmp)
            return dict(path=p, action='kept_write_verify_failed')
        os.replace(tmp, out)
        os.remove(p)
        row['action'] = 'converted'
        return row
    except Exception as e:  # keep original on any failure
        return dict(path=p, action='kept_error', error=repr(e))


def _npz_arrays(p):
    import numpy as np
    if p.endswith('.npy'):
        return {'depth': np.load(p, allow_pickle=False)}
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _depth_job(p, dry_run):
    import numpy as np
    try:
        if p.endswith('.npz'):
            with zipfile.ZipFile(p) as z:
                if all(i.compress_type == zipfile.ZIP_LZMA for i in z.infolist()):
                    return dict(path=p, action='kept_already_lzma')
        arrays = _npz_arrays(p)
        if p.endswith('.npz') and 'depth' not in arrays and 'depth' not in Path(p).name:
            return dict(path=p, action='kept_not_depth')
        out = p[:-4] + '.npz'
        if p.endswith('.npy') and os.path.exists(out):
            return dict(path=p, action='kept_target_exists')
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w', zipfile.ZIP_LZMA) as z:
            for k, a in arrays.items():
                t = io.BytesIO()
                np.save(t, a, allow_pickle=False)
                z.writestr(k + '.npy', t.getvalue())
        back = _npz_arrays_from_bytes(buf.getvalue())
        for k, a in arrays.items():
            b = back.get(k)
            if b is None or b.dtype != a.dtype or b.shape != a.shape or b.tobytes() != a.tobytes():
                return dict(path=p, action='kept_not_bit_exact')
        row = dict(path=p, new_path=out, old_sha256=sha256_file(p), old_bytes=os.path.getsize(p),
                   new_bytes=len(buf.getvalue()), new_sha256=hashlib.sha256(buf.getvalue()).hexdigest(),
                   arrays={k: dict(dtype=str(a.dtype), shape=list(a.shape),
                                   sha256=hashlib.sha256(a.tobytes()).hexdigest()) for k, a in arrays.items()})
        if row['new_bytes'] >= row['old_bytes'] and p.endswith('.npz'):
            return dict(path=p, action='kept_no_gain')
        if dry_run:
            row['action'] = 'dry_run'
            return row
        tmp = unique_tmp(out)
        write_new(tmp, buf.getvalue())
        if sha256_file(tmp) != row['new_sha256']:
            os.remove(tmp)
            return dict(path=p, action='kept_write_verify_failed')
        os.replace(tmp, out)
        if out != p:
            os.remove(p)
        row['action'] = 'converted'
        return row
    except Exception as e:
        return dict(path=p, action='kept_error', error=repr(e))


def _npz_arrays_from_bytes(b):
    import numpy as np
    with np.load(io.BytesIO(b), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def is_depth(p):
    n = Path(p).name
    if '/kit-runtime/' in p or '/runtime/' in p:
        return False
    if n.endswith('.npy'):
        return 'depth' in n
    return n.endswith('.npz') and ('depth' in n or n in ('fixed.npz', 'wrist.npz') or re.match(r'.*(head|wrist|fixed).*\.npz$', n))


def is_evidence_png(p):
    return p.endswith('.png') and not ASSET_CONTEXT_RE.search(p) and '/kit-runtime/' not in p \
        and '/runtime/' not in p and '/.asset-lfs-cache/' not in p


def convert(files, m, dry_run):
    pngs = [p for s, p in files if is_evidence_png(p) and not declared_attachment(p)]
    depths = [p for s, p in files if is_depth(p) and not declared_attachment(p)]
    with cf.ProcessPoolExecutor(WORKERS) as ex:
        for job, items in ((_png_job, pngs), (_depth_job, depths)):
            for row in ex.map(job, items, [dry_run] * len(items), chunksize=8):
                m.write(**row)
                m.totals[f"{job.__name__}:{row['action']}"] += 1
                if row['action'] in ('converted', 'dry_run'):
                    m.totals['old_bytes'] += row['old_bytes']
                    m.totals['new_bytes'] += row['new_bytes']


def phase_convert(args, files=None):
    m = Manifest(args.tag, 'convert')
    if files is None:
        files = []
        for tsv in args.inventory:
            files.extend(load_inventory(tsv))
        roots = tuple(str(r) + '/' for r in experiment_roots())
        files = [(s, p) for s, p in files if p.startswith(roots) and os.path.exists(p)]
    convert(files, m, args.dry_run)
    return m.close(phase='convert', dry_run=args.dry_run,
                   png='lossless WebP (method 4, exact), decoded pixels equal source',
                   depth="LZMA NPZ; np.load(path)['depth'] works; dtype/shape/bytes equal source")


# ---------------------------------------------------------------- hardlink
ASSET_EXT = ('.stl', '.obj', '.dae', '.urdf', '.usd', '.usda', '.usdc', '.mtl', '.ply', '.glb')


def phase_hardlink(args):
    require_container()
    m = Manifest(args.tag, 'hardlink')
    groups = collections.defaultdict(list)
    prefix = str(CONTAINER / 'work') + '/'
    source = ((s, p) for tsv in args.inventory for s, p in load_inventory(tsv) if p.startswith(prefix)) \
        if args.inventory else walk_files(CONTAINER / 'work')
    for s, p in source:
        if not os.path.isfile(p) or os.path.islink(p):
            continue
        if p.lower().endswith(ASSET_EXT) and s > 0 and '/runtime/' not in p:
            groups[s].append(p)
    for s, ps in groups.items():
        if len(ps) < 2:
            continue
        by_hash = collections.defaultdict(list)
        for p in ps:
            by_hash[sha256_file(p)].append(p)
        for h, same in by_hash.items():
            if len(same) < 2:
                continue
            same.sort(key=natural_key)
            master = same[0]
            os.chmod(master, 0o444)
            ino = os.stat(master).st_ino
            for p in same[1:]:
                if os.stat(p).st_ino == ino:
                    continue
                m.write(path=p, sha256=h, bytes=s, linked_to=master, action='dry_run' if args.dry_run else 'hardlinked')
                if not args.dry_run:
                    tmp = p + '.hardlink-tmp'
                    os.link(master, tmp)
                    os.replace(tmp, p)
                m.totals['links'] += 1
                m.totals['bytes'] += s
    return m.close(phase='hardlink', dry_run=args.dry_run, note='byte-identical robot/scene assets share one inode, mode 0444')


# ---------------------------------------------------------------- pack
PACK_SKIP_RE = re.compile(r'(\.(html?|md|mp4|mkv|zip|tar|zst|xz)$|/delivery/|/README|/REPORT|_packed-smallfiles)', re.I)
STORED_EXT = ('.jpg', '.jpeg', '.webp', '.png', '.npz', '.gz', '.zst', '.xz', '.zip', '.mp4')


def pack_unit(unit: Path, m, dry_run):
    files = []
    for s, p in walk_files(unit):
        rel = os.path.relpath(p, unit)
        if s >= PACK_MAX_BYTES or rel.count('/') < 2 or PACK_SKIP_RE.search('/' + rel):
            continue
        files.append((rel, p, s))
    if len(files) < 2:
        return
    files.sort(key=lambda x: natural_key(x[0]))
    zpath = unit / '_packed-smallfiles.zip'
    if zpath.exists():
        m.write(unit=str(unit), action='kept_pack_exists')
        return
    index = []
    logical = sum(s for _, _, s in files)
    alloc = sum(max(EXFAT_CLUSTER, -(-s // EXFAT_CLUSTER) * EXFAT_CLUSTER) for _, _, s in files)
    if dry_run:
        m.write(unit=str(unit), members=len(files), logical_bytes=logical, allocated_bytes=alloc, action='dry_run')
        m.totals['members'] += len(files)
        m.totals['allocated_bytes'] += alloc
        return
    tmp = unique_tmp(zpath)
    with open(tmp, 'xb') as zf, zipfile.ZipFile(zf, 'w', allowZip64=True) as z:
        for rel, p, s in files:
            data = Path(p).read_bytes()
            ct = zipfile.ZIP_STORED if p.lower().endswith(STORED_EXT) else zipfile.ZIP_DEFLATED
            z.writestr(zipfile.ZipInfo.from_file(p, rel), data, compress_type=ct)
            index.append(dict(path=rel, bytes=s, sha256=hashlib.sha256(data).hexdigest()))
    with open(tmp, 'rb+') as f:
        os.fsync(f.fileno())
    # Verify every member against the source before any deletion.
    with zipfile.ZipFile(tmp) as z:
        for row in index:
            if hashlib.sha256(z.read(row['path'])).hexdigest() != row['sha256']:
                os.remove(tmp)
                m.write(unit=str(unit), action='kept_verify_failed', member=row['path'])
                return
    os.replace(tmp, zpath)
    idx = unit / '_packed-smallfiles.index.json'
    atomic_write_text(idx, json.dumps(dict(created=now(), archive=zpath.name, members=index,
                                           note='Members were deleted from disk after sha256 verification; read with zipfile.'),
                                      ensure_ascii=False) + '\n')
    for rel, p, s in files:
        os.remove(p)
    for d in sorted({os.path.dirname(p) for _, p, _ in files}, key=len, reverse=True):
        try:
            os.removedirs(d)
        except OSError:
            pass
    zbytes = zpath.stat().st_size
    m.write(unit=str(unit), archive=str(zpath), members=len(files), logical_bytes=logical,
            allocated_bytes_before=alloc, archive_bytes=zbytes, action='packed')
    m.totals['members'] += len(files)
    m.totals['allocated_bytes_before'] += alloc
    m.totals['archive_bytes'] += zbytes


def pack_units():
    for top in sorted(LEGACY.iterdir()):
        if not top.is_dir():
            continue
        kids = [k for k in top.iterdir() if k.is_dir()]
        yield from (kids if kids else [top])


def phase_pack(args):
    m = Manifest(args.tag, 'pack')
    for unit in pack_units():
        pack_unit(unit, m, args.dry_run)
    return m.close(phase='pack', dry_run=args.dry_run, threshold_bytes=PACK_MAX_BYTES,
                   rule='files < 1 MiB at depth >= 3 under each legacy-outputs/<run>/<child>; reports/videos/delivery stay')


# ---------------------------------------------------------------- finalize-run
def phase_finalize_run(args):
    run = Path(args.run).resolve()
    refs = live_references()
    if referenced(run, refs):
        raise SystemExit(f'run still referenced by a live process: {run}')
    # Sealed collection evidence is byte-addressed. Re-encoding a referenced file
    # would invalidate the report even when its decoded contents were identical.
    record = run / "record.json"
    protected = set()
    if record.is_file():
        data = json.loads(record.read_bytes())
        if data.get("format_version") == 1 and data.get("report_type") == "任务运行报告":
            protected = {str(run / item["path"]) for item in data["evidence"]}
    out = {'caches': phase_caches(args, roots=[run])}
    files = [(size, path) for size,path in walk_files(run) if path not in protected]
    m = Manifest(args.tag, 'frames')
    dedup_frames(files, m, args.dry_run)
    out['frames'] = m.close(phase='frames', run=str(run), dry_run=args.dry_run)
    files = [(size, path) for size,path in walk_files(run) if path not in protected]
    m = Manifest(args.tag, 'convert')
    convert(files, m, args.dry_run)
    out['convert'] = m.close(phase='convert', run=str(run), dry_run=args.dry_run)
    atomic_write_text(run / 'storage-finalize.json', json.dumps(out, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: v['totals'] for k, v in out.items()}, indent=2))


def resolve_manifests(path, tag=None):
    """Which manifests a lookup reads, in order: (description, {'frames': [...], 'convert': [...]}).

    v0.4.46 (Codex review 2026-11-17, item 13): the lookup read the batch of 2026-11-02 only and the command line could not
    name another, so a file converted by a later finalize-run (all of them since) came back as "not there, no steps"
    although its replacement and the conversion record existed. Order now: a batch named with --tag; otherwise the
    manifests named in the task run's own storage-finalize.json, then every other batch, newest first."""
    import glob
    phases = ('frames', 'convert')
    if tag:
        return f'batch {tag} (named on the command line)', {ph: sorted(glob.glob(str(AUDIT / tag / ph / 'manifest-*.jsonl'))) for ph in phases}
    own = {ph: [] for ph in phases}; d = Path(path).parent; record = None
    while d != d.parent:
        if (d / 'storage-finalize.json').is_file(): record = d / 'storage-finalize.json'; break
        d = d.parent
    if record is not None:
        try: data = json.loads(record.read_text())
        except (OSError, ValueError): data = {}
        for ph in phases:
            name = (data.get(ph) or {}).get('manifest') if isinstance(data.get(ph), dict) else None
            if name and os.path.exists(name): own[ph].append(name)
    rest = {ph: [f for f in sorted(glob.glob(str(AUDIT / '*' / ph / 'manifest-*.jsonl')), key=lambda f: os.path.basename(f), reverse=True) if f not in own[ph]] for ph in phases}
    where = (f'the archive record of the task run ({record}), then every other batch, newest first' if record is not None and any(own.values())
             else 'every batch, newest first (no archive record of a task run above this path)')
    return where, {ph: own[ph] + rest[ph] for ph in phases}


def resolve(path, tag=None):
    """Where an old path's content lives now: frame dedup -> lossless convert -> small-file ZIP."""
    member = Path(path)
    archive = member.parent
    if archive.parent.name == 'motion-frames' and archive.match('chunk-*.zip'):
        step = dict(step='packed', archive=str(archive), member=member.name, archive_exists=archive.is_file(),
                    member_in_archive=False)
        if archive.is_file():
            try:
                with zipfile.ZipFile(archive) as z:
                    timeline = json.loads(z.read('timeline.json'))
                    rel = str(Path('motion-frames') / archive.name / member.name)
                    expected = next(row['frame_hashes'][camera] for row in timeline
                                    for camera, ref in row['paths'].items() if ref == rel)
                    actual = hashlib.sha256(z.read(member.name)).hexdigest()
                    step.update(member_in_archive=True, sha256=actual, hash_verified=actual == expected)
            except (KeyError, StopIteration, ValueError, OSError, zipfile.BadZipFile) as exc:
                step['error'] = type(exc).__name__
        return dict(query=str(path), exists=False, steps=[step], current=str(path), current_exists=False,
                    readable=bool(step.get('hash_verified')), searched='motion chunk index and member bytes',
                    manifests_read={'frames': 0, 'convert': 0})
    steps = []; where, manifests = resolve_manifests(path, tag); read = {'frames': 0, 'convert': 0}
    def rows(phase, needle):
        for f in manifests[phase]:
            read[phase] += 1
            for line in open(f):
                if needle not in line: continue          # the path is in the line as text; most lines are skipped unparsed
                try: row = json.loads(line)
                except ValueError: continue
                row['_manifest'] = f; yield row
    p = str(path); quoted = lambda text: json.dumps(text, ensure_ascii=False)[1:-1]
    for r in rows('frames', quoted(p)):
        if r.get('path') == p and r.get('action') == 'removed':
            steps.append(dict(step='identical_frame', sha256=r['sha256'], use=r['identical_to'], manifest=r['_manifest']))
            p = r['identical_to']
            break
    for r in rows('convert', quoted(p)):
        if r.get('path') == p and r.get('action') == 'converted':
            steps.append(dict(step='lossless_convert', use=r['new_path'], manifest=r['_manifest'],
                              **{k: r[k] for k in ('sha256', 'new_sha256', 'pixel_sha256', 'numeric_sha256') if k in r}))
            p = r['new_path']
            break
    if not os.path.exists(p):
        d = Path(p).parent
        while d != d.parent and not (d / '_packed-smallfiles.index.json').exists():
            d = d.parent
        idx = d / '_packed-smallfiles.index.json'
        if idx.exists():
            rel = os.path.relpath(p, d)
            if any(m['path'] == rel for m in json.loads(idx.read_text())['members']):
                # v0.4.50 (Codex review of v0.4.49): the index naming a member is not the member being there. The archive
                # is opened and asked; a missing archive or a missing member is said, and the lookup does not succeed.
                archive = d / '_packed-smallfiles.zip'; inside = False
                if archive.is_file():
                    try:
                        with zipfile.ZipFile(archive) as z: inside = rel in z.namelist()
                    except Exception: inside = False
                steps.append(dict(step='packed', archive=str(archive), member=rel, archive_exists=archive.is_file(), member_in_archive=inside))
    readable = os.path.exists(p) or any(s['step'] == 'packed' and s.get('member_in_archive') for s in steps)
    return dict(query=str(path), exists=os.path.exists(str(path)), steps=steps, current=p, current_exists=os.path.exists(p),
                readable=readable, searched=where, manifests_read=read)


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == 'resolve':
        # resolve <path> [--tag BATCH]; exit 1 when neither the path nor a replacement of it exists (v0.4.46)
        named = sys.argv[sys.argv.index('--tag') + 1] if '--tag' in sys.argv[:-1] else None
        found = resolve(sys.argv[2], named)
        print(json.dumps(found, indent=2, ensure_ascii=False))
        if not found['readable']: sys.exit(1)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['caches', 'lfs', 'frames', 'convert', 'hardlink', 'pack', 'finalize-run'])
    ap.add_argument('run', nargs='?')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--tag', default='maintenance-' + time.strftime('%Y%m%d'))
    ap.add_argument('--inventory', nargs='*', default=[])
    args = ap.parse_args()
    if args.phase in ('caches', 'frames', 'convert', 'hardlink', 'finalize-run'):
        require_container()
    fn = {'caches': phase_caches, 'lfs': phase_lfs, 'frames': phase_frames, 'convert': phase_convert,
          'hardlink': phase_hardlink, 'pack': phase_pack, 'finalize-run': phase_finalize_run}[args.phase]
    res = fn(args)
    if res:
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
