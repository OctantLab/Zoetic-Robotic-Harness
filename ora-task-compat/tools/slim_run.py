"""Shrink finished generic runs (harness v0.3).

Tiers
  lossless (default) — nothing is lost:
    * private-cli-audit/ (≈10k small files per run) -> private-cli-audit.tar.zst + file index with sha256, verified, then removed
    * private depth arrays that are byte-identical to the public copy -> hard link to the public file
    * Kit / worker logs -> .zst
    * runtime/ caches of the finished run (rebuildable; storage rule 4) -> removed
  lean — keeps only what is needed to read the experiment: report, videos, text records, the JPEGs the
    model saw, the private physics log. DELETES unique evidence (full depth, lossless RGB, controller traces,
    perception-model requests, the audit archive). Storage rule 3 requires the user's explicit instruction
    for that, so it only runs with --user-approved "<quote and date of the instruction>".

Usage: slim_run.py [--tier lossless|lean] [--apply] [--user-approved TEXT] RUN_DIR...
Without --apply it only reports what would be reclaimed. Writes slim-record.json into each run.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

# Heavy binary evidence only; all text records (calls, action results, receipts, policy-state, history) stay.
LEAN_DELETE = ('private-observations', 'controller', 'model-requests', 'private-cli-audit.tar.zst')
LEAN_DELETE_GLOBS = ('public/observations/*/*/depth*.np*', 'kit-startup*.log*', 'worker.log*')


def size(p):
    p = Path(p)
    if p.is_symlink() or not p.exists(): return 0
    if p.is_file(): return p.stat().st_blocks*512
    return sum(f.stat().st_blocks*512 for f in p.rglob('*') if f.is_file() and not f.is_symlink())


def finished(run):
    try: return json.loads((run/'launch-status.json').read_text()).get('state') in ('exited', 'refused')
    except Exception: return False


def live(run):
    me = os.getpid()
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name) == me: continue
        try:
            if os.readlink(p/'cwd').startswith(str(run)) or f'--run\0{run}\0' in (p/'cmdline').read_text(): return True
        except OSError: pass
    return False


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


def pack_audit(run, apply):
    d = run/'private-cli-audit'; out = run/'private-cli-audit.tar.zst'
    if not d.is_dir(): return 0, None
    before = size(d)
    if not apply: return before, 'would pack'
    files = sorted(f for f in d.rglob('*') if f.is_file())
    index = [{'path': str(f.relative_to(run)), 'bytes': f.stat().st_size, 'sha256': sha(f)} for f in files]
    tmp = out.with_suffix('.partial')
    with open(tmp, 'wb') as sink:
        tar = subprocess.Popen(['tar', '-C', str(run), '-cf', '-', 'private-cli-audit'], stdout=subprocess.PIPE)
        z = subprocess.run(['zstd', '-T4', '--long=27', '-10', '-q', '-c'], stdin=tar.stdout, stdout=sink); tar.wait()
    if tar.returncode or z.returncode: tmp.unlink(missing_ok=True); raise RuntimeError('audit pack failed')
    listed = subprocess.run(f'zstd -dc --long=27 {tmp!s} | tar -tf - | grep -vc "/$"', shell=True, capture_output=True, text=True)
    if listed.returncode or int(listed.stdout.strip() or 0) != len(files): tmp.unlink(missing_ok=True); raise RuntimeError('audit archive verification failed')
    tmp.rename(out)
    (run/'private-cli-audit.index.json').write_text(json.dumps({'archive': out.name, 'archive_sha256': sha(out), 'files': len(index),
        'restore': 'zstd -dc --long=27 private-cli-audit.tar.zst | tar -xf -', 'index': index}))
    shutil.rmtree(d)
    return before - size(out), f'packed {len(files)} files'


def array_key(path):
    """Content key of a depth array (dtype, shape, raw bytes incl. NaN/Inf), independent of the container compression."""
    try:
        import numpy as np
        a = np.load(path, allow_pickle=False); a = a[a.files[0]] if hasattr(a, 'files') else a
        return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()
    except Exception:
        return 'file:' + sha(path)


def dedupe_depth(run, apply):
    """Private depth arrays identical to a public depth array (same dtype, shape and bytes) become hard links to it."""
    saved = 0; n = 0
    pub = {array_key(f): f for f in (run/'public/observations').glob('*/*/depth*.np*')}
    for f in (run/'private-observations').glob('*/*/depth*.np*'):
        if f.stat().st_nlink > 1: continue
        cand = pub.get(array_key(f))
        if cand is None: continue
        saved += f.stat().st_blocks*512; n += 1
        if apply:
            tmp = f.with_name(f.name + '.lnk'); os.link(cand, tmp); os.replace(tmp, f)
    return saved, f'{n} duplicate depth arrays hard-linked to the public copy' if n else None


def compress_logs(run, apply):
    saved = 0; n = 0
    for f in list(run.glob('*.log')) + list(run.glob('*-initialization-stack.txt')):
        if f.stat().st_size < 65536: continue
        before = f.stat().st_blocks*512
        if apply:
            if subprocess.run(['zstd', '-q', '-10', '--rm', str(f)]).returncode: continue
            saved += before - Path(str(f) + '.zst').stat().st_blocks*512
        else: saved += int(before*.85)
        n += 1
    return saved, f'{n} logs compressed' if n else None


def drop_runtime(run, apply):
    d = run/'runtime'
    if not d.is_dir(): return 0, None
    keep = {'shared-cache-binding.json'}; saved = 0
    for p in d.iterdir():
        if p.name in keep or p.is_symlink(): continue
        saved += size(p)
        if apply: shutil.rmtree(p) if p.is_dir() else p.unlink()
    return saved, 'runtime caches removed' if saved else None


def lean(run, apply):
    saved = 0; removed = []
    targets = [run/n for n in LEAN_DELETE] + [f for g in LEAN_DELETE_GLOBS for f in run.glob(g)]
    for p in targets:
        if not p.exists(): continue
        s = size(p); saved += s; removed.append({'path': str(p.relative_to(run)), 'bytes': s})
        if apply: shutil.rmtree(p) if p.is_dir() else p.unlink()
    return saved, removed


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('runs', nargs='+', type=Path)
    ap.add_argument('--tier', choices=('lossless', 'lean'), default='lossless'); ap.add_argument('--apply', action='store_true')
    ap.add_argument('--user-approved'); a = ap.parse_args()
    if a.tier == 'lean' and a.apply and not a.user_approved:
        raise SystemExit('lean tier deletes unique evidence: pass --user-approved "<the user\'s instruction and date>"')
    total = 0
    for run in a.runs:
        run = run.resolve()
        if not finished(run) or live(run): print('skip (not finished or in use)', run); continue
        before = size(run); steps = []
        for fn in (pack_audit, dedupe_depth, compress_logs, drop_runtime):
            try: s, note = fn(run, a.apply)
            except Exception as exc: s, note = 0, f'{fn.__name__} failed: {exc}'
            if note: steps.append({'step': fn.__name__, 'bytes_saved': s, 'note': note})
        lean_removed = None
        if a.tier == 'lean':
            s, lean_removed = lean(run, a.apply); steps.append({'step': 'lean', 'bytes_saved': s, 'removed': len(lean_removed)})
        saved = sum(x['bytes_saved'] for x in steps); total += saved
        if a.apply:
            rec = run/'slim-record.json'; history = json.loads(rec.read_text()) if rec.exists() else []
            history.append({'time': time.time(), 'tier': a.tier, 'bytes_before': before, 'bytes_after': size(run), 'steps': steps,
                            'user_approved': a.user_approved, 'lean_removed': lean_removed,
                            'kept': 'report, review videos + time map, calls, action-results, public history, model-input JPEGs, private physics log, config'})
            rec.write_text(json.dumps(history, indent=1))
        print(f'{"applied" if a.apply else "dry-run"} {a.tier} {run.parent.name}/{run.name}: {before/1e6:.0f} MB -> saves {saved/1e6:.0f} MB', flush=True)
    print(f'TOTAL saved {total/1e9:.2f} GB over {len(a.runs)} runs')


if __name__ == '__main__':
    main()
