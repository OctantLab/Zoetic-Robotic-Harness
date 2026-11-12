"""Host-only private-marker test (v0.4.9, hand-off item A3).

Claim under test: PhysX contact reports, drive/force diagnostics, the layout-stability diagnostic, the per-step physics
record and the offline evaluation stay in host-private files and never reach anything a policy can see.

With `--private-marker-test` (modes without a policy model only) every row those channels produce carries one unique
marker string, in memory and on disk. The run then checks two things:
  1. boundary: every tool result returned by TaskTools.invoke is serialised and searched for the marker;
  2. files: everything under public/ (the folder mounted into the policy CLI), action-results/ and receipts/ is searched.
A positive control counts the marker in the private files, so "not found" cannot come from the marker never being written.

What this does not prove: a number copied out of a private row into a new object loses the marker. That route is covered
only by reading the code (which modules touch `drive_diagnostics`, contact views and the reward manager).
"""
import gzip
import json
import uuid
from pathlib import Path

STATE = {'marker': None, 'tagged': {}, 'boundary_checked': 0, 'boundary_hits': []}
#: Folders whose content a policy can read, or that hold what was returned to it.
VISIBLE = ('public', 'action-results', 'receipts')
PRIVATE = ('private-drive-diagnostics', 'private-physics.jsonl.gz', 'private-offline-evaluation.json', 'layout-stability-diagnostic.json')


def enable(run):
    STATE.update(marker='ZPM' + uuid.uuid4().hex, tagged={}, boundary_checked=0, boundary_hits=[])
    (Path(run) / 'private-marker-test.json').write_text(json.dumps({'marker': STATE['marker'], 'visible_scanned': VISIBLE, 'private_control': PRIVATE}, indent=1))
    return STATE['marker']


def tag(row, channel):
    """Add the marker to a private row (dict). No effect unless the test is enabled."""
    if STATE['marker'] and isinstance(row, dict):
        row['private_marker'] = f"{STATE['marker']}:{channel}"; STATE['tagged'][channel] = STATE['tagged'].get(channel, 0) + 1
    return row


def check_result(name, result):
    """Boundary check for one tool result."""
    if not STATE['marker']: return
    STATE['boundary_checked'] += 1
    try: text = json.dumps(result, default=str)
    except Exception: text = repr(result)
    if STATE['marker'] in text: STATE['boundary_hits'].append({'tool': name, 'at': STATE['boundary_checked']})


def wrap(tools):
    original = tools.invoke

    def checked(name, arguments):
        result = original(name, arguments); check_result(name, result); return result
    tools.invoke = checked
    return tools


def _contains(path, needle):
    try:
        data = gzip.open(path, 'rb').read() if path.suffix == '.gz' else path.read_bytes()
    except Exception as exc:
        return None, f'{type(exc).__name__}'
    if path.suffix == '.npz':                      # arrays are stored deflated inside the archive
        import zipfile
        try:
            with zipfile.ZipFile(path) as archive: data = b''.join(archive.read(n) for n in archive.namelist())
        except Exception as exc: return None, f'{type(exc).__name__}'
    return needle in data, None


def scan(run):
    run = Path(run); marker = STATE['marker']
    if not marker: return {'enabled': False}
    needle = marker.encode(); hits = []; unreadable = []; scanned = 0
    for top in VISIBLE:
        base = run / top
        for path in (sorted(p for p in base.rglob('*') if p.is_file()) if base.is_dir() else []):
            found, error = _contains(path, needle); scanned += 1
            if error: unreadable.append({'path': str(path.relative_to(run)), 'error': error})
            elif found: hits.append(str(path.relative_to(run)))
    control = {}
    for name in PRIVATE:
        base = run / name; files = sorted(p for p in base.rglob('*') if p.is_file()) if base.is_dir() else ([base] if base.is_file() else [])
        control[name] = sum(bool(_contains(p, needle)[0]) for p in files)
    passed = not hits and not STATE['boundary_hits'] and not unreadable and bool(STATE['tagged']) and any(control.values()) and STATE['boundary_checked'] > 0
    return {'enabled': True, 'passed': passed, 'visible_files_scanned': scanned, 'visible_files_with_marker': hits, 'visible_files_unreadable': unreadable,
            'tool_results_checked': STATE['boundary_checked'], 'tool_results_with_marker': STATE['boundary_hits'],
            'rows_tagged_by_channel': dict(STATE['tagged']), 'private_files_with_marker': control,
            'limits': 'a value copied out of a private row into a new object would not carry the marker; see private_marker.py'}
