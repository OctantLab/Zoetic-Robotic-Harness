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
PRIVATE = ('private-drive-diagnostics', 'private-physics.jsonl.gz', 'private-offline-evaluation.json', 'layout-stability-diagnostic.json', 'private-egg-audit/audit.json', 'private-common-physics/metadata.json', 'private-common-physics/audit.json', 'private-task-instruments/scene.json')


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
    def search(stream):
        tail = b''
        found = False
        while chunk := stream.read(1024 * 1024):
            data = tail + chunk
            found |= needle in data
            tail = data[-(len(needle) - 1):]
        return found  # read through EOF to verify compressed trailers
    try:
        if path.suffix == '.npz':
            import zipfile
            found = False
            with zipfile.ZipFile(path) as archive:
                for name in archive.namelist():
                    with archive.open(name) as stream:
                        found |= search(stream)
            return found, None
        with (gzip.open(path, 'rb') if path.suffix == '.gz' else path.open('rb')) as stream:
            return search(stream), None
    except Exception as exc:
        return None, type(exc).__name__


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
    control = {}; private_errors = []; marked_files = []
    for name in PRIVATE:
        base = run / name; files = sorted(p for p in base.rglob('*') if p.is_file()) if base.is_dir() else ([base] if base.is_file() else [])
        control[name] = 0
        for path in files:
            found, error = _contains(path, needle)
            if error:
                private_errors.append({'path': str(path.relative_to(run)), 'error': error})
            if found:
                control[name] += 1
                marked_files.append(str(path.relative_to(run)))
    passed = not private_errors and not hits and not STATE['boundary_hits'] and not unreadable and bool(STATE['tagged']) and any(control.values()) and STATE['boundary_checked'] > 0
    if (run / "private-egg-audit").exists():
        passed = passed and control["private-egg-audit/audit.json"] == 1
    if (run / "private-common-physics/metadata.json").is_file():
        passed = passed and control["private-common-physics/metadata.json"] == 1 and control["private-common-physics/audit.json"] == 1
    if (run / "private-task-instruments/scene.json").is_file():
        passed = passed and control["private-task-instruments/scene.json"] == 1
    return {'enabled': True, 'passed': passed, 'visible_files_scanned': scanned, 'visible_files_with_marker': hits, 'visible_files_unreadable': unreadable,
            'tool_results_checked': STATE['boundary_checked'], 'tool_results_with_marker': STATE['boundary_hits'],
            'rows_tagged_by_channel': dict(STATE['tagged']), 'private_files_with_marker': control, 'private_marked_paths': marked_files, 'private_files_unreadable': private_errors,
            'limits': 'a value copied out of a private row into a new object would not carry the marker; see private_marker.py'}
