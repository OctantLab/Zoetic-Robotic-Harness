"""Compare two runs of the same no-model plan field by field (T2 step 0: noise floor and regression check). Host only.

Usage: baseline_compare.py <out.json> <run A> <run B>

Compared: every receipt in order (receipts/action-NNNN.json), every observation packet in publishing order, the private
physics record row by row, the offline evaluation, the mode report
(calibration / acceptance / trial), calibration-results.json and acceptance results when present, and the row counts of
the private physics record and the motion timeline. Wall-clock times, ids, hashes, paths and the private marker are
skipped. Numbers are compared exactly; the output says how many differ and by how much, grouped by field name, so the
table can serve as the tolerance for later "behaviour unchanged" checks. Nothing is judged as pass or fail here.
"""
import gzip
import json
import re
import sys
from pathlib import Path

# Field names left out of the comparison: clock times, identifiers, hashes, file locations and host bookkeeping.
# v0.4.21: a word must be a whole "_"-separated part of the name, or the name must be one of the listed names. Until
# v0.4.20 the words were matched anywhere in the name, so "path" also hid self_collision_path, inter_arm_collision_path,
# path_clearance and path_used, and "lease" also hid released, place_and_release and release_fingertip_m: a release that
# failed or a path with a collision compared as "no difference". Those fields are compared now.
SKIP_PARTS = frozenset(('wall', 'unix', 'elapsed', 'sha256', 'pid', 'marker', 'fingerprint', 'hostname', 'lease', 'started', 'finished'))
SKIP_NAMES = frozenset(('id', 'run', 'path', 'paths', 'project_seconds', 'compute_seconds', 'plan_timing', 'harness_commit',
                        'harness_release', 'output_root', 'runtime_directory', 'site_cache'))
SKIP_ENDINGS = ('_id', 'duration_s')


def skipped(name):
    name = str(name).lower()
    if name in SKIP_NAMES or name.endswith(SKIP_ENDINGS) or name.startswith('/'): return True     # "/..." = a file name used as a key
    return not SKIP_PARTS.isdisjoint(name.split('_'))


class _Skip:
    """SKIP.search(name) as before, for callers that use it."""
    @staticmethod
    def search(name): return skipped(name)


SKIP = _Skip()


def load(path):
    try: return json.loads(Path(path).read_text())
    except Exception: return None


def rows(path):
    try:
        opener = gzip.open if str(path).endswith('.gz') else open
        with opener(path, 'rt') as stream: return sum(1 for _ in stream)
    except Exception: return None


class Diff:
    def __init__(self): self.numbers = 0; self.equal = 0; self.by_field = {}; self.other = []; self.leaves = 0

    def walk(self, a, b, path, field=''):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b), key=str):
                if SKIP.search(str(key)): continue
                if key not in a or key not in b: self.note(f'{path}/{key}', 'missing_on_one_side', key in a, key in b); continue
                self.walk(a[key], b[key], f'{path}/{key}', str(key))
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b): self.note(path, 'length', len(a), len(b))
            for index, (x, y) in enumerate(zip(a, b)): self.walk(x, y, f'{path}[{index}]', field)
        elif isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
            self.leaves += 1
            if a != b: self.note(path, 'value', a, b)
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
            self.numbers += 1; gap = abs(float(a) - float(b))
            entry = self.by_field.setdefault(field, {'compared': 0, 'different': 0, 'max_abs_difference': 0., 'example': None})
            entry['compared'] += 1
            if gap == 0: self.equal += 1
            else:
                entry['different'] += 1
                if gap > entry['max_abs_difference']: entry.update(max_abs_difference=gap, example={'where': path, 'a': a, 'b': b})
        else:
            self.leaves += 1
            if a != b: self.note(path, 'type_or_value', str(a)[:80], str(b)[:80])

    def note(self, path, kind, a, b):
        if len(self.other) < 60: self.other.append({'where': path, 'kind': kind, 'a': a if not isinstance(a, str) else a[:120], 'b': b if not isinstance(b, str) else b[:120]})
        else: self.other_more = getattr(self, 'other_more', 0) + 1

    def summary(self):
        differing = {k: v for k, v in self.by_field.items() if v['different']}
        return {'numbers_compared': self.numbers, 'numbers_identical': self.equal, 'numbers_different': self.numbers - self.equal,
                'other_values_compared': self.leaves, 'other_differences': len(self.other) + getattr(self, 'other_more', 0),
                'fields_with_numeric_difference': dict(sorted(differing.items(), key=lambda kv: -kv[1]['max_abs_difference'])),
                'other_difference_list': self.other}


def compare(a, b):
    a, b = Path(a), Path(b); out = {'a': a.name, 'b': b.name, 'task': (load(a / 'config.json') or {}).get('task'),
                                     'release': [(load(x / 'config.json') or {}).get('harness_release') for x in (a, b)]}
    receipts = [sorted((x / 'receipts').glob('action-*.json')) for x in (a, b)]
    out['receipts'] = {'count': [len(receipts[0]), len(receipts[1])]}
    diff = Diff(); status_same = 0
    for index, (x, y) in enumerate(zip(*receipts)):
        ra, rb = load(x), load(y)
        if ra is None or rb is None: diff.note(f'receipt[{index}]', 'unreadable', ra is None, rb is None); continue
        key = lambda r: (r.get('action'), r.get('execution_status'), r.get('failure_stage'), r.get('failure_code'), r.get('native_actions'), r.get('physics_steps'))
        status_same += key(ra) == key(rb)
        diff.walk(ra, rb, f'receipt[{index}]')
    out['receipts'].update(same_action_status_code_ticks=status_same, **diff.summary())
    for label, names in (('offline_evaluation', ('private-offline-evaluation.json',)),
                         ('report', ('calibration-report.json', 'acceptance-report.json', 'trial-report.json', 'mechanism-report.json')),
                         ('calibration_results', ('calibration-results.json',)), ('motion_options', ('motion-options.json',)),
                         ('table_plane_estimate', ('table-plane-estimate.json',))):
        name = next((n for n in names if (a / n).is_file() and (b / n).is_file()), None)
        if not name: out[label] = None; continue
        part = Diff(); part.walk(load(a / name), load(b / name), name); out[label] = {'file': name, **part.summary()}
    # Observation packets in publishing order (time, remaining ticks, robot state, joint feedback as the model gets them).
    packets = [sorted((p for p in (load(f) for f in (x / 'public/observations').glob('obs-*/packet.json')) if p), key=lambda p: p.get('sequence', 0)) for x in (a, b)]
    part = Diff()
    for index, (pa, pb) in enumerate(zip(*packets)): part.walk(pa, pb, f'packet[{index}]')
    out['observation_packets'] = {'count': [len(packets[0]), len(packets[1])], **part.summary()}
    # Private physics record row by row (step number and robot state per physics step; hash chain and marker are skipped).
    part = Diff(); count = [0, 0]
    try:
        with gzip.open(a / 'private-physics.jsonl.gz', 'rt') as fa, gzip.open(b / 'private-physics.jsonl.gz', 'rt') as fb:
            for index, (la, lb) in enumerate(zip(fa, fb)):
                part.walk(json.loads(la), json.loads(lb), 'physics_row'); count = [index + 1, index + 1]
        out['physics_record'] = {'rows_compared': count[0], **part.summary()}
    except Exception as exc: out['physics_record'] = {'rows_compared': 0, 'not_compared': repr(exc)[:160]}
    out['row_counts'] = {name: [rows(a / name), rows(b / name)] for name in ('private-physics.jsonl.gz', 'motion-timeline.jsonl', 'observation-clocks.jsonl')}
    out['row_counts']['observations'] = [len(list((x / 'public/observations').glob('obs-*'))) for x in (a, b)]
    return out


if __name__ == '__main__':
    result = compare(sys.argv[2], sys.argv[3]); Path(sys.argv[1]).write_text(json.dumps(result, indent=1, default=str))
    r = result['receipts']
    print(json.dumps({'a': result['a'], 'b': result['b'], 'task': result['task'], 'receipts': r['count'], 'same_status': r['same_action_status_code_ticks'],
                      'numbers': [r['numbers_compared'], r['numbers_different']], 'other_differences': r['other_differences'],
                      'largest': {k: v['max_abs_difference'] for k, v in list(r['fields_with_numeric_difference'].items())[:5]},
                      'offline_evaluation_differences': None if not result['offline_evaluation'] else
                          [result['offline_evaluation']['numbers_different'], result['offline_evaluation']['other_differences']],
                      'row_counts': result['row_counts']}))
