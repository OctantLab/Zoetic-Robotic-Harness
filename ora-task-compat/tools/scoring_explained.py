"""One reader for the original scoring's remaining conditions, as the host writes them (v0.4.35).

private-offline-evaluation.json holds original_conditions_still_unmet.explained, written by
robodojo_generic/backend_isaac_scoring.py. Its parts do not share one shape:

    sequential_groups   [{'position', 'being_checked', 'conditions': [ROW, ...], ...}, ...]
    triggered           [{'when': [ROW, ...], 'then': [ROW, ...], 'mode'}, ...]
    at_the_end          [[ROW, ...], ...]                         a list of groups, each a list of rows
    counters            [{'conditions': [ROW, ...], 'allowed', 'counted'}, ...]

    ROW = {'condition': text, 'last_value': number or absent, ...}   one condition
        | {'any_of': [ROW, ...]}  |  {'all_of': [ROW, ...]}          nested, alternating

Until v0.4.34 comparison_table.py and the result-page script each read this by hand as if every part were a list of
{'conditions': [...]}: a remaining at_the_end group raised, a triggered group was silently left out, nested either-or
entries were flattened and a lone condition at 0.5 counted as held (Codex review 2026-11-16, R05). Every reader now
goes through this module. HOST ONLY, like the file it reads.

A row is held / not held / unknown (True / False / None). The thresholds are the manager's own (RoboDojo
reward_manager.check_once, mirrored in backend_isaac_scoring.met()): a lone condition and a member of an all-of hold at
last_value >= 1, a condition that is a direct member of an either-or holds above 0. A condition with no last_value was
never evaluated: unknown, never "held" and never "not held".

Two things a reader must not lose:
- last_value can be OLD. The manager checks the conditions of a group in order and stops at the first that fails, so a
  later condition keeps the result of an earlier tick. Each entry carries last_tick_evaluated, and stale=True when that
  is before the newest evaluation tick found in the file.
- counters. A counter limits how often something may happen (push_T: the block may be lifted 0 times). The original
  reward is 0 whenever counted differs from allowed, whatever the conditions say; counters_ok reports that.
"""

PARTS = ('sequential_groups', 'triggered', 'at_the_end', 'counters')
HOME = 'all_robot_back_to_origin'


def name(row):
    """Short name of one condition row: its first word."""
    return str(row.get('condition', '')).split(' ')[0] if isinstance(row, dict) else ''


def held(row, either_member=False):
    """True, False or None (unknown) for one row, nested rows included."""
    if not isinstance(row, dict): return None
    if 'condition' in row:
        value = row.get('last_value')
        if not isinstance(value, (int, float)) or isinstance(value, bool): return None
        return value > 0 if either_member else value >= 1
    if 'any_of' in row:
        values = [held(r, True) for r in row.get('any_of') or []]
        if any(v is True for v in values): return True
        return None if (not values or any(v is None for v in values)) else False
    if 'all_of' in row:
        values = [held(r) for r in row.get('all_of') or []]
        if any(v is False for v in values): return False
        return None if (not values or any(v is None for v in values)) else True
    return None


def leaves(row):
    """Every single-condition row inside a row."""
    if not isinstance(row, dict): return []
    if 'condition' in row: return [row]
    return [leaf for key in ('any_of', 'all_of') for member in row.get(key) or [] for leaf in leaves(member)]


def label(row, top=True):
    """Readable name of a row: 'a', 'a or b', '(a and b) or c'."""
    if not isinstance(row, dict): return '?'
    if 'condition' in row: return name(row) or '?'
    for key, word in (('any_of', ' or '), ('all_of', ' and ')):
        if key in row:
            text = word.join(label(r, False) for r in row.get(key) or []) or '?'
            return text if top else f'({text})'
    return '?'


def _entry(row, where, part, group):
    inner = leaves(row); firsts = [r['first_tick_positive'] for r in inner if r.get('first_tick_positive') is not None]
    ticks = [r['last_tick_evaluated'] for r in inner if isinstance(r.get('last_tick_evaluated'), (int, float))]
    return {'last_tick_evaluated': max(ticks) if ticks else None, 'stale': None,
            'condition': label(row), 'names': [name(r) for r in inner], 'where': where, 'part': part, 'group': group,
            'held': held(row), 'evaluated': any(r.get('last_value') is not None for r in inner),
            'first_tick_positive': min(firsts) if firsts else None,
            'text': str(row.get('condition')) if 'condition' in row else label(row)}


def read(evaluation):
    """{'available', 'reason', 'entries', 'errors'} for one private-offline-evaluation.json (already parsed, or None).

    available is False when the file is missing, unreadable or carries no explained structure: the caller must then show
    "not known", never "nothing left". errors lists parts the host could not write and rows this reader could not place.
    """
    if not isinstance(evaluation, dict): return {'available': False, 'reason': 'no evaluation', 'entries': [], 'errors': [], 'counters_ok': None}
    pending = evaluation.get('original_conditions_still_unmet')
    explained = pending.get('explained') if isinstance(pending, dict) else None
    if not isinstance(explained, dict): return {'available': False, 'reason': 'no explained structure', 'entries': [], 'errors': [], 'counters_ok': None}
    if 'error' in explained: return {'available': False, 'reason': f"host could not explain: {explained['error']}", 'entries': [], 'errors': [str(explained['error'])], 'counters_ok': None}
    entries = []; errors = [f'{key}: {explained[key]}' for key in explained if key.endswith('_error')]

    def rows(items, where, part, group):
        if not isinstance(items, list): errors.append(f'{where}[{group}].{part}: not a list'); return
        for row in items:
            if isinstance(row, dict) and any(k in row for k in ('condition', 'any_of', 'all_of')): entries.append(_entry(row, where, part, group))
            else: errors.append(f'{where}[{group}].{part}: unreadable row')
    for group, item in enumerate(explained.get('sequential_groups') or []):
        if isinstance(item, dict): rows(item.get('conditions'), 'sequential_groups', 'conditions', group)
        else: errors.append(f'sequential_groups[{group}]: not an object')
    for group, item in enumerate(explained.get('triggered') or []):
        if isinstance(item, dict):
            rows(item.get('when'), 'triggered', 'when', group); rows(item.get('then'), 'triggered', 'then', group)
        else: errors.append(f'triggered[{group}]: not an object')
    for group, item in enumerate(explained.get('at_the_end') or []):
        rows(item, 'at_the_end', 'conditions', group)
    for group, item in enumerate(explained.get('counters') or []):
        if isinstance(item, dict):
            before = len(entries); rows(item.get('conditions'), 'counters', 'conditions', group)
            for entry in entries[before:]: entry.update(allowed=item.get('allowed'), counted=item.get('counted'))
        else: errors.append(f'counters[{group}]: not an object')
    newest = max((e['last_tick_evaluated'] for e in entries if e['last_tick_evaluated'] is not None), default=None)
    for e in entries: e['stale'] = None if (newest is None or e['last_tick_evaluated'] is None) else e['last_tick_evaluated'] < newest
    counters = [(i.get('allowed'), i.get('counted')) for i in explained.get('counters') or [] if isinstance(i, dict)]
    counters_ok = None if any(a is None or c is None for a, c in counters) else all(a == c for a, c in counters)
    return {'available': True, 'reason': None, 'entries': entries, 'errors': errors, 'counters_ok': counters_ok if counters else True}


def is_home(entry):
    """An entry that is only about the arms being back at their start pose."""
    return bool(entry['names']) and all(n == HOME for n in entry['names'])


def split_home(entries, parts=('sequential_groups', 'triggered', 'at_the_end')):
    """(entries about the objects, entries about the arms being home) among the parts that decide task completion."""
    relevant = [e for e in entries if e['where'] in parts]
    return [e for e in relevant if not is_home(e)], [e for e in relevant if is_home(e)]
