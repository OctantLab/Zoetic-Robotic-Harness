#!/usr/bin/env python3
"""Cell-layout fitting: compare robot base placements against the object positions of task layouts.

Inputs
  --grid NAME=PATH   one or more `reach-grid-<arm>.json` files written by the calibration bench plan `reach_grid`
                     (one run per candidate base placement; `--base-offset inward,forward,up` on the bench launch).
                     A left-arm grid is mirrored for the right arm.
  --layout TASK_SEED one or more layout names under Assets/Eval_Layout/RoboDojo/arx_x5/0/ (for example deposit_coin_33).
  --margin RAD       smallest joint-limit margin counted as usable (default 0.10).

For every object in every layout it asks, for either arm: can the fingertip be placed at the object (2 cm above the table),
and can the same gripper orientation be kept while lifting 12 cm and 22 cm? Separately for a vertical gripper.
Robot-only kinematics (joint limits, self and other-arm clearance at home): no scene obstacles, no dynamics.

Run with the runtime python:  ora-runtime/robodojo-runtime/env/bin/python work/ora-task-compat/tools/layout_fit.py ...
"""
import argparse
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LAYOUTS = ROOT / 'ora-runtime/robodojo-runtime/assets/Assets/Eval_Layout/RoboDojo/arx_x5/0'
KEYS = ('pick', 'pick_lift12', 'pick_lift22', 'vertical_pick', 'vertical_lift12', 'vertical_lift22')


def load_grid(path):
    g = json.loads(Path(path).read_text()); base = g['base_xyz']; step = g['step_m']; cells = {}
    for x, y, h, hit in g['rows']:
        cells[(round((x - base[0]) / step), round((y - base[1]) / step), h)] = hit
    return {'arm': g['arm'], 'base': base, 'step': step, 'cells': cells, 'heights': g['heights_above_table_m']}


def layout_objects(name):
    data = json.loads((LAYOUTS / f'{name}.json').read_text()); out = []
    for section in ('Rigid', 'Geometry', 'Articulation'):
        for items in (data.get(section) or {}).values():
            for item in items:
                if item.get('label') and item.get('default_pos') and item['label'] != 'camera_stand':
                    out.append({'layout': name, 'label': item['label'], 'pos': item['default_pos'][:2],
                                'placement_range': {'x': item.get('xlim'), 'y': item.get('ylim')} if item.get('relative_plane') == 'Table' else None})
    return out


def capability(grid, xy, side, margin):
    base_x = grid['base'][0] if side == grid['arm'] else -grid['base'][0]
    dx = xy[0] - base_x
    if side != grid['arm']: dx = -dx   # mirror image of the measured arm
    i, j = int(round(dx / grid['step'])), int(round((xy[1] - grid['base'][1]) / grid['step']))
    hits = [grid['cells'].get((i, j, h)) for h in grid['heights']]
    if hits[0] is None: return dict.fromkeys(KEYS, 0)
    ok = lambda hit, f: (hit or {}).get(f, -1) >= margin
    low = [f for f in hits[0] if ok(hits[0], f)]; l12 = [f for f in low if ok(hits[1], f)]; l22 = [f for f in l12 if ok(hits[2], f)]
    vertical = lambda fams: int(any(f.startswith('tilt0') for f in fams))
    return {'pick': int(bool(low)), 'pick_lift12': int(bool(l12)), 'pick_lift22': int(bool(l22)),
            'vertical_pick': vertical(low), 'vertical_lift12': vertical(l12), 'vertical_lift22': vertical(l22)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--grid', action='append', required=True); p.add_argument('--layout', action='append', required=True)
    p.add_argument('--margin', type=float, default=.10); p.add_argument('--out', type=Path)
    a = p.parse_args()
    objects = [o for name in a.layout for o in layout_objects(name)]
    report = {'margin_rad': a.margin, 'objects': len(objects), 'placements': {}}
    print(f'{len(objects)} objects from {len(a.layout)} layouts; joint margin >= {a.margin} rad; counts are objects reachable by either arm')
    print('%-26s %-22s %s | workspace cells: pick+lift22 / vertical pick / vertical pick+lift22' % ('placement', 'left base xyz', ' '.join(k[:14].rjust(15) for k in KEYS)))
    per_object = {}
    for item in a.grid:
        name, path = item.split('=', 1); grid = load_grid(path); totals = collections.Counter(); rows = {}
        for o in objects:
            both = [capability(grid, o['pos'], side, a.margin) for side in ('left', 'right')]
            best = {k: max(c[k] for c in both) for k in KEYS}
            for k in KEYS: totals[k] += best[k]
            rows[(o['layout'], o['label'])] = best
        area = collections.Counter()
        for (i, j, h), hit in grid['cells'].items():
            if h != grid['heights'][0]: continue
            hs = [grid['cells'].get((i, j, hh)) or {} for hh in grid['heights']]
            low = [f for f, m in hs[0].items() if m >= a.margin]; l22 = [f for f in low if hs[1].get(f, -1) >= a.margin and hs[2].get(f, -1) >= a.margin]
            area['pick_lift22'] += bool(l22); area['vertical_pick'] += any(f.startswith('tilt0') for f in low)
            area['vertical_pick_lift22'] += any(f.startswith('tilt0') for f in l22)
        per_object[name] = rows
        report['placements'][name] = {'grid': str(path), 'base_xyz': grid['base'], 'objects_reachable': dict(totals), 'workspace_cells': dict(area),
                                      'cell_area_cm2': round(grid['step'] ** 2 * 1e4, 1)}
        print('%-26s %-22s %s | %d / %d / %d' % (name, [round(v, 3) for v in grid['base']], ' '.join(str(totals[k]).rjust(15) for k in KEYS),
                                                area['pick_lift22'], area['vertical_pick'], area['vertical_pick_lift22']))
    names = list(per_object)
    print('\nper object, vertical pick+lift22 / any-orientation pick+lift22:  ' + '   '.join(names))
    for o in objects:
        key = (o['layout'], o['label'])
        print('  %-26s %-20s (%+.2f, %+.2f)  %s' % (o['layout'], o['label'], o['pos'][0], o['pos'][1],
              '   '.join('%d/%d' % (per_object[n][key]['vertical_lift22'], per_object[n][key]['pick_lift22']) for n in names)))
    report['per_object'] = [{'layout': o['layout'], 'label': o['label'], 'pos': o['pos'], **{n: per_object[n][(o['layout'], o['label'])] for n in names}} for o in objects]
    if a.out: a.out.write_text(json.dumps(report, indent=1)); print('report:', a.out)


if __name__ == '__main__':
    main()
