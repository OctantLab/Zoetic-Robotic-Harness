"""Host-only offline evaluation of the depth table-plane estimate (E1). Not part of any run; nothing here reaches a policy.

For each run folder given: estimate the table plane from the first and the last published head observation and compare with
the declared cell constant (which equals the scene's table top in every readable RoboDojo layout, see test_v049.py).

Usage: python table_plane_eval.py <output.json> <run folder> [<run folder> ...]
"""
import json
import sys
from pathlib import Path
import workstation


def evaluate(run):
    run = Path(run); config = json.loads((run / 'config.json').read_text())
    rows = []
    packets = sorted(((json.loads(p.read_text()).get('sequence', 0), p.parent) for p in (run / 'public/observations').glob('obs-*/packet.json')), key=lambda r: int(r[0]))
    for label, (sequence, folder) in (('first', packets[0]), ('last', packets[-1])):
        plane = workstation.estimate_from_observation(folder / 'head', expected_z=workstation.declared(config)['table_top_z_m'])
        error = None if plane['table_top_z_m'] is None else round(plane['table_top_z_m'] - workstation.DECLARED['table_top_z_m'], 5)
        rows.append({'which': label, 'sequence': int(sequence), 'estimate': plane, 'error_m_estimate_minus_reference': error})
    return {'run': run.name, 'task': config.get('task'), 'layout_id': config.get('layout_id'), 'robot': config.get('robot'),
            'reference_table_top_z_m': workstation.DECLARED['table_top_z_m'], 'reference': 'declared cell constant = scene table top (host-side comparison only)',
            'observations': rows}


if __name__ == '__main__':
    out = Path(sys.argv[1]); results = [evaluate(r) for r in sys.argv[2:]]
    errors = [abs(o['error_m_estimate_minus_reference']) for r in results for o in r['observations'] if o['error_m_estimate_minus_reference'] is not None]
    refused = sum(o['error_m_estimate_minus_reference'] is None for r in results for o in r['observations'])
    summary = {'runs': len(results), 'estimates': len(errors), 'refused': refused,
               'max_abs_error_m': max(errors) if errors else None, 'mean_abs_error_m': round(sum(errors) / len(errors), 5) if errors else None}
    out.write_text(json.dumps({'summary': summary, 'results': results}, indent=1))
    print(json.dumps(summary))
    for r in results:
        for o in r['observations']:
            e = o['estimate']
            print(r['task'], r['layout_id'], r['run'], o['which'], e.get('table_top_z_m'), o['error_m_estimate_minus_reference'], e.get('inlier_fraction'), e.get('tilt_from_vertical_deg'), e.get('spread_m'), e.get('refused'))
