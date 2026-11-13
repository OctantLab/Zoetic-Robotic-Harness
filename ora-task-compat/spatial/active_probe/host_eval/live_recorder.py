"""HOST-PRIVATE: snapshot of simulator object poses around a live probe, for the developer's comparison only.

Called by tools/sim_probe_worker.py around (not inside) the sensor-only probe code.  The snapshot is written to a
private-* file in the run directory and is never passed to the probe, a tool result or a model.
"""
import json


def snapshot(session):
    import truth_tools                                  # harness module; host bench access to simulator state
    truth = truth_tools.scene_truth(session, {}, host_bench=True)
    return {'objects': [{k: o.get(k) for k in ('name', 'label', 'position_m', 'orientation_xyzw', 'orientation_wxyz', 'size_m') if k in o} for o in truth.get('objects', [])],
            'table': truth.get('table')}


def compare(before, after, result):
    """Simulator-internal displacement of the object nearest to the probed blob vs the sensor-only estimate."""
    import numpy as np
    an = (result or {}).get('analysis') or {}; mo = an.get('motion')
    tgt = next((b for b in result.get('blobs', []) if b['id'] == result.get('target')), None)
    if mo is None or tgt is None: return {'available': False}
    c = np.asarray(tgt['centroid'], float); rows = []
    A = {(o.get('name') or o.get('label') or str(i)): o for i, o in enumerate(before['objects'])}
    B = {(o.get('name') or o.get('label') or str(i)): o for i, o in enumerate(after['objects'])}
    for k, o in A.items():
        if k not in B or o.get('position_m') is None: continue
        d = np.asarray(B[k]['position_m'], float) - np.asarray(o['position_m'], float)
        rows.append({'object': k, 'distance_to_blob_m': float(np.linalg.norm(np.asarray(o['position_m'], float)[:2] - c[:2])), 'internal_shift_mm': float(np.linalg.norm(d[:2]) * 1e3), 'internal_shift_vector_m': d.tolist()})
    rows.sort(key=lambda r: r['distance_to_blob_m'])
    out = {'available': bool(rows), 'objects': rows, 'estimated_shift_mm': mo['shift_norm_m'] * 1e3, 'estimated_turn_deg': mo['turn_about_vertical_deg'],
           'note': 'object origin shift (not blob centroid): differs from the estimate when the object also turned'}
    if rows:
        out['nearest_object'] = rows[0]['object']
        out['shift_vector_error_mm'] = float(np.linalg.norm(np.asarray(mo['shift_m'])[:2] - np.asarray(rows[0]['internal_shift_vector_m'])[:2]) * 1e3)
        out['others_moved_mm'] = {r['object']: round(r['internal_shift_mm'], 2) for r in rows[1:] if r['internal_shift_mm'] > 0.5}
    return out
