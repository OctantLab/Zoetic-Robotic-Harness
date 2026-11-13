"""Host-side check of tests/offline_probe.py output against the simulator's internal object poses.

Usage: compare_probe.py --run <run dir> --analysis <analysis.json> [--label t]
Reads <run>/private-physics.jsonl.gz (simulator internal state, host only) and writes host-compare.json next to
the analysis file.  The result is for the developer's report only.
"""
import sys, json, gzip, pathlib, argparse
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE)]
import numpy as np
from se3 import quat_to_mat, make_T, inv_T, log_so3

ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--analysis', required=True); ap.add_argument('--label', default=None)
args = ap.parse_args()
run = pathlib.Path(args.run); doc = json.loads(pathlib.Path(args.analysis).read_text())
packets = {}
for d in (run / 'public/observations').iterdir():
    if d.is_dir() and (d / 'packet.json').is_file():
        p = json.loads((d / 'packet.json').read_text()); packets[p['observation_id']] = p
order = sorted(packets.values(), key=lambda p: p['sequence'])
last = {}                                    # action_id -> {label: T_world_obj} at the last physics step of that action
with gzip.open(run / 'private-physics.jsonl.gz', 'rt') as f:
    first = None
    for line in f:
        d = json.loads(line); poses = {}
        for b in d.get('blocks', []):
            q = b.get('orientation_wxyz'); pos = b.get('position_m', b.get('position'))
            if q is None or pos is None: continue
            poses[b.get('label')] = make_T(quat_to_mat([q[1], q[2], q[3], q[0]]), pos)
        if first is None: first = poses
        last[d.get('action_id')] = poses
def pose_at(oid):
    """Object poses when shot `oid` was taken: after the latest action at or before it."""
    i = next(k for k, p in enumerate(order) if p['observation_id'] == oid)
    for p in reversed(order[:i + 1]):
        aid = (p.get('action_result') or {}).get('action_id')
        if aid in last: return last[aid]
    return first
rows = []
for r in doc['pairs']:
    if r.get('result') != 'analysed': continue
    A, B = pose_at(r['a']), pose_at(r['b'])
    c = np.asarray(r['blob']['centroid'], float); est = r['analysis'].get('motion')
    if est is None: continue
    best = None
    for label in A:
        if args.label and label != args.label: continue
        if label not in B: continue
        Tm = B[label] @ inv_T(A[label])                       # world motion of this object between the two shots
        dist = float(np.linalg.norm(A[label][:3, 3][:2] - c[:2]))
        if best is None or dist < best[0]: best = (dist, label, Tm)
    if best is None: continue
    _, label, Tm = best
    shift_true = (Tm[:3, :3] @ c + Tm[:3, 3]) - c; yaw_true = float(np.degrees(log_so3(Tm[:3, :3])[2]))
    shift_est = np.asarray(est['shift_m'], float)
    rows.append({'sequence_b': r['sequence_b'], 'object': label, 'object_origin_to_blob_centroid_m': best[0], 'tool_travel_mm': r['tool_travel_m'] * 1e3,
                 'internal_shift_mm': float(np.linalg.norm(shift_true[:2]) * 1e3), 'estimated_shift_mm': float(np.linalg.norm(shift_est[:2]) * 1e3),
                 'shift_vector_error_mm': float(np.linalg.norm((shift_est - shift_true)[:2]) * 1e3),
                 'internal_turn_deg': yaw_true, 'estimated_turn_deg': est['turn_about_vertical_deg'], 'turn_error_deg': est['turn_about_vertical_deg'] - yaw_true,
                 'verdict': r['analysis']['verdict'], 'blob_moved_fraction': r['analysis'].get('segmentation', {}).get('blob_moved_fraction')})
for x in rows:
    print(f"seq {x['sequence_b']:3d} obj {x['object']}: internal shift {x['internal_shift_mm']:5.1f} mm turn {x['internal_turn_deg']:6.1f} deg | estimated {x['estimated_shift_mm']:5.1f} mm {x['estimated_turn_deg']:6.1f} deg | vector err {x['shift_vector_error_mm']:5.1f} mm turn err {x['turn_error_deg']:6.1f} deg | {x['verdict']}")
out = pathlib.Path(args.analysis).with_name('host-compare.json')
out.write_text(json.dumps({'note': 'HOST-PRIVATE: compares sensor-only estimates with simulator internal state; not for any tool or model', 'rows': rows}, indent=1))
print('->', out)
