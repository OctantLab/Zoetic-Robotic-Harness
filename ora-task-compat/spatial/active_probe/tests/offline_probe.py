"""Offline test b): rigid-body segmentation and motion estimate on recorded pushes (sensor data only).

Reads public/observations of a finished task run.  A "push" is a pair of consecutive shots between which one
hand travelled horizontally close to the table.  Uses the fixed head camera only, plus the robot's own hand pose
to leave the tool out.  Writes analysis.json; the host-side comparison lives in host_eval/ and is a separate entry.
"""
import sys, json, time, pathlib, argparse
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE)]
import numpy as np
from adapters.harness_recorded import RecordedRun
from blobs import table_from_world_points, extract_blobs, footprint
from probe_plan import ProbePlan, SafetyZone
from probe_analyze import analyze_probe, nn
from se3 import quat_to_mat

ap = argparse.ArgumentParser()
ap.add_argument('--run', required=True); ap.add_argument('--out', required=True); ap.add_argument('--camera', default='head')
ap.add_argument('--max-obj-height', type=float, default=0.06); ap.add_argument('--tip-offset', type=float, default=0.0)
ap.add_argument('--min-travel', type=float, default=0.008); ap.add_argument('--max-travel', type=float, default=0.06)
args = ap.parse_args()
out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)
run = RecordedRun(args.run); ids = run.frame_ids(); rng = np.random.default_rng(0)

def tip(oid, arm):
    p = np.asarray(run.robot_state(oid)['end_effectors'][arm]['pose_xyz_xyzw'], float)
    return p[:3] + args.tip_offset * quat_to_mat(p[3:])[:, 0]

f0 = run.frame(ids[0], args.camera); P0, _ = f0.points_world(2)
table = table_from_world_points(P0, rng)
print('table: normal', np.round(table.n, 4), 'offset', round(table.d, 4), 'rms mm', round(table.inlier_rms_m * 1e3, 3))
rows = []
for a, b in zip(ids[:-1], ids[1:]):
    for arm in ('left', 'right'):
        ta, tb = tip(a, arm), tip(b, arm); d = tb - ta; travel = float(np.linalg.norm(d[:2]))
        low = max(table.height(ta[None])[0], table.height(tb[None])[0]) < args.max_obj_height
        if not (args.min_travel <= travel <= args.max_travel) or abs(d[2]) > 0.01 or not low: continue
        fa, fb = run.frame(a, args.camera), run.frame(b, args.camera)
        Pa, _ = fa.points_world(2)
        # leave the tool out of both clouds at both of its positions (symmetric, so it cannot look like a change)
        excl_a = excl_b = [(ta + [0, 0, 0.02], 0.045), (tb + [0, 0, 0.02], 0.045)]
        keep = np.linalg.norm(Pa - excl_a[0][0], axis=1) > excl_a[0][1]
        blobs = extract_blobs(Pa[keep], table, max_height=args.max_obj_height)
        dirn = np.r_[d[:2] / travel, 0.]
        # the blob the hand was heading into: nearest blob point ahead of the tool within 6 cm
        best = None
        for bl in blobs:
            rel = bl.points_world[:, :2] - ta[:2]; ahead = rel @ dirn[:2]; side = np.abs(rel @ np.array([-dirn[1], dirn[0]]))
            m = (ahead > -0.01) & (ahead < travel + 0.05) & (side < 0.03)
            if m.sum() >= 15 and (best is None or m.sum() > best[0]): best = (int(m.sum()), bl)
        row = {'a': a, 'b': b, 'sequence_b': run.by_id[b]['sequence'], 'arm': arm, 'tool_travel_m': travel, 'direction': dirn.tolist(),
               'tool_before': ta.tolist(), 'tool_after': tb.tolist(), 'blobs_seen': len(blobs)}
        if best is None:
            row['result'] = 'no blob in front of the tool'; rows.append(row); continue
        bl = best[1]; fp = footprint(bl, table)
        plan = ProbePlan('push', bl.blob_id, True, [], [], {'direction': dirn.tolist(), 'push_distance_m': travel})
        t0 = time.time()
        r = analyze_probe([fa], [fb], bl, table, plan, SafetyZone(enabled=True), [x for x in blobs if x is not bl], rng=np.random.default_rng(1),
                          roi_top_margin_m=0.008, exclude_before=excl_a, exclude_after=excl_b)
        r.pop('_points', None)
        row.update(result='analysed', blob={'points': len(bl.points_world), 'centroid': bl.centroid.tolist(), 'length_m': fp['length_m'], 'width_m': fp['width_m'], 'height_m': fp['height_m']},
                   analysis=r, wall_s=round(time.time() - t0, 2))
        rows.append(row)
        m = r.get('motion', {}); s = r.get('segmentation', {})
        print(f"seq {row['sequence_b']:3d} {arm:5s} tool {travel * 1e3:5.1f} mm  blob {len(bl.points_world):5d} pts h={fp['height_m'] * 1e3:.0f}mm -> {r['verdict']:26s} shift {m.get('shift_norm_m', 0) * 1e3:5.1f} mm along {m.get('shift_along_push_m', 0) * 1e3:5.1f} turn {m.get('turn_about_vertical_deg', 0):5.1f} deg"
              f" moved/static {s.get('blob_moved_fraction', 0):.2f}/{s.get('blob_static_fraction', 0):.2f} chg {r.get('change')}", flush=True)
meta = {'run': str(args.run), 'camera': args.camera, 'inputs': 'public/observations only (RGB-D, calibration, robot pose readings)',
        'table': {'normal': table.n.tolist(), 'offset': table.d, 'rms_m': table.inlier_rms_m}, 'max_obj_height_m': args.max_obj_height}
(out / 'analysis.json').write_text(json.dumps({'meta': meta, 'pairs': rows}, indent=1, default=float))
print('pairs', len(rows), 'analysed', sum(r['result'] == 'analysed' for r in rows), '->', out / 'analysis.json')
