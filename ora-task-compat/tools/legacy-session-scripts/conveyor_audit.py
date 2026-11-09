"""Host-only offline audit for match_and_pick_from_conveyor: lift / follow / hold from the private rigid-state log."""
import gzip, json, sys
import numpy as np

run = sys.argv[1]
rows = [json.loads(l) for l in gzip.open(run + '/private-rigid-state.jsonl.gz', 'rt')]
paths = rows[0]['body_paths']
X = np.array([[t[:3] for t in r['transforms_xyz_xyzw']] for r in rows])  # steps x bodies x 3
idx = {p: i for i, p in enumerate(paths)}
ee = {'left': idx['/World/envs/env_0/robot0/Geometry/gripper_end'], 'right': idx['/World/envs/env_0/robot1/Geometry/gripper_end']}
objects = [p for p in paths if '/rigid/' in p]
out = {'steps': len(rows), 'objects': {}}
best = None
for p in objects:
    z = X[:, idx[p], 2]; base = float(np.median(z[:20]))
    rise = z - base
    info = {'category': p.split('/rigid/')[1].split('/')[0], 'name': p.rsplit('/', 1)[1],
            'max_rise_m': round(float(rise.max()), 4), 'final_rise_m': round(float(rise[-1]), 4)}
    lifted = np.where(rise > 0.02)[0]
    if len(lifted):
        arm = min(ee, key=lambda a: float(np.linalg.norm(X[lifted, idx[p]] - X[lifted, ee[a]], axis=1).mean()))
        off = X[lifted, idx[p]] - X[lifted, ee[arm]]
        tail = X[-25:, idx[p]]
        info.update(arm=arm, lifted_steps=int(len(lifted)), first_lift_step=int(lifted[0]),
                    mean_distance_to_gripper_m=round(float(np.linalg.norm(off, axis=1).mean()), 4),
                    offset_std_mm=round(float(np.linalg.norm(off.std(axis=0))) * 1000, 2),
                    ee_travel_while_lifted_m=round(float(np.linalg.norm(X[lifted[-1], ee[arm]] - X[lifted[0], ee[arm]])), 4),
                    held_at_end=bool(rise[-1] > 0.02),
                    final_window_motion_mm=round(float(np.linalg.norm(tail.max(0) - tail.min(0))) * 1000, 3),
                    reached_10cm=bool(rise.max() >= 0.10))
        if best is None or info['max_rise_m'] > out['objects'][best]['max_rise_m']: best = p
    out['objects'][p.rsplit('/', 1)[1]] = info
    if best == p: best = p.rsplit('/', 1)[1]
out['most_lifted_object'] = best
text = json.dumps(out, indent=1).encode(); target = run + '/host-conveyor-audit.json'
open(target, 'ab').close()
with open(target, 'r+b') as f: f.write(text); f.truncate(len(text))
print(json.dumps({k: v for k, v in out['objects'].items() if v['max_rise_m'] > 0.01} or 'no object lifted >1cm', indent=1))
