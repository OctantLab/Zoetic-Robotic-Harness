"""Digest of the robot calibration bench runs (harness v0.3).

Usage: calibration_summary.py <robot> [--since <unix time>]
Reads every generic/<task>/calibration-*/calibration-results.json of that robot, merges the plans per arm and physics
device, and writes _ops/calibration-summary-<robot>.json plus a readable digest on stdout. Host tool; nothing here is
shown to a policy. The numbers describe the simulated robot only.
"""
import json, sys
from pathlib import Path
from ops_paths import GENERIC, ops_dir

robot = sys.argv[1]; since = float(sys.argv[sys.argv.index('--since') + 1]) if '--since' in sys.argv else 0.


def med(s): return s.get('median') if isinstance(s, dict) else None


def rng(s): return None if not isinstance(s, dict) or not s.get('n') else [s['min'], s['median'], s['max'], s['n']]


runs = []
for f in sorted(GENERIC.glob('*/calibration-*/calibration-results.json'), key=lambda p: p.stat().st_mtime):
    if f.stat().st_mtime < since: continue
    try:
        cfg = json.loads((f.parent/'config.json').read_text()); res = json.loads(f.read_text())
    except Exception: continue
    if cfg.get('robot') != robot: continue
    runs.append((f.parent, cfg, res))

digest = {'robot': robot, 'runs': [], 'empty_close': {}, 'width_scan': {}, 'hold_carry': {}, 'contact_descent': {}, 'tracking': {}, 'repeat_cycle': {}, 'camera_check': {}, 'errors': []}
for run, cfg, res in runs:
    dev = cfg.get('physics_device'); meta = res.get('_meta') or {}
    digest['runs'].append({'run': run.name, 'task': cfg['task'], 'layout': cfg['layout_id'], 'physics': dev, 'plans': cfg.get('calibration_plans'), 'arms': cfg.get('calibration_arms'),
                           'wall_s': meta.get('wall_s'), 'tool_calls': meta.get('tool_calls'), 'finished': bool(meta), 'sites': meta.get('sites')})
    for plan, body in res.items():
        if plan == '_meta': continue
        r = body.get('result') or {}
        if r.get('error'): digest['errors'].append({'run': run.name, 'plan': plan, 'error': r['error'][-400:]}); continue
        if plan == 'camera_check':
            digest['camera_check'][run.name] = {c: {'seen': v['seen'], 'xy_err_mm': rng(v['centroid_xy_error_mm']), 'top_err_mm': rng(v['top_height_error_mm'])} for c, v in r.get('per_camera', {}).items()}
            continue
        for arm, a in r.items():
            if not isinstance(a, dict): continue
            if a.get('error'): digest['errors'].append({'run': run.name, 'plan': plan, 'arm': arm, 'error': str(a['error'])[-400:]}); continue
            key = f'{arm}@{dev}'
            bad = [x['error'][-300:] for x in (a.get('rows') or []) if isinstance(x, dict) and x.get('error')]
            if bad: digest['errors'].append({'run': run.name, 'plan': plan, 'arm': arm, 'trial_errors': len(bad), 'first': bad[0]})
            if plan == 'empty_close':
                digest[plan][key] = {'closed_settled_mm': rng(a['closed_gap_mm']), 'closed_immediate_mm': rng(a['closed_gap_immediate_mm']), 'open_mm': rng(a['open_gap_mm']),
                                     'misreported_not_empty': a['misreported_not_empty']}
            elif plan == 'width_scan':
                digest[plan][key] = {'fit': a.get('linear_fit'), 'per_gauge': {g: {'w': v['width_mm'], 'lifted': f"{v['lifted']}/{v['trials']}", 'sum_mm': rng(v['finger_sum_mm']),
                                     'sum_not_lifted_mm': rng(v['finger_sum_mm_not_lifted']), 'states': v['grip_states']} for g, v in a['per_gauge'].items()}}
            elif plan == 'hold_carry':
                digest[plan][key] = [{'gauge': r_.get('gauge'), 'mass_g': r_.get('mass_g'), 'mu': r_.get('friction'), 'lifted': r_.get('lifted'), 'sum_mm': r_.get('finger_sum_mm'),
                                      'sag_mm': r_.get('lift_sag_mm'), 'modes': [(m['mode'], 'held' if m['held'] else 'DROPPED', m['slip_mm'], m['sim_s'], m['wall_s']) for m in r_.get('modes', [])]}
                                     for r_ in a['rows'] if 'error' not in r_]
            elif plan == 'contact_descent':
                digest[plan][key] = {'free_air_lag_mm_by_settle': [rng(x) for x in a.get('free_air_lag_mm_by_settle_ticks', [])],
                                     'table_press': [(x.get('commanded_fingertip_above_table_mm'), x.get('status', [None])[:2], x.get('lag_mm_after_0_1_2_3_ticks'), x.get('measured_fingertip_above_table_mm')) for x in a['table_press'] if 'error' not in x],
                                     'place': [(x.get('support_estimate_error_mm'), x.get('gripper_opened', x.get('released')), x.get('stop_reason') or x.get('abort_reason'), x.get('release_fingertip_above_table_mm'),
                                                x.get('descent_lags_mm'), x.get('final_xy_error_mm'), x.get('final_tilt_deg')) for x in a['place'] if 'error' not in x]}
            elif plan == 'tracking':
                digest[plan][key] = {'error_mm_by_settle': [rng(x) for x in a['error_mm_by_settle_ticks']], 'failed_legs': a['failed_legs'],
                                     'legs': [(x['leg'], x['interaction'], x['error_mm_after_0_1_2_3_ticks'], x['z_error_mm'], x['action_sim_s']) for x in a['rows'] if x.get('status') and x['status'][0] in ('reached', 'completed')],
                                     'loaded': [(x.get('gauge'), x.get('lifted'), x.get('held_after'), [(l['leg'], l['error_mm_after_0_1_2_3_ticks'], l['z_error_mm']) for l in x.get('legs', [])]) for x in a['loaded'] if 'error' not in x]}
            elif plan == 'repeat_cycle':
                digest[plan][key] = {'success': f"{a['success']}/{a['trials']}", 'xy_error_mm': rng(a['xy_error_mm']), 'cycle_sim_s': rng(a['cycle_sim_s']), 'cycle_wall_s': rng(a['cycle_wall_s']),
                                     'rows': [(x.get('grip_state'), x.get('finger_sum_mm'), x.get('gripper_opened', x.get('released')), x.get('stop_reason') or x.get('abort_reason'), x.get('xy_error_mm'), x.get('final_tilt_deg'), x.get('yaw_change_deg')) for x in a['rows'] if 'error' not in x]}

out = ops_dir()/f'calibration-summary-{robot}.json'
out.write_text(json.dumps(digest, indent=1))
print('SUMMARY', out)
print(json.dumps(digest, indent=None, separators=(',', ':'))[:int(sys.argv[sys.argv.index('--chars') + 1]) if '--chars' in sys.argv else 6000])
