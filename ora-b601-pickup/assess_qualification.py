"""Host-only post-run qualification statistics; never a policy-facing score."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from analyze_stop_causes import analyze


def assess(run):
    run = Path(run)
    diagnostic = analyze(run)
    rows = [json.loads(line) for line in (run/'private-vial-motion.jsonl').read_text().splitlines()]
    end = rows[-1]['sim_seconds']
    hold = [r for r in rows if r['sim_seconds'] >= end-.4-1e-8]
    vials = []
    for i in range(2):
        initial = rows[0]['vials'][i]['position'][2]
        gains = [r['vials'][i]['position'][2]-initial for r in rows]
        raised = [r for r in rows if r['vials'][i]['position'][2]-initial >= .015]
        following = {}
        for arm in ('left', 'right'):
            def relative(group):
                positions = []
                for r in group:
                    tool = np.asarray(r['end_effectors_xyz_wxyz'][arm])
                    rotation = Rotation.from_quat([*tool[4:7], tool[3]])
                    positions.append(rotation.inv().apply(np.asarray(r['vials'][i]['position'])-tool[:3]))
                return np.asarray(positions)
            def spread(group):
                points = relative(group)
                return float(np.max(np.linalg.norm(points-points[0], axis=1))) if len(points)>1 else None
            following[arm] = {'relative_position_drift_raised_m':spread(raised),
                              'relative_position_drift_final_0_4s_m':spread(hold)}
        vials.append({'index':i+1,'maximum_height_gain_m':max(gains),'final_height_gain_m':gains[-1],
            'final_hold_window_sim_s':hold[-1]['sim_seconds']-hold[0]['sim_seconds'],
            'minimum_height_gain_in_hold_m':min(r['vials'][i]['position'][2]-initial for r in hold),
            'peak_speed_in_hold_m_s':max(float(np.linalg.norm(r['vials'][i]['velocity'])) for r in hold),
            'following':following,'raised_samples':len(raised)})
    result={'host_only':True,'policy_already_stopped':True,'private_data_never_fed_to_policy':True,
        'vials':vials,'stop_analysis':diagnostic,'visual_review_required':True,
        'verified_task_success':None,
        'limitations':['Rigid-body origin height is not lowest surface clearance.',
            'Relative drift measures following/stability; visual evidence and grasp contacts must also be reviewed.',
            'Contact coverage is sampled robot contacts; no complete visual/cooked-mesh/continuous penetration certificate.',
            'Finite positive mass and inertia do not certify agreement with a physical robot.']}
    (run/'private-qualification-assessment.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args()
    result=assess(args.run)
    print(json.dumps({'vials':result['vials'],'failure_counts':result['stop_analysis']['failure_counts']},indent=2))
