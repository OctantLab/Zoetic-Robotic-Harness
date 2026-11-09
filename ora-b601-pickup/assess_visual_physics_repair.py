"""Offline evidence checks for the visual/physical repair. Never used by policy."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from assess_qualification import assess
from ora.agent.tools.observed_clearance import box_corners


def assess_repair(run):
    run=Path(run); base=assess(run)
    def rows(name):
        path=run/name
        return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    gates=rows('render-synchronization.jsonl')
    final=[g['samples'][-1].get('robot_geometry') for g in gates if g['samples']]
    valid=bool(final) and all(v and v['passed'] for v in final) and all(g['matched'] for g in gates)
    position=max((r['position_error_m'] for g in final if g for r in g['checks']),default=None)
    angle=max((r['angle_error_rad'] for g in final if g for r in g['checks']),default=None)
    placement=json.loads((run/'private-vial-placement.json').read_text())
    table=float(placement['table_bounds'][1][2])
    mount=json.loads((run/'camera-mount-reset-repair.json').read_text())
    rot=Rotation.from_euler('XYZ',mount['mount_intrinsic_xyz_deg'],degrees=True).as_matrix()
    # Generic housing is behind the optical plane, identical to the public gate.
    corners=box_corners([-.03,-.012,.005],[.03,.012,.029])@rot.T+mount['mount_position_m']
    minimum={arm:float('inf') for arm in ('left','right')}
    for record in rows('private-vial-motion.jsonl'):
        for arm,ee in record['end_effectors_xyz_wxyz'].items():
            R=Rotation.from_quat([*ee[4:7],ee[3]]).as_matrix()
            z=float((corners@R.T+ee[:3])[:,2].min())
            minimum[arm]=min(minimum[arm],z-table)
    camera={k:(v if np.isfinite(v) else None) for k,v in minimum.items()}
    actions=base['stop_analysis']['actions']
    pairs=[p for a in actions for p in a['private_contact_pairs'] if p['force_bearing_samples']]
    non_vial=[p for p in pairs if '/Vial_' not in p['actor1']]
    penetration=max([max(0.,-(p['minimum_reported_separation_m'] or 0.)) for p in pairs] or [0.])
    selected=max(base['vials'],key=lambda v:v['maximum_height_gain_m'])
    contact=[p for p in pairs if p['actor1'].endswith('/Vial_'+str(selected['index']))]
    bilateral=all(any(p['actor0'].endswith('/'+finger) for p in contact) for finger in ('gripper_left','gripper_right'))
    drift=min([v['relative_position_drift_raised_m'] for v in selected['following'].values() if v['relative_position_drift_raised_m'] is not None] or [float('inf')])
    physical=selected['minimum_height_gain_in_hold_m']>=.10 and drift<.005 and bilateral
    result={'run':str(run.resolve()),'host_only':True,'no_llm_called':True,
        'render_quality':{'passed':valid,'captures':len(gates),'max_render_calls':max([len(g['samples']) for g in gates] or [0]),
            'max_accepted_link_position_error_m':position,'max_accepted_link_angle_error_rad':angle,
            'scope':'visible robot links in the three render products; unseen geometry not certified'},
        'camera_housing_clearance_m':camera,'camera_clearance_passed':all(v is not None and v>=.005 for v in camera.values()),
        'contact_check':{'maximum_force_bearing_penetration_m':penetration,'acceptance_limit_m':.0005,
            'non_vial_force_bearing_pairs':non_vial,'passed':not non_vial and penetration<=.0005,
            'scope':'recorded force-bearing contact pairs; not all cooked geometry or continuous intersections'},
        'selected_vial':selected,'bilateral_contact_recorded':bilateral,'height_follow_hold_passed':physical,
        'manual_visual_review_required':True,'verified_task_success':None,
        'all_automatic_checks_passed':valid and all(v is not None and v>=.005 for v in camera.values()) and not non_vial and penetration<=.0005 and physical}
    (run/'repair-verification.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    import sys
    print(json.dumps(assess_repair(Path(sys.argv[1])),indent=2))
