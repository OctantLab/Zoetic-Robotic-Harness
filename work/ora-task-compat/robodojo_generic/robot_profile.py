"""Robot profiles (harness v0.3): one data file per arm instead of per-robot branches.

A profile holds the facts the generic harness needs about an embodiment: controlled
frame, fingertip/pad offsets, gripper thresholds, resource needs, the public design
bundle shown to the policy, and the robot-specific sentences of the policy manuals.
It references ORA's embodiment descriptor and can be cross-checked against it.
Adding an arm = adding robots/<id>.json (+ an adapter for its simulator registration).
"""
import json
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT = 'b601'
QUERY_SENTENCE = {'classic': 'Query those\nresults by action ID.', 'composite': 'Results are returned directly\nwith each call.'}


class Profile(dict):
    @property
    def id(self): return self['id']
    @property
    def fingertip(self): return float(self['fingertip_offset_m'])

    def render(self, text, toolset='classic'):
        """Fill {{TOKEN}} placeholders of manuals/tool descriptions for this robot."""
        for key, value in self['text'].items():
            text = text.replace('{{' + key + '}}', value)
        import prompt_mode
        return prompt_mode.render(text.replace('{{QUERY_SENTENCE}}', QUERY_SENTENCE[toolset]))

    def manual(self, name, toolset='classic'):
        return self.render((HERE/name).read_text(), toolset)

    def grip_state(self, finger_qpos):
        """Three-level estimate from measured finger joints after a close: never proof of a grasp."""
        gap = float(sum(abs(float(x)) for x in finger_qpos)); g = self['gripper']
        state = 'empty' if gap < g['empty_close_finger_sum_m'] else 'thin_or_uncertain' if gap < g['thin_object_finger_sum_m'] else 'holding'
        return state, gap

    def verify_against_ora(self):
        """Compare profile facts against ORA's embodiment descriptor (including finger contact geometry)."""
        path = ROOT/self['ora_descriptor']; rows = []
        if not path.is_file(): return {'descriptor': str(self['ora_descriptor']), 'available': False, 'passed': False}
        d = json.loads(path.read_text())
        cps = (d.get('control') or {}).get('controlled_points') or []
        if not cps:
            return {'descriptor': str(self['ora_descriptor']), 'descriptor_id': d.get('descriptor_id'), 'available': True, 'checks': [], 'passed': False, 'reason': 'missing_controlled_points'}
        cp = cps[0]
        rows.append(('controlled_link', cp['source_name'], self['controlled_link']))
        rows.append(('approach_axis', cp['local_axes']['approach'], self['approach_axis_local']))
        rows.append(('jaw_axis', cp['local_axes']['closing'], self['jaw_axis_local']))
        if len(cps) > 1:
            rows.append(('all_controlled_links', [p['source_name'] for p in cps], [self['controlled_link']]*len(cps)))
        grippers = (d.get('geometry') or {}).get('grippers') or []
        g0 = grippers[0] if grippers else {}
        if g0.get('opening_mode') is not None:
            expected_mode = 'symmetric' if (self.get('line_motion_options') or {}).get('symmetric_jaw', True) else g0.get('opening_mode')
            rows.append(('gripper_opening_mode', g0.get('opening_mode'), expected_mode))
        fingers = ((g0.get('contact_geometry') or {}).get('fingers') or [])
        jaw = [float(v) for v in self['jaw_axis_local']]
        approach = [float(v) for v in self['approach_axis_local']]
        if len(fingers) == 2:
            dirs = [[float(v) for v in f.get('opening_direction_local', ())] for f in fingers]
            aligned = all(len(v) == 3 and abs(sum(a*b for a, b in zip(v, jaw))) > .999 for v in dirs)
            opposing = all(len(v) == 3 for v in dirs) and sum(a*b for a, b in zip(dirs[0], dirs[1])) < -.999
            rows.append(('jaw_opening_axes', {'aligned': aligned, 'opposing': opposing}, {'aligned': True, 'opposing': True}))
            tips = []
            for f in fingers:
                bounds = f.get('collision_bounds_m') or {}
                hi = bounds.get('maximum') or ()
                lo = bounds.get('minimum') or ()
                if len(hi) == 3 and len(lo) == 3:
                    val = max(sum(float(a)*b for a, b in zip(hi, approach)), sum(float(a)*b for a, b in zip(lo, approach)))
                    tips.append(round(val, 4) + 0.0)
            if len(tips) == 2:
                rows.append(('finger_distal_tip_m', round(max(tips), 4) + 0.0, round(float(self['fingertip_offset_m']), 4) + 0.0))
        ref = (g0.get('reference_parameters') or {})
        if ref.get('pad_approach_interval_m') and self.get('finger_pad_span_m'):
            rows.append(('finger_pad_span_m', ref['pad_approach_interval_m'], self['finger_pad_span_m']))
            rows.append(('fingertip_offset_m', ref['pad_approach_interval_m'][1], self['fingertip_offset_m']))
        if ref.get('contact_center_distance_m') is not None:
            rows.append(('pad_centre_offset_m', ref['contact_center_distance_m'], self['pad_centre_offset_m']))
        if ref.get('nominal_maximum_aperture_m') is not None:
            rows.append(('nominal_max_aperture_m', ref['nominal_maximum_aperture_m'], self['nominal_max_aperture_m']))
        missing_ref = [k for k in ('pad_approach_interval_m', 'contact_center_distance_m', 'nominal_maximum_aperture_m') if ref.get(k) is None]
        checks = [{'field': k, 'ora': a, 'profile': b, 'match': json.dumps(a) == json.dumps(b)} for k, a, b in rows]
        return {'descriptor': str(self['ora_descriptor']), 'descriptor_id': d.get('descriptor_id'), 'available': True,
                'reference_parameters_present': bool(ref), 'missing_reference_parameters': missing_ref,
                'checks': checks, 'passed': bool(checks) and all(c['match'] for c in checks)}


@lru_cache(maxsize=None)
def load(robot=None):
    robot = robot or DEFAULT
    path = HERE/'robots'/f'{robot}.json'
    if not path.is_file(): raise ValueError(f'unknown robot profile {robot}')
    return Profile(json.loads(path.read_text()))


def available():
    return sorted(p.stem for p in (HERE/'robots').glob('*.json'))
