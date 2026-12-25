"""CPU tests of the local-policy layer with a fake robot and a scripted model server (no simulator, no model).

Run: <runtime python> -B test_lp.py
The fake robot returns results in the shapes recorded from real v0.3 runs (vision_ground localization,
grasp_plan ik_reachability, action_result / execution_status); session.backend and the composite results
(place_and_release gripper_opened / retreated, carry_to failed_step stage) follow harness v0.4.51.
"""
import json
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/'robodojo_generic')]
import formal_io
import lp_policy
import lp_samples
import robot_profile
from lp_mock_server import scripted, serve
from lp_skills import SKILLS, validate
from scipy.spatial.transform import Rotation

DOWN = Rotation.from_matrix(np.array([[0., 1., 0.], [0., 0., -1.], [-1., 0., 0.]])).as_quat().tolist()
TABLE = 0.75
NAMES = ['observe', 'vision_ground', 'grasp_plan', 'grasp_execute', 'grasp_and_verify', 'carry_to', 'place_and_release', 'move_to',
         'move_pose', 'set_gripper', 'recover_pose', 'wait_ticks', 'finish_episode', 'rotate_wrist', 'rotate_pitch']


class World:
    def __init__(self, root):
        self.public = root/'public'; (self.public/'task').mkdir(parents=True); (self.public/'observations').mkdir()
        (self.public/'task/mission.json').write_text(json.dumps({'task': 'Put the red block on the blue block.'}))
        self.control = root/'control'; self.control.mkdir()
        self.profile = robot_profile.load('b601'); self.tip = self.profile.fingertip
        self.home = {'left': [-.3, -.35, .95], 'right': [.3, -.35, .95]}
        self.pos = {a: list(p) for a, p in self.home.items()}; self.joints = {'left': [0.]*6, 'right': [0.]*6}
        self.fingers = {'left': [.044, .044], 'right': [.044, .044]}; self.command = {'left': 'open', 'right': 'open'}
        self.objects = {'red block': {'center': [-.2, -.1, TABLE + .02], 'size': [.04, .04, .04]},
                        'blue block': {'center': [-.05, -.15, TABLE + .02], 'size': [.04, .04, .04]},
                        'far cup': {'center': [.0, .9, TABLE + .04], 'size': [.06, .06, .08]}}
        self.held = {'left': None, 'right': None}; self.ticks = 0; self.calls = []; self.refs = {}; self.grasps = {}
        self.session = type('S', (), {})(); self.session.config = {'task': 'stack_blocks', 'protocol_notes': True, 'robot': 'b601'}
        # Since harness v0.4 (backend interface T2) the tools read robot state, time and the arm mounts through session.backend.
        kinematics = type('K', (), {'base_origin': staticmethod(lambda arm: [self.home[arm][0], self.home[arm][1] - .1, TABLE])})()
        self.session.backend = type('B', (), {'proprioception': staticmethod(self.proprioception), 'physics_step': staticmethod(lambda: 10*self.ticks),
                                              'idle_pump': staticmethod(lambda token: None), 'kinematics': staticmethod(lambda: kinematics)})()
        self.publisher = type('P', (), {})(); self.publisher.public = self.public; self.publisher.current = None
        self.publish()

    # -- the pieces of TaskTools / session / publisher the policy layer uses --------------
    def definitions(self): return [{'name': n} for n in NAMES]

    def proprioception(self):
        return {'end_effectors': {a: {'pose_xyz_xyzw': [*self.pos[a], *DOWN], 'gripper_finger_qpos': list(self.fingers[a]),
                                      'gripper_command_target': self.command[a], 'arm_joint_qpos': list(self.joints[a])} for a in self.pos}}

    def publish(self):
        oid = 'obs-' + uuid.uuid4().hex[:16]; cameras = {}
        for cam in formal_io.CAMERAS:
            d = self.public/'observations'/oid/cam; d.mkdir(parents=True)
            from PIL import Image
            Image.new('RGB', (640, 480), (90, 90, 90)).save(d/'rgb.jpg', quality=75)
            formal_io.write_depth(d/'depth.npz', np.full((480, 640), .5, np.float32))
            formal_io.save(d/'calibration.json', {'intrinsic_cv': [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
                                                  'cam2world_cv': [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 1.5], [0, 0, 0, 1]]})
            cameras[cam] = {'files': {k: {'path': f'/observations/{oid}/{cam}/{f}'} for k, f in (('rgb', 'rgb.jpg'), ('depth', 'depth.npz'), ('calibration', 'calibration.json'))}}
        self.publisher.current = {'observation_id': oid, 'proprioception': self.proprioception(), 'cameras': cameras}

    def action(self, name, status='reached', code=None, steps=10):
        self.ticks += steps
        if steps: self.publish()
        return {'tool_result': {'status': 'submitted'}, 'action_result': {'action_id': 'action-' + uuid.uuid4().hex[:8], 'state': 'completed',
                'executed_physics_steps': steps, 'result': {'action': name, 'execution_status': status, 'failure_code': code}}}

    def follow(self, arm):
        if self.held[arm]:
            o = self.objects[self.held[arm]]; o['center'] = [self.pos[arm][0], self.pos[arm][1], self.pos[arm][2] - self.tip]

    def reachable(self, arm, xy): return float(np.linalg.norm(np.array(xy) - np.array(self.home[arm][:2]))) < .45

    def invoke(self, name, a):
        self.calls.append((name, a))
        if name == 'observe':
            self.publish(); return {'packet': self.publisher.current, 'physics_advanced': False}
        if name == 'vision_ground':
            hits = [(k, o) for k, o in self.objects.items() if all(w in k for w in a['text'].split())]
            candidates = []
            for i, (k, o) in enumerate(hits[:a.get('max_candidates', 3)]):
                ref = 'target-' + uuid.uuid4().hex[:24]; self.refs[ref] = k; c = np.array(o['center']); s = np.array(o['size'])
                candidates.append({'rank': i, 'candidate_id': f'T{i}', 'target_ref': ref, 'localization': {'status': 'localized',
                    'center_xyz_m': c.tolist(), 'extent_xyz_m': s.tolist(), 'aabb_max_xyz_m': (c + s/2).tolist(),
                    'support_z_m': float(c[2] - s[2]/2), 'height_above_support_m': float(s[2])}})
            return {'success': True, 'status': 'candidates', 'candidates': candidates, 'observation_id': self.publisher.current['observation_id'],
                    'public_previews': [{'path': self.publisher.current['cameras']['head']['files']['rgb']['path']}] if candidates else []}
        if name == 'grasp_plan':
            key = self.refs[a['target_ref']]; cid = 'grasp-' + uuid.uuid4().hex[:24]; self.grasps[cid] = (a['arm'], key)
            return {'success': True, 'candidates': [{'candidate_id': cid, 'ik_reachability': {'reachable': self.reachable(a['arm'], self.objects[key]['center'][:2])}}]}
        if name == 'grasp_execute':
            arm, key = self.grasps[a['candidate_id']]; c = self.objects[key]['center']
            self.pos[arm] = [c[0], c[1], c[2] + self.tip]; self.joints[arm] = [.4]*6; self.at = (arm, key)
            return self.action(name)
        if name == 'grasp_and_verify':
            arm = a['arm']; self.command[arm] = 'close'; key = getattr(self, 'at', (None, None))
            if key[0] == arm: self.held[arm] = key[1]; self.fingers[arm] = [.02, .02]
            else: self.fingers[arm] = [.0005, .0005]
            self.pos[arm][2] += a.get('lift_m', .04); self.follow(arm); self.action(name)
            gap = sum(self.fingers[arm]); state, _ = self.profile.grip_state(self.fingers[arm])
            return {'arm': arm, 'grip_state': state, 'finger_sum_m': gap, 'lift_achieved_m': a.get('lift_m', .04)}
        if name in ('carry_to', 'move_to', 'move_pose'):
            if name == 'carry_to': arm, target = a['arm'], a['position_m']
            else:
                arm, t = next(iter(a['targets'].items()))
                target = t['position_m'] if 'position_m' in t else (np.array(self.pos[arm]) + np.array(t['translation_m'])).tolist()
            if not self.reachable(arm, target[:2]):
                out = self.action(name, 'planner_failed', 'ik_failed:move', 0)
                return {'reached': False, 'remaining_m': 1.0, 'stop_reason': 'ik_failed:move', 'failed_step': {'stage': 'carry', 'action_id': None,
                        'execution_status': 'planner_failed', 'failure_code': 'ik_failed:move', 'physics_steps': 0}} if name == 'carry_to' else out
            self.pos[arm] = [float(x) for x in target]; self.joints[arm] = [.4]*6; self.follow(arm); out = self.action(name)
            return {'reached': True, 'remaining_m': 0.0, 'failed_step': None} if name == 'carry_to' else out
        if name == 'place_and_release':
            arm = a['arm']
            if not self.reachable(arm, a['target_xy']): return {'gripper_opened': False, 'reason': 'above_not_reached', 'gripper_left_as_is': True}
            z = a['support_surface_z_m'] + a.get('held_below_fingertip_m', 0) + a.get('clearance_m', 0)
            self.pos[arm] = [a['target_xy'][0], a['target_xy'][1], z + self.tip]; self.follow(arm)
            key = self.held[arm]; self.held[arm] = None; self.at = (None, None)
            if key: self.objects[key]['center'][2] = a['support_surface_z_m'] + self.objects[key]['size'][2]/2
            self.fingers[arm] = [.044, .044]; self.command[arm] = 'open'; self.pos[arm][2] += a.get('retreat_m', .06); self.action(name)
            return {'gripper_opened': True, 'retreated': True, 'retreat_move_status': 'finished', 'stop_reason': 'reached_clearance',
                    'release_fingertip_m': [a['target_xy'][0], a['target_xy'][1], z]}
        if name == 'set_gripper':
            for arm, v in a['targets'].items():
                self.command[arm] = v; self.fingers[arm] = [.044, .044] if v == 'open' else [.0005, .0005]
                if v == 'open': self.held[arm] = None
            return self.action(name)
        if name == 'recover_pose':
            for arm in a['targets']: self.pos[arm] = list(self.home[arm]); self.joints[arm] = [0.]*6; self.follow(arm)
            return self.action(name)
        if name in ('wait_ticks', 'rotate_wrist', 'rotate_pitch'): return self.action(name)
        if name == 'finish_episode':
            (self.control/'policy-finish.json').write_text(json.dumps(a)); return {'accepted': True, 'evaluation_performed': False}
        raise ValueError('tool_disabled')


def step(skill, args, **text):
    return {'last': text.get('last', 'n/a'), 'seen': 'table with blocks', 'think': text.get('think', 'next step'), 'unsure': 'positions are estimates',
            'need': 'none', 'check': 'look at the images', 'action': {'skill': skill, 'args': args}}


def setup(replies, **options):
    root = Path(tempfile.mkdtemp(prefix='lp-test-')); world = World(root)
    server = serve(scripted(replies), report_usage=options.pop('report_usage', True))
    settings = {'id': 'mock', 'served_model': 'mock-model', 'endpoint': server.endpoint, 'max_steps_per_round': options.pop('max_steps', 6),
                'max_images': 3, 'schema': 'strict', 'pixels': 'norm1000', **options}
    (root/'local-policy.json').write_text(json.dumps(settings)); lp_policy._agent = None
    return root, world, server


def run_loop(root, world, rounds):
    """The run-loop contract of formal_worker: one policy call, then its tool calls, physics frozen during the call."""
    results = []
    for turn in range(rounds):
        before = world.ticks
        result = lp_policy.policy_call(root, world.publisher, world, turn, [])
        assert world.ticks == before, 'policy call advanced physics'
        assert set(result['output']['report']) == {'observation', 'judgement', 'uncertainty', 'needed_information', 'next_action', 'verification', 'previous_result'}
        assert result['output']['tool_calls'], 'an empty tool_calls list would end the run'
        for call in result['output']['tool_calls']: world.invoke(call['name'], json.loads(call['arguments']))
        results.append(result)
        if (world.control/'policy-finish.json').exists(): break
    return results


def test_stack_end_to_end():
    root, world, server = setup([
        step('find', {'name': 'red', 'description': 'red block'}), step('find', {'name': 'blue', 'description': 'blue block'}),
        step('pick', {'name': 'red'}),
        step('look', {'views': ['left_wrist']}), step('place', {'arm': 'left', 'on': 'blue'}),
        step('home', {'arms': 'both'}), step('finish', {'reason': 'red block placed on blue block, arms home'})])
    results = run_loop(root, world, 10); server.close()
    assert len(results) == 4, len(results)
    red, blue = world.objects['red block']['center'], world.objects['blue block']['center']
    assert abs(red[0] - blue[0]) < 1e-6 and abs(red[2] - (blue[2] + .04)) < 1e-6, (red, blue)
    assert (world.control/'policy-finish.json').exists() and world.held == {'left': None, 'right': None}
    agent = lp_policy._agent
    assert agent.ledger.holding == {'left': None, 'right': None} and agent.ledger.objects['red']['gen'] == -1
    assert results[0]['message'] == {**results[0]['message'], 'steps': 3, 'input_tokens': 3000, 'output_tokens': 240, 'token_counts_reported_by_server': True}
    assert all(len([c for c in r['messages'][1]['content'] if c['type'] == 'image_url']) <= 3 for r in server.requests)
    round1 = server.requests[3]['messages'][1]['content']                # first step after the pick
    assert 'holding red (not yet proven)' in round1[0]['text'] and 'is red between the left fingers' in round1[0]['text']
    assert len([c for c in round1 if c['type'] == 'image_url']) == 2      # head + wrist of the holding arm
    assert server.requests[0]['response_format']['json_schema']['strict'] is True
    audit = sorted((root/'local-policy/model-calls').glob('*-request.json'))
    assert len(audit) == 7 and (root/'local-policy/model-calls/system.txt').read_text() == agent.system
    assert 'base64' not in audit[0].read_text() and json.loads(audit[0].read_text())['images'][0]['sha256']
    assert len((root/'local-policy/samples.jsonl').read_text().splitlines()) == 7
    assert len(agent.system) < 6000 and 'recover_pose home' in agent.system       # short manual + the task's protocol note
    assert max(len(r['messages'][1]['content'][0]['text']) for r in server.requests) < 3000


def test_rejected_replies_cost_steps_not_rounds():
    root, world, server = setup(['I will pick the block.', step('pick', {'name': 'red'}), step('grab', {}),
                                 step('nudge', {'arm': 'left', 'dz': 0.5}), step('find', {'name': 'red', 'description': 'red block'}),
                                 step('pick', {'name': 'red', 'arm': 'left'})])
    results = run_loop(root, world, 1); server.close()
    assert results[0]['message']['rejected_replies'] == 4 and results[0]['message']['steps'] == 6
    assert world.held['left'] == 'red block'
    cards = [r['messages'][1]['content'][0]['text'] for r in server.requests]
    assert 'not a JSON object' in cards[1] and 'nothing remembered as' in cards[2] and 'unknown skill' in cards[3] and 'between -0.12 and 0.12' in cards[4]


def test_repeat_guard_and_pick_warning():
    far = {'name': 'cup'}
    root, world, server = setup([step('find', {'name': 'cup', 'description': 'far cup'}), step('pick', far),
                                 step('pick', far), step('pick', {'name': 'cup', 'arm': 'right'}),
                                 step('look', {'views': ['head']}), step('home', {'arms': 'both'})])
    results = run_loop(root, world, 3); server.close()
    cards = [r['messages'][1]['content'][0]['text'] for r in server.requests]
    assert 'already failed in round 1' in cards[3], cards[3]              # identical pick refused inside round 2
    assert results[1]['output']['tool_calls'][0]['arguments'] == json.dumps({'name': 'cup', 'arm': 'right'})
    assert 'has failed 2 times in a row' in cards[4] and 'no reachable grasp' in cards[2]
    assert not [c for c in world.calls if c[0] == 'grasp_execute']        # nothing was executed on an unreachable target
    queue = lp_samples.queue(root)
    assert queue['queued'] >= 3, queue


def test_finish_gate_bounces_once():
    root, world, server = setup([step('nudge', {'arm': 'left', 'dx': 0.05}), step('finish', {'reason': 'done'}),
                                 step('finish', {'reason': 'stopping anyway'})])
    run_loop(root, world, 2); server.close()
    card = server.requests[2]['messages'][1]['content'][0]['text']
    assert 'before finish: the left arm is not at its start pose' in card and (world.control/'policy-finish.json').exists()


def test_step_limit_inserts_look_and_point():
    root, world, server = setup([step('note', {'text': 'left arm is nearer'}), step('point', {'name': 'spot', 'camera': 'head', 'u': 500, 'v': 500}),
                                 step('look', {'views': ['head']})], max_steps=3, report_usage=False)
    results = run_loop(root, world, 1); server.close()
    assert results[0]['output'].get('harness_inserted_action') and results[0]['output']['tool_calls'][0]['name'] == 'look'
    assert results[0]['message']['input_tokens'] is None and results[0]['message']['token_counts_reported_by_server'] is False
    spot = lp_policy._agent.ledger.objects['spot']
    assert spot['kind'] == 'point' and np.allclose(spot['center'], [0, 0, 1.0], atol=2e-3), spot
    assert 'left arm is nearer' in lp_policy._agent.ledger.notes and lp_samples.queue(root)['queued'] == 3


def test_export_training_rows():
    root, world, server = setup([step('find', {'name': 'red', 'description': 'red block'}), step('pick', {'name': 'blue'}),
                                 step('pick', {'name': 'red'})])
    run_loop(root, world, 1); server.close()
    lp_samples.queue(root)
    (root/'local-policy/teacher-labels.jsonl').write_text(json.dumps({'sample': 2, 'reply': json.dumps(step('pick', {'name': 'red'}))}) + '\n')
    out = root/'train.jsonl'; written = lp_samples.export(root, out)
    assert written == {'teacher': 1, 'student': 2}, written
    row = json.loads(out.read_text().splitlines()[0])
    assert [m['role'] for m in row['messages']] == ['system', 'user', 'assistant'] and Path(row['messages'][1]['content'][1]['path']).is_file()


def test_schema_parse_and_seams():
    from lp_policy import parse, step_schema
    assert validate({'type': 'object', 'properties': SKILLS['move']['args'], 'required': ['arm']}, {'arm': 'left', 'xyz': [0, 0]}) == 'xyz must have 3 to 3 items'
    assert validate({'type': 'object', 'properties': SKILLS['find']['args'], 'required': ['name']}, {'name': 'Red Block'}).startswith('name must be a short lowercase')
    assert parse('```json\n' + json.dumps(step('wait', {'ticks': 5})) + '\n```')[0]['action']['skill'] == 'wait'
    assert parse('{"action": "pick"}')[1] and parse('{broken')[1]
    schema = step_schema(['pick', 'home'])
    assert [a['properties']['skill']['enum'] for a in schema['properties']['action']['anyOf']] == [['pick'], ['home']]
    from lp_client import LocalChat
    try: LocalChat({'endpoint': 'http://example.com/v1'}, Path(tempfile.mkdtemp()), Path('.')); raise AssertionError('remote endpoint accepted')
    except ValueError: pass
    from lp_worker import InlineExecutor
    with InlineExecutor(max_workers=1) as pool:
        assert pool.submit(lambda x: x + 1, 1).result() == 2 and isinstance(pool.submit(lambda: 1/0).exception(), ZeroDivisionError)
    import lp_launch
    run = Path(tempfile.mkdtemp()); (run/'request.json').write_text(json.dumps({'model': 'gpt-6-astra', 'effort': 'high'}))
    argv, env = lp_launch.rewrite(['python', '-B', '/x/robodojo_generic/formal_worker.py', '--run', str(run), '--mode', 'formal'], {'PYTHONPATH': '/a'},
                                  {'id': 'qwen-3.8-27b'}, 'models/qwen-27b.json')
    assert argv[2].endswith('local_policy/lp_worker.py') and env['PYTHONPATH'].endswith(':/a')
    assert json.loads((run/'request.json').read_text())['model'] == 'qwen-3.8-27b' and (run/'local-policy.json').is_file()


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for test in tests:
        test(); print('ok', test.__name__)
    print(f'{len(tests)}/{len(tests)} passed')
