"""Focused boundary regression tests; physical tests live in mechanism_checks."""
from pathlib import Path
import io
import json
import sys
import unittest
import zipfile
import os
from unittest.mock import patch
import numpy as np
from formal_io import ROOT,save,write_depth,read_depth_bytes,read_artifact,public_feedback,READ_ONLY,WRITABLE
sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import new_run


def _session(clock,**extra):
    """A session as the action channel reads it since the backend interface (T2): configuration, and the physics clock
    and the robot's own readings through session.backend. v0.4.46 (Codex review 2026-11-17, item 14): the two skill tests
    below still built the pre-interface session (_clock, _proprioception, no config) and had failed since then."""
    from types import SimpleNamespace
    backend=SimpleNamespace(physics_step=clock,proprioception=lambda:{'end_effectors':{}},hold=lambda arms,kind:None,guard_control=lambda stop:None)
    return SimpleNamespace(_run_native_control=lambda **kw:0,_clock=clock,status=lambda:{'terminal':False},
        _proprioception=lambda:{'end_effectors':{}},robots={},config={},backend=backend,is_terminal=False,**extra)


class Boundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_root=new_run('ora-task-compat/stack_blocks','unit')
        cls.public=cls.data_root/'public';cls.public.mkdir()
        for n in READ_ONLY+WRITABLE:(cls.public/n).mkdir()

    def test_depth_roundtrip_bit_patterns(self):
        a=np.arange(640*480,dtype=np.float32).reshape(480,640)
        a.view(np.uint32)[0,:5]=[0x7fc01234,0x7f800000,0xff800000,0x80000000,0x00000001]
        path=self.data_root/'depth.npz';write_depth(path,a)
        self.assertEqual(a.tobytes(),read_depth_bytes(path.read_bytes()).tobytes())

    def test_depth_extra_members_and_wrong_shape_refused(self):
        b=io.BytesIO()
        with zipfile.ZipFile(b,'w') as z:z.writestr('other.npy',b'bad')
        with self.assertRaises(ValueError):read_depth_bytes(b.getvalue())
        with self.assertRaises(ValueError):write_depth(self.data_root/'invalid.npz',np.zeros((1,1),dtype=np.float32))

    def test_artifact_boundary(self):
        (self.public/'work/good.txt').write_text('allowed')
        private=self.data_root/'private.txt';private.write_text('private')
        (self.public/'work/escape').symlink_to(private)
        self.assertEqual(read_artifact(self.public,'/work/good.txt')['text'],'allowed')
        for path in (str(private),'/work/../private.txt','/work/escape','/work//good.txt'):
            with self.assertRaises((ValueError,OSError)):read_artifact(self.public,path)

    def test_receipt_projection_excludes_private_channels(self):
        raw={'action_id':'a','execution_status':'not_reached','state_changed':True,
             'after':{'left':{'gripper_finger_qpos':[.02,.02]}},'task_success':True,
             'official_success':True,'terminal_after_action':True,'control_trace':{'path':'private/secret'},
             'ik_attempts':[{'private_truth':'sentinel'}], 'arms':{'left':{'pose_error':{'translation_m':.02},'secret':'sentinel'}}}
        out=public_feedback(raw)
        self.assertEqual(out['execution_status'],'not_reached')
        self.assertNotIn('sentinel',json.dumps(out));self.assertNotIn('private/secret',json.dumps(out))
        self.assertFalse(any(k in out for k in ('task_success','terminal_after_action','official_success')))

    def test_model_route_and_missing_lease_refused_before_spawn(self):
        from model_backends import Transport
        for family,route in [('sam3','/v1/segment-point'),('grasp','/v1/grasp-proposals')]:
            transport=Transport(self.data_root,family)
            with patch.dict(os.environ,{},clear=True),patch('model_backends.subprocess.run') as spawn:
                with self.assertRaises(ValueError):transport.post('http://127.0.0.1/private',json={})
                with self.assertRaises(RuntimeError):transport.post('http://127.0.0.1'+route,json={})
                spawn.assert_not_called()

    def test_model_result_projection_hides_private_details(self):
        from formal_tools import TaskTools
        from types import SimpleNamespace
        tools=TaskTools.__new__(TaskTools);tools.publisher=SimpleNamespace(raw_names={})
        raw={'candidate_id':'candidate-current','image_base64':'private-image','official_success':True,
             'model_path':'/home/example/private','nested':{'source_root':'private','score':.8}}
        out=tools.project(raw)
        self.assertEqual(out['nested'],{'score':.8});self.assertEqual(out['candidate_id'],'candidate-current')
        self.assertNotIn('/home/',str(out));self.assertNotIn('private-image',str(out))

    def test_oblique_candidates_preserve_contact_pivot_and_approach_distance(self):
        from oblique_candidates import ObliqueTopDownProposer
        base={'candidate_id':'sensor-estimate','grasp_center_xyz_m':[.1,.2,.8],
              'pregrasp_center_xyz_m':[.1,.2,.84], 'approach_world':[0.,0.,-1.],
              'jaw_world':[1.,0.,0.], 'rank':0}
        compiler={'controlled_point_to_contact_baseline_m':-.0075}
        bounds={k:[-2.,2.] for k in ('x','y','z')}
        candidates=ObliqueTopDownProposer.expand([base],compiler,bounds,32)
        self.assertEqual(len(candidates),7)
        self.assertEqual(len({c['candidate_id'] for c in candidates}),7)
        expected=np.array([.1,.2,.8075])
        for c in candidates:
            approach=np.asarray(c['approach_world']);contact=np.asarray(c['grasp_center_xyz_m'])
            np.testing.assert_allclose(contact-.0075*approach,expected,atol=1e-12)
            np.testing.assert_allclose(contact-np.asarray(c['pregrasp_center_xyz_m']),.04*approach,atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.norm(approach)),1.)
            self.assertAlmostEqual(float(approach@c['jaw_world']),0.)
        shifted={**base,'grasp_center_xyz_m':[.4,.2,.8],'pregrasp_center_xyz_m':[.4,.2,.84]}
        moved=ObliqueTopDownProposer.expand([shifted],compiler,bounds,32)
        for before,after in zip(candidates,moved):
            np.testing.assert_allclose(np.asarray(after['grasp_center_xyz_m'])-before['grasp_center_xyz_m'],[.3,0.,0.],atol=1e-12)

    def test_oblique_candidates_tilt_away_from_arm_base_with_bounded_raise(self):
        from oblique_candidates import ObliqueTopDownProposer
        base=[{'candidate_id':'jaw-x','grasp_center_xyz_m':[.1,-.03,.772],'pregrasp_center_xyz_m':[.1,-.03,.812],
               'approach_world':[0.,0.,-1.],'jaw_world':[1.,0.,0.],'rank':0},
              {'candidate_id':'jaw-y','grasp_center_xyz_m':[.1,-.03,.772],'pregrasp_center_xyz_m':[.1,-.03,.812],
               'approach_world':[0.,0.,-1.],'jaw_world':[0.,1.,0.],'rank':1}]
        compiler={'controlled_point_to_contact_baseline_m':-.0075}
        bounds={k:[-2.,2.] for k in ('x','y','z')}
        origin=[.3,-.45,.765];top=.795
        candidates=ObliqueTopDownProposer.expand(base,compiler,bounds,32,base_origin=origin,top_z=top)
        outward=np.array([.1-.3,-.03+.45,0.]);outward/=np.linalg.norm(outward)
        tilted=[c for c in candidates if abs(c['approach_world'][2])<.999]
        self.assertTrue(tilted)
        self.assertEqual(candidates[-2:],[{**b,'source_index':len(candidates)-2+i,'rank':len(candidates)-2+i} for i,b in enumerate(base)])
        for c in tilted:
            approach=np.asarray(c['approach_world'])
            self.assertGreater(float(approach@outward),.4)  # away from the arm base
            self.assertAlmostEqual(float(approach@c['jaw_world']),0.)
            pad=np.asarray(c['grasp_center_xyz_m'])-.0075*approach
            self.assertLessEqual(pad[2],top-ObliqueTopDownProposer.TOP_MARGIN_M+1e-9)
            np.testing.assert_allclose(np.asarray(c['grasp_center_xyz_m'])-c['pregrasp_center_xyz_m'],.04*approach,atol=1e-12)
        self.assertEqual(len({c['candidate_id'] for c in candidates}),len(candidates))
        self.assertTrue(all(c['jaw_world']==[1.,0.,0.] for c in tilted))  # jaw-y would tilt sideways

    def test_committed_skill_refusal_has_queryable_terminal_and_no_dispatch(self):
        from formal_execution import ActionChannel
        from types import SimpleNamespace
        session=_session(lambda:0)
        publisher=SimpleNamespace(raw=({'observation_id':'obs-unit'},self.data_root),publish=lambda:None)
        ledger=[]
        runtime=SimpleNamespace(drive_skill_stage=lambda *a,**kw:{'kind':'refusal','reason':'candidate_not_admitted'},
            build_skill_receipt=lambda **kw:ledger.append(kw) or {})
        channel=ActionChannel(self.data_root,session);channel.publisher=publisher
        channel.skill_tools=SimpleNamespace(runtime=runtime,refresh_pointer=lambda:None)
        action={'schema':'ora-skill-sequence-action.v1','action_id':'skill-unit','observation_id':'obs-unit',
            'bound_observation_sha256':'unit','action':'execute_skill_sequence',
            'arguments':{'skill':'grasp_execute','candidate_id':'candidate-unit','rationale':'unit boundary',
                         'stop_before_commit':False,'sequence':['open','pregrasp'],'resume_from':0}}
        result=channel.execute(action)
        self.assertTrue(result['terminal']);self.assertEqual(result['result']['execution_status'],'aborted')
        self.assertEqual(result['result']['dispatched_stage_actions'],0)
        self.assertEqual(channel.query(action['action_id']),result)
        self.assertEqual(channel.execute(action),result);self.assertEqual(len(ledger),1)

    def test_skill_fault_keeps_completed_stage_and_partial_steps(self):
        from formal_execution import ActionChannel
        from types import SimpleNamespace
        tick=[0];ledger=[]
        def execute(action):
            tick[0]+=1
            return {'action_id':action['action_id'],'execution_status':'reached','consumed':True}
        session=_session(lambda:tick[0],execute=execute)
        publisher=SimpleNamespace(raw=({'observation_id':'obs-unit'},self.data_root),publish=lambda:None)
        def drive(action,**kw):
            if kw['stage_index']:raise RuntimeError('injected next-stage fault')
            return {'kind':'mutation','action':{'schema':'ora-motion-action.v3',
                'action_id':action['action_id']+':00-open','observation_id':action['observation_id'],
                'bound_observation_sha256':action['bound_observation_sha256'],'action':'wait','arguments':{'ticks':1}}}
        runtime=SimpleNamespace(drive_skill_stage=drive,build_skill_receipt=lambda **kw:ledger.append(kw) or {})
        channel=ActionChannel(self.data_root,session);channel.publisher=publisher
        channel.skill_tools=SimpleNamespace(runtime=runtime,refresh_pointer=lambda:None)
        action={'schema':'ora-skill-sequence-action.v1','action_id':'partial-skill-unit','observation_id':'obs-unit',
            'bound_observation_sha256':'unit','action':'execute_skill_sequence',
            'arguments':{'skill':'grasp_execute','candidate_id':'candidate-unit','rationale':'unit boundary',
                         'stop_before_commit':False,'sequence':['open','pregrasp'],'resume_from':0}}
        result=channel.execute(action)
        self.assertEqual(result['state'],'failed');self.assertEqual(result['executed_physics_steps'],1)
        self.assertEqual(result['stages'][0]['status'],'executed')
        self.assertEqual(result['stages'][1]['reason'],'stage_driver_fault')
        self.assertEqual(channel.query(action['action_id']),result);self.assertEqual(len(ledger),1)


if __name__=='__main__':unittest.main(verbosity=2)
