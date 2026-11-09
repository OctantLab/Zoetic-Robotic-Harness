"""Focused boundary regression tests; physical tests live in mechanism_checks."""
from pathlib import Path
import io
import json
import sys
import unittest
import zipfile
import numpy as np
from formal_io import ROOT,save,write_depth,read_depth_bytes,read_artifact,public_feedback,READ_ONLY,WRITABLE
sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import new_run


class Boundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_root=new_run('ora-task-compat/match_and_pick_from_conveyor','unit')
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

    def test_swept_path_rejects_obstacle_between_clear_endpoints(self):
        import observed_clearance as c
        from types import SimpleNamespace
        from unittest.mock import patch
        session=SimpleNamespace(_proprioception=lambda:{'end_effectors':{'left':{'arm_joint_qpos':[0.]}}})
        def spheres(_session,_arm,q):return np.array([[q[0],0.,0.]]),np.array([.02]),['moving_link']
        with patch.object(c,'world_spheres',spheres):
            self.assertFalse(c.screen(session,{'left':[1.]},np.array([[.5,0.,0.]]))['passed'])
            self.assertTrue(c.screen(session,{'left':[1.]},np.array([[.5,1.,0.]]))['passed'])

    def test_contact_segment_exempts_only_fingers_near_their_endpoint(self):
        import observed_clearance as c
        from types import SimpleNamespace
        from unittest.mock import patch
        session=SimpleNamespace(_proprioception=lambda:{'end_effectors':{'left':{'arm_joint_qpos':[0.]}}})
        target=np.array([[1.,0.,0.]])  # the object at the commanded finger endpoint
        def fingers(_s,_a,q):return np.array([[q[0],0.,0.]]),np.array([.01]),['gripper_left']
        def wrist(_s,_a,q):return np.array([[q[0],0.,0.],[q[0],0.,0.]]),np.array([.01,.01]),['gripper_left','link6']
        with patch.object(c,'world_spheres',fingers):
            self.assertFalse(c.screen(session,{'left':[1.]},target)['passed'])  # free-space move keeps the margin
            self.assertTrue(c.screen(session,{'left':[1.]},target,contact_segment=True)['passed'])
            other=np.array([[1.,0.,0.],[.5,0.,0.]])  # a second surface on the way, outside the endpoint radius
            self.assertFalse(c.screen(session,{'left':[1.]},other,contact_segment=True)['passed'])
        with patch.object(c,'world_spheres',wrist):
            self.assertFalse(c.screen(session,{'left':[1.]},target,contact_segment=True)['passed'])  # non-finger link still checked

    def test_grasp_backend_uses_b601_standoff_and_geometric_fallback(self):
        from isolated_service import backends,STANDOFF_M
        from oblique_candidates import ObliqueTopDownProposer
        root=new_run('ora-task-compat/match_and_pick_from_conveyor','unit')
        _,grasp=backends(root)
        self.assertEqual(STANDOFF_M,.04)
        self.assertEqual(grasp.contact_backend.hover_offset_m,.04)
        self.assertIsInstance(grasp.topdown_backend,ObliqueTopDownProposer)
        self.assertEqual(grasp.topdown_backend.base.hover_offset_m,.04)

    def test_path_refusal_releases_controller_journal_for_next_action(self):
        import observed_clearance as c
        from types import SimpleNamespace
        from unittest.mock import patch
        from ora.environment.backends.robodojo import motion_stall
        root=new_run('ora-task-compat/match_and_pick_from_conveyor','unit')
        session=SimpleNamespace(output_root=root,action_sequence=19)
        journal=root/'controller'/'action-0019.jsonl';journal.parent.mkdir();journal.touch()
        calls=[]
        original=motion_stall.drive_until_settled
        try:
            with patch.object(motion_stall,'drive_until_settled',lambda execution,**kw:calls.append(kw) or 'driven'):
                c.install(session,root)
                with patch.object(c,'capture_cloud',lambda s:(np.zeros((1,3)),'unit')), \
                     patch.object(c,'screen',lambda s,t,cl,**kw:{'passed':False,'arms':[]}):
                    with self.assertRaisesRegex(ValueError,'blocks sampled arm path'):
                        motion_stall.drive_until_settled(SimpleNamespace(session=session),joint_targets={'left':[0.]},segment='move')
                self.assertFalse(journal.exists())  # the next action may open action-0019.jsonl again
                kept=list(journal.parent.glob('action-0019.refused-*.jsonl'));self.assertEqual(len(kept),1)
                record=json.loads(next((root/'path-screen').glob('0019-move-refused-*.json')).read_text())
                self.assertEqual(record['refused_journal']['physics_samples'],0)
                self.assertEqual(calls,[])  # refused before any drive
                journal.touch()  # the next action's own journal
                with patch.object(c,'capture_cloud',lambda s:(np.zeros((1,3)),'unit')), \
                     patch.object(c,'screen',lambda s,t,cl,**kw:{'passed':True,'arms':[]}):
                    self.assertEqual(motion_stall.drive_until_settled(SimpleNamespace(session=session),joint_targets={'left':[0.]},segment='move'),'driven')
                self.assertTrue(journal.exists())
        finally:
            motion_stall.drive_until_settled=original

    def test_missing_velocity_window_does_not_qualify_zero_speed(self):
        from controller import velocity_feedback
        from types import SimpleNamespace
        import torch
        robot=SimpleNamespace(arm_joint_indices=[0]);raw=torch.tensor([[.03]])
        art=SimpleNamespace(root_physx_view=SimpleNamespace(get_dof_velocities=lambda:raw),data=SimpleNamespace(joint_vel=raw))
        s=SimpleNamespace(robots={'left':robot},environment=SimpleNamespace(robot_manager=SimpleNamespace(robot_key=[art],robot_list=[robot])),
                          encoder_history={'left':[(0,np.array([1.])),(1,np.array([1.]))]},_clock=lambda:1)
        value=velocity_feedback(s,'left')
        self.assertIsNone(value['encoder_window_speed_max_rad_s'])
        self.assertGreater(value['raw_vs_encoder_max_difference_rad_s'],.029)

    def test_model_service_deadline_keeps_terminal_audit(self):
        import os,subprocess
        from unittest.mock import patch
        from isolated_service import Client
        run=self.data_root/'service-timeout';run.mkdir()
        with patch.dict(os.environ,{'CONVEYOR_GPU_LOCK_HELD':'1'}), patch('isolated_service.subprocess.run',
                side_effect=subprocess.TimeoutExpired(['test-only'],360)):
            with self.assertRaises(RuntimeError):Client(run,'segmentation').request('/healthz')
        audit=json.loads(next((run/'isolated-services').glob('*/audit.json')).read_text())
        self.assertTrue(audit['terminal']);self.assertTrue(audit['process_exited'])
        self.assertEqual(audit['error'],'model_service_deadline')

    def test_numeric_model_metadata_is_lossless_json_and_nonfinite_rejected(self):
        p=self.data_root/'model-metadata.json'
        save(p,{'transform':np.eye(4),'score':np.float32(.5),'count':np.int64(3)})
        d=json.loads(p.read_text());self.assertEqual(d['transform'],np.eye(4).tolist())
        self.assertEqual(d['score'],.5);self.assertEqual(d['count'],3)
        with self.assertRaises(ValueError):save(p,{'value':np.array([float('nan')])})


if __name__=='__main__':unittest.main(verbosity=2)
