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
from isaac_storage import ensure_storage
import uuid


class Boundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_root=ensure_storage(min_free_gib=1)/'work/ora-task-compat/stack_blocks_by_language'/('unit-'+uuid.uuid4().hex[:8]);cls.data_root.mkdir()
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


    def test_task_tool_surface_has_no_model_tools(self):
        from formal_tools import ALLOWED,DISABLED,DisabledBackend
        self.assertFalse(ALLOWED & DISABLED)
        for name in ('vision_segment','grasp_plan','grasp_execute','check_task'):
            self.assertNotIn(name,ALLOWED)
        with self.assertRaises(RuntimeError):DisabledBackend().propose

    def test_strict_pose_thresholds(self):
        sys.path.insert(0,str(ROOT/'ORA'))
        from tracked_control import strict_pose
        base=[0,0,0,0,0,0,1]
        self.assertTrue(strict_pose(base,[.0029,0,0,0,0,0,1]))
        self.assertFalse(strict_pose(base,[.0031,0,0,0,0,0,1]))
        self.assertFalse(strict_pose(base,[0,0,0,0,0,np.sin(.016/2),np.cos(.016/2)]))

if __name__=='__main__':unittest.main(verbosity=2)
