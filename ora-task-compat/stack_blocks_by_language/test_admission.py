"""Authorization/proof and smoke bounds without starting a model or simulator."""
import json,sys,unittest,uuid
from copy import deepcopy
from pathlib import Path
from formal_io import ROOT,save
sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import ensure_storage


class Admission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=ensure_storage(min_free_gib=1)/'work/ora-task-compat/stack_blocks_by_language'/('admission-unit-'+uuid.uuid4().hex[:8]);cls.root.mkdir()

    def test_call_without_authorization_refused_before_imports(self):
        import formal_cli
        old=formal_cli.initialize_imports
        formal_cli.initialize_imports=lambda:(_ for _ in ()).throw(AssertionError('native backend reached'))
        try:
            with self.assertRaisesRegex(RuntimeError,'LLM calls remain prohibited'):formal_cli.call(self.root,self.root/'public','unused')
        finally:formal_cli.initialize_imports=old

    def test_missing_failed_and_stale_proof(self):
        from launch_formal import validate_proof
        with self.assertRaises(ValueError):validate_proof(None,{},'native')
        p=self.root/'proof.json'
        for value in ({'passed':False,'fingerprint':{}},{'passed':True,'fingerprint':{'changed':'binary'}}):
            save(p,value)
            with self.assertRaises(ValueError):validate_proof(p,{},'native')
        save(p,{'passed':True,'fingerprint':{'a':'b'}})
        self.assertTrue(validate_proof(p,{'a':'b'},'native')['passed'])

    def test_smoke_limits(self):
        from smoke_limits import SmokeLimit
        class Session:
            def _proprioception(self):return {'end_effectors':{'left':{'pose_xyz_xyzw':[0,0,1,0,0,0,1]}}}
        action={'action_id':'one','action':'move_pose','arguments':{'targets':{'left':{'position_m':[0,0,1.004],'orientation_xyzw':[0,0,0,1]}}}}
        for kind in ('set_gripper','recover_motion','wait_ticks'):
            v=deepcopy(action);v['action']=kind
            with self.assertRaises(ValueError):SmokeLimit(Session()).validate(v)
        for position in ([0,0,1.006],[float('nan'),0,1]):
            v=deepcopy(action);v['arguments']['targets']['left']['position_m']=position
            with self.assertRaises(ValueError):SmokeLimit(Session()).validate(v)
        limit=SmokeLimit(Session());limit.validate(action);limit.validate(action)
        v=deepcopy(action);v['action_id']='two'
        with self.assertRaises(ValueError):limit.validate(v)


if __name__=='__main__':unittest.main(verbosity=2)
