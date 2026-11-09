"""Regression: learned proposal defaults must fit both B601 compilers."""
import sys,unittest
from copy import deepcopy
from pathlib import Path
from formal_io import ROOT
sys.path[:0]=[str(ROOT/'ORA'),str(ROOT/'work/ora-b601-pickup')]
from b601_tools import B601_COMPILER_IDENTITIES
from model_backends import Backend
from ora.agent.tools.grasp import ContactGraspNetApiProposer,_compile_grasp_candidate,_compiled_grasp_geometry


class ModelStandoff(unittest.TestCase):
    def test_bounded_variants_preserve_contact_frame_and_compiler_limits(self):
        import numpy as np
        from grasp_proposals import tilted_candidates
        parent={'candidate_id':'synthetic-pca','rank':0,'backend_score':.5,
            'pose_convention':'pca_topdown_parallel_jaw_center_v1',
            'grasp_center_xyz_m':[0.,0.,1.],'pregrasp_center_xyz_m':[0.,0.,1.04],
            'approach_world':[0.,0.,-1.],'jaw_world':[1.,0.,0.],
            'gripper_opening_m':.04,'checks':{'workspace':'passed','aperture':'passed'}}
        points=np.tile([0.,0.,1.04],(16,1));bounds={a:[-2.,2.] for a in ('x','y','z')}
        for compiler in B601_COMPILER_IDENTITIES.values():
            values=tilted_candidates([parent],compiler=compiler,target_points_world=points,bounds=bounds)
            self.assertEqual(len(values),12)
            self.assertEqual(len({x['candidate_id'] for x in values}),12)
            for candidate in values:
                _compile_grasp_candidate(candidate,compiler_identity=compiler)
                g=_compiled_grasp_geometry(candidate,compiler_identity=compiler)
                self.assertAlmostEqual(g['approach_distance'],.04)
                self.assertLessEqual(g['contact_baseline'][2],1.03+1e-12)
                np.testing.assert_allclose(g['contact_baseline'][:2],[0.,0.],atol=1e-12)
                self.assertFalse(candidate['execution_ready'])
            low=points.copy();low[:,2]=1.015
            self.assertEqual(tilted_candidates([parent],compiler=compiler,target_points_world=low,bounds=bounds),[])
            with self.assertRaisesRegex(ValueError,'finite'):
                tilted_candidates([parent],compiler=compiler,target_points_world=np.full((16,3),np.nan),bounds=bounds)

    def test_hybrid_runtime_constructs_without_resident_service(self):
        from unittest.mock import patch
        from grasp_proposals import B601ApproachProposer
        from b601_tools import B601Tools
        sys.path.insert(0,str(ROOT/'work'))
        from isaac_storage import new_run
        run=new_run('ora-task-compat/stack_blocks_by_language','unit-model-runtime')
        sam=Backend(run,'sam3');grasp=Backend(run,'grasp')
        try:
            with patch('model_backends.Transport.post',side_effect=AssertionError('construction must not infer')):
                hybrid=B601ApproachProposer(contact_backend=grasp)
                ready=hybrid.require_ready()
                self.assertTrue(ready['source_and_files_verified'])
                self.assertFalse(ready['resident_model_loaded'])
                self.assertFalse(ready['inference_verified'])
                runtime=B601Tools(control_root=run/'control',manual_path=Path(__file__).parent/'POLICY_MANUAL.txt',
                    event_path=run/'events.jsonl',workspace_bounds_m={a:[-2.,2.] for a in ('x','y','z')},
                    tool_surface_profile='robodojo_placement_closed_skills_v2',
                    segmentation_backend=sam,grounding_backend=sam,grasp_backend=hybrid)
                self.assertTrue(runtime.definitions())
            with patch('model_backends.verify_sources',side_effect=RuntimeError('bad source')):
                with self.assertRaisesRegex(RuntimeError,'bad source'):hybrid.require_ready()
        finally:sam.close();grasp.close()

    def test_learned_standoff_compiles_without_changing_contact_or_limits(self):
        identities=deepcopy(B601_COMPILER_IDENTITIES)
        backend=Backend(Path('/unused-no-inference'),'grasp')
        generic=ContactGraspNetApiProposer()
        try:
            def candidate(offset):
                return {'candidate_id':'synthetic-candidate','rank':0,'backend_score':1.,
                    'checks':{'workspace':'passed','aperture':'passed'},
                    'pose_convention':'contact_graspnet_panda_gripper_origin_opencv_v2',
                    'source_gripper_origin_xyz_m':[0.,0.,1.],
                    'source_pregrasp_origin_xyz_m':[0.,0.,1.+offset],
                    'approach_world':[0.,0.,-1.],'jaw_world':[1.,0.,0.],
                    'gripper_opening_m':.04}
            for arm,compiler in identities.items():
                with self.subTest(arm=arm):
                    old=candidate(generic.hover_offset_m)
                    with self.assertRaisesRegex(ValueError,'exceeds bounded servo distance'):
                        _compile_grasp_candidate(old,compiler_identity=compiler)
                    new=candidate(backend.inner.hover_offset_m)
                    _compile_grasp_candidate(new,compiler_identity=compiler)
                    old_g=_compiled_grasp_geometry(old,compiler_identity=compiler)
                    new_g=_compiled_grasp_geometry(new,compiler_identity=compiler)
                    self.assertAlmostEqual(new_g['approach_distance'],.04)
                    self.assertEqual(new_g['contact_baseline'].tolist(),old_g['contact_baseline'].tolist())
                    self.assertEqual(new_g['grip_site'].tolist(),old_g['grip_site'].tolist())
                    self.assertEqual(compiler['maximum_approach_m'],.05)
            self.assertEqual(B601_COMPILER_IDENTITIES,identities)
        finally:backend.close();generic.close()


if __name__=='__main__':unittest.main(verbosity=2)
