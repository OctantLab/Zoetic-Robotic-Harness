from b601_tools import BASELINE
from ora.agent.tools.grasp import GRASP_COMPILER_IDENTITIES,_compiled_grasp_geometry
import numpy as np
for arm in ['left','right']:
 c=GRASP_COMPILER_IDENTITIES[f'contact_graspnet_to_b601_{arm}_gripper_end_v1']
 for approach,jaw in [([1,0,0],[0,1,0]),([0,0,-1],[1,0,0])]:
  a=np.array(approach);o=np.array([.1,.2,.3]);candidate={'pose_convention':c['source_pose_convention'],'source_gripper_origin_xyz_m':o.tolist(),'source_pregrasp_origin_xyz_m':(o-.04*a).tolist(),'approach_world':approach,'jaw_world':jaw,'gripper_opening_m':.02}
  r=_compiled_grasp_geometry(candidate,compiler_identity=c)
  assert np.allclose(r['grip_site']+BASELINE*a,r['contact_baseline'])
  assert np.allclose(r['rotation'][:,0],a)
  assert np.allclose(r['rotation'][:,1],jaw)
  assert abs(np.linalg.det(r['rotation'])-1)<1e-9
  assert np.allclose(r['grip_site']-r['pregrasp_grip_site'],.04*a)
print('PASS: both-arm frame conversion, contact baseline, jaw axis, and pregrasp displacement')
