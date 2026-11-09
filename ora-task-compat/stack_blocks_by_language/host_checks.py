"""Private diagnostic helpers. Synthetic inputs never enter the physical plant."""
from copy import copy
import numpy as np

def evaluator_contract(env):
    fp=copy(env.reward_manager.func_parser)
    class Layout:
        def get_instance_name(self,label,env_idx):return label
        def get_instance_pose(self,inst_name,env_idx):return positions[inst_name],np.array([1.,0.,0.,0.])
    fp.layout_manager=Layout()
    args=dict(env_idx=0,label_list=['block_0','block_1','block_2'],xy_threshold=.0175,z_threshold=None,in_order=True)
    positions={f'block_{i}':np.array([0.,0.,.7825+i*.035]) for i in range(3)}
    correct=fp.is_stacked(args)
    positions={'block_0':np.array([0.,0.,.8525]),'block_1':np.array([0.,0.,.8175]),'block_2':np.array([0.,0.,.7825])}
    reverse=fp.is_stacked(args)
    positions={f'block_{i}':np.array([i*.04,0.,.7825+i*.035]) for i in range(3)}
    wrong_xy=fp.is_stacked(args)
    return {'source':'original is_stacked implementation with isolated synthetic layout inputs; real scene unchanged','correct_order':correct,'reverse_order':reverse,'wrong_xy':wrong_xy,'passed':correct==1. and reverse==0. and wrong_xy==0.}

def support_geometry(before,after):
    result={}
    for label,obj in after.items():
        p=np.array(obj['position']);q=np.array(obj['quaternion_wxyz'])
        from scipy.spatial.transform import Rotation
        rot=Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
        half_extent_z=float(np.sum(np.abs(rot[2]))*.0175)
        result[label]={'center_z_m':float(p[2]),'bottom_minus_tabletop_m':float(p[2]-half_extent_z-.765),
            'drift_m':float(np.linalg.norm(p-np.array(before[label]['position']))),
            'method':'nominal 35mm cube visual envelope vs original tabletop z=.765; not cooked contact separation'}
    return result
