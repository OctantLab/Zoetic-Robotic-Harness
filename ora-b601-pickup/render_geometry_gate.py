"""Robot-only render acceptance: actual RTX bbox transforms vs live encoders/FK.

No environment asset, object labels, contacts or success state are queried.
Annotations are private quality-control buffers and never exposed as sensors.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def compare(rendered, physical, position_tolerance=.0005, angle_tolerance=.002):
    position=float(np.linalg.norm(rendered[:3,3]-physical[:3,3]))
    angle=float(Rotation.from_matrix(physical[:3,:3].T@rendered[:3,:3]).magnitude())
    return {'position_error_m':position,'angle_error_rad':angle,
            'passed':position<=position_tolerance and angle<=angle_tolerance}


def install(session):
    import omni.replicator.core as rep
    import omni.usd
    from pxr import Semantics
    env=session.environment; stage=omni.usd.get_context().get_stage()
    arts={arm:env.robot_manager.robot_key[env.robot_manager.robot_list.index(robot)]
          for arm,robot in session.robots.items()}
    for arm,art in arts.items():
        for path in art.root_physx_view.link_paths[0]:
            sem=Semantics.SemanticsAPI.Apply(stage.GetPrimAtPath(path),'robotRenderQuality')
            sem.CreateSemanticTypeAttr().Set('class')
            sem.CreateSemanticDataAttr().Set('robot_'+arm+'_'+path.split('/')[-1])
    annotators=[]
    for view in env.capture_manager.tiled_cameras:
        annotator=rep.AnnotatorRegistry.get_annotator('bounding_box_3d')
        annotator.attach([view._render_product_path]);annotators.append(annotator)
    def check():
        expected={}
        for art in arts.values():
            poses=art.root_physx_view.get_link_transforms().detach().cpu().numpy()[0]
            for path,pose in zip(art.root_physx_view.link_paths[0],poses):
                m=np.eye(4);m[:3,:3]=Rotation.from_quat(pose[3:]).as_matrix();m[:3,3]=pose[:3]
                expected[path]=m
        rows=[];covered=set()
        for index,annotator in enumerate(annotators):
            data=annotator.get_data()
            if not isinstance(data,dict):continue
            for path,record in zip(data.get('info',{}).get('primPaths',[]),data.get('data',[])):
                if path not in expected:continue
                covered.add(path)
                rows.append({'camera_index':index,'link':path.split('/')[-1],
                             **compare(np.asarray(record['transform']).T,expected[path])})
        # Off-camera bodies do not produce bbox3D. Record coverage explicitly;
        # never claim unseen visual geometry has been measured.
        return {'passed':len(covered)>=2 and all(r['passed'] for r in rows),
                'visible_links_checked':len(covered),'physical_links':len(expected),'checks':rows,
                'scope':'rendered robot links only; off-camera geometry not certified'}
    env.capture_manager._robot_geometry_gate=check
    env.capture_manager._robot_geometry_max_renders=64
    return {'method':'RTX bbox3D rigid transforms vs live PhysX robot link poses',
            'tolerances':{'position_m':.0005,'angle_rad':.002},
            'consecutive_passes':2,'max_renders':64,'environment_truth_used':False}
