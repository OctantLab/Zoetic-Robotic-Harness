"""Process-local swap_T diagnostic composition; frozen upstream stays untouched."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
COMMON=ROOT/'work/ora-b601-pickup'
sys.path[:0]=[str(COMMON),str(ROOT/'ORA'),str(ROOT/'work')]
from session import B601Session
from launch import save,digest


def build(config):
    import prepare_visual_physics_assets as assets
    # The current repaired shared assets must be verified and reused read-only.
    for path in (assets.ROBOT,assets.VIAL):
        evidence=json.loads(path.with_suffix('.json').read_text())
        assert evidence['sha256']==digest(path),f'Frozen repaired asset drift: {path}'
        assert evidence['builder_sha256']==digest(assets.__file__),'Shared asset builder changed; repair must be separately reviewed'
    assets.prepare=lambda:(assets.ROBOT,assets.VIAL)
    import robot_adapter
    original=robot_adapter.install
    def install(composed):
        original(composed)
        from env.camera_manager.capture import tiled_capture_manager as capture
        camera_class=capture.CameraView
        class DistinctRenderProductCamera(camera_class):
            sequence=0
            def __init__(self,*args,**kwargs):
                # Replicator's graph can retain a destroyed product's path.
                # Every construction gets a new identity, with unchanged camera
                # prims, resolution, annotators, local mounts and pixel values.
                kwargs['name']=f'swap_T_camera_{type(self).sequence:04d}'
                type(self).sequence+=1
                super().__init__(*args,**kwargs)
        capture.CameraView=DistinctRenderProductCamera
        from env.scene_manager.objects.rigid import RigidObject
        from pxr import PhysxSchema
        setup=RigidObject._setup_physics
        def setup_report(obj,*args,**kwargs):
            result=setup(obj,*args,**kwargs)
            # Instrument original T bodies before PhysX initialization. No shape,
            # material, drive or gravity changes; data remain host-private.
            if obj.category_name=='t':
                PhysxSchema.PhysxContactReportAPI.Apply(obj.stage.GetPrimAtPath(obj.prim_path)).CreateThresholdAttr().Set(0.)
            return result
        RigidObject._setup_physics=setup_report
        get_transform=RigidObject._get_object_transform
        def rigid_transform(obj,device=None):
            if obj.category_name!='t':return get_transform(obj,device=device)
            # The native get_local_pose path entered torch.to_list during a
            # reset crash. Read the live rigid view's world pose directly and
            # apply the same environment-origin subtraction; do not read USD.
            import torch
            pos,rot=obj.get_world_pose()
            if device is None:device=pos.device if isinstance(pos,torch.Tensor) else 'cpu'
            pos=torch.as_tensor(pos,dtype=torch.float32,device=device).reshape(-1)[:3]
            rot=torch.as_tensor(rot,dtype=torch.float32,device=device).reshape(-1)[:4]
            origin=torch.as_tensor(obj.env_origin,dtype=torch.float32,device=device).reshape(-1)[:3]
            return pos-origin,rot,device
        RigidObject._get_object_transform=rigid_transform
        from env.seed_manager.seed_manager import SeedManager
        upstream_init=SeedManager.init_eval
        def init_eval(manager,*args,**kwargs):
            if manager.task_name!='swap_T':return upstream_init(manager,*args,**kwargs)
            manager.eval_seed=0;manager.seed_info={0:{'scene_layout':config['diagnostic_layout']}}
            manager.seed_list=[0];manager.st_idx=0;manager.ed_idx=1;manager.type='eval';manager.idx=0;manager._current_batch_seeds=None
        SeedManager.init_eval=init_eval
    robot_adapter.install=install
    from bootstrap import build_environment
    try:
        env,app,manifest=build_environment(config)
    finally:
        robot_adapter.install=original
    manifest['official_layout_pointer_file']=manifest.pop('layout_file')
    manifest['layout_file']={'path':config['diagnostic_layout'],'sha256':digest(config['diagnostic_layout']),'official_layout':False}
    manifest['compatibility_diagnostic']=True
    manifest['private_instrumentation']={'T_body_contact_reports':True,'physics_parameters_changed':False,'policy_visible':False}
    manifest['T_rigid_pose_adapter']='live rigid world pose minus environment origin; bypass native local-pose torch.to_list path; no USD transform or physical-state changes'
    manifest['camera_render_product_lifecycle']='unique identity per sensor construction; detach private bbox annotations before release/rebuild'
    manifest['perception_and_policy']={'llm_called':False,'sam3_loaded_by_worker':False,'contact_graspnet_loaded_by_worker':False,
        'preexisting_services':'left untouched; worker has no service client or model inference calls'}
    return env,app,manifest


class SwapTSession(B601Session):
    def __init__(self,config,output_root):
        super().__init__(config,output_root)
        self.environment_factory=build

    def start(self):
        result=super().start()
        self.source['robot_swap'].update(original_scene_and_evaluator=False,original_evaluator=True,
            original_table_clutter_retained=False,layout='synthetic_compatibility_diagnostic',official_benchmark=False)
        # The common pickup manifest also names its vial repair. This task has
        # no vial instances and must not suggest that asset was loaded.
        self.source['b601_asset_repair'].pop('vial',None)
        self.source['b601_asset_repair'].pop('vial_solver_iterations',None)
        self.source['scene_asset_scope']='original red/blue T blocks and original fixtures; no production vials'
        save(self.output_root/'source-manifest.json',self.source)
        self.source_hash=digest(self.output_root/'source-manifest.json')
        self._compat_manifest_ready=True
        self._start_execution_capture()
        return result

    def _start_execution_capture(self):
        # The shared pickup worker expects output_root to be a session child.
        # This task uses the run directory itself: bind the actual run ID and
        # the final task-specific source manifest before recording any frame.
        if not getattr(self,'_compat_manifest_ready',False) or not self.execution_capture['enabled']:
            return
        from ora.environment.execution_capture import ExecutionCapture
        from ora.environment.backends.robodojo.session import CAMERAS
        self._execution_recorder=ExecutionCapture(self.output_root,backend='robodojo',cameras=list(CAMERAS),
            identity={'run_id':self.output_root.name,'task':self.task,'source_manifest_sha256':self.source_hash},config=self.execution_capture)
        self._execution_action={}
        self.environment.execution_capture_callback=self._after_capture_physics_step
        self._capture_execution_boundary('reset')

    def _after_capture_physics_step(self):
        # Task rule: sample 0.1 wall seconds after the previous acquisition
        # completed; action/reset boundaries still capture explicitly.
        import time
        if time.monotonic()>=getattr(self,'_next_capture_wall',0.):
            self._capture_execution_boundary('control',force=True)
            self._next_capture_wall=time.monotonic()+.1
