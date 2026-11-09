"""Conveyor-only process adaptations. No scene truth is projected to policy."""
def make_session(config,output_root):
    import hashlib,json
    import prepare_visual_physics_assets as assets
    from isaac_storage import require_data_path
    output_root=require_data_path(output_root)
    assert config['task']=='match_and_pick_from_conveyor' and config['physics_device']=='cpu'
    assert hashlib.sha256(assets.ROBOT.read_bytes()).hexdigest()==json.loads(assets.ROBOT.with_suffix('.json').read_text())['sha256']
    assets.prepare=lambda:(assets.ROBOT,assets.VIAL)
    from ora.environment.backends.robodojo import graphics_compat
    def activate(runtime_directory):
        import json,subprocess,sys
        from pathlib import Path
        _,paths=graphics_compat.installation(runtime_directory)
        code="""import json,sys
from pathlib import Path
from ora.environment.backends.robodojo import graphics_compat as g
runtime=Path(sys.argv[1]); cache=runtime/'cache/graphics-readback'; cache.mkdir(parents=True,exist_ok=True)
gate=g._start_gate(); gate.root=lambda:cache
value,provenance=g.cached_readback(runtime)
value['readback_cache']={'directory':str(cache),'provenance':provenance}
print(json.dumps(value))
"""
        child=subprocess.run([sys.executable,'-B','-c',code,str(runtime_directory)],capture_output=True,text=True,
            timeout=graphics_compat.READBACK_TIMEOUT_S)
        if child.returncode:raise graphics_compat.GraphicsCompatibilityError(child.stderr[-4000:])
        value=json.loads(child.stdout.strip().splitlines()[-1]);graphics_compat._configure(paths)
        return value
    graphics_compat.activate=activate
    import robot_adapter
    original=robot_adapter.install
    def install(composed):
        original(composed)
        from env.environment.base_env import BaseEnv
        original_physics=BaseEnv.setup_physics
        def physics(env,sim):
            original_physics(env,sim)
            import carb
            # IsaacLab ContactSensor would set this; this harness owns a raw
            # contact view instead, so it must explicitly enable processing.
            carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
        BaseEnv.setup_physics=physics
        from env.scene_manager.objects.rigid import RigidObject
        from pxr import PhysxSchema
        setup=RigidObject._setup_physics
        def reporting(obj):
            result=setup(obj)
            PhysxSchema.PhysxContactReportAPI.Apply(obj.stage.GetPrimAtPath(obj.prim_path)).CreateThresholdAttr().Set(0.)
            return result
        RigidObject._setup_physics=reporting
    robot_adapter.install=install
    from session import B601Session
    class ConveyorSession(B601Session):
        def public_feedback_contract(self):
            value=super().public_feedback_contract()
            value.update(position_tolerance_m=.003,orientation_tolerance_rad=.015)
            value['conveyor_arrival']={'position_m':.003,'orientation_rad':.015,
                'joint_rad':.004 if self.config.get('no_model_diagnostic',False) else .012,
                'velocity_rad_s':.02,'stable_seconds':.1,'convergence_window_seconds':1.,
                'velocity_source':'consecutive live encoder positions over a full 0.1s window',
                'terminal_control':'constant final joint target; original ramp retained before convergence'}
            return value
        def _start_execution_capture(self):
            if self.execution_capture['enabled'] and self._execution_recorder is None:
                from ora.environment.execution_capture import ExecutionCapture
                from ora.environment.backends.robodojo.session import CAMERAS
                self._execution_recorder=ExecutionCapture(self.output_root,backend='robodojo',cameras=list(CAMERAS),
                    identity={'run_id':self.output_root.name,'task':self.task,'source_manifest_sha256':self.source_hash},config=self.execution_capture)
            super()._start_execution_capture()
        def start(self):
            value=super().start()
            from ora.environment.backends.robodojo.common import write_json,file_hash
            import carb
            write_json(self.output_root/'actual-seed-readback.json',{
                'requested_layout_id':int(self.config['layout_id']),'session_layout_id':self.layout_id,
                'loaded_layout_id':self.environment.harness_loaded_layout_id,
                'environment_seeds':self.environment.env_seeds,'source_layout':self.source.get('layout_file')})
            assert self.layout_id==self.environment.harness_loaded_layout_id==int(self.config['layout_id'])
            self.source['robot_swap']['layout']=self.layout_id
            self.source['b601_asset_repair'].pop('vial',None)
            self.source['b601_asset_repair'].pop('vial_solver_iterations',None)
            self.source['conveyor_adapter']={'cpu_contact_processing_enabled':not carb.settings.get_settings().get_as_bool('/physics/disableContactProcessing'),
                'arrival_position_m':.003,'arrival_orientation_rad':.015,
                'joint_tolerance_rad':.004 if self.config.get('no_model_diagnostic',False) else .012,'stability_seconds':.1}
            write_json(self.output_root/'source-manifest.json',self.source)
            self.source_hash=file_hash(self.output_root/'source-manifest.json')
            if self._execution_recorder:self._execution_recorder.identity['source_manifest_sha256']=self.source_hash
            import controller
            controller.install(self)
            return value
        def _persist_receipt(self,receipt,**kwargs):
            if hasattr(self,'convergence') and receipt.get('action')!='set_gripper':
                states={a:self.convergence[a] for a in receipt.get('target_arms',[]) if a in self.convergence}
                receipt['convergence']=states
                if states and not all(v['reached'] for v in states.values()) and receipt.get('execution_status')=='reached':
                    receipt['execution_status']='not_reached';receipt['failure_code']='convergence_not_verified'
            return super()._persist_receipt(receipt,**kwargs)
        def finalize_operator_video(self):
            if self._execution_recorder and self._execution_recorder._closed:return None
            if self._execution_recorder:self._capture_execution_boundary('terminal')
            return super().finalize_operator_video()
    return ConveyorSession(config,output_root)
