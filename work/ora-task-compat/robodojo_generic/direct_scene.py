"""M01/M10. Load the real simulator scene without a stability trial before observing it."""
def setup_scene(env):
    from isaacsim.core.simulation_manager import SimulationManager
    import omni.usd
    from ora.environment.backends.robodojo.camera_capture import (
        attach_camera_parameters, install_single_environment_readback, wait_for_render_assets,
    )
    from ora.environment.backends.robodojo.bridge import EvaluatorLayoutInput, RobodojoError
    from formal_io import save
    from private_marker import tag

    # Match the bridge's real camera, evaluator and saved-layout initialization.
    # Both upstream settling and its additional 200-step observation loop are
    # optional experiments here. Rendering for texture readiness advances no physics.
    context = omni.usd.get_context()
    output = env.harness_output_root
    round_index = int(getattr(env, 'harness_round_index', 0))
    clock = lambda: int(env.sim.sim.current_time_step_index)
    before = clock()
    attach_camera_parameters(env.capture_manager)
    wait_for_render_assets(
        manager=env.capture_manager, render=env.render, assets_loading=SimulationManager.assets_loading,
        stage_status=lambda: {'loading':list(context.get_stage_loading_status()),
                              'streaming':bool(context.get_stage_streaming_status())},
        physics_clock=clock, output_root=output,
        record_name='render-readiness.jsonl' if round_index==0 else f'render-readiness-round-{round_index:04d}.jsonl',
    )
    layout = env.scene_manager.layout_manager
    env.reward_manager.func_parser.layout_manager = EvaluatorLayoutInput(layout)
    install_single_environment_readback(env.capture_manager, output)
    env.scene_manager.apply_saved_poses(env_idx_list=[0])
    if not layout.layout_valid[0]:
        raise RobodojoError('official layout is invalid')
    save(output/'layout-stability-diagnostic.json', tag({
        'status':'skipped_by_user', 'measured':False, 'passed':None, 'result':None,
        'accepted_although_not_settled':False, 'actors':[],
        'physics_step_before_load_setup':before, 'physics_step_after_load_setup':clock(),
        'stability_trial_steps':0, 'reset_observation_loop_steps':0,
    },'layout_stability'))
