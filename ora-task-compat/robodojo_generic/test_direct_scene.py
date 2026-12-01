"""CPU regressions for formal direct admission and camera/scene startup."""
import json
import sys
from types import ModuleType,SimpleNamespace as NS

import pytest


def test_real_launch_options_preserve_cli_admission(monkeypatch,tmp_path):
    import formal_cli
    import launch_formal as launcher
    monkeypatch.setattr(launcher,'ROOT',tmp_path)
    monkeypatch.setattr(launcher,'ensure_storage',lambda: None)
    layout=tmp_path/'ora-runtime/robodojo-runtime/assets/Assets/Eval_Layout/RoboDojo/arx_x5/0/stack_bowls_1.json'
    layout.parent.mkdir(parents=True);layout.write_text('{}')
    cert=tmp_path/'unit-fixture.json'
    cert.write_text(json.dumps({'passed':True,'robot_design':'b601','model':'gpt-6.2-astra'}))
    seen=[]
    def covered(proof,robot):
        seen.append(robot)
        return True,None
    class ReachedAllocation(Exception):
        pass
    def allocate(*args):
        raise ReachedAllocation
    monkeypatch.setattr(formal_cli,'proof_covers',covered)
    monkeypatch.setattr(launcher,'new_run',allocate)
    def launch(*opts):
        monkeypatch.setattr(sys,'argv',['launch_formal','--mode','formal','--task','stack_bowls','--layout-id','1',
                                        '--model-backends','disabled','--no-depth',*opts])
        return launcher.main()
    with pytest.raises(ValueError,match='native qualification required'):launch()
    with pytest.raises(SystemExit):launch('--waive-admission')
    with pytest.raises(ReachedAllocation):launch('--qualification',str(cert))
    assert seen==['b601']
    with pytest.raises(ValueError,match='mechanism acceptance required'):
        launch('--no-direct-scene-start','--qualification',str(cert))
    monkeypatch.setattr(formal_cli,'proof_covers',lambda *_:(False,'source changed'))
    with pytest.raises(ValueError,match='source changed'):launch('--qualification',str(cert))


@pytest.mark.parametrize('valid',[True,False])
def test_direct_setup_loads_actual_layout_without_trial(monkeypatch,tmp_path,valid):
    import direct_scene
    from ora.environment.backends.robodojo import bridge,camera_capture
    log=[]
    for pkg in ('isaacsim','isaacsim.core','omni'):
        if pkg not in sys.modules:monkeypatch.setitem(sys.modules,pkg,ModuleType(pkg))
    manager=ModuleType('isaacsim.core.simulation_manager')
    manager.SimulationManager=NS(assets_loading=lambda:False)
    monkeypatch.setitem(sys.modules,manager.__name__,manager)
    usd=ModuleType('omni.usd');usd.get_context=lambda:NS(get_stage_loading_status=lambda:(),get_stage_streaming_status=lambda:False)
    monkeypatch.setitem(sys.modules,usd.__name__,usd);monkeypatch.setattr(sys.modules['omni'],'usd',usd,raising=False)
    monkeypatch.setattr(camera_capture,'attach_camera_parameters',lambda *_:log.append('attach'))
    monkeypatch.setattr(camera_capture,'wait_for_render_assets',lambda **kw:log.append(('ready',kw['physics_clock']())))
    monkeypatch.setattr(camera_capture,'install_single_environment_readback',lambda *_:log.append('readback'))
    layout=NS(layout_valid=[valid]);env=NS(harness_output_root=tmp_path,capture_manager=object(),render=lambda:None,
        scene_manager=NS(layout_manager=layout,apply_saved_poses=lambda **kw:log.append(('layout',kw['env_idx_list']))),
        sim=NS(sim=NS(current_time_step_index=97)),reward_manager=NS(func_parser=NS()))
    if not valid:
        with pytest.raises(bridge.RobodojoError,match='layout is invalid'):direct_scene.setup_scene(env)
        assert not (tmp_path/'layout-stability-diagnostic.json').is_file()
        return
    direct_scene.setup_scene(env)
    assert log==['attach',('ready',97),'readback',('layout',[0])]
    row=json.loads((tmp_path/'layout-stability-diagnostic.json').read_text())
    assert row['status']=='skipped_by_user' and row['measured'] is False and row['passed'] is None and row['result'] is None
    assert row['stability_trial_steps']==row['reset_observation_loop_steps']==0
    assert row['physics_step_before_load_setup']==row['physics_step_after_load_setup']==97


def test_two_gib_floor_still_enforces_mount_identity(monkeypatch):
    import isaac_storage
    monkeypatch.setattr(isaac_storage,'mount_info',lambda _:{'uuid':'OTHER','options':'rw'})
    monkeypatch.setenv('ISAAC_TEST_FREE_FLOOR_GIB','2')
    with pytest.raises(RuntimeError,match='STORAGE missing'):isaac_storage.ensure_storage()
    monkeypatch.setenv('ISAAC_TEST_FREE_FLOOR_GIB','1')
    with pytest.raises(ValueError,match='at least 2 GiB'):isaac_storage.ensure_storage()
