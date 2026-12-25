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
    # Default admission mode is 'open'; --waive-admission is an alias for 'open' and no longer conflicts with direct start.
    with pytest.raises(ReachedAllocation):launch()
    with pytest.raises(ReachedAllocation):launch('--waive-admission')
    # Strict mode preserves full legacy CLI/mechanism/proof_covers invariants.
    with pytest.raises(ValueError,match='native qualification required'):launch('--admission-mode','strict')
    with pytest.raises(ReachedAllocation):launch('--admission-mode','strict','--qualification',str(cert))
    assert seen==['b601']
    with pytest.raises(ValueError,match='mechanism acceptance required'):
        launch('--admission-mode','strict','--no-direct-scene-start','--qualification',str(cert))
    monkeypatch.setattr(formal_cli,'proof_covers',lambda *_:(False,'source changed'))
    with pytest.raises(ValueError,match='source changed'):launch('--admission-mode','strict','--qualification',str(cert))


def test_open_and_boundary_admission_modes_and_advisory_binding(monkeypatch,tmp_path):
    import collection_v1
    import formal_cli
    import gpu_lease
    import launch_formal as launcher

    monkeypatch.setattr(collection_v1,'start',lambda *a,**kw:None)
    monkeypatch.setattr(gpu_lease,'LOCK_PATH',tmp_path/'gpu.lock')
    monkeypatch.setattr(gpu_lease,'memory',lambda:{'total_MiB':32000,'used_MiB':0,'free_MiB':32000})
    monkeypatch.setattr(launcher,'ensure_storage',lambda:tmp_path)
    monkeypatch.setattr(launcher,'ipc_directory',lambda *a:tmp_path/'ipc')
    monkeypatch.setattr(launcher,'mount_info',lambda *a:{'target':str(tmp_path),'fstype':'ext4'})
    monkeypatch.setattr(launcher,'verify_libraries',lambda *a:{'ok':True})
    monkeypatch.setattr(launcher,'worker_environment',lambda e:dict(e))
    monkeypatch.setattr(launcher.subprocess,'check_output',lambda *a,**kw:b'')
    monkeypatch.setattr(launcher.subprocess,'call',lambda *a,**kw:0)
    monkeypatch.setattr(formal_cli,'_working_tree_provenance',lambda:{
        'git_commit':'a'*40,'git_branch':'main','dirty':True,'git_status_porcelain':[' M x.py'],'working_tree_sha256':'w'*64})
    monkeypatch.setattr(formal_cli,'boundary_fingerprint',lambda model=None:{'boundary_fingerprint_sha256':'b'*64,'files':{}})

    layout=tmp_path/'ora-runtime/robodojo-runtime/assets/Assets/Eval_Layout/RoboDojo/arx_x5/0/stack_bowls_1.json'
    layout.parent.mkdir(parents=True);layout.write_text('{}')
    monkeypatch.setattr(launcher,'ROOT',tmp_path)
    cert=tmp_path/'qual.json'
    cert.write_text(json.dumps({
        'passed':True,'robot_design':'arx_x5','model':'gpt-6-astra',
        'boundary_fingerprint_sha256':'b'*64,'git_commit':'c'*40,
    }))

    def run_launch(run_name,opts):
        run=tmp_path/run_name;run.mkdir(parents=True)
        monkeypatch.setattr(launcher,'new_run',lambda *a,**kw:run)
        monkeypatch.setattr(sys,'argv',['launch_formal','--mode','formal','--task','stack_bowls','--layout-id','1',
                                        '--robot','b601','--model','gemini-4-carbon','--model-backends','isolated',*opts])
        assert launcher.main()==0
        return run

    # Open mode accepts mismatched robot/model/commit on a dirty tree without --models-proof and records advisory fields.
    r_open=run_launch('run-open',['--qualification',str(cert)])
    cfg=json.loads((r_open/'config.json').read_text())
    assert cfg['admission_mode']=='open'
    assert cfg['source_provenance']['dirty'] is True
    assert cfg['source_provenance']['working_tree_sha256']=='w'*64
    binding=json.loads((r_open/'qualification-binding.json').read_text())
    assert binding['boundary_matched'] is True
    assert binding['robot_matched'] is False
    assert binding['model_matched'] is False
    assert binding['commit_matched'] is False
    assert binding['dirty'] is True

    # Boundary mode reuses qualification across robot/model/non-boundary edits when boundary_fingerprint_sha256 matches.
    r_bound=run_launch('run-boundary',['--admission-mode','boundary','--qualification',str(cert)])
    assert json.loads((r_bound/'config.json').read_text())['admission_mode']=='boundary'

    # Boundary mode rejects missing qualification or mismatched boundary_fingerprint_sha256.
    bad_cert=tmp_path/'bad-qual.json'
    bad_cert.write_text(json.dumps({'passed':True,'robot_design':'b601','model':'gemini-4-carbon','boundary_fingerprint_sha256':'0'*64}))
    with pytest.raises(ValueError,match='boundary admission'):
        run_launch('run-bound-missing',['--admission-mode','boundary'])
    with pytest.raises(ValueError,match='boundary_fingerprint_sha256'):
        run_launch('run-bound-mismatch',['--admission-mode','boundary','--qualification',str(bad_cert)])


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
