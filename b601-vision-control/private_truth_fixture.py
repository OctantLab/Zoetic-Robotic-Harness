"""Independent known-overlap fixture; never mounted or replayed to model seeds."""
import argparse
import json
from pathlib import Path
import numpy as np
from types import SimpleNamespace

def main(output):
    import sys
    from isaac_adapter import ROOT,RUNTIME
    sys.path.insert(0,str(ROOT/'ORA'))
    from ora.environment.backends.robodojo.graphics_compat import activate
    activate(RUNTIME)
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'multi_gpu':False,'fast_shutdown':True,
        'extra_args':['--/app/uploadDumpsOnStartup=false','--/crashreporter/skipOldDumpUpload=true',
                      '--/crashreporter/url=','--portable-root',str(Path(output).with_name(Path(output).name+'-kit'))]})
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import DynamicCuboid,FixedCuboid
    import omni.usd
    from pxr import UsdPhysics,Gf
    from private_truth import PrivateTruthRecorder,analyze
    world=World(stage_units_in_meters=1.,physics_dt=1/120,rendering_dt=1/120)
    stage=omni.usd.get_context().get_stage()
    world.scene.add(FixedCuboid('/World/Fixed',position=np.array([0.,0.,0.]),scale=np.array([.2,.2,.2])))
    world.scene.add(DynamicCuboid('/World/Overlap',position=np.array([0.,0.,.19]),scale=np.array([.2,.2,.2]),mass=1.))
    robot=SimpleNamespace(get_joint_positions=lambda:np.zeros(8),get_joint_velocities=lambda:np.zeros(8))
    rec=PrivateTruthRecorder(stage,world,robot,output)
    world.reset();rec.attach()
    try:
        for _ in range(30):world.step(render=False)
        world.pause();rec.close();report=analyze(output)
        pairs=report['physical_penetration_pairs']
        assert report['complete'] and report['hash_chain_valid']
        assert any(set(x['colliders'])=={'/World/Fixed','/World/Overlap'} and x['max_penetration_m']>.005 for x in pairs)
        Path(output,'fixture-result.json').write_text(json.dumps({'passed':True,'known_initial_overlap_m':.01,
            'observed_max_penetration_m':max(x['max_penetration_m'] for x in pairs),'steps':report['recorded_steps']}))
    finally:
        rec.close();app.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();main(a.output)
