"""Bounded sensor retry; no physics advances and no fabricated depth."""
import json
from pathlib import Path
import numpy as np


def depth_stats(depth):
    d=np.asarray(depth)
    valid=np.isfinite(d)&(d>0)
    return {'shape':list(d.shape),'valid_fraction':float(valid.mean()),
            'nan_count':int(np.isnan(d).sum()),'inf_count':int(np.isinf(d).sum()),
            'zero_count':int((d==0).sum()),
            'range_m':[float(d[valid].min()),float(d[valid].max())] if valid.any() else None}


def validate_depth_streams(session):
    # --no-depth (config depth_camera False): the depth buffer is not inspected and nothing derived from it is written.
    if session.config.get('depth_camera') is False:return session.environment.get_obs()
    from ora.environment.backends.robodojo.session import CAMERAS
    from ora.environment.backends.robodojo.bridge import RobodojoError
    before=session._clock()
    evidence=Path(session.output_root)/'private-sensor-diagnostics'
    for attempt in range(3):
        raw=session.environment.get_obs()
        stats={name:depth_stats(raw['vision'][actual]['depth']) for name,actual in CAMERAS.items()}
        if session._clock()!=before:raise RobodojoError('depth retry advanced physics')
        if all(v['valid_fraction']>0 for v in stats.values()):
            with (Path(session.output_root)/'depth-validation.jsonl').open('a') as stream:
                stream.write(json.dumps({'observation_sequence':session.observation_sequence,
                    'attempts':attempt+1,'physics_step_before':before,'physics_step_after':session._clock(),
                    'valid_fractions':{k:v['valid_fraction'] for k,v in stats.items()}})+'\n')
            return raw
        evidence.mkdir(exist_ok=True,mode=0o700)
        folder=evidence/f'observation-{session.observation_sequence:04d}-attempt-{attempt}'
        folder.mkdir(exist_ok=False)
        from PIL import Image
        for name,actual in CAMERAS.items():
            data=raw['vision'][actual]
            Image.fromarray(np.asarray(data['color'])).save(folder/(name+'.jpg'),quality=75)
            np.savez_compressed(folder/(name+'-depth.npz'),depth=np.asarray(data['depth'],dtype=np.float32))
        (folder/'stats.json').write_text(json.dumps({'physics_step':before,'stats':stats,
            'robot':session._proprioception(),'root_cause':'unknown; inspect field of view, clipping, renderer and synchronization'},indent=2))
        if attempt<2:
            for _ in range(4):session.environment.render()
    raise RobodojoError('B601 depth stream invalid after 3 read-only attempts; private raw evidence saved')
