"""Start one run with a different GPU-memory admission figure than the robot profile's (operator override).

Usage: launch_with_vram_override.py <vram_gib_with_models> <reason> -- <launch_formal.py arguments>
The robot profile on disk is not touched (the worker still loads it and its fingerprint is unchanged); only this
launcher process sees the lowered admission need. The override and its reason are written into the run directory.
Why it exists: the profile's figure (B601 with models: 16 GiB) reserves room for a resident perception model, but
model requests are short-lived processes serialized across runs, so the measured steady use is about 8 GiB per run.
"""
import json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]/'robodojo_generic'
gib = float(sys.argv[1]); reason = sys.argv[2]; assert sys.argv[3] == '--'
sys.argv = [str(HERE/'launch_formal.py')] + sys.argv[4:]
sys.path.insert(0, str(HERE))
import robot_profile
_load = robot_profile.load
def load(robot=None):
    p = _load(robot); p['resources'] = dict(p['resources'], vram_gib_with_models=gib); return p
robot_profile.load = load
import launch_formal
_save = launch_formal.save
def save(path, value):
    _save(path, value)
    if Path(path).name == 'gpu-admission.json':
        _save(Path(path).parent/'gpu-admission-override.json', {'vram_gib_with_models_used_for_admission': gib, 'profile_value_unchanged': True,
                                                              'reason': reason, 'time': time.time()})
launch_formal.save = save
raise SystemExit(launch_formal.main())
