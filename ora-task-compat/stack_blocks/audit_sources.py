"""CPU-only source/layout audit. Writes only to a verified Test-backed run."""
import hashlib
import json
from pathlib import Path
import subprocess
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit():
    assets = ROOT/'ora-runtime/robodojo-runtime/assets/Assets'
    layouts = assets/'Eval_Layout/RoboDojo/arx_x5'
    rows = []
    for path in sorted(layouts.glob('*/stack_blocks_*.json')):
        if not re.fullmatch(r'stack_blocks_\d+\.json',path.name):continue
        value = json.loads(path.read_text())
        cubes = value.get('Rigid', {}).get('block', [])
        rows.append(dict(path=str(path), sha256=digest(path), eval_seed=path.parent.name,
            objects=[{'label': x['label'], 'category_idx': x['category_idx'],
                      'scale': x['scale'], 'size_group':x['group'], 'size_m': json.loads((assets/'Object/RoboDojo/Rigid/block'/f"{x['category_idx']:05d}"/'metadata.json').read_text())['geometry']['aligned_bbox']['extents'],
                      'mass_kg': x['physics'].get('mass')} for x in cubes]))
    revisions = {}
    for key, path in {'ORA': ROOT/'ORA', 'RoboDojo':ROOT/'ora-runtime/robodojo-runtime/source/RoboDojo',
                      'IsaacLab':ROOT/'ora-runtime/robodojo-runtime/source/RoboDojo/third_party/IsaacLab'}.items():
        revisions[key] = subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
    common = ROOT/'work/ora-b601-pickup'
    files = [common/name for name in ('session.py','bootstrap.py','robot_adapter.py','b601_tools.py',
        'camera_adapter.py','ik_planner.py','kinematics_adapter.py','prepare_visual_physics_assets.py',
        'drive_diagnostics.py','self_collision_guard.py','render_geometry_gate.py','motion_profile.py',
        'robot/b601-flat-v1.usdc','robot/b601-flat-v1.json','robot/robot.urdf','robot/curobo.yml')]
    return {'host_only':True, 'not_policy_memory':True, 'task':'stack_blocks',
        'revisions':revisions,'layout_count':len(rows),'layouts':rows,
        'loaded_adapter_files':{str(p):digest(p) for p in files},
        'task_source_sha256':digest(ROOT/'ora-runtime/robodojo-runtime/source/RoboDojo/task/RoboDojo/tasks/stack_blocks.py'),
        'changes_scope':'task-specific wrappers only; original scene objects/table/evaluator retained',
        'model_services_requested':False, 'llm_requested':False}
