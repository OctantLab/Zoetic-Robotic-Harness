"""Task-scoped adaptation; no edits to shared source or historical assets."""
import hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/'ORA'),str(ROOT/'work/ora-b601-pickup')]
import prepare_visual_physics_assets as assets

def frozen_assets():
    report=json.loads(assets.ROBOT.with_suffix('.json').read_text())
    assert hashlib.sha256(assets.ROBOT.read_bytes()).hexdigest()==report['sha256']
    # Reuse read-only repaired asset. Never invoke prepare(), which could
    # regenerate assets in another task's shared/historical directory.
    return assets.ROBOT,assets.VIAL
assets.prepare=frozen_assets
from storage_paths import install as install_storage_paths
install_storage_paths()
from session import B601Session

def StackB601Session(config,output_root):
    from simulation_adapter import make_session
    return make_session(config,output_root)

def config(run):
    return dict(task='stack_blocks_by_language',action_codec='motion_action_v3',
        output_root=str(run),runtime_directory=str(run/'runtime'),headless=True,
        robodojo_root=str(ROOT/'ora-runtime/robodojo-runtime/source/RoboDojo'),
        asset_root=str(ROOT/'ora-runtime/robodojo-runtime/assets/Assets'),physics_device='cuda:0',renderer_gpu=0,accept_eula=True,
        required_revision='ee67a1468510da7624a089164402359f2afc72c8',
        required_asset_revision='a14409d7fae673c00499e01fd88b4457df6351b1',
        required_isaaclab_revision='afca7b09d60d8beb9c1cb28b43066499940b969b',
        required_curobo_revision='d17b54ce32cba095c0b000c4c58777075d11de0e',
        required_xpolicylab_revision='432f82b1758c5b1202e42a3dfe014546dbc50871',
        workspace_bounds_m={'x':[-1.5,1.5],'y':[-1.5,1.5],'z':[-.5,1.5]},
        contact_approach_route='global_precontact_then_local',execution_capture={'enabled':True,'fps':10})
