"""HOST ONLY: replay archived commands to qualify wrist-camera framing.

This diagnostic reads an old run. Never mount this script, its output or its
trajectory in a restricted CLI. It is not an autonomous task evaluation.
Camera candidates are fixed robot-relative extrinsics, not object tracking.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'ORA'))
from session import B601Session


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--selected-only', action='store_true')
    args = parser.parse_args()
    source = args.source_run.resolve()
    root = ROOT / 'work/ora-b601-pickup' / ('camera-framing-' + uuid.uuid4().hex[:8])
    root.mkdir()
    (root.parent / 'latest-camera-framing.txt').write_text(str(root))
    config = json.loads((source / 'config.json').read_text())
    config.update(output_root=str(root), runtime_directory=str(root/'runtime'), headless=True)
    (root/'runtime').mkdir()
    (root/'runtime/graphics-compat').symlink_to(ROOT/'ora-runtime/robodojo-runtime/graphics-compat', target_is_directory=True)
    (root/'config.json').write_text(json.dumps(config, indent=2))
    session = None
    code = 1
    records = []
    project_start = time.time()
    try:
        session = B601Session(config, root)
        session.start()
        import numpy as np
        from PIL import Image
        from scipy.spatial.transform import Rotation
        import camera_adapter
        from ora.environment.backends.robodojo.session import CAMERAS
        from ora.environment.benchmarks.robodojo import PHYSICS_DT_S
        from ora.orchestrator.action_executor import execute_runtime_action

        def aimed(position, aim=(0., 0., 0.)):
            forward = np.asarray(aim) - position
            forward /= np.linalg.norm(forward)
            right = np.cross(forward, [0., 0., 1.])
            right /= np.linalg.norm(right)
            up = np.cross(right, forward)
            return list(position), Rotation.from_matrix(np.column_stack((right, up, -forward))).as_euler('XYZ', degrees=True).tolist()

        profiles = {
            'opposite-10cm': aimed([-.08, 0., -.10]),
            'opposite-16cm': aimed([-.12, 0., -.16]),
            'opposite-side': aimed([-.08, .06, -.14]),
            'opposite-short': aimed([-.12, 0., -.06]),
        }
        default = (list(camera_adapter.MOUNT_POSITION_M), list(camera_adapter.MOUNT_INTRINSIC_XYZ_DEG))
        if args.selected_only:
            profiles = {'selected': default}
        (root/'diagnostic-provenance.json').write_text(json.dumps({
            'mode': 'host_only_archived_action_replay', 'source_run': str(source),
            'new_llm_trial': False, 'cli_receives_trajectory': False,
            'profiles': profiles, 'physics_and_object_assets_unchanged': True,
        }, indent=2))

        def capture(stage_name):
            step = int(session.environment.sim.sim.current_time_step_index)
            for name, (position, angles) in profiles.items():
                camera_adapter.MOUNT_POSITION_M = position
                camera_adapter.MOUNT_INTRINSIC_XYZ_DEG = angles
                # Flush renderer accumulation without stepping physics.
                for _ in range(4):
                    session.environment.render()
                raw = session.environment.get_obs()
                folder = root/'frames'/stage_name/name
                folder.mkdir(parents=True)
                row = {'stage': stage_name, 'profile': name, 'physics_step': step,
                       'captured_unix_s': time.time(), 'project_start_unix_s': project_start,
                       'simulation_seconds': (session._clock()-session.reset_physics_steps)*PHYSICS_DT_S,
                       'physics_dt_s': PHYSICS_DT_S,
                       'proprioception': session._proprioception(), 'cameras': {}}
                for public, actual in CAMERAS.items():
                    data = raw['vision'][actual]
                    Image.fromarray(np.asarray(data['color'])).save(folder/(public+'.jpg'), quality=75)
                    depth = np.asarray(data['depth'], dtype=np.float32)
                    np.savez_compressed(folder/(public+'-depth.npz'), depth=depth)
                    intrinsic, transform = session._calibration(actual)
                    row['cameras'][public] = {
                        'intrinsics': np.asarray(intrinsic).tolist(),
                        'cam2world_cv': np.asarray(transform).tolist(),
                        'finite_positive_depth_fraction': float(np.mean(np.isfinite(depth)&(depth>0))) }
                (folder/'metadata.json').write_text(json.dumps(row, indent=2))
                records.append(row)
                assert int(session.environment.sim.sim.current_time_step_index) == step
            camera_adapter.MOUNT_POSITION_M, camera_adapter.MOUNT_INTRINSIC_XYZ_DEG = default
            for _ in range(4):
                session.environment.render()
            print('CAPTURE', stage_name, flush=True)

        capture('00-initial')
        receipts = []
        stages = {3: '01-approach', 4: '02-precontact', 5: '03-contact-open',
                  6: '04-closed', 7: '05-small-lift', 10: '06-lifted'}
        for index, path in enumerate(sorted((source/'actions').glob('*.json'))):
            payload = json.loads(path.read_text())
            observation, _ = session.observe(root/'observations')
            manifest = root/'observations'/observation['observation_id']/'observation.json'
            payload.update(action_id='camera-replay-'+uuid.uuid4().hex,
                           observation_id=observation['observation_id'],
                           bound_observation_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
            try:
                receipt = execute_runtime_action(session, payload)
            except Exception as error:
                receipt = {'error': str(error), 'traceback': traceback.format_exc()}
            receipts.append({'source_action': path.name, 'action': payload, 'result': receipt})
            (root/'replay-receipts.json').write_text(json.dumps(receipts, indent=2, default=str))
            print('ACTION', index, json.dumps(receipt, default=str)[:250], flush=True)
            if index in stages:
                capture(stages[index])
        (root/'result.json').write_text(json.dumps({'diagnostic_completed': True,
            'task_success_claimed': False, 'new_llm_trial': False,
            'stages': len(stages)+1, 'candidate_profiles': list(profiles),
            'visibility_requires_image_review': True}, indent=2))
        code = 0
    except BaseException:
        (root/'error.txt').write_text(traceback.format_exc())
        traceback.print_exc()
    finally:
        if session and getattr(session, 'drive_diagnostics', None):
            session.drive_diagnostics.close()
        if session and getattr(session, '_execution_recorder', None):
            session._execution_recorder.close()
        print('CAMERA_FRAMING', code, root, flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


if __name__ == '__main__':
    main()
