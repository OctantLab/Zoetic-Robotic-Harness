"""Generate an independent host-only scene preview; never invokes a task LLM."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'ORA'))
from session import B601Session


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    config = dict(task='general_pickup', action_codec='motion_action_v3',
        runtime_directory=str(output/'runtime'), output_root=str(output),
        robodojo_root=str(ROOT/'ora-runtime/robodojo-runtime/source/RoboDojo'),
        asset_root=str(ROOT/'ora-runtime/robodojo-runtime/assets/Assets'),
        physics_device='cuda:0', renderer_gpu=0, accept_eula=True, headless=True,
        required_revision='ee67a1468510da7624a089164402359f2afc72c8',
        required_asset_revision='a14409d7fae673c00499e01fd88b4457df6351b1',
        required_isaaclab_revision='afca7b09d60d8beb9c1cb28b43066499940b969b',
        required_curobo_revision='d17b54ce32cba095c0b000c4c58777075d11de0e',
        required_xpolicylab_revision='432f82b1758c5b1202e42a3dfe014546dbc50871',
        workspace_bounds_m={'x':[-1.5,1.5], 'y':[-1.5,1.5], 'z':[-.5,1.5]},
        contact_approach_route='global_precontact_then_local',
        production_vial_seed=args.seed, execution_capture={'enabled':False})
    (output/'runtime').mkdir()
    (output/'runtime/graphics-compat').symlink_to(ROOT/'ora-runtime/robodojo-runtime/graphics-compat', target_is_directory=True)
    (output/'config.json').write_text(json.dumps(config, indent=2))
    session = None
    code = 1
    try:
        session = B601Session(config, output)
        session.start()
        observation, _ = session.observe(output/'observations')
        source = output/'observations'/observation['observation_id']
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        from ora.environment.benchmarks.robodojo import PHYSICS_DT_S
        image = Image.open(source/'head/rgb.png').convert('RGB')
        image.save(output/'head-native.jpg', quality=75)
        depth = np.load(source/'head/depth-m.npy', allow_pickle=False)
        np.savez_compressed(output/'head-depth-m.npz', depth=depth)
        calibration = json.loads((source/'head/calibration.json').read_text())
        (output/'head-calibration.json').write_text(json.dumps(calibration, indent=2))
        placement = json.loads((output/'private-vial-placement.json').read_text())
        import usdrt
        hierarchy=session.environment.camera_manager.cameras[0][0]._prim_view._get_fabric_hierarchy()
        hierarchy.update_world_xforms()
        render_poses=[]
        for vial in placement['vials']:
            matrix=np.asarray(hierarchy.get_world_xform(usdrt.Sdf.Path(vial['path']))).T
            error=float(np.linalg.norm(matrix[:3,3]-np.asarray(vial['settled']['position'])))
            descendants={suffix:np.asarray(hierarchy.get_world_xform(usdrt.Sdf.Path(vial['path']+suffix))).T.tolist()
                for suffix in ['/Visual/Glass','/Visual/Cap','/Visual/CapCenter']}
            render_poses.append({'path':vial['path'], 'fabric_world_matrix':matrix.tolist(), 'physics_render_position_error_m':error,
                'visual_mesh_transforms':descendants})
        (output/'private-render-poses.json').write_text(json.dumps(render_poses,indent=2))
        projection = []
        for vial in placement['vials']:
            centre = np.array(vial['settled']['position']) + [0,0,.037]
            camera_point = np.asarray(calibration['extrinsic_cv']) @ np.r_[centre,1]
            pixel = np.asarray(calibration['intrinsic_cv']) @ camera_point[:3]
            pixel = pixel[:2]/pixel[2]
            visible = camera_point[2]>0 and 8<pixel[0]<image.width-8 and 8<pixel[1]<image.height-8
            cap_point=np.asarray(calibration['extrinsic_cv']) @ np.r_[np.array(vial['settled']['position'])+[0,0,.072],1]
            cap_pixel=np.asarray(calibration['intrinsic_cv']) @ cap_point[:3]
            u,v=np.rint(cap_pixel[:2]/cap_pixel[2]).astype(int)
            crop=np.asarray(image)[max(0,v-9):min(image.height,v+10), max(0,u-9):min(image.width,u+10)].astype(float)
            blue=(crop[:,:,2]>crop[:,:,0]*1.3)&(crop[:,:,2]>crop[:,:,1]*1.1)&(crop[:,:,2]>50)
            projection.append({'centre_pixel_native':pixel.tolist(), 'in_head_frame':bool(visible),
                'cap_pixel_native':[int(u),int(v)],'blue_cap_pixels':int(blue.sum())})
        assert all(row['in_head_frame'] for row in projection), 'A vial is outside the head-camera frame'
        elapsed = time.monotonic()-start
        simulation = session._clock()*PHYSICS_DT_S
        # Operator preview only. Preserve the native pixels and calibration
        # separately; this larger review JPEG is not a geometry input.
        preview = image.resize((1280,960), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(preview)
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
        draw.rectangle((0,904,1280,960), fill=(15,20,26))
        draw.text((14,909), f'Seed {args.seed} | HEAD RGB | Project {elapsed:.2f}s | Simulation {simulation:.3f}s', font=font, fill='white')
        draw.text((14,934), f'Native {image.width}x{image.height} | Review 1280x960 JPEG75 | 2 production-line vials', font=font, fill=(190,200,210))
        preview_path = output/f'seed-{args.seed}-head.jpg'
        preview.save(preview_path, quality=75)
        (output/'head-projection-checks.json').write_text(json.dumps(projection,indent=2))
        assert all(row['blue_cap_pixels']>=4 for row in projection), 'Both blue vial caps must actually appear in RGB'
        assert all(row['physics_render_position_error_m']<.001 for row in render_poses), 'Rendered vial root differs from live physics'
        (output/'result.json').write_text(json.dumps({
            'passed':True, 'seed':args.seed, 'vial_count':2,
            'settling_passed':placement['passed'], 'head_projection':projection,
            'native_size':list(image.size), 'review_image':str(preview_path),
            'review_sha256':hashlib.sha256(preview_path.read_bytes()).hexdigest(),
            'project_elapsed_seconds':elapsed, 'simulation_seconds':simulation,
            'original_table_clutter_retained':True, 'original_camera_pose_retained':True,
            'preview_resampled':True, 'task_llm_invoked':False,
            'scope':'Static scene preview and settling; no grasp or complete penetration certification',
            'context_report_reference_only':str(ROOT/'work/ora-b601-pickup/reports/B601_CLI_INPUT_AND_CAMERA_REVIEW_20261028.md')}, indent=2))
        code = 0
    except BaseException:
        (output/'error.txt').write_text(traceback.format_exc())
        traceback.print_exc()
    finally:
        if session and getattr(session, '_execution_recorder', None):
            session._execution_recorder.close()
        print('PREVIEW_RESULT', code, output, flush=True)
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(code)


if __name__ == '__main__':
    main()
