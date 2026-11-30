"""GPU vs CPU PhysX speed benchmark on an original RoboDojo scene with the B601 (host-only, no models).

Usage (one fresh run_id per call; same task/layout/steps for both devices):
  python3 -B work/ora-task-compat/physics_device_bench/launch_bench.py --device cuda:0
  python3 -B work/ora-task-compat/physics_device_bench/launch_bench.py --device cpu
  python3 -B work/ora-task-compat/physics_device_bench/compare.py <run_gpu> <run_cpu>

Config is the generic formal B601 config (robot profile, base offset, refined spheres, line motion),
except: physics device forced, model backends disabled, no policy CLI. Holds the shared GPU lease.
"""
from pathlib import Path
import argparse, fcntl, json, os, subprocess, sys, time

HERE = Path(__file__).resolve().parent
GENERIC = HERE.parent / 'robodojo_generic'
ROOT = HERE.parents[2]
sys.path[:0] = [str(GENERIC), str(ROOT / 'work/ora-b601-pickup'), str(ROOT / 'work')]
import robot_profile
from isaac_storage import STORAGE_UUID, ensure_storage, new_run, mount_info, ipc_directory
from runtime_dependencies import worker_environment, verify_libraries
from gpu_lease import LOCK_PATH, memory


def save(p, v):
    t = p.with_name(p.name + '.tmp'); t.write_text(json.dumps(v, indent=2, ensure_ascii=False) + '\n'); t.replace(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', choices=('cuda:0', 'cpu'), required=True)
    ap.add_argument('--task', default='stack_blocks')
    ap.add_argument('--layout-id', type=int, default=21)
    ap.add_argument('--physics-seconds', type=float, default=20.0, help='phase A: arm motion, physics only')
    ap.add_argument('--render-seconds', type=float, default=8.0, help='phase B: arm motion, render every native tick')
    ap.add_argument('--idle-seconds', type=float, default=10.0, help='phase D: no motion, physics only')
    ap.add_argument('--observes', type=int, default=10, help='phase C: full harness observe() calls')
    ap.add_argument('--motion-recorder', action='store_true', help='add an equal-length scripted motion with the production recorder')
    args = ap.parse_args()
    ensure_storage(min_free_gib=8)
    layout = ROOT / f'ora-runtime/robodojo-runtime/assets/Assets/Eval_Layout/RoboDojo/arx_x5/0/{args.task}_{args.layout_id}.json'
    if not layout.is_file():
        raise SystemExit(f'layout unavailable: {layout}')
    run = new_run('ora-task-compat/physics-device-bench', 'gpu' if args.device != 'cpu' else 'cpu')
    runtime = run / 'runtime'; runtime.mkdir(exist_ok=True); (runtime / 'tmp').mkdir(exist_ok=True)
    (runtime / 'graphics-compat').symlink_to(ROOT / 'ora-runtime/robodojo-runtime/graphics-compat', target_is_directory=True)
    profile = robot_profile.load('b601')
    config = dict(task=args.task, action_codec='motion_action_v3', layout_id=args.layout_id, model_backends='disabled',
        correct_table_proxy=True, support_base_contact=True, runtime_directory=str(runtime), output_root=str(run),
        robodojo_root=str(ROOT / 'ora-runtime/robodojo-runtime/source/RoboDojo'),
        asset_root=str(ROOT / 'ora-runtime/robodojo-runtime/assets/Assets'),
        physics_device=args.device, physics_device_reason='physics device benchmark (forced)',
        renderer_gpu=0, accept_eula=True, headless=True,
        required_revision='ee67a1468510da7624a089164402359f2afc72c8', required_asset_revision='a14409d7fae673c00499e01fd88b4457df6351b1',
        required_isaaclab_revision='afca7b09d60d8beb9c1cb28b43066499940b969b', required_curobo_revision='d17b54ce32cba095c0b000c4c58777075d11de0e',
        required_xpolicylab_revision='432f82b1758c5b1202e42a3dfe014546dbc50871',
        workspace_bounds_m={'x': [-1.5, 1.5], 'y': [-1.5, 1.5], 'z': [-.5, 1.5]},
        contact_approach_route='global_precontact_then_local', b601_motion_profile='adaptive', execution_capture={'enabled': False},
        robot='b601', toolset='composite', protocol_notes=True, depth_camera=True,
        refined_finger_spheres=bool(profile['refined_finger_spheres']), refined_link_spheres=bool(profile.get('refined_link_spheres')),
        line_motion=bool(profile.get('line_motion')), native_step_limit_scale=1.0)
    off = (profile.get('cell_layout') or {}).get('base_offset_inward_forward_up_m')
    if off:
        dx, dy, dz = [float(v) for v in off]
        config['robot_base_offset_m'] = {'left': [dx, dy, dz], 'right': [-dx, dy, dz]}
    bench = dict(device=args.device, physics_seconds=args.physics_seconds, render_seconds=args.render_seconds,
                 idle_seconds=args.idle_seconds, observes=args.observes, motion_recorder=args.motion_recorder)
    from launch_formal import NO_SETTLE_GATE_TASKS
    config['accept_unsettled_layout'] = args.task in NO_SETTLE_GATE_TASKS
    save(run / 'config.json', config); save(run / 'bench-request.json', bench)
    save(run / 'storage-binding.json', {'mount': mount_info(run), 'storage_uuid': STORAGE_UUID, 'fallback': False})
    print('RUN', run, flush=True)
    raw = subprocess.check_output(['bash', '-c', f'source {ROOT}/claude-work/runtime/no-wrapper-environment.sh; env -0'])
    env = worker_environment(dict(i.decode().split('=', 1) for i in raw.split(b'\0') if i))
    env.update(PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='0',
               PYTHONPATH=os.pathsep.join([str(HERE), str(GENERIC), str(ROOT / 'work/ora-b601-pickup'), str(ROOT / 'ORA'), str(ROOT / 'work')]),
               ISAAC_EXPERIMENT_RUN_ROOT=str(run), TORCH_EXTENSIONS_DIR=str(runtime / 'cache/torch-extensions'),
               TMPDIR=str(runtime / 'tmp'), B601_GPU_LOCK_PATH=str(LOCK_PATH))
    python = ROOT / 'ora-runtime/robodojo-runtime/env/bin/python'
    save(run / 'native-library-preflight.json', verify_libraries(python, env))
    ipc_directory(run.name)
    with LOCK_PATH.open('a+') as lock:
        print('WAIT_GPU_LOCK', flush=True); fcntl.flock(lock, fcntl.LOCK_EX)
        ensure_storage(min_free_gib=8)
        env.update(B601_TASK_GPU_LOCK_OWNER=run.name, B601_TASK_GPU_LOCK_FD=str(lock.fileno()))
        save(run / 'gpu-before.json', memory())
        save(run / 'launch-status.json', {'state': 'running', 'pid': os.getpid(), 'started': time.time()})
        with (run / 'worker.log').open('w') as log:
            code = subprocess.call([str(python), '-B', str(HERE / 'bench_worker.py'), '--run', str(run)], env=env,
                                   stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
        save(run / 'launch-status.json', {'state': 'exited', 'returncode': code, 'finished': time.time()})
    print('EXIT', code, run, flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
