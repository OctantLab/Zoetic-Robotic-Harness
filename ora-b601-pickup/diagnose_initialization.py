"""Host-only initialization probe; no LLM and no manipulation commands."""
import argparse, json, os, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'work'))
sys.path.insert(0, str(ROOT / 'ORA'))
from isaac_storage import new_run
from bootstrap import bind_process_paths, build_environment

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    run = new_run('ora-b601-pickup', 'initialization-diagnostic')
    bind_process_paths(run / 'runtime')
    (run / 'runtime/graphics-compat').symlink_to(ROOT / 'ora-runtime/robodojo-runtime/graphics-compat', target_is_directory=True)
    config = json.loads(args.config.read_text())
    config.update(output_root=str(run), runtime_directory=str(run / 'runtime'), headless=True)
    (run / 'config.json').write_text(json.dumps(config, indent=2))
    print('DIAGNOSTIC', run, flush=True)
    started = time.time()
    result = {'llm_called': False, 'manipulation_commands': 0,
              'config_source': str(args.config), 'LD_LIBRARY_PATH': os.environ.get('LD_LIBRARY_PATH')}
    try:
        env, app, manifest = build_environment(config)
        env.reset(seed=[0])
        obs = env.get_obs()
        import numpy as np
        from PIL import Image
        cameras = {}
        for name, data in obs['vision'].items():
            rgb = np.asarray(data['color'])
            Image.fromarray(rgb[..., :3].astype(np.uint8)).save(run / (name + '.jpg'), quality=75)
            cameras[name] = {'rgb_shape': list(rgb.shape), 'rgb_std': float(rgb.std()), 'fields': list(data)}
        assert len(cameras) == 3 and all(c['rgb_std'] > 0 for c in cameras.values())
        result.update(passed=True, cameras=cameras)
    except BaseException:
        result.update(passed=False, error=traceback.format_exc())
    result['elapsed_s'] = time.time() - started
    temp = run / 'result.tmp'
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(run / 'result.json')
    print(json.dumps(result), flush=True)
    # Kit teardown on this host may hang; all diagnostic files are closed.
    os._exit(0 if result['passed'] else 1)

if __name__ == '__main__':
    main()
