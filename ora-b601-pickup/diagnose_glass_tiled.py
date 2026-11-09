"""Compare real ORA camera products at frozen physics; host diagnostic only."""
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / 'ORA'))
from isaac_storage import new_run
from session import B601Session


def main():
    run = new_run('ora-b601-pickup', 'glass-tiled-diagnostic')
    (run.parent / 'latest-glass-tiled-diagnostic.txt').write_text(str(run))
    cfg = json.loads((run.parent / 'grasp-qualification-clutter-74eebc83/config.json').read_text())
    cfg.update(output_root=str(run), runtime_directory=str(run / 'runtime'),
               execution_capture={'enabled': False})
    (run / 'runtime/graphics-compat').symlink_to(
        HERE.parents[1] / 'ora-runtime/robodojo-runtime/graphics-compat', target_is_directory=True)
    (run / 'config.json').write_text(json.dumps(cfg, indent=2))
    session = B601Session(cfg, run)
    session.start()
    import carb
    import numpy as np
    from PIL import Image
    settings = carb.settings.get_settings()
    keys = ['/rtx/translucency/worldEps', '/rtx/translucency/maxRefractionBounces']
    original = {k: settings.get(k) for k in keys}
    clock = session._clock()
    rows = []
    # Independent one-variable comparisons, plus combined setting and reversal.
    for label, eps, bounces in [('baseline', 1., 6), ('eps-zero-only', 0., 6),
                                ('bounces-only', 1., 12), ('exact-both', 0., 12),
                                ('baseline-restored', 1., 6)]:
        settings.set_float(keys[0], eps)
        settings.set_int(keys[1], bounces)
        for _ in range(96):
            session.environment.render()
        cameras = []
        for name, view in zip(('head', 'left_wrist', 'right_wrist'),
                              session.environment.capture_manager.tiled_cameras):
            rgba, _ = view.get_data('rgba')
            depth, _ = view.get_data('depth')
            rgb = np.asarray(rgba[0, :, :, :3]).copy()
            depth = np.asarray(depth[0]).copy()
            Image.fromarray(rgb).save(run / f'{label}-{name}.png')
            np.savez_compressed(run / f'{label}-{name}-depth.npz', depth=depth)
            cameras.append(dict(name=name, rgb_shape=list(rgb.shape), depth_shape=list(depth.shape),
                                finite_depth_fraction=float(np.isfinite(depth).mean())))
        rows.append(dict(label=label, settings={k: settings.get(k) for k in keys}, cameras=cameras))
        assert session._clock() == clock, 'Diagnostic advanced physics'
        print('TILED_GLASS', label, flush=True)
    for k, value in original.items():
        settings.set(k, value)
    (run / 'result.json').write_text(json.dumps(dict(host_only=True, llm_called=False,
        no_physics_advanced=True, original=original, variants=rows), indent=2))
    print('DIAGNOSTIC', run, flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
