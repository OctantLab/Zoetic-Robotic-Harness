"""Launch a formal run whose policy is a local model (same launcher, storage checks, GPU lease and run layout).

Usage (all other options are launch_formal.py's own):
  python lp_launch.py --policy-model models/qwen-27b.json --mode formal --task stack_blocks --layout-id 26 \
      --robot b601 --parallel --waive-admission

launch_formal.py is reused unchanged. This wrapper only intercepts the moment it starts the worker:
it writes <run>/local-policy.json, corrects request.json (the launcher records its default CLI model
there), and starts lp_worker.py instead of formal_worker.py. The admission proofs of launch_formal
are CLI-specific; a local-policy run uses lp_preflight.py and, until that proof is wired into the
launcher, has to be started with --waive-admission (recorded in the run as waived).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GENERIC = HERE.parent/'robodojo_generic'


def rewrite(argv, env, settings, model_file):
    """Pure part of the interception: returns the worker command and environment for a local policy."""
    argv = [str(a) for a in argv]
    index = next(i for i, a in enumerate(argv) if a.endswith('formal_worker.py'))
    run = Path(argv[argv.index('--run') + 1])
    argv[index] = str(HERE/'lp_worker.py')
    env = dict(env, PYTHONPATH=str(HERE) + ':' + env.get('PYTHONPATH', ''))
    request = json.loads((run/'request.json').read_text())
    request.update(model=settings['id'], effort=None, speed=None, policy_backend='local_openai_compatible',
                   policy_model_file=str(model_file), policy_layer='local_policy')
    (run/'request.json').write_text(json.dumps(request, ensure_ascii=False, indent=2) + '\n')
    (run/'local-policy.json').write_text(json.dumps(settings, ensure_ascii=False, indent=2) + '\n')
    return argv, env


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--policy-model', type=Path, required=True)
    own, rest = parser.parse_known_args()
    model_file = own.policy_model if own.policy_model.is_absolute() else HERE/own.policy_model
    settings = json.loads(model_file.read_text())
    if '--mode' in rest and rest[rest.index('--mode') + 1] != 'formal': raise SystemExit('a local policy runs only with --mode formal')
    if '--toolset' in rest and rest[rest.index('--toolset') + 1] != 'composite': raise SystemExit('a local policy needs --toolset composite')
    sys.path.insert(0, str(GENERIC))
    sys.argv = [str(GENERIC/'launch_formal.py'), *rest]
    import launch_formal
    real = subprocess.call
    def call(argv, *args, **kwargs):
        if not any(str(a).endswith('formal_worker.py') for a in argv): return real(argv, *args, **kwargs)
        argv, kwargs['env'] = rewrite(argv, kwargs['env'], settings, model_file)
        return real(argv, *args, **kwargs)
    launch_formal.subprocess = type('SubprocessProxy', (), {'call': staticmethod(call), 'check_output': staticmethod(subprocess.check_output),
                                                            'run': staticmethod(subprocess.run), 'STDOUT': subprocess.STDOUT})
    return launch_formal.main()


if __name__ == '__main__':
    raise SystemExit(main())
