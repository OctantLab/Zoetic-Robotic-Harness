"""Worker entry for a local-model policy: the v0.3 run loop with the policy layer swapped.

formal_worker.py is reused unchanged (budget, 40 rounds / 3600 s, crash-safe evaluation, recorder,
teardown). Three names are replaced before its main() runs:
  1. formal_cli.policy_call  -> lp_policy.policy_call (local OpenAI-compatible model, skill surface);
  2. formal_cli.fingerprint  -> the same fingerprint plus this directory, so a run records the
     local-policy source it used and `source_unchanged` covers it;
  3. formal_worker's thread pool -> an inline executor, so the policy runs on the simulator's main
     thread and may call read-only tools between model steps (the model request itself still runs in
     a thread while the main thread renders).
These are seams, not edits: once formal_worker.py is free to change they should become a `policy=`
argument (see README, "Follow-ups").
"""
import concurrent.futures
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
GENERIC = HERE.parent/'robodojo_generic'
for path in (str(HERE), str(GENERIC)):
    if path not in sys.path: sys.path.insert(0, path)


class InlineExecutor:
    def __init__(self, max_workers=1): pass
    def __enter__(self): return self
    def __exit__(self, *exc): return False
    def submit(self, fn, *args, **kwargs):
        future = concurrent.futures.Future()
        try: future.set_result(fn(*args, **kwargs))
        except BaseException as exc: future.set_exception(exc)
        return future


def install():
    import formal_cli
    import formal_worker
    import lp_policy
    from formal_io import sha
    base = formal_cli.fingerprint
    def fingerprint(robot=None):
        table = base(robot)
        table.update({str(p): sha(p) for p in sorted(HERE.glob('*.py')) + sorted(HERE.glob('*.txt')) + sorted((HERE/'models').glob('*.json'))})
        return table
    formal_cli.fingerprint = fingerprint
    formal_cli.policy_call = lp_policy.policy_call
    formal_worker.concurrent = types.SimpleNamespace(futures=types.SimpleNamespace(ThreadPoolExecutor=InlineExecutor))
    return formal_worker


if __name__ == '__main__':
    code = install().main(); sys.stdout.flush(); sys.stderr.flush(); os._exit(code)
