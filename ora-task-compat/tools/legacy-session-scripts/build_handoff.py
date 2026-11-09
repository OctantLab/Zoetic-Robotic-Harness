"""Build reviewer handoff: layer A (text) and layer B (visual evidence). Hard links where possible."""
import glob, json, os, shutil
from pathlib import Path

ROOT = Path('/srv/zrh')
G = ROOT/'.isaac-test-data/work/ora-task-compat/generic'
R = G/'delivery-rescore-20261108'
S = Path('/tmp/zrh-archive/scratchpad')
OUT = G/'handoff-20261109'; A = OUT/'A-text'; B = OUT/'B-visual'
ASSETS = ROOT/'ora-runtime/robodojo-runtime/assets/Assets'; RD = ROOT/'ora-runtime/robodojo-runtime/source/RoboDojo'
M = json.load(open(S/'rescore-manifest.json')); M.update(json.load(open(S/'rescore-manifest-sol.json')))


def put(src, dst):
    src, dst = Path(src), Path(dst)
    if not src.is_file(): return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists(): return 0
    try: os.link(src.resolve(), dst)
    except OSError: shutil.copy2(src, dst)
    return 1


def tree(src, dst, exts=None, skip=('__pycache__',)):
    n = 0
    for f in Path(src).rglob('*'):
        if f.is_file() and not any(s in f.parts for s in skip) and (exts is None or f.suffix in exts):
            n += put(f, Path(dst)/f.relative_to(src))
    return n


# 01 reports
for f in ('REPORT.html', 'RUBRIC.md', 'aggregate.txt', 'objective-metrics.txt'): put(R/f, A/'01-reports/rescore'/f)
for d, name in (('delivery-arx-oracle-20261106', 'arx-vs-b601-oracle'), ('delivery-oracle-20261106', 'b601-oracle-vs-nosam-vs-sam3'),
                ('delivery-nosam-20261105', 'b601-nosam'), ('delivery-compare-20261105', 'astra-orig-final-terra')):
    for f in ('REPORT.html', 'summary.json'): put(G/d/f, A/'01-reports/earlier'/name/f)
# 02 scores + notes, 03 timelines
tree(R/'scores', A/'02-scores/scores'); tree(R/'task-notes', A/'02-scores/task-notes'); tree(R/'timelines', A/'03-timelines')
# 04 per-run text records
for cfg, items in M.items():
    for x in items:
        r = G/x['task']/x['run']; d = A/'04-runs'/cfg/f'{x["task"]}_s{x["seed"]}'
        for f in ('trial-report.json', 'config.json', 'request.json', 'task-instruction.json', 'token-usage.json', 'launch-status.json',
                  'tool-definitions.json', 'private-offline-evaluation.json', 'layout-stability-diagnostic.json'):
            put(r/f, d/f)
        put(r/'public/memory/grasp-journal.md', d/'grasp-journal.md')
        tree(r/'calls', d/'calls'); tree(r/'action-results', d/'action-results')
        (d/'RUN_ID.txt').write_text(f'{x["task"]}/{x["run"]}\n') if not (d/'RUN_ID.txt').exists() else None
# 05 robots
b601 = next(G.glob('arrange_largest_number/formal-*/public/robot'), None)
for cfg, items in M.items():
    if cfg == '3_astra_final':
        b601 = G/items[0]['task']/items[0]['run']/'public/robot'; break
tree(b601, A/'05-robots/B601-RS(model-visible copy)')
for f in ('robot.urdf', 'curobo.yml', 'geometry-audit.json'): put(ROOT/'work/ora-b601-pickup/robot'/f, A/'05-robots/B601-RS(harness)'/f)
tree(ROOT/'work/ora-task-compat/robodojo_generic/robot_refined', A/'05-robots/B601-RS(harness)/refined-finger-spheres')
for f in ('X5A.urdf', 'robot_config.yml', 'curobo.yml'): put(ASSETS/'Robots/x5'/f, A/'05-robots/ARX-X5'/f)
tree(ASSETS/'Robots/x5/meshes', A/'05-robots/ARX-X5/meshes', exts={'.STL', '.stl'})
put(ROOT/'ORA/ora/agent/tools/arx_x5_gripper.py', A/'05-robots/ARX-X5/arx_x5_gripper_geometry.py')
# 06 scene
tasks = sorted({x['task'] for v in M.values() for x in v}); seeds = sorted({(x['task'], x['seed']) for v in M.values() for x in v})
for t in tasks:
    put(RD/f'task/RoboDojo/tasks/{t}.py', A/f'06-scene/task-source/{t}.py'); put(RD/f'task/RoboDojo/config/{t}.yml', A/f'06-scene/task-config/{t}.yml')
for f in (RD/'task/RoboDojo/tasks').glob('*.py'):
    if not f.stem in tasks and f.stem.startswith(('base', '_', 'common')): put(f, A/'06-scene/task-source'/f.name)
tree(RD/'env_cfg', A/'06-scene/env_cfg', exts={'.yml', '.yaml'})
cats = set()
for t, s in seeds:
    lf = ASSETS/f'Eval_Layout/RoboDojo/arx_x5/0/{t}_{s}.json'; put(lf, A/f'06-scene/layouts/{t}_{s}.json')
    def walk(o):
        if isinstance(o, dict):
            if isinstance(o.get('category'), str): cats.add(o['category'])
            for v in o.values(): walk(v)
        elif isinstance(o, list):
            for v in o: walk(v)
    walk(json.load(open(lf)))
for c in sorted(cats):
    for d in (ASSETS/'Object/RoboDojo').glob(f'*/{c}'):
        for f in d.glob('*/*.json'): put(f, A/'06-scene/object-metadata'/d.parent.name/c/f.parent.name/f.name)
# 07 harness + rules
tree(ROOT/'work/ora-task-compat/robodojo_generic', A/'07-harness/robodojo_generic', exts={'.py', '.txt', '.md'})
tree(ROOT/'work/ora-b601-pickup', A/'07-harness/ora-b601-pickup', exts={'.py'}, skip=('__pycache__',) + tuple(p.name for p in (ROOT/'work/ora-b601-pickup').iterdir() if p.is_dir()))
tree(ROOT/'ORA/ora', A/'07-harness/ORA-ora', exts={'.py', '.json', '.md'})
put(ROOT/'work/ora-codex-cli/runtime/native_codex.py', A/'07-harness/native_codex.py')
for f in ('AGENTS.md',): put(ROOT/f, A/'08-rules'/f)
put(ROOT/'work/b601-vision-control/HARNESS_RULES.txt', A/'08-rules/HARNESS_RULES.txt')
for f in ('queue-arx-log.txt', 'queue-arx2-log.txt', 'queue-sol-log.txt', 'queue-oracle-log.txt', 'queue-nosam-log.txt', 'queue-terra2-log.txt', 'queue-log.txt',
          'token-stats.json'):
    put(S/f, A/'09-run-logs'/f)

# Layer B
for cfg, items in M.items():
    for x in items:
        r = G/x['task']/x['run']; d = B/'videos'/cfg/f'{x["task"]}_s{x["seed"]}'
        for f in r.glob('review-video/*'):
            if f.suffix in ('.mp4', '.json') or f.name.endswith('.ffconcat'): put(f, d/f.name)
        for f in (r/'public/observations').glob('*/*'):
            if f.suffix in ('.jpg', '.jpeg'): put(f, B/'model-input-rgb'/cfg/f'{x["task"]}_s{x["seed"]}'/f.parent.name/f.name)
for d in R.glob('frames-*'): tree(d, B/'review-keyframes'/d.name)
for d in ('lift-check', 'lift-check-b601'): tree(G/'delivery-arx-oracle-20261106'/d, B/'review-keyframes'/d)

def du(p): return sum(f.stat().st_size for f in Path(p).rglob('*') if f.is_file())
print('A', round(du(A)/1e6, 1), 'MB', sum(1 for _ in A.rglob('*') if _.is_file()), 'files')
print('B', round(du(B)/1e9, 2), 'GB', sum(1 for _ in B.rglob('*') if _.is_file()), 'files')
