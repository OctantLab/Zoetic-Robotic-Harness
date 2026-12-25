"""Read-only experiment token inventory; JSON to stdout, no experiment writes.

Usage: python3 work/audit_recent_tokens.py
Window uses America/Los_Angeles, as the experiment coordination journal does.
Provider response IDs are counted once. Cached/reasoning tokens are subsets.
"""
import datetime as dt
import json
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / '.isaac-test-data'
BASE = DATA / 'work/ora-task-compat'
TZ = ZoneInfo('America/Los_Angeles')
START = dt.datetime(2026, 11, 1, tzinfo=TZ)
END = dt.datetime.now(TZ)
FIELDS = ['input_tokens', 'cached_input_tokens', 'output_tokens', 'reasoning_tokens', 'total_tokens']
errors = []

def read(p):
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception as e:
        errors.append([str(p), str(e)])
        return {}

cohorts = {}
for folder, slots, label in [
    ('delivery-batch-20261103', [None], '01 初批 Astra'),
    ('delivery-terra-20261103', [None], '02 初批 Terra'),
    ('delivery-batch2-20261104', [None], '03 第二批 Astra 原始'),
    ('delivery-compare-20261105', ['final'], '04 第二批 Astra 改进'),
    ('delivery-compare-20261105', ['terra'], '05 第二批 Terra'),
    ('delivery-nosam-20261105', ['nosam'], '06 B601 无 SAM3'),
    ('delivery-oracle-20261106', ['oracle'], '07 B601 特权信息'),
    ('delivery-arx-oracle-20261106', ['arx'], '08 ARX X5 特权信息'),
]:
    for row in read(BASE / 'generic' / folder / 'summary.json'):
        for slot in slots:
            x = row if slot is None else row.get(slot, {})
            if isinstance(x, dict) and x.get('run'):
                cohorts.setdefault(x['run'], label)

runs = []
for task in BASE.iterdir():
    if not task.is_dir() or task.name in ('generic', 'handover-20261103'):
        continue
    runs.extend(p for p in task.iterdir() if p.is_dir())
for task in (BASE / 'generic').iterdir():
    if task.is_dir() and not task.name.startswith(('delivery-', 'resource-', '_', 'seed-')):
        runs.extend(p for p in task.iterdir() if p.is_dir())

# Earlier projects use different wrappers. Inspect their known audit roots,
# avoiding traversal of assets, images, runtime snapshots and caches.
extra_audits = []
for name in ['ora-codex-cli/private/audit/cli', 'ora-native-bridge/private/audit']:
    p = DATA / 'work' / name
    if p.is_dir():
        extra_audits.append(p)
for name in ['ora-b601-pickup', 'ora-vial-transfer', 'ora-x5-vial-pickup']:
    parent = DATA / 'work' / name / 'runs'
    if parent.is_dir():
        for p in parent.iterdir():
            if (p / 'private-cli-audit').is_dir():
                extra_audits.append(p / 'private-cli-audit')

audit_pairs = [(p, p / 'private-cli-audit') for p in runs if (p / 'private-cli-audit').is_dir()]
audit_pairs += [(p.parent, p) for p in sorted(set(extra_audits))]
seen, records, omitted, duplicates = {}, [], [], 0
for run, audit in audit_pairs:
    req = read(run / 'request.json')
    config = read(run / 'config.json')
    trial = read(run / 'trial-report.json')
    row = dict(run=run.name, path=str(run), task=config.get('task', run.parent.name),
               model=req.get('model'), cohort=cohorts.get(run.name, '09 其他运行/预检/中止'),
               sessions=0, requests=0, known=0, unknown=0, empty_sessions=0,
               sums={f: 0 for f in FIELDS}, missing={f: 0 for f in FIELDS},
               first=None, last=None, by_day={}, termination=trial.get('termination'),
               mode=req.get('mode'), request_status={})
    for s in audit.iterdir():
        if not s.is_dir():
            continue
        timing = read(s / 'call_timing.json')
        usage = read(s / 'token_usage.json')
        stamp = timing.get('started_at')
        if not stamp:
            if usage:
                omitted.append(dict(path=str(s), reason='missing timestamp', mtime=dt.datetime.fromtimestamp((s/'token_usage.json').stat().st_mtime,TZ).isoformat()))
            continue
        when = dt.datetime.fromisoformat(stamp)
        if not START <= when <= END:
            continue
        row['sessions'] += 1
        day = when.astimezone(TZ).date().isoformat()
        row['first'] = min(row['first'] or stamp, stamp)
        row['last'] = max(row['last'] or stamp, stamp)
        requests = usage.get('requests', [])
        if not requests:
            row['empty_sessions'] += 1
        for i, r in enumerate(requests):
            identity = r.get('response_id') or str(s) + ':' + str(r.get('request_number', i))
            if identity in seen:
                duplicates += 1
                if seen[identity] != {f:r.get(f) for f in FIELDS}:
                    errors.append([identity, 'conflicting duplicate usage'])
                continue
            seen[identity] = {f:r.get(f) for f in FIELDS}
            row['requests'] += 1
            status = r.get('status', 'unknown')
            row['request_status'][status] = row['request_status'].get(status, 0) + 1
            if not row['model']:
                row['model'] = r.get('model', 'unknown')
            known = isinstance(r.get('total_tokens'), int) and r['total_tokens'] >= 0
            row['known' if known else 'unknown'] += 1
            daily = row['by_day'].setdefault(day, dict(requests=0, known=0, tokens=0))
            daily['requests'] += 1
            daily['known'] += int(known)
            daily['tokens'] += r['total_tokens'] if known else 0
            for f in FIELDS:
                v = r.get(f)
                if isinstance(v, int) and v >= 0:
                    row['sums'][f] += v
                else:
                    row['missing'][f] += 1
    if row['sessions']:
        if row['cohort'].startswith('09'):
            task = row['task']
            if task in ('stack_blocks', 'stack_blocks_by_language', 'match_and_pick_from_conveyor'):
                row['cohort'] = '00 ' + task
            elif task in ('fold_clothes', 'hang_mugs', 'insert_key', 'solve_equation'):
                row['cohort'] = '01 初批 Astra'
            elif run.name == 'formal-5700e14f':
                row['cohort'] = '03 第二批 Astra 原始'
            elif run.name in ('formal-90adbeac', 'formal-c6cb8030'):
                row['cohort'] = '04 第二批 Astra 改进'
            elif run.name == 'formal-1861cb7e':
                row['cohort'] = '06 B601 无 SAM3'
            elif run.name in ('formal-630de608', 'formal-6540362d'):
                row['cohort'] = '08 ARX X5 特权信息'
        records.append(row)

def aggregate(key):
    result = {}
    for r in records:
        k = r.get(key) or 'unknown'
        z = result.setdefault(k, dict(runs=0,sessions=0,requests=0,known=0,unknown=0,empty_sessions=0,**{f:0 for f in FIELDS}))
        z['runs'] += 1
        for f in ['sessions','requests','known','unknown','empty_sessions']:
            z[f] += r[f]
        for f in FIELDS:
            z[f] += r['sums'][f]
    return result

print(json.dumps(dict(start=START.isoformat(),end=END.isoformat(), discovered_runs=len(runs),
                     audit_roots=len(audit_pairs), duplicates=duplicates, errors=errors,
                     omitted=omitted, by_cohort=aggregate('cohort'), by_model=aggregate('model'),
                     by_task=aggregate('task'), records=records), ensure_ascii=False))
