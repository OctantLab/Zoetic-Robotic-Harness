"""Correction-data tools for local-policy runs (DAgger: the student acts, a teacher corrects chosen steps).

  python lp_samples.py queue  <run>            # steps worth a teacher's correction -> <run>/local-policy/teacher-queue.jsonl
  python lp_samples.py export <run> <out.jsonl> # chat-format training rows from one run

A queued row carries the exact input the student saw (system text hash, state card, image paths), so the
teacher answers from the same sensor-only information and its answer is something the student can learn.
Teacher answers go to <run>/local-policy/teacher-labels.jsonl as {"sample": n, "reply": "<JSON step>"}.

Runs used for training must come from a seed pool that is never used for evaluation. This script works
on one run at a time and never copies anything into another run or into a model's inputs.
"""
import json
import sys
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


def queue(run):
    base = run/'local-policy'; samples = rows(base/'samples.jsonl')
    results = {}
    for entry in rows(base/'skill-log.jsonl'):
        results.setdefault((entry['round'], entry['skill'], json.dumps(entry['args'], sort_keys=True)), entry['result'])
    inserted = {int(p.stem) for p in (run/'calls').glob('*.json') if json.loads(p.read_text())['output'].get('harness_inserted_action')}
    picked = []
    for s in samples:
        reasons = []
        if s['verdict'].startswith('rejected'): reasons.append(s['verdict'])
        if s['round'] in inserted: reasons.append('round ended without a robot action')
        if s['idle_rounds'] >= 2: reasons.append(f'no robot motion for {s["idle_rounds"]} rounds')
        if s['action']:
            result = results.get((s['round'], s['action']['skill'], json.dumps(s['action']['args'], sort_keys=True)))
            if result is not None and not result.get('ok', True):
                reasons.append('action failed: ' + str(result.get('error') or result.get('failure') or result.get('status')))
        if reasons: picked.append({**s, 'reasons': reasons})
    with (base/'teacher-queue.jsonl').open('w') as f:
        for row in picked: f.write(json.dumps(row, ensure_ascii=False) + '\n')
    return {'samples': len(samples), 'queued': len(picked), 'file': str(base/'teacher-queue.jsonl')}


def export(run, out):
    base = run/'local-policy'; system = (base/'model-calls/system.txt').read_text()
    queued = {r['sample'] for r in rows(base/'teacher-queue.jsonl')}
    teacher = {r['sample']: r['reply'] for r in rows(base/'teacher-labels.jsonl')}
    written = {'teacher': 0, 'student': 0}
    with Path(out).open('w') as f:
        for s in rows(base/'samples.jsonl'):
            if s['sample'] in teacher: source, reply = 'teacher', teacher[s['sample']]
            elif s['verdict'] == 'accepted' and s['sample'] not in queued: source, reply = 'student', s['reply']
            else: continue
            content = [{'type': 'text', 'text': s['text']}] + [{'type': 'image', 'path': str(run/'public'/i['path'].lstrip('/'))} for i in s['images']]
            f.write(json.dumps({'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': content},
                                             {'role': 'assistant', 'content': reply}], 'source': source, 'run': run.name, 'sample': s['sample']},
                               ensure_ascii=False) + '\n')
            written[source] += 1
    return written


if __name__ == '__main__':
    command, run = sys.argv[1], Path(sys.argv[2])
    print(json.dumps(queue(run) if command == 'queue' else export(run, sys.argv[3]), ensure_ascii=False))
