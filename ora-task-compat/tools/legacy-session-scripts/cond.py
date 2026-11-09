import json,sys,glob,os
T='/srv/zrh/.isaac-test-data/work/ora-task-compat/generic/delivery-rescore-20261108/timelines'
RO={'scene_truth','geometry_query','reach_map','observe','align_plan','action_query','artifact_read'}
def short(a):
    out=[]
    for arm in ('left','right'):
        if arm in a and isinstance(a[arm],dict):
            p=a[arm].get('position_m'); out.append(f"{arm[0]}:{p}")
    if 'targets' in a: out.append(json.dumps(a['targets'],separators=(',',':'))[:120])
    if 'ticks' in a: out.append(f"t{a['ticks']}")
    if not out: out.append(json.dumps(a,separators=(',',':'))[:120])
    return ' '.join(out)
f=sys.argv[1]
d=json.load(open(f))
print(f"{d['config']} {d['task']} s{d['seed']} {d['run']} term={d['termination']} calls={d['model_calls']} vid={d['review_video_dir']}")
for r in d['rounds']:
    ro=[t['tool'] for t in r.get('tools',[]) if t['tool'] in RO or 'action_id' not in t]
    print(f"R{r['round']} {r.get('judgement','')[:110]} || RO:{','.join(ro)}")
    for t in r.get('tools',[]):
        if t['tool'] in RO or 'action_id' not in t: continue
        e=t.get('effect') or {}
        mv=e.get('objects_moved') or {}
        mvs=' '.join(f"{k}:{v.get('disp_mm')}/{v.get('max_rise_mm')}/{v.get('end_z_vs_initial_mm')}" for k,v in mv.items())
        fe=e.get('fingers_end') or {}
        fes=' '.join(f"{k[0]}{v[0]}" for k,v in fe.items())
        print(f"   * {t['tool']} {short(t.get('args',{}))} {t.get('status')} {t.get('failure') or ''} sim={e.get('sim_s')} F[{fes}] M[{mvs}] #{str(t.get('action_id',''))[-6:]}")
