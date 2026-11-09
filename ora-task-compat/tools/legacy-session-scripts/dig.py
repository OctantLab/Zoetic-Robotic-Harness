import json,sys
d=json.load(open(sys.argv[1]))
print(d['config'],d['task'],d['seed'],d['run'],'term',d['termination'],'calls',d['model_calls'],'journal',bool(d.get('grasp_journal')))
print('INIT',d['objects_initial_m']); print('FINAL',d['objects_final_m'])
for r in d['rounds']:
    print(f"R{r['round']} J:{r['judgement'][:160]} | N:{r['next_action'][:120]}")
    for t in r['tools']:
        a=t['args']; s=json.dumps(a) if not isinstance(a,str) else a
        line=f"   {t['tool']} {s[:150]}"
        if 'status' in t: line+=f" ->{t['status']} {t.get('failure') or ''} w{t.get('wall_s')}"
        e=t.get('effect')
        if e:
            om=e.get('objects_moved')
            line+=f" | sim{e.get('sim_s')} fing{e.get('fingers_end')} moved={json.dumps(om)[:400]}"
        print(line)
