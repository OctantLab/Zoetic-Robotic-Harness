import json,sys
d=json.load(open(sys.argv[1]))
print(d['config'],d['task'],d['seed'],d['run'],d['termination'],'calls',d['model_calls'])
print('init',d['objects_initial_m']); print('final',d['objects_final_m'])
print('journal',str(d['grasp_journal'])[:1500])
for r in d['rounds']:
    print(f"R{r['round']} J: {r.get('judgement','')[:260]}")
    print(f"   N: {r.get('next_action','')[:200]}")
    for t in r.get('tools',[]):
        a=json.dumps(t.get('args',{}),separators=(',',':'))
        s=f"   - {t['tool']} {a[:230]}"
        if 'status' in t: s+=f" | [{t.get('action_id','')[7:15]}] {t['status']} {t.get('failure')} w{t.get('wall_s')}"
        e=t.get('effect')
        if e:
            s+=f" | sim{e.get('sim_s')} mv={json.dumps(e.get('objects_moved'),separators=(',',':'))} f={e.get('fingers_end')}"
            extra={k:v for k,v in e.items() if k not in('objects_moved','sim_s','fingers_end')}
            if extra: s+=f" X={extra}"
        print(s)
