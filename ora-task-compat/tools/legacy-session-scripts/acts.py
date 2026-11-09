import json,sys
d=json.load(open(sys.argv[1]))
for r in d['rounds']:
    for i,t in enumerate(r.get('tools',[])):
        a=t.get('args',{}); 
        if isinstance(a,str):
            try: a=json.loads(a)
            except: pass
        s=json.dumps(a,separators=(',',':'))
        e=t.get('effect') or {}
        mv=e.get('objects_moved') or {}
        print(f"{r['round']}.{i} {t['tool']} {t.get('status','')} {t.get('failure') or ''} {s[:110]} {('MV'+json.dumps(mv)) if mv else ''} {('f='+str(e.get('fingers_end',{}).get('left'))) if e else ''}")
