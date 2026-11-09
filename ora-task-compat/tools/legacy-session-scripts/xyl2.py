from score import *
def xyl_run(f,verbose=True):
    d,run,recs,by=load(f)
    lay=json.load(open(f"{L}/play_Xylophone_{d['seed']}.json"))
    xo=lay['Geometry']['xylophone'][0]; xp=np.array(xo['default_pos']); xqi=np.array(xo['default_ori'])*np.array([1,-1,-1,-1])
    m0z=[b for b in recs[0]['blocks'] if b['label']=='mallet'][0]['position_m'][2]
    st={aid:[xy_state(r,xp,xqi,m0z) for r in rs] for aid,rs in by.items()}
    # strike events across whole run
    events=[]; incontact=None; maxz=1.0
    for aid,ss in st.items():
        for s in ss:
            c = s['inhand'] and s['bar']>=0 and s['hl'][2]<=0.037
            if c:
                if incontact!=s['bar']:
                    events.append(dict(aid=aid,bar=s['bar'],lifted=maxz>=0.050 or incontact is None and maxz>=0.050,slide=incontact is not None))
                    incontact=s['bar']
                maxz=0
            else:
                incontact=None if s['hl'][2]>0.037 or not s['inhand'] else incontact
                maxz=max(maxz,s['hl'][2])
    k=0;credit=[]
    for e in events:
        if e['bar']==k:
            credit.append((k,1.0 if (e['lifted'] and not e['slide']) else 0.5,e['aid'])); k+=1
    return d,st,events,credit
if __name__=='__main__':
    for f in sys.argv[1:]:
        d,st,events,credit=xyl_run(f)
        print('====',os.path.basename(f))
        aid2=dict()
        for rnd,i,x in calls(d):
            a=x.get('action_id'); ss=st.get(a)
            s=''
            if ss:
                s='held %d->%d z%.3f->%.3f hz[min %.3f] bars%s dee%.2f stand%s'%(ss[0]['held'],ss[-1]['held'],ss[0]['p'][2],ss[-1]['p'][2],min(q['hl'][2] for q in ss),sorted(set(q['bar'] for q in ss if q['hl'][2]<0.045)),ss[-1]['dee'],np.round(ss[-1]['stand'][:2],3))
            if x['tool'] in PHYS or x.get('status'):
                print(rnd,x['tool'],(x.get('status') or ''),(x.get('failure') or ''),s)
        print('EVENTS',[(e['bar'],'L' if e['lifted'] else '-','S' if e['slide'] else '') for e in events])
        print('CREDIT',[(c[0],c[1]) for c in credit])
