from score import *
from xyl2 import xyl_run
def score_xyl(f):
    d,st,events,credit=xyl_run(f)
    _,run,recs,by=load(f)
    rnd_of={x.get('action_id'):rnd for rnd,i,x in calls(d) if x.get('action_id')}
    aids=list(st.keys())
    m0=np.array([b for b in recs[0]['blocks'] if b['label']=='mallet'][0]['position_m'])
    s0=np.array([b for b in recs[0]['blocks'] if b['label']=='mallet_stand'][0]['position_m'])
    prevm=m0; prevs=s0; prevheld=False
    credit_aids={c[2]:c for c in credit}
    first_held=None; info={}
    key={}; harm={}
    held_n=0; maxrun=0; run_n=0
    for a in aids:
        ss=st[a]
        for s in ss:
            if s['inhand'] and s['p'][2]>m0[2]+0.010: held_n+=1; run_n+=1; maxrun=max(maxrun,run_n)
            else: run_n=0
        h0=prevheld; h1=ss[-1]['held']; anyheld=any(s['held'] for s in ss)
        mdisp=np.linalg.norm(ss[-1]['p']-prevm); sdisp=np.linalg.norm(ss[-1]['stand'][:2]-prevs[:2])
        if a in credit_aids:
            cs=[c for c in credit if c[2]==a]
            key[a]='struck bar(s) %s in order'%','.join(str(c[0]+1) for c in cs)
        elif not h0 and anyheld and first_held is None:
            first_held=a; key[a]='mallet lifted off stand in gripper (z %.3f->%.3f)'%(prevm[2],ss[-1]['p'][2])
        if h0 and not ss[-1]['inhand'] and ss[-1]['p'][2]<=m0[2]+0.02 and len(credit)<8:
            harm[a]='dropped/released mallet before finishing (z end %.3f)'%ss[-1]['p'][2]
        elif not h0 and not anyheld and mdisp>0.015:
            harm[a]='knocked mallet without grasp (%.0f mm)'%(mdisp*1000)
        if sdisp>0.02 and a not in key: harm[a]=(harm.get(a,'')+' stand pushed %.0f mm'%(sdisp*1000)).strip()
        prevm=ss[-1]['p']; prevs=ss[-1]['stand']; prevheld=h1
    if first_held is None:
        for a in aids:
            if any(s['held'] for s in st[a]): first_held=a; break
    cl=classify(d,by,lambda a:key.get(a),lambda a:harm.get(a))
    touched=[a for a in aids if np.linalg.norm(st[a][-1]['p']-st[a][0]['p'])>0.003]
    over=[a for a in aids if any(s['held'] and s['bar']>=0 for s in st[a])]
    held_s=held_n/250.0; maxrun_s=maxrun/250.0
    ms=[]
    def m(name,w,aw,ev): ms.append({'name':name,'weight':w,'award':aw,'evidence':ev})
    m('approach mallet & make gripper contact',5,1 if (touched or first_held) else 0,'mallet moved by robot in %d actions'%len(touched))
    m('grasp mallet: lifted off stand AND follows gripper >=1 s',20,1 if maxrun_s>=1.0 else (0.5 if maxrun_s>0 else 0),
      ('first held at round %s; '%rnd_of.get(first_held) if first_held else 'never held; ')+'longest continuous hold %.1f s sim'%maxrun_s)
    m('transport mallet head over xylophone bars',5,1 if over else 0,('first over bars round %s'%rnd_of.get(over[0])) if over else 'never over bars')
    for i in range(8):
        c=[x for x in credit if x[0]==i]
        if c: ev='bar %d struck after bar %d, round %s%s'%(i+1,i,rnd_of.get(c[0][2]),'' if c[0][1]==1 else ' (no lift; slid/dragged onto bar, half credit)')
        else: ev='not struck in sequence'
        m('strike bar %d (left->right #%d) in order'%(i+1,i+1),8.75,c[0][1] if c else 0,ev)
    prog=round(sum(x['weight']*x['award'] for x in ms),1)
    succ=len(credit)==8 and all(c[1]==1.0 for c in credit)
    A,R,W,H=summarize(d,cl)
    info=dict(events=[(e['bar'],e['lifted'],rnd_of.get(e['aid'])) for e in events],credit=[(c[0],c[1],rnd_of.get(c[2])) for c in credit],held_s=held_s,maxrun_s=maxrun_s,final_mallet=d['objects_final_m'])
    return d,ms,prog,succ,A,R,W,H,info,cl
if __name__=='__main__':
    for f in sorted(glob.glob(D+'/timelines/*Xylo*')):
        d,ms,prog,succ,A,R,W,H,info,cl=score_xyl(f)
        print(os.path.basename(f),prog,succ,A,R,'hold %.1fs maxrun %.1f'%(info['held_s'],info['maxrun_s']),'credit',info['credit'])
        for h in H: print('    H',h)
