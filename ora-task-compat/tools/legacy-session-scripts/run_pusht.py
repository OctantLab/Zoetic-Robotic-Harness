from score import *
def tilt(q):
    w,x,y,z=q; return math.degrees(math.acos(max(-1,min(1,1-2*(x*x+y*y)))))
def score_pusht(f):
    d,run,recs,by=load(f)
    lay=json.load(open(f"{L}/push_T_{d['seed']}.json"))
    pad=lay['Geometry']['t_cushion'][0]; pp=np.array(pad['default_pos'][:2]); py=yaw(pad['default_ori'])
    aids=list(by.keys())
    st={}
    prev=pt_state(recs[0],pp,py)
    for a in aids:
        s0=prev; s1=pt_state(by[a][-1],pp,py)
        tl=max(tilt([b for b in r['blocks'] if b['label']=='t'][0]['orientation_wxyz']) for r in by[a])
        st[a]=(s0,s1,tl); prev=s1
    e0,y0,_=pt_state(recs[0],pp,py); e1,y1,p1=pt_state(recs[-1],pp,py)
    rnd_of={x.get('action_id'):rnd for rnd,i,x in calls(d) if x.get('action_id')}
    def dE(a): s0,s1,_=st[a]; return E(s1[0],s1[1])-E(s0[0],s0[1])
    def key(a):
        v=dE(a)
        if v<=-3: return 'pushed T: err %.0fmm/%.1fdeg -> %.0fmm/%.1fdeg'%(st[a][0][0],st[a][0][1],st[a][1][0],st[a][1][1])
    def harm(a):
        v=dE(a); s0,s1,tl=st[a]
        if v>=10 or tl>20: return 'T pushed away/upset: err %.0fmm/%.1fdeg -> %.0fmm/%.1fdeg%s'%(s0[0],s0[1],s1[0],s1[1],', tilt %.0fdeg'%tl if tl>20 else '')
    cl=classify(d,by,key,harm)
    touched=[a for a in aids if abs(dE(a))>=1 or np.linalg.norm(st[a][1][2][:2]-st[a][0][2][:2])>0.002]
    improved=[a for a in aids if dE(a)<=-10]
    Es=[(E(st[a][1][0],st[a][1][1]),a) for a in aids]
    best=min(Es) if Es else (E(e0,y0),None)
    ms=[]
    def m(name,w,aw,ev): ms.append({'name':name,'weight':w,'award':aw,'evidence':ev})
    m('approach & contact T, first error-reducing push',10, 1 if improved else (0.5 if touched else 0),
      ('first improving push round %s; '%rnd_of.get(improved[0]) if improved else '')+'T touched in %d actions'%len(touched))
    r=e1/e0
    m('coarse transport: final pos error <=50%% of initial (%.0fmm)'%e0,15, 1 if r<=0.5 else (0.5 if r<=0.8 else 0),'final pos err %.0fmm (%.0f%% of initial)'%(e1,100*r))
    m('position within 30mm of pad (0.5 if <=60mm)',20, 1 if e1<=30 else (0.5 if e1<=60 else 0),'final %.1fmm'%e1)
    m('position within 7mm (task threshold; 0.5 if <=15mm)',20, 1 if e1<=7 else (0.5 if e1<=15 else 0),'final %.1fmm'%e1)
    m('yaw within 15deg while pos<=60mm (0.5 if <=30deg)',15, (1 if abs(y1)<=15 else (0.5 if abs(y1)<=30 else 0)) if e1<=60 else 0,'final yaw err %.1fdeg (initial %.1f)'%(y1,y0))
    m('yaw within 7deg while pos<=30mm (0.5 if <=12deg)',15, (1 if abs(y1)<=7 else (0.5 if abs(y1)<=12 else 0)) if e1<=30 else 0,'final yaw err %.1fdeg'%y1)
    lastmove = touched[-1] if touched else None
    last_phys=[a for a in aids][-1] if aids else None
    settled = (lastmove!=last_phys) if aids else False
    m('T flat & stationary at end with arm retreated (only if pos<=60mm)',5, (1 if settled else 0.5) if e1<=60 else 0, 'final tilt %.1fdeg, last T-moving action round %s, last physical action round %s'%(tilt(recs[-1]['blocks'][0]['orientation_wxyz']) if recs[-1]['blocks'][0]['label']=='t' else -1, rnd_of.get(lastmove), rnd_of.get(last_phys)))
    prog=round(sum(x['weight']*x['award'] for x in ms),1)
    succ= e1<=7 and abs(y1)<=7
    A,R,W,H=summarize(d,cl)
    info=dict(e0=e0,y0=y0,e1=e1,y1=y1,best=best,bestround=rnd_of.get(best[1]),final_pos=p1.tolist())
    return d,ms,prog,succ,A,R,W,H,info,cl
if __name__=='__main__':
    for f in sorted(glob.glob(D+'/timelines/*push_T*')):
        d,ms,prog,succ,A,R,W,H,info,cl=score_pusht(f)
        print(os.path.basename(f),prog,succ,A,R,'init %.0f/%.1f final %.0f/%.1f best E %.0f r%s'%(info['e0'],info['y0'],info['e1'],info['y1'],info['best'][0],info['bestround']))
        for h in H: print('    H',h)
