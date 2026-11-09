"""Host-only offline audit of lift / carry / release / final stability from the private physics log."""
import json,gzip,sys
import numpy as np
run=sys.argv[1]
rows=[json.loads(l) for l in gzip.open(run+'/private-object-physics.jsonl.gz','rt')]
labels=[b['label'] for b in rows[0]['blocks']]
P={l:np.array([[b for b in r['blocks'] if b['label']==l][0]['position_m'] for r in rows]) for l in labels}
EE={a:np.array([r['robot']['end_effectors'][a]['pose_xyz_xyzw'][:3] for r in rows]) for a in ('left','right')}
G={a:np.array([r['robot']['end_effectors'][a]['gripper'] for r in rows]) for a in ('left','right')}
z0={l:P[l][0,2] for l in labels}
out={'steps':len(rows),'blocks':{}}
for l in labels:
    z=P[l][:,2]; lifted=np.where(z>z0[l]+0.01)[0]
    info={'initial_m':P[l][0].round(4).tolist(),'final_m':P[l][-1].round(4).tolist(),'max_rise_m':round(float(z.max()-z0[l]),4)}
    if len(lifted):
        # Carry = block above its start AND an arm's gripper closed; pick the arm with the longest such window.
        cand={arm:np.where((z>z0[l]+0.01)&(G[arm]<0.9))[0] for arm in ('left','right')}
        arm=max(cand,key=lambda k:len(cand[k])); w=cand[arm]
        if len(w):
            # First contiguous closed-and-raised run; a later re-close (next grasp) is a different event.
            breaks=np.where(np.diff(w)>1)[0]; w=w[:breaks[0]+1] if len(breaks) else w
            a,b=int(w[0]),int(w[-1]); off=P[l][a:b+1]-EE[arm][a:b+1]
            after=P[l][b+1:] if b+1<len(rows) else P[l][-1:]
            info.update(carry_steps=[a,b],carry_step_count=int(len(w)),carrier_arm=arm,
                block_travel_during_carry_m=round(float(np.linalg.norm(P[l][b]-P[l][a])),4),
                ee_travel_during_carry_m=round(float(np.linalg.norm(EE[arm][b]-EE[arm][a])),4),
                block_minus_ee_offset_drift_mm=round(float(np.linalg.norm(off[-1]-off[0]))*1000,2),
                block_minus_ee_offset_std_mm=round(float(np.linalg.norm(off.std(axis=0)))*1000,2),
                peak_rise_during_carry_m=round(float(z[a:b+1].max()-z0[l]),4),
                after_release_z_range_mm=round(float(after[:,2].max()-after[:,2].min())*1000,3),
                gripper_open_after=round(float(G[arm][-1]),3),
                ee_retreat_from_block_m=round(float(np.linalg.norm(EE[arm][-1]-EE[arm][b])),4))
    segs=[]
    for arm in ('left','right'):
        w=np.where((z>z0[l]+0.01)&(G[arm]<0.9))[0]
        for seg in (np.split(w,np.where(np.diff(w)>1)[0]+1) if len(w) else []):
            a,b=int(seg[0]),int(seg[-1]);off=P[l][a:b+1]-EE[arm][a:b+1];nxt=P[l][b+1:b+60,2]
            segs.append({'arm':arm,'steps':[a,b],'rise_mm':round(float(z[a:b+1].max()-z0[l])*1000,1),
                'block_travel_mm':round(float(np.linalg.norm(P[l][b]-P[l][a]))*1000,1),
                'offset_std_mm':round(float(np.linalg.norm(off.std(axis=0)))*1000,2),
                'z_range_60_steps_after_release_mm':round(float(nxt.max()-nxt.min())*1000,3) if len(nxt) else None,
                'z_after_release_m':round(float(P[l][min(b+59,len(rows)-1),2]),4)})
    # A closed gripper while this block merely rests raised on the stack (another block in hand) is not a carry.
    info['carry_segments']=sorted([g for g in segs if g['block_travel_mm']>=10],key=lambda x:x['steps'][0])
    tail=P[l][-25:]; info['final_window_motion_mm']=round(float(np.linalg.norm(tail.max(0)-tail.min(0)))*1000,3)
    out['blocks'][l]=info
fin={l:P[l][-1] for l in labels}; order=sorted(labels,key=lambda l:fin[l][2])
out['final_stack_order_bottom_to_top']=order
out['final_xy_offsets_mm']=[round(float(np.linalg.norm(fin[order[i+1]][:2]-fin[order[i]][:2]))*1000,1) for i in range(len(order)-1)]
out['final_dz_mm']=[round(float(fin[order[i+1]][2]-fin[order[i]][2])*1000,1) for i in range(len(order)-1)]
out['final_gripper']={a:round(float(G[a][-1]),3) for a in G}
text=json.dumps(out,indent=1).encode();target=run+'/host-physics-audit.json'
open(target,'ab').close()
with open(target,'r+b') as f:f.write(text);f.truncate(len(text))
print(target)
