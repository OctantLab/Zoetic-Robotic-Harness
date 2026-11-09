import json,glob,os,collections
T='/srv/zrh/.isaac-test-data/work/ora-task-compat/generic/delivery-rescore-20261108/timelines'
RO={'scene_truth','geometry_query','reach_map','observe','align_plan','action_query','artifact_read','grasp_plan','vision_segment','vision_ground','mark_point','finish_episode'}
OKST={'reached','completed'}
def arms_of(t,prevf):
    a=t.get('args',{}) or {}
    if isinstance(a,str):
        try: a=json.loads(a)
        except: a={}
    s=set()
    for k in ('left','right'):
        if k in a: s.add(k)
    if isinstance(a.get('targets'),dict):
        for k in a['targets']:
            if k in ('left','right'): s.add(k)
    if t['tool']=='grasp_execute':
        e=t.get('effect') or {}; fe=e.get('fingers_end') or {}
        for k in ('left','right'):
            if k in fe and prevf.get(k) is not None and fe[k][0] < prevf[k][0]-0.005: s.add(k)
        if not s: s={'left','right'}
    return s
def classify(path, overrides=None, task=None):
    overrides=overrides or {}
    d=json.load(open(path)); task=d['task']
    acts=[]  # flat list
    for r in d['rounds']:
        for i,t in enumerate(r.get('tools',[])):
            acts.append(dict(round=r['round'],idx=i,t=t,tool=t['tool'],aid=str(t.get('action_id',''))[-6:]))
    # physical classification
    prevf={'left':None,'right':None}
    attempts={'left':[], 'right':[]}; cur={'left':[], 'right':[]}
    for k,a in enumerate(acts):
        t=a['t']
        a['phys']= ('action_id' in t) or (t['tool'] not in RO)
        if not a['phys']: continue
        e=t.get('effect') or {}
        a['err']= 'error' in t and 'action_id' not in t
        st=t.get('status'); fl=t.get('failure') or ''
        a['failed']= a['err'] or (st not in OKST and fl!='gripper_stalled_before_target')
        a['arms']=arms_of(t,prevf) if not a['err'] else set()
        a['mv']=e.get('objects_moved') or {}
        a['sim']=e.get('sim_s') or 0
        fe=e.get('fingers_end') or {}
        a['fe']=fe
        for arm in a['arms']: cur[arm].append(k)
        is_open = t['tool']=='set_gripper' and any(v=='open' for v in ((t.get('args') or {}).get('targets') or {}).values())
        if is_open:
            for arm in a['arms']:
                attempts[arm].append(cur[arm]); cur[arm]=[]
        for kk in ('left','right'):
            if kk in fe: prevf[kk]=fe[kk]
    for arm in ('left','right'):
        if cur[arm]: attempts[arm].append(cur[arm])
    # attempt success: some action of that arm lifted an object >=15mm end_z (held)
    att_of={}
    for arm in ('left','right'):
        for j,att in enumerate(attempts[arm]):
            lifted=set()
            for k in att:
                f=acts[k]['fe'].get(arm)
                holding = f is None or (0.003 < f[0] < 0.040)
                if len(acts[k]['arms'])>1 and not holding: continue
                for o,v in acts[k]['mv'].items():
                    if (v.get('end_z_vs_initial_mm') or 0)>=15 and not acts[k]['failed']:
                        # must be held: not a pure set_gripper open
                        lifted.add(o)
            info=dict(success=bool(lifted), lifted=lifted, opp=all(o.startswith('opponent') for o in lifted) if lifted else False)
            for k in att: att_of.setdefault(k,[]).append(info)
    labels=[]
    epoch=0; seen=set(); count=collections.Counter(); last_ro_tool=None; last_phys_label=None
    ring_placed_pending=False
    released=set()
    for k,a in enumerate(acts):
        t=a['t']; lab=None; why=''
        key=(a['round'],a['idx'])
        if key in overrides or (a['aid'] and a['aid'] in overrides):
            lab,why=overrides.get(key) or overrides.get(a['aid'])
        elif not a['phys']:
            tool=t['tool']; ak=(tool,json.dumps(t.get('args'),sort_keys=True))
            if tool=='finish_episode': lab,why='support','episode declaration'
            elif 'error' in t: lab,why='wasted','query errored'
            elif tool in ('action_query','artifact_read'): lab,why='wasted','re-reads action result already returned'
            elif (ak,epoch) in seen: lab,why='wasted','identical query repeated with no state change'
            elif tool=='reach_map':
                count[(tool,epoch)]+=1
                lab,why=('support','reach check before target') if count[(tool,epoch)]<=2 else ('wasted','excess reach_map calls in unchanged state')
            else:
                count[(tool,epoch)]+=1
                lab,why=('support','first query of new state') if count[(tool,epoch)]<=1 else ('wasted',f'repeated {tool} with no state change')
            seen.add((ak,epoch))
        else:
            infos=att_of.get(k,[])
            tool=t['tool']
            if a['failed']:
                lab,why='wasted',f"failed: {t.get('failure') or t.get('error','refused')}"
            elif tool=='wait_ticks':
                if last_phys_label=='productive' and not (acts[k-1]['phys'] and acts[k-1]['tool']=='wait_ticks'): lab,why='support','settle check after productive step'
                else: lab,why='wasted','wait with no purpose / repeated wait'
            elif tool=='recover_pose':
                later_obj=any(acts[j]['phys'] and acts[j].get('mv') and not acts[j].get('failed') for j in range(k+1,len(acts)))
                prevfail = any(acts[j]['phys'] and acts[j].get('failed') and 'collision' in (acts[j]['t'].get('failure') or '') for j in range(max(0,k-3),k))
                if task=='play_tic_tac_toe' and ring_placed_pending: lab,why='productive','return home after ring placement (lets scripted opponent move)'
                elif not later_obj: lab,why='support','final retreat'
                elif prevfail: lab,why='support','clears arm after collision refusal'
                else: lab,why='wasted','unneeded recover/home move'
            elif tool in ('move_pose','move_to') and (a['arms'] & released) and not a['mv']:
                lab,why='productive','retreat after release'
            else:
                succ=any(i['success'] for i in infos) if infos else False
                opp=infos and all(i['opp'] for i in infos if i['success']) and succ
                # repeated gripper command with no change
                if tool=='set_gripper':
                    prev=[j for j in range(k-1,-1,-1) if acts[j]['phys'] and not acts[j].get('err')]
                    pj=prev[0] if prev else None
                    if pj is not None and acts[pj]['tool']=='set_gripper' and acts[pj]['t'].get('args',{}).get('targets')==t.get('args',{}).get('targets') and not a['mv']:
                        lab,why='wasted','repeated identical gripper command, no effect'
                if lab is None:
                    drop=[o for o,v in a['mv'].items() if (v.get('end_z_vs_initial_mm') or 0)<=2 and (v.get('disp_mm') or 0)>=15 and tool!='set_gripper']
                    if drop and succ: lab,why='wasted','held object lost/dropped during this motion'
                    elif opp and task=='play_tic_tac_toe': lab,why='wasted','robot moved opponent X itself instead of letting scripted opponent play'
                    elif succ: lab,why='productive','part of a grasp/transport/place sequence that lifted the object'
                    else: lab,why='wasted','part of failed grasp attempt (approach/close/probe/reopen without lift)'
        if task=='play_tic_tac_toe' and a['phys'] and not a.get('failed'):
            if t['tool']=='set_gripper' and lab=='productive' and any(o.startswith('player') and (v.get('end_z_vs_initial_mm',0)>=10) for o,v in a['mv'].items()) : ring_placed_pending=True
            if t['tool']=='set_gripper' and lab=='productive' and 'open' in json.dumps(t.get('args')): ring_placed_pending=True if any(acts[j].get('mv') and any(o.startswith('player') for o in acts[j].get('mv')) for j in range(max(0,k-4),k)) else ring_placed_pending
            if t['tool'] in ('move_pose','move_to','grasp_execute') and a['mv'] and any(o.startswith(('player','opponent')) for o in a['mv']) : ring_placed_pending=False
            if t['tool']=='recover_pose': ring_placed_pending=False if lab=='productive' else ring_placed_pending
        a['label']=lab; a['why']=why
        if a['phys'] and not a.get('err'):
            isopen = t['tool']=='set_gripper' and 'open' in json.dumps(t.get('args'))
            if isopen and lab=='productive': released |= a['arms']
            elif t['tool']!='wait_ticks' and not (isopen): released -= a['arms']
        if a['phys']:
            last_phys_label=lab
            if a['sim']>0: epoch+=1
    return d,acts
