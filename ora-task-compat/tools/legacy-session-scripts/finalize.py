import sys,json,os,collections
sys.path.insert(0,os.path.dirname(__file__))
from classify import classify,T
OUT='/srv/zrh/.isaac-test-data/work/ora-task-compat/generic/delivery-rescore-20261108/scores'
HARM={
 '5_b601_oracle__arrange_largest_number__s1':{'f9b12a':'withdrew closed gripper pressed on the 7, flipping it face-down (56 mm); it was later placed face-down'},
 '5_b601_oracle__arrange_largest_number__s29':{'12d5b5':'opened on the slipping 5 in mid-air; it fell face-down','090f8a':'released 9 ~30 mm above pad 1; it bounced off the pad and landed face-down'},
 '6_arx_oracle__arrange_largest_number__s1':{'09beed':'released the 1 ~10 mm above pad 3; it tipped face-down (mirrored) and stayed so'},
 '5_b601_oracle__play_tic_tac_toe__s72':{'41b793':'tilted approach swept the ring row, knocking player_piece0 72 mm and player_piece1 45 mm'},
 '6_arx_oracle__play_tic_tac_toe__s72':{'fd2f7c':'transport flung the opponent X out to (-0.34, 0.03), off the work area'},
}
A_W=[('identify target order 7310/9853 from RGB-D before acting',4)]
def arr(name,digs,final,fin_ev,idf=(1,'stated correct descending order in round 0')):
    ms=[dict(name='identify digits and target order',weight=4,award=idf[0],evidence=idf[1])]
    for dg,(g,ge),(p,pe),(o,oe) in digs:
        ms.append(dict(name=f'{dg}: grasp (lift-off + follows gripper)',weight=8,award=g,evidence=ge))
        ms.append(dict(name=f'{dg}: placed on correct pad (<=20 mm from centre)',weight=10,award=p,evidence=pe))
        ms.append(dict(name=f'{dg}: released flat, upright (yaw<=45 deg, not face-down)',weight=5,award=o,evidence=oe))
    ms.append(dict(name='all four correct, released, arms clear',weight=4,award=final,evidence=fin_ev))
    return ms
N0=(0,'no lift'); P0=(0,'not on its pad'); O0=(0,'n/a')
S1=['7->pad1','3->pad2','1->pad3','0->pad4']; S29=['9->pad1','8->pad2','5->pad3','3->pad4']
M={}
M['1_astra_orig__arrange_largest_number__s1']=dict(ms=arr('',[
 (S1[0],(1,'R23 #20fcef lift 41 mm, R25 #2dfafd carried 189 mm'),(1,'final (-0.128,-0.097,0.778) on pad 1'),(1,'upright, yaw 25 deg; frame 1_astra_orig_s1_end.png')),
 (S1[1],(0,'R28-29 approach IK-failed'),P0,O0),(S1[2],N0,P0,O0),(S1[3],N0,P0,O0)],0,'only 7 placed'),
 key='after placing 7 the 3 approach failed IK twice and the call budget ran out (31 rounds, 8 rounds of perception/planning before the first motion)')
M['1_astra_orig__arrange_largest_number__s29']=dict(ms=arr('',[
 (S29[0],(0,'two closures on 9 (R7,R11) closed on nothing'),P0,O0),(S29[1],(0,'R33/R37 closed on nothing'),P0,O0),
 (S29[2],N0,P0,O0),(S29[3],(0.5,'R24 #bed8f1 lift 45 mm, held 0.3 s, slipped during R27 transport #922942'),P0,O0)],0,'nothing placed; frame 1_astra_orig_s29_end.png pads empty'),
 key='closures with fingers fully shut (missed thin digits) and a slip in transport; no digit ever placed')
M['2_terra_final__arrange_largest_number__s1']=dict(ms=arr('',[
 (S1[0],(1,'R6 #8bd85e lift 30 mm, R8 to 81 mm, R12 #22e401 carried 191 mm'),(1,'final (-0.134,-0.104,0.778) on pad 1'),(1,'yaw 21 deg upright')),
 (S1[1],(0,'4 grasp_execute attempts (R21,R25,R29,R34) never lifted the 3'),P0,O0),(S1[2],N0,P0,O0),(S1[3],N0,P0,O0)],0,'only 7 placed'),
 key='repeated identical grasp_execute on the 3 (4x) without changing approach; plan->execute->probe cycle cost 3 rounds per attempt')
M['2_terra_final__arrange_largest_number__s29']=dict(ms=arr('',[
 (S29[0],(0,'R27 close on nothing; R29 probe showed no lift'),P0,O0),(S29[1],(0.5,'R39 #35ad40 lifted 8 by 20 mm on the very last call (tilted), follow not shown'),P0,O0),
 (S29[2],N0,P0,O0),(S29[3],N0,P0,O0)],0,'nothing placed'),
 key='22 rounds of perception/planning only (R0-R21) before the first motion; budget exhausted')
M['3_astra_final__arrange_largest_number__s1']=dict(ms=arr('',[
 (S1[0],(1,'R3 #7dff91 lift 31 mm, R4 to 82 mm, R5 #79259f carried 190 mm'),(0.5,'released R7 #9c22ef; slid to (-0.149,-0.119) on pad-1 edge, ~37 mm from estimated centre'),(1,'yaw 21 deg upright')),
 (S1[1],(1,'R17 #0df63f lift 49 mm, R18 #9eda23 carried 159 mm'),(1,'final (-0.050,-0.102,0.778) on pad 2'),(1,'yaw 23 deg')),
 (S1[2],(1,'R23 #778713 lift 30 mm, R24 #3b0f01 carried 268 mm'),(1,'final (0.031,-0.098,0.778) on pad 3'),(1,'yaw 13 deg')),
 (S1[3],(0,'R29 grasp_execute + R31 two closures, no lift'),P0,O0)],0,'0 not placed; frame 3_astra_final_s1_end.png'),
 key='ran out of time budget while regrasping the 0 (last digit); 7 left off-centre')
M['3_astra_final__arrange_largest_number__s29']=dict(ms=arr('',[
 (S29[0],(0,'grasp proposals for 9 unreachable; never attempted'),P0,O0),(S29[1],N0,P0,O0),
 (S29[2],(1,'R32 #70d614 lift 27 mm, R34 #15e7af carried 116 mm'),(1,'final (0.051,-0.086,0.778) on pad 3'),(1,'yaw 15 deg')),
 (S29[3],(0.5,'R25 #6c72c9 lift 39 mm, held 0.3 s, dropped in R28 #7d5aa4 (controller_stalled)'),P0,O0)],0,'only 5 placed'),
 key='5 attempts on the 3 (R4-R25) before a lift, then dropped in transport; 9 judged unreachable')
M['4_astra_nosam__arrange_largest_number__s1']=dict(ms=arr('',[
 (S1[0],(1,'R12 #8044cc lift 44 mm, carried >1 s (R13-R19)'),(0,'dropped in R22 #1efbac at (-0.208,-0.113) on table'),O0),
 (S1[1],(0,'R25-26 close+lift, 3 not lifted'),P0,O0),(S1[2],N0,P0,O0),
 (S1[3],(1,'R12 lift 45 mm, R15 #b96e39 carried 134 mm'),(1,'final (0.128,-0.085,0.777) on pad 4'),(1,'yaw 30 deg'))],0,'only 0 placed'),
 key='7 transport hit 4 ik_branch_jump rejections, grasp loosened and it dropped; budget ran out')
M['4_astra_nosam__arrange_largest_number__s29']=dict(ms=arr('',[
 (S29[0],(1,'R17 #f6e813 lift 52 mm, R19 #c7eb85 carried 255 mm'),(0.5,'final (-0.135,-0.094,0.778) on pad 1 lower-left, ~22 mm off estimated centre (frame 4_astra_nosam_s29_after9.png)'),(1,'yaw 11 deg')),
 (S29[1],(0.5,'R26 #835e05 lift 51 mm on last action; still held at end'),P0,O0),(S29[2],N0,P0,O0),(S29[3],N0,P0,O0)],0,'only 9 placed'),
 key='5 rounds of reach_map before first motion and 3 missed pinches on 9; budget ended with 8 in hand')
M['5_b601_oracle__arrange_largest_number__s1']=dict(ms=arr('',[
 (S1[0],(1,'R10 #1226d3 lift 80 mm, R16 #8d4036 carried 146 mm'),(1,'final (-0.130,-0.085,0.778) on pad 1'),(0,'face-down (flipped by R7 #f9b12a); frame 5_b601_oracle_s1_end.png')),
 (S1[1],N0,P0,O0),
 (S1[2],(1,'R29 #7134e9 lift 75 mm, held ~1 s'),(0,'still in left gripper at end (z 0.846)'),O0),
 (S1[3],(1,'R26 #4b7961 lift 73 mm, R28 #66e6fd carried 142 mm'),(1,'final (0.124,-0.092,0.777) on pad 4'),(0.5,'upright face but yaw 54 deg (>45)'))],0,'2 placed (7 face-down)'),
 key='7 knocked face-down by a closed-gripper descent/withdraw, never righted; time budget ran out holding the 1')
M['5_b601_oracle__arrange_largest_number__s29']=dict(ms=arr('',[
 (S29[0],(1,'R8 #cb2cbe lift 35 mm, carried in 5 steps to pad 1 (R12-R25)'),(0,'R26 #090f8a released high; bounced off pad, final (-0.083,-0.123) face-down on table'),O0),
 (S29[1],N0,P0,O0),(S29[2],(0.5,'R14 #984a05 lift 19 mm, slipping; released R17'),(0,'face-down on table'),O0),(S29[3],N0,P0,O0)],0,'nothing placed; frame 5_b601_oracle_s29_end.png'),
 key='transport of 9 broken into many short moves by 5 ik_branch_jump rejections; release from ~30 mm flipped it off the pad')
M['6_arx_oracle__arrange_largest_number__s1']=dict(ms=arr('',[
 (S1[0],(1,'R5 #eff29c lift 53 mm, R6 #861530 carried 189 mm'),(1,'final (-0.130,-0.086,0.778)'),(1,'yaw 27 deg')),
 (S1[1],(1,'R13 #c47acc lift 53 mm, R16 #84fae2 carried 147 mm'),(1,'final (-0.039,-0.078,0.778)'),(1,'yaw 21 deg')),
 (S1[2],(1,'R13 lift 53 mm, R20 #ffe709 carried 280 mm'),(1,'recentred R29-R33, final (0.042,-0.087,0.778)'),(0,'face-down/mirrored since R23 release #09beed; frame 6arx_s1_end_zoom.png')),
 (S1[3],(1,'R5 lift 53 mm, R6 carried 132 mm'),(1,'final (0.127,-0.087,0.777)'),(1,'yaw 24 deg'))],0.5,'order 7310 on the four pads, arms home, but the 1 is mirrored (face-down)'),
 key='the 1 was released from height and landed face-down (mirrored); the correction recentred it but never flipped it')
M['6_arx_oracle__arrange_largest_number__s29']=dict(ms=arr('',[
 (S29[0],(1,'R7 #23e251 lift 53 mm, R9 #820201 carried 278 mm'),(1,'final (-0.127,-0.072,0.778)'),(1,'yaw 1 deg')),
 (S29[1],(1,'R20 #7d00ec lift 53 mm, R21 #74ccb9 carried 118 mm'),(1,'final (-0.043,-0.072,0.777)'),(1,'yaw 2 deg')),
 (S29[2],(1,'R7 lift 53 mm, R9 carried 118 mm'),(1,'final (0.045,-0.072,0.778)'),(1,'yaw 1 deg')),
 (S29[3],(1,'R28 #fcb5c9 lift 53 mm, R30 #64fb1d carried 337 mm'),(1,'final (0.119,-0.076,0.778), 8 mm off'),(1,'yaw 33 deg'))],1,'9853 on pads, grippers open, left arm retreated above (home cancelled); frame 6arx_s29_end.png'),
 key='none (success); waste was in repeated reach_map/scene_truth and 3-4x repeated set_gripper per grasp')
# tic
def tic(idf,moves,final=(0,'board not filled')):
    ms=[dict(name='identify own pieces (5 rings = first player) and board',weight=4,award=idf[0],evidence=idf[1])]
    for i in range(5):
        if i<len(moves): (g,ge),(p,pe),(r,re)=moves[i]
        else: (g,ge),(p,pe),(r,re)=(0,'not reached'),(0,'not reached'),(0,'not reached')
        ms.append(dict(name=f'move {i+1}: grasp ring (lift-off + follows)',weight=6,award=g,evidence=ge))
        ms.append(dict(name=f'move {i+1}: ring in an empty cell (<=15 mm, resting on board)',weight=10,award=p,evidence=pe))
        ms.append(dict(name=f'move {i+1}: release + return home so opponent can reply',weight=2,award=r,evidence=re))
    ms.append(dict(name='board filled (9 pieces, distinct cells), grippers open',weight=6,award=final[0],evidence=final[1]))
    return ms
ID1=(1,'chose rings as first-player pieces in round 0/1')
IDH=(0.5,'alternated between X and rings as its own piece (R3,R6,R13,R30...) and attempted X grasps')
M['1_astra_orig__play_tic_tac_toe__s23']=dict(ms=tic(ID1,[((0,'R19 closed on nothing above ring; 17 move commands IK-failed'),(0,'-'),(0,'-'))]),key='never reached contact height: 17 IK/planner failures on low ring poses, 21 observe calls')
M['1_astra_orig__play_tic_tac_toe__s72']=dict(ms=tic(ID1,[((0,'3 closures on central ring (R9,R15,R24) shut fully, ring only pushed ~22 mm'),(0,'-'),(0,'-'))]),key='closing across the 3 mm-tall ring with level jaws at 777-779 mm never pinched it; then 9 rounds of reach_map only')
M['2_terra_final__play_tic_tac_toe__s23']=dict(ms=tic(IDH,[((0,'4 grasp_execute on rings (R7,R12,R28,R35) closed on nothing'),(0,'-'),(0,'-'))]),key='grasp_execute candidates never pinched the ring; X/O indecision; 4 grasp_execute refused')
M['2_terra_final__play_tic_tac_toe__s72']=dict(ms=tic(IDH,[((0,'R3,R15 grasp_execute + R38 close all missed'),(0,'-'),(0,'-'))]),key='same as s23: ring never pinched, X/O indecision, 3 refused X grasps')
M['3_astra_final__play_tic_tac_toe__s23']=dict(ms=tic(ID1,[((0.5,'R33 #5b00eb lift 25 mm, held 0.2 s, slipped during R35 transport #24ce72'),(0,'ring fell back near the supply row'),(0,'-'))]),key='5 pinch attempts before one lifted the ring; slipped in first transport')
M['3_astra_final__play_tic_tac_toe__s72']=dict(ms=tic(ID1,[((0,'7 pinch/expansion attempts on central ring, max rise 15 mm while tilted, never followed'),(0,'-'),(0,'-'))]),key='ring repeatedly pushed/tilted; never lifted')
M['4_astra_nosam__play_tic_tac_toe__s23']=dict(ms=tic(ID1,[((1,'R17 #564f4b lift 24 mm, R19 #4fb348 carried 264 mm'),(1,'centre cell, final (0.005,-0.085,0.781); frame 4_astra_nosam_s23_end.png'),(0.5,'released+retreated R22-R23, never homed'))]),key='budget ran out right after the first move (26 calls); no home return to let the opponent reply')
M['4_astra_nosam__play_tic_tac_toe__s72']=dict(ms=tic(ID1,[((1,'R30 #0d3e10 lift 27 mm, R32 #c24253 carried 266 mm, still held'),(0,'still in gripper above board centre at end'),(0,'-'))]),key='4 pinch attempts; budget ended while carrying the first ring')
M['5_b601_oracle__play_tic_tac_toe__s23']=dict(ms=tic(ID1,[((0,'5 closures (R8,R15,R23,R29,R32) closed fully, rings pushed ~23 mm'),(0,'-'),(0,'-'))]),key='scene truth did not help pinch the ring; every closure missed')
M['5_b601_oracle__play_tic_tac_toe__s72']=dict(ms=tic(ID1,[((1,'R29 #015926 lift 42 mm, R31 #0e340d carried 89 mm'),(1,'near-left cell, final (-0.083,-0.162,0.781)'),(0.5,'released+retreated R33, not homed; went to pick an X instead'))]),key='after the first ring it tried to move the opponent X itself instead of returning home; X dropped onto the board')
M['6_arx_oracle__play_tic_tac_toe__s23']=dict(ms=tic(ID1,[
 ((1,'R6 #d5f846 lift 52 mm, R7 #87db46 carried 255 mm'),(1,'centre (0.000,-0.081,0.781)'),(0.5,'retreated, not homed before handling an X')),
 ((1,'R19 #522dee lift 60 mm'),(1,'near-left (-0.078,-0.160,0.781)'),(1,'R26 #604fe7 home')),
 ((1,'R32 #70df84 lift 52 mm, R33 carried 141 mm'),(1,'near-right (0.080,-0.160,0.781)'),(1,'R34 #70d4bc home'))],(0,'6/9 cells; 3 X placed by the robot itself; frame 6_arx_oracle_s23_end.png')),
 key='played both sides: spent ~45% of physical actions moving opponent X pieces; ran out of calls with 2 rings left')
M['6_arx_oracle__play_tic_tac_toe__s72']=dict(ms=tic(ID1,[
 ((1,'R5 #6554a7 lift 52 mm, R6 #24123b carried 248 mm'),(1,'centre (0.001,-0.082,0.781)'),(0.5,'retreated, not homed; then handled an X')),
 ((1,'R23 #6bc955 lift 53 mm, R24 carried 83 mm'),(1,'near-left (-0.080,-0.160,0.781)'),(0.5,'retreated, not homed; then handled an X'))],(0,'4/9 cells; frame 6_arx_oracle_s72_end.png')),
 key='played both sides; one X flung off the table (R33) and recovered; 8 reach_map-only rounds deciding where to put an X')
allrows={}
for name,spec in M.items():
    over={k:('harmful',v) for k,v in HARM.get(name,{}).items()}
    d,acts=classify(os.path.join(T,name+'.json'),over)
    ms=spec['ms']; score=round(sum(m['weight']*m['award'] for m in ms),1)
    c=collections.Counter(a['label'] for a in acts)
    rounds_phys=collections.defaultdict(bool)
    for a in acts:
        rounds_phys[a['round']] |= bool(a['phys'] and not a.get('err') and 'action_id' in a['t'])
    nr=len(d['rounds']); nophys=sum(1 for r in d['rounds'] if not rounds_phys[r['round']])
    wex=[];seenr=set()
    for a in acts:
        if a['label']=='wasted' and a['why'] not in seenr:
            wex.append(dict(round=a['round'],tool=a['tool'],reason=a['why'])); seenr.add(a['why'])
    hex_=[dict(round=a['round'],tool=a['tool'],reason=a['why']) for a in acts if a['label']=='harmful']
    task=d['task']
    own = (name=='6_arx_oracle__arrange_largest_number__s29')
    notes=f"waste {c['wasted']}/{len(acts)} = {100*c['wasted']/len(acts):.0f}%. Mats positions not available from scene_truth (RuntimeError); pad centres estimated from digit rest heights (z 0.777-0.778 = on pad) and the ARX-placed digits (y~-0.087 s1, -0.073 s29) - estimates, not truth." if task=='arrange_largest_number' else f"waste {c['wasted']}/{len(acts)} = {100*c['wasted']/len(acts):.0f}%. The scripted opponent (support arm) never moved in any run; cell centres inferred from placed pieces (x in -0.08/0/0.08, y in -0.16/-0.08/0.0; on-board z 0.781). Robot-moved X pieces are counted as wasted, not progress."
    out=dict(config=d['config'],task=task,seed=d['seed'],run=d['run'],milestones=ms,progress_score=score,own_success=own,near_success=score>=80,
      actions=dict(total=len(acts),productive=c['productive'],support=c['support'],wasted=c['wasted'],harmful=c['harmful'],failed=sum(1 for a in acts if a.get('failed'))),
      rounds=dict(total=nr,no_physical_action=nophys),wasted_examples=wex[:6],harmful_examples=hex_,key_failure=spec['key'],notes=notes)
    json.dump(out,open(os.path.join(OUT,name+'.json'),'w'),indent=1,ensure_ascii=False)
    allrows[name]=(score,own,c,len(acts),nophys,nr,sum(1 for a in acts if a.get('failed')))
    print(f"{name:52s} {score:6.1f} own={own} tot={len(acts)} P={c['productive']} S={c['support']} W={c['wasted']} H={c['harmful']} F={allrows[name][6]} noPhys={nophys}/{nr}")
json.dump({k:[v[0],v[1],dict(v[2]),v[3],v[4],v[5],v[6]] for k,v in allrows.items()},open('/tmp/zrh-archive/scratchpad/rows.json','w'))
