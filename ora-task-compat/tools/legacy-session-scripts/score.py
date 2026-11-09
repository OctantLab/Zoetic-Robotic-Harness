import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from classify import classify

B = '/srv/zrh/.isaac-test-data/work/ora-task-compat/generic/delivery-rescore-20261108'
TL = B + '/timelines/'
OUT = B + '/scores/'
H = 'harmful'

MT = [('定位/接近面包 approach bread', 5), ('切片A抓取 slice A grasp (lift>=20mm & follows >=1s or >=100mm)', 15),
      ('切片A运至烤面包机 slice A transport to toaster', 7.5), ('切片A插入槽 slice A inserted in slot', 12.5),
      ('切片B抓取 slice B grasp', 15), ('切片B运至烤面包机 slice B transport', 7.5), ('切片B插入槽 slice B inserted', 12.5),
      ('按下拉杆 press lever', 15), ('松爪退开且面包留槽内 release & retreat, bread stays', 10)]
OT = [('鼠标抓取 mouse grasp', 8), ('鼠标运送 mouse transport', 7), ('鼠标放在鼠标垫上 mouse on mat (released, stays)', 10),
      ('键盘推动 keyboard deliberate push toward frame', 10), ('键盘进入框内 keyboard covers frame region', 15),
      ('手办抓取 figurine grasp', 8), ('手办运送 figurine transport', 7), ('手办直立放在底座 figurine upright on stand', 10),
      ('闹钟抓取 alarm grasp', 8), ('闹钟运送 alarm transport', 7), ('闹钟直立放在抽屉顶 alarm upright on drawer top', 10)]

Z = (0, '')
RUNS = {}

# ---------------- make_toast ----------------
RUNS['1_astra_orig__make_toast__s15'] = dict(
    aw=[(1, 'R24-R26 open left gripper reached contact pose at outer slice'), (0, 'R27/R31/R35 closures stalled; lifts R29/R33/R36/R38 moved no bread (max rise 0); end frame bread on shelf'),
        Z, Z, Z, Z, Z, Z, Z],
    ov={}, kf='Never lifted a slice: 8 IK failures on approach/lift, closures on the shelf-packed slices never produced lift-off.',
    notes='Ended at policy declaration; all bread still on shelf.')
RUNS['2_terra_final__make_toast__s15'] = dict(
    aw=[(1, 'R31 grasp_execute contacted bread_2 (6mm)'), (0, 'R33/R34/R37 lifts moved nothing; end frame bread on shelf'), Z, Z, Z, Z, Z, Z, Z],
    ov={}, kf='30 rounds (R0-R30) of alternating left/right grasp_plan/reach_map/geometry loops on the same target before the first motion; the single grasp_execute did not retain a slice.',
    notes='Hit 40-call budget. First physical action only at R31.')
RUNS['3_astra_final__make_toast__s15'] = dict(
    aw=[(1, 'R9/R10 approach at outer slice'),
        (1, 'bread_3: R22 rise 23mm, R24 +100mm, R25 hold 0.4s, R30 carried 234mm at +161mm (frame R25hold)'),
        (0.5, 'R30 bread_3 held at end of move ~50% of way to toaster; R34 dropped onto table at -65mm before reaching slot (frame R34drop)'),
        (0, 'not inserted'),
        (0.5, 'bread_2 lifted together with bread_3 (R24 +97mm, R25 hold 0.4s) but fell during R30 (-22mm); <1s follow, unintended double grasp'),
        (0, 'bread_2 not carried'), (0, ''), (0, 'lever never approached'), (0, '')],
    ov={(34, 'move_pose'): (H, 'carried slice dropped onto table (bread_3 end z -65mm)')},
    kf='Double-slice grasp at the shelf and an unreachable carrying orientation; ~16 reach_map rounds searching for a toaster pose, then slice slipped while moving above slot.',
    notes='Two slices end on the table; recover_pose hit native budget.')
RUNS['4_astra_nosam__make_toast__s15'] = dict(
    aw=[(1, 'R9 right gripper at outer slice'),
        (1, 'bread_0: R12 rise 40mm, R13 hold, R15 74mm, R16 +163mm, R18 carried 253mm'),
        (1, 'R18 slice held above near slot at +160mm (frame R18abovetoaster)'),
        (0, 'R20 reorientation above slot dropped slice; final bread_0 on table [0.05,-0.123]'),
        (0, 'R24 approach IK-failed; no second grasp'), Z, Z, (0, ''), (0, '')],
    ov={(20, 'move_pose'): (H, 'reorienting held slice above slot dropped it (bread_0 -65mm on table after)')},
    kf='Slice reached above the slot but an in-air wrist reorientation to correct tilt released it; no time left for slice B.',
    notes='Run ended at R28 by budget after in-flight call. Grasp journal present (not evidence).')
RUNS['5_b601_oracle__make_toast__s15'] = dict(
    aw=[(1, 'R8 approach bread_3'),
        (1, 'bread_0: R29 rise 37mm, R30 hold, R31 77mm carry, R35 77mm carry; still held at end (+70mm) (frame R31held)'),
        (0.5, 'bread_0 held at final x=-0.016, ~31% of way to toaster; R34/R37 transfers plan_rejected'),
        (0, ''),
        (1, 'bread_3: R12 rise 94mm, R13 hold 0.32s, R18 carried 110mm while elevated'),
        (0, 'bread_3 slid during R18 handoff move and fell (R19 -7mm); not carried toward toaster'),
        (0, ''), (0, ''), (0, 'slice still in gripper, nothing in toaster')],
    ov={(18, 'move_pose'): (H, 'held bread_3 slipped out during transfer'),
        (23, 'move_pose'): (H, 'knocked bread_1 off shelf (126mm, -22mm)'),
        (24, 'recover_pose'): (H, 'bread_1 pushed further off shelf (-66mm)')},
    kf='Lifts succeeded twice but no reachable slot-aligned insertion pose was found; 2 transfers plan_rejected (ik_branch_jump), one slice dropped, another knocked off.',
    notes='scene_truth called almost every round (~30 times). Ended holding bread_0 mid-table.')
RUNS['6_arx_oracle__make_toast__s15'] = dict(
    aw=[(1, 'R11/R15 approach bread_0'),
        (1, 'bread_0: R16 rise 70mm, R18 +146mm, R21 181mm carry, R25 79mm, R29 115mm'),
        (1, 'R29 slice held at toaster edge (+92mm) (frame R29slip)'),
        (0, 'slipped at R29/R30 onto toaster side; final z 0.816, not in slot'),
        (0, 'no second slice attempted'), Z, Z, (0, ''), (0, '')],
    ov={(29, 'move_pose'): (H, 'slot-alignment move made held slice slip (fell -17mm after)')},
    kf='Held slice reached the toaster but the sideways grip slipped during the final slot-aligned move; 3 plan_rejected/IK failures on the way.',
    notes='Native ARX X5. Ends with bread_0 leaning on toaster.')

# ---------------- organize_table ----------------
S15_DUP = 'NOTE: timeline identical to 1_astra_orig s15 (same run formal-abc96476); scored identically.'
ot_1_15 = dict(
    aw=[(1, 'R2 grasp_execute rise 26mm, R4 +66mm, R5 carried 259mm'), (1, 'R5 held above pad'),
        (1, 'R7 released; end frame mouse on pad [0.458,0.032]'),
        (1, 'R14/R15/R19 pushes moved keyboard 52+39+139mm toward frame'),
        (0.5, 'keyboard final [0.12,0.043] overshoots; frame lower edge still uncovered in end frame'),
        (0, 'R24 grasp_execute knocked figurine over (-62mm)'), Z, (0, ''),
        (0, 'R32 alarm rise 17mm only, fell back at R35 (-15mm)'), Z, Z],
    ov={(20, 0): (H, 'extra push overshot keyboard past frame and shoved figurine 45mm'),
        (24, 'grasp_execute'): (H, 'knocked figurine over (garage -62mm)')},
    kf='Mouse done; keyboard pushed past the frame; figurine knocked over by its own grasp; alarm grasp did not lift; drawer only probed at end.',
    notes='Hit 40-call budget.')
RUNS['1_astra_orig__organize_table__s15'] = dict(ot_1_15)
RUNS['3_astra_final__organize_table__s15'] = dict(ot_1_15, notes='Hit 40-call budget. ' + S15_DUP)
RUNS['1_astra_orig__organize_table__s15']['notes'] = 'Hit 40-call budget. NOTE: same run directory formal-abc96476 as 3_astra_final s15.'
RUNS['2_terra_final__organize_table__s15'] = dict(
    aw=[(1, 'R2 rise 27mm, R5 +57mm, R9 carried 260mm'), (1, 'R9 held over pad'), (1, 'R14 released; end frame mouse on pad [0.432,0.012]'),
        (0, 'R21-R34 left-arm push moves never contacted keyboard (0 mm); keyboard unmoved'), (0, ''),
        (0.5, 'R38 grasp_execute rise 23mm, R39 hold 0.4s; run ended still holding, <1s follow'), (0, ''), (0, ''),
        Z, Z, Z],
    ov={}, kf='Keyboard push path planned at wrong height twice (two identical 5-move sequences, zero contact); figurine grasp only at the last round.',
    notes='Hit 40-call budget; alarm never attempted.')
RUNS['4_astra_nosam__organize_table__s15'] = dict(
    aw=[(1, 'R10 rise 36mm, R16 carried 128mm at +39mm'), (0.5, 'held at ~45% of way; R12/R14/R18 transfers plan_rejected'),
        (0.5, 'mouse slipped at R19, then pushed; final [0.354,0.002] straddles pad left edge (end frame)'),
        (0, ''), (0, ''), Z, Z, Z, Z, Z, Z],
    ov={(19, 'move_pose'): (H, 'mouse slipped out of grasp onto desk during transfer')},
    kf='ik_branch_jump plan rejections (8x) fragmented the mouse transfer; whole run spent on the mouse.',
    notes='Hit 40-call budget.')
RUNS['5_b601_oracle__organize_table__s15'] = dict(
    aw=[(1, 'R7 rise 70mm, R9 carried 256mm'), (1, 'R9 above pad'), (1, 'R11 released, R12 wait; end mouse on pad [0.461,0.025]'),
        (1, 'R22/R28/R29/R33/R39 pushes moved keyboard 50-110mm each'),
        (0.5, 'keyboard final [0.024,0.003] rotated, partly overlapping frame (end frame)'),
        (0, 'figurine knocked over by left arm R37/R38 (-43/-50mm)'), Z, Z,
        (0, 'alarm knocked 89mm (R14) and tipped (R27 -11mm); never grasped'), Z, Z],
    ov={(14, 'move_pose'): (H, 'approach swept alarm 89mm'),
        (27, 'move_pose'): (H, 'push knocked alarm (-11mm, tipped)'),
        (37, 'move_pose'): (H, 'arm knocked figurine over (-43mm)'),
        (38, 'move_pose'): (H, 'figurine pushed further (-50mm)')},
    kf='Many side/rear keyboard pushes rotated it instead of seating it; the pushing arm swept the alarm and figurine.',
    notes='Hit 40-call budget.')
RUNS['6_arx_oracle__organize_table__s15'] = dict(
    aw=[(1, 'R5 rise 67mm, R6 carried 197mm'), (1, 'R6 above pad'), (1, 'R8 released; end frame mouse on pad [0.397,-0.011]'),
        (1, 'R12/R13/R14 moved keyboard 37+112+121mm'), (0.5, 'keyboard final [0.138,0.05] overshoots frame; figurine lying on it'),
        (0, 'figurine knocked over (R14 -33mm) and pushed around (R16/R18/R21); R19 pinch missed'), Z, Z,
        (1, 'R25 rise 64mm, R27 +247mm, R28-R30 carried ~230mm'), (1, 'R30 above drawer top'),
        (0.5, 'R31 released on drawer top (final z 0.995) but lying on its back, not upright')],
    ov={(14, 'move_to'): (H, 'retreat knocked figurine over (-33mm)'),
        (16, 'move_pose'): (H, 'approach shoved fallen figurine 110mm'),
        (18, 'move_pose'): (H, 'approach pushed figurine 89mm and lifted keyboard edge'),
        (21, 'recover_pose'): (H, 'home move dragged figurine 187mm')},
    kf='Best organize run: mouse placed, keyboard pushed (overshoot), alarm on drawer but on its back; figurine knocked over by the keyboard push and never recovered.',
    notes='Native ARX X5. Drawer handle pull at end did not open the drawer.')
RUNS['1_astra_orig__organize_table__s45'] = dict(
    aw=[(1, 'R2 rise 29mm, R3 +89mm, R4 carried 232mm'), (1, 'R4 above pad'), (1, 'R6 released; R7 frame mouse on pad [0.48,-0.044]'),
        (0, 'pushes R14/R18/R20 IK-failed, R22/R23 budget-exhausted; keyboard moved 7mm'), (0, ''),
        (0.5, 'after knocking it over (R10), regrasp R30 rise 44mm, R32 +21mm, holds 0.64s; never transported (<1s, no carry)'), (0, ''), (0, ''),
        Z, Z, Z],
    ov={(10, 'move_pose'): (H, 'pre-push approach knocked figurine over (-54mm) onto keyboard')},
    kf='Keyboard approach knocked the figurine onto the keyboard; repeated push attempts failed IK; time budget ended during figurine regrasp.',
    notes='Ended at new_call_time_budget (34 calls).')
RUNS['2_terra_final__organize_table__s45'] = dict(
    aw=[(1, 'R2 rise 29mm, R3 +89mm, R6 carried 226mm'), (1, 'R6 above pad'), (1, 'R10 released; end mouse on pad [0.466,-0.043]'),
        (0, 'R18/R20/R23 push moves never contacted; keyboard moved only by R27 alarm-grasp collision (accidental, not credited)'), (0, 'not in frame'),
        (0, 'R33 grasp_execute knocked figurine 161mm and over (-59mm); R36 missed'), Z, Z,
        (0, 'R27 alarm rise 15mm then tipped (-15mm)'), Z, Z],
    ov={(27, 'grasp_execute'): (H, 'alarm grasp tipped alarm and shoved keyboard 67mm'),
        (33, 'grasp_execute'): (H, 'figurine grasp knocked it over (-59mm)')},
    kf='Keyboard push never made contact; grasp_execute on alarm/figurine knocked both over; many vision_ground/grasp_plan re-queries.',
    notes='Policy declaration at R39.')
RUNS['3_astra_final__organize_table__s45'] = dict(
    aw=[(1, 'R2 rise 29mm, R3 +89mm, R4 carried 242mm'), (1, 'R4 above pad'), (1, 'R6 released; end mouse on pad [0.492,-0.025]'),
        (0, 'R11 push 0mm; keyboard unmoved'), (0, ''),
        (0.5, 'R29 rise only 15mm, dragged during R31 (end z -11mm)'), (0, 'figurine not carried to stand (final ~8cm from start)'), (0, 'R32 release -> fell over (-57mm)'),
        (0.5, 'R34 rise 28mm, R35 +46mm at end; <1s follow, not transported'), (0, ''), (0, '')],
    ov={(32, 0): (H, 'opening gripper dropped figurine on its side (-57mm)')},
    kf='Keyboard push too high (no contact); figurine grasp too weak (15mm lift) and dropped; alarm lifted only in final round.',
    notes='Ended at budget_after_inflight_call (36 rounds).')
RUNS['4_astra_nosam__organize_table__s45'] = dict(
    aw=[(0.5, 'R6 rise 63mm, R7 hold 0.32s, R9 52mm; dropped in R12 (<1s, <100mm carry)'), (0, 'R12 dropped at ~20% of way'),
        (1, 'R23/R29 pushes slid mouse onto pad; end frame upright on pad [0.49,0.007]'),
        (0.5, 'R34 push moved keyboard 15mm then stalled'), (0, ''), Z, Z, Z, Z, Z, Z],
    ov={(12, 'move_pose'): (H, 'reorienting transfer dropped the mouse')},
    kf='Mouse dropped mid-transfer but recovered by pushing; left-arm keyboard push stalled after 15mm; only two objects touched.',
    notes='Policy declaration (partial completion claimed).')
RUNS['5_b601_oracle__organize_table__s45'] = dict(
    aw=[(1, 'R6 rise 62mm, R9/R12/R15 carried 52+57+120mm'), (1, 'R15 above pad'), (1, 'R18 released; end mouse on pad [0.492,-0.06]'),
        (0, 'deliberate pushes R21-R28 moved keyboard 7mm; 54mm move at R31 was an accidental collision'), (0, ''),
        Z, Z, Z,
        (0.5, 'R33 rise 51mm, R34 hold 0.2s; fell during R37 transport (<1s)'), (0, 'dropped mid-move (end z +6mm) short of drawer'), (0, '')],
    ov={(37, 'move_pose'): (H, 'raised transfer toward drawer dropped the alarm')},
    kf='scene_truth fixed-object query errored (report_issue R2); keyboard push contact height wrong; alarm slipped during big up-and-over move.',
    notes='Policy declaration at R39.')
RUNS['6_arx_oracle__organize_table__s45'] = dict(
    aw=[(0, 'R7/R8 closures cancelled (action deadline); R9 lift moved nothing'), Z, Z, Z, Z, Z, Z, Z, Z, Z, Z],
    ov={}, kf='Infrastructure: 5 of 9 physical actions cancelled by action deadline (100-160 s wall each); only 10 rounds fit in the time budget.',
    notes='Ended at budget_after_inflight_call after 10 rounds; treat as harness/infra failure rather than policy failure.')


def write(name):
    spec = RUNS[name]
    d = json.load(open(TL + name + '.json'))
    lad = MT if d['task'] == 'make_toast' else OT
    ms, prog = [], 0.0
    for (n, w), (a, ev) in zip(lad, spec['aw']):
        ms.append(dict(name=n, weight=w, award=a, evidence=ev))
        prog += w * a
    if d['task'] == 'organize_table':
        ms.append(dict(name='打开抽屉并收纳杂物 open drawer & stow misc items', weight=0, award=0,
                       evidence='task config spawns no miscellaneous items; reward has no drawer check; not scored'))
    cl = classify(d, spec['ov'])
    cnt = {k: 0 for k in ('productive', 'support', 'wasted', 'harmful')}
    for c in cl:
        cnt[c[3]] += 1
    failed = sum(1 for c in cl if c[5])
    nophys = sum(1 for r in d['rounds'] if not any('status' in t for t in r['tools']))
    wasted = [c for c in cl if c[3] == 'wasted']
    # pick diverse examples
    seen, wex = set(), []
    for c in wasted:
        key = c[4].split(':')[0].split('#')[0]
        if key not in seen:
            seen.add(key); wex.append(dict(round=c[0], tool=c[2], reason=c[4]))
    hex_ = [dict(round=c[0], tool=c[2], reason=c[4]) for c in cl if c[3] == 'harmful']
    prog = round(prog, 2)
    res = dict(config=d['config'], task=d['task'], seed=d['seed'], run=d['run'], milestones=ms, progress_score=prog,
               own_success=False, near_success=prog >= 80,
               actions=dict(total=len(cl), failed=failed, **cnt), rounds=dict(total=len(d['rounds']), no_physical_action=nophys),
               wasted_examples=wex[:8], harmful_examples=hex_, key_failure=spec['kf'],
               notes=spec['notes'] + f" termination={d['termination']}, model_calls={d['model_calls']}.")
    json.dump(res, open(OUT + name + '.json', 'w'), ensure_ascii=False, indent=1)
    return res


if __name__ == '__main__':
    rows = []
    for n in sorted(RUNS):
        r = write(n)
        a = r['actions']
        rows.append((n, r['progress_score'], a['total'], a['productive'], a['support'], a['wasted'], a['harmful'], a['failed'], r['rounds']['no_physical_action']))
    for x in rows:
        print('%-40s prog=%6.2f tot=%3d prod=%3d sup=%3d waste=%3d harm=%2d fail=%2d nophysR=%2d waste%%=%.0f' % (*x, 100 * x[5] / x[2]))
