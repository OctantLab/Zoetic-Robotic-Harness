import sys, json
sys.path.insert(0, '/tmp/zrh-archive/scratchpad')
from score_pd import write

P = 'press_by_number'; D = 'deposit_coin'


def pm(ev, awards=(1, 1, 1, 1, 1, 1)):
    names = [('read cards (7,2) and map to left/middle red', 5), ('approach: closed gripper reaches pre-press pose over left red', 5),
             ('left red pressed 7x (5 pts/press)', 35), ('middle red pressed 2x (10 pts/press)', 20),
             ('blue pressed after both red groups', 25), ('release & retreat, no extra/unintended presses', 10)]
    return [dict(name=n, weight=w, award=a, evidence=e) for (n, w), a, e in zip(names, awards, ev)]


def dm(ev, awards):
    names = [('locate/approach coin', 5), ('grasp: lifted off holder and follows gripper (>=1 s sim or >=100 mm travel)', 25),
             ('transport to bank', 15), ('align coin with slot', 15), ('insert: coin inside bank, below slot plane', 30),
             ('release & retreat, coin stays deposited', 10)]
    return [dict(name=n, weight=w, award=a, evidence=e) for (n, w), a, e in zip(names, awards, ev)]


PRESS_NOTE = ('Interpretation: instruction read literally = left red x7 (card 7), middle red x2 (card 2), then blue once. '
              'Task source run_reward additionally checks blue after EACH red group and robot back to origin; no run did that, so all runs fail the source-strict protocol (original reward 0). '
              'Recorder logs no button joint positions; presses judged from commanded fingertip depth vs cap top (0.796 m), reached status, '
              'the press/raise cadence, and wrist-camera frames (cap seated on housing at press).')

runs = []
# ---------------- press_by_number ----------------
runs.append(dict(config='1_astra_orig', task=P, seed=63, own_success=True,
    milestones=pm(['R0 cards read 7/2 (head frame f0 confirms 7,2)', 'R7 tilted pre-press pose reached after 4 IK/collision failures',
                   'R8,R10,R12,R15,R17,R19,R22 left-arm descents to fingertip z 0.785 (11 mm below cap top), each followed by raise; left_wrist f56 contact',
                   'R28,R30 right-arm presses on middle red at z 0.785',
                   'R33 blue descent stalled at contact (right_wrist f244: cap bottomed) = press; R35 pressed blue a second time',
                   'arm raised after blue (R36), but duplicate blue press R35; arms not returned home'],
                  (1, 1, 1, 1, 1, 0.5)),
    ov={'0.set_gripper': 'support', '24.recover_pose': 'support', '33.move_pose': 'productive', '35.move_pose': 'wasted'},
    wreason={'35.move_pose': 'second blue press: R33 stall had already bottomed the blue cap'},
    key_failure='None for instruction goal; duplicate blue press and no blue between groups/home return (source-strict fail).',
    notes=PRESS_NOTE + ' 9 IK/collision/stall failures, mostly while finding a reachable tilted orientation.'))

runs.append(dict(config='2_terra_final', task=P, seed=63, own_success=True,
    milestones=pm(['R0 cards read 7/2', 'R27 pre-press pose (z 0.833) reached only after 26 rounds of alternating geometry_query/reach_map',
                   'R28,R30 + 5 batched cycles in R31: fingertip z 0.801 then 0.833; left_wrist f64 shows cap seated on housing at press, f68/f78/f88 released',
                   'R32 two batched press cycles on middle red (left arm)', 'R36 blue press (z 0.801) after red groups; right_wrist f253 contact',
                   'R36 raise after blue; model declared result unverified'],
                  (1, 1, 1, 1, 1, 1)),
    ov={'20.set_gripper': 'support', '33.set_gripper': 'support'},
    key_failure='None for instruction goal (model itself left it "unverified"); ~20 rounds of repeated read-only measurement before first motion.',
    notes=PRESS_NOTE + ' Press depth 0.801 is the shallowest of all configs; depression accepted from wrist video (no joint data).'))

runs.append(dict(config='3_astra_final', task=P, seed=63, own_success=True,
    milestones=pm(['R0 cards read 7/2', 'R5 left pre-press pose reached after IK + inter-arm collision failures',
                   'R6,R8,R11,R13,R15,R17,R19 descents to z 0.797 + raises; left_wrist f70 cap seated vs f58 hover',
                   'R22,R24 middle red presses (left arm)', 'R27 blue press with right arm after reds', 'R28 raise after blue'],
                  (1, 1, 1, 1, 1, 1)),
    ov={'1.set_gripper': 'support'},
    key_failure='None for instruction goal; source-strict protocol (blue between groups, home) not followed.',
    notes=PRESS_NOTE + ' Each press followed by a 5-tick wait (wasted). recover_pose home of left arm hit native budget (R26).'))

runs.append(dict(config='4_astra_nosam', task=P, seed=63, own_success=True,
    milestones=pm(['R0 cards read 7/2', 'R5 left pre-press pose reached', 'R6,R8,R11,R13,R15,R17,R19 descents to z 0.797 + raises',
                   'R24,R26 middle red presses (right arm)', 'R29 blue press after reds', 'R30 raise after blue'],
                  (1, 1, 1, 1, 1, 1)),
    ov={'1.0': 'support', '22.recover_pose': 'support'},
    key_failure='None for instruction goal; source-strict protocol not followed.',
    notes=PRESS_NOTE + ' Round 1 issued 5 identical close commands (4 wasted); a 4-tick wait after every press.'))

runs.append(dict(config='5_b601_oracle', task=P, seed=63, own_success=True,
    milestones=pm(['R0 cards read 7/2 (+scene_truth)', 'R2 pre-press pose reached', 'R3..R15 seven descents to z 0.797, each with scene_truth joint check',
                   'R18,R20 middle red presses', 'R26 blue press (z 0.796) after reds', 'R27 raise after blue'],
                  (1, 1, 1, 1, 1, 1)),
    ov={'1.0': 'support'},
    key_failure='None for instruction goal; source-strict protocol not followed.',
    notes=PRESS_NOTE + ' Oracle scene_truth confirmed depression at fingertip z 0.797, which calibrates the B601 runs. 5 duplicate close commands in R1.'))

runs.append(dict(config='6_arx_oracle', task=P, seed=63, own_success=True,
    milestones=pm(['R0 cards read 7/2', 'R5 left hover reached (inter-arm collision on dual move first)', 'R6,R9,R11,R13,R15,R17,R19 descents (TCP z 0.948) with scene_truth checks',
                   'R23,R25 middle red presses', 'R29 blue press after reds', 'R30 raise after blue'],
                  (1, 1, 1, 1, 1, 1)),
    ov={'3.set_gripper': 'support', '27.recover_pose': 'support'},
    key_failure='None for instruction goal; source-strict protocol not followed.',
    notes=PRESS_NOTE + ' Every press followed by a 10-tick wait + scene_truth (waits wasted).'))

# ---------------- deposit_coin ----------------
DN = ('Bank top/slot plane ~0.875 m (piggy_bank slot_opening z=0.11 on table 0.765); success region per task source = coin between bank bottom (0.773) and center (0.82). '
      'Coin origin ~ disk center (radius ~14 mm).')

runs.append(dict(config='1_astra_orig', task=D, seed=22, own_success=False, default_phys='support',
    milestones=dm(['R20 open jaws reached coin rim pose', 'R23 lift +9 mm then lost; R29 +8 mm then lost; never lifted clear', 'no grasp', 'no', 'no',
                   'R30 open dropped coin flat beside holder (z -13 mm); end frame coin on table'], (1, 0, 0, 0, 0, 0)),
    ov={'7.set_gripper': 'wasted', '8.set_gripper': 'wasted', '26.move_pose': 'wasted', '27.set_gripper': 'wasted', '29.move_to': 'wasted',
        '35.move_pose': 'wasted', '30.set_gripper': 'harmful'},
    wreason={'7.set_gripper': 'pre-narrowing close at standoff, undone next round', '8.set_gripper': 'reopen undoing R7',
             '26.move_pose': 'repeat of failed rim pinch 2 mm deeper', '27.set_gripper': 'repeat of failed pinch', '29.move_to': 'repeat lift test',
             '35.move_pose': 'retreat after giving up, no task value'},
    hreason={'30.set_gripper': 'opening while coin partly lifted knocked it out of holder, flat on table (no reachable regrasp)'},
    key_failure='Upright thin coin never retained by rim pinch; 12 IK/planner failures; final open knocked coin onto table.',
    notes=DN + ' grasp_execute aborted once and refused once by clearance gate.'))

runs.append(dict(config='1_astra_orig', task=D, seed=33, own_success=False, default_phys='support',
    milestones=dm(['R3 grasp_execute', 'R3-R6 coin +23,+74,+139 mm with gripper', 'R10 222 mm transfer to bank, coin at +145 mm', 'R12-R23 coin brought edge-on into slot mouth',
                   'final coin z 0.882 (center ~7 mm above slot plane): wedged upright in slot, not inside (end frame)', 'R25 released, R27 retreat, coin stays upright in slot but not deposited'],
                  (1, 1, 1, 1, 0, 0.5)),
    ov={'3.grasp_execute': 'productive', '4.move_pose': 'productive', '6.move_pose': 'productive', '10.move_pose': 'productive', '12.move_pose': 'productive',
        '14.move_pose': 'productive', '16.move_pose': 'productive', '17.move_pose': 'productive', '19.move_pose': 'productive', '21.move_pose': 'productive',
        '23.move_pose': 'productive', '25.set_gripper': 'productive', '27.move_pose': 'productive', '28.wait_ticks': 'support', '30.set_gripper': 'wasted'},
    wreason={'30.set_gripper': 'closing empty gripper after task ended'},
    key_failure='Coin pushed only to slot mouth (lower edge ~4 mm in) and released; never pushed below slot plane.',
    notes=DN + ' Five 5-tick waits between 4-mm alignment steps.'))

runs.append(dict(config='2_terra_final', task=D, seed=22, own_success=False, default_phys='support',
    milestones=dm(['R25 gripper brought near coin; R26/R28 descents stalled', 'coin never moved (no objects_moved in whole run)', 'no', 'no', 'no', 'no'], (1, 0, 0, 0, 0, 0)),
    ov={'30.move_to': 'wasted'},
    wreason={'30.move_to': 'lift test after closing on nothing'},
    key_failure='Four grasp_execute attempts aborted before closure, manual descents stalled on holder; coin untouched.',
    notes=DN + ' 12 rounds of measurement before the first motion; repeated vision/grasp_plan loops.'))

runs.append(dict(config='2_terra_final', task=D, seed=33, own_success=False, default_phys='support',
    milestones=dm(['R14 grasp_execute', 'R14 +28 mm, R15 +66 mm, R17 hold, R21 +120 mm with gripper', 'R21/R23 coin carried 218 mm to bank at +119 mm', 'R26-R33 small deltas bring coin upright into slot (left_wrist f341)',
                   'final coin z 0.885: upright, only lower edge in slot (left_wrist f424), not inside', 'R34 open, R36/R39 retreat; coin stays wedged upright, not deposited'],
                  (1, 1, 1, 1, 0, 0.5)),
    ov={'14.grasp_execute': 'productive', '15.move_pose': 'productive', '21.move_pose': 'productive', '23.move_pose': 'productive', '26.move_pose': 'productive',
        '28.move_pose': 'productive', '31.move_pose': 'productive', '33.move_pose': 'productive', '34.set_gripper': 'productive', '36.move_pose': 'productive',
        '39.move_pose': 'productive', '37.wait_ticks': 'support', '6.grasp_execute': 'wasted', '7.move_pose': 'wasted'},
    wreason={'6.grasp_execute': 'repeat of R2 grasp (completed, coin not taken)', '7.move_pose': 'lift test of empty grasp'},
    key_failure='Coin seated only at the slot mouth and released; no push-through below slot plane.',
    notes=DN + ' Many geometry_query rounds during slot alignment (one per 2-6 mm step).'))

runs.append(dict(config='3_astra_final', task=D, seed=22, own_success=False, default_phys='support',
    milestones=dm(['R13 open jaws at coin rim pose', 'coin never moved', 'no', 'no', 'no', 'no'], (1, 0, 0, 0, 0, 0)),
    ov={'8.set_gripper': 'wasted', '12.set_gripper': 'wasted', '29.set_gripper': 'wasted'},
    wreason={'8.set_gripper': 'pre-narrowing close, undone R12', '12.set_gripper': 'reopen undoing R8', '29.set_gripper': 'closing with known lateral miss'},
    key_failure='Two grasp_execute aborts, 4 approach stalls on the holder; single closure missed the coin.',
    notes=DN + ' 13 action_query calls re-reading results already returned; observe after every action.'))

runs.append(dict(config='3_astra_final', task=D, seed=33, own_success=False, default_phys='support',
    milestones=dm(['R8/R16 jaws at rim', 'R18 +22 mm, R21 +76 mm (0.24 s sim); lost during R27 transfer', 'R27 coin dropped on table 176 mm away (z -16 mm)', 'no', 'no', 'no'],
                  (1, 0.5, 0, 0, 0, 0)),
    ov={'16.move_pose': 'productive', '17.set_gripper': 'productive', '18.move_pose': 'productive', '21.move_pose': 'productive', '27.move_pose': 'harmful',
        '12.move_pose': 'wasted', '13.set_gripper': 'wasted', '14.move_pose': 'wasted', '15.set_gripper': 'wasted'},
    wreason={'12.move_pose': 'repeat of failed rim pinch 7 mm deeper', '13.set_gripper': 'repeat pinch', '14.move_pose': 'repeat lift test', '15.set_gripper': 'reopen after repeat'},
    hreason={'27.move_pose': 'fast 0.4 s transfer with weak rim grip dropped coin onto table, out of regrasp reach'},
    key_failure='Weak rim grip; coin slipped during transfer and fell to table; 9 reach_map calls searching a slot pose while holding.',
    notes=DN))

runs.append(dict(config='4_astra_nosam', task=D, seed=22, own_success=False, default_phys='support',
    milestones=dm(['R4 jaws at coin', 'coin never moved', 'no', 'no', 'no', 'no'], (1, 0, 0, 0, 0, 0)),
    ov={'2.0': 'wasted', '3.set_gripper': 'wasted', '5.move_pose': 'wasted', '20.move_pose': 'wasted', '22.set_gripper': 'wasted', '23.move_to': 'wasted',
        '24.set_gripper': 'wasted', '28.recover_pose': 'wasted'},
    wreason={'2.0': 'pre-narrowing close (x3) at standoff', '3.set_gripper': 'reopen undoing R2', '5.move_pose': '3 mm re-adjust with no new info',
             '20.move_pose': 'repeat pinch 5 mm deeper', '22.set_gripper': 'repeat pinch', '23.move_to': 'repeat lift test', '24.set_gripper': 'reopen after repeat',
             '28.recover_pose': 'homing at end, not needed'},
    key_failure='Four rim pinches with near-identical poses; none moved the coin.',
    notes=DN))

runs.append(dict(config='4_astra_nosam', task=D, seed=33, own_success=False, default_phys='support',
    milestones=dm(['R6 jaws at coin', 'R18 lift moved coin +6 mm then lost', 'no', 'no', 'no', 'no'], (1, 0, 0, 0, 0, 0)),
    ov={'5.0': 'wasted', '6.0': 'wasted', '11.move_pose': 'wasted', '12.set_gripper': 'wasted', '13.move_to': 'wasted', '14.set_gripper': 'wasted'},
    wreason={'5.0': 'pre-narrowing close (x3)', '6.0': 'reopen undoing R5', '11.move_pose': 'repeat pinch 2 mm off', '12.set_gripper': 'repeat pinch',
             '13.move_to': 'repeat lift', '14.set_gripper': 'reopen after repeat'},
    key_failure='Five pinch attempts on upright coin, none retained (max rise 6 mm).',
    notes=DN))

runs.append(dict(config='5_b601_oracle', task=D, seed=22, own_success=False, default_phys='support',
    milestones=dm(['R6 jaws at coin rim', 'R21 +19 mm, R22 hold, R23 +131 mm, R24 carried toward bank (~1.0 s sim following)',
                   'R24 coin slipped mid-transfer and landed on bank top (+95 mm, outside slot)', 'never aligned with slot', 'no',
                   'R33-R38 regrasp from bank top failed; end frame coin flat on bank back'], (1, 1, 0.5, 0, 0, 0)),
    ov={'16.move_pose': 'productive', '17.move_pose': 'productive', '18.set_gripper': 'productive', '21.move_pose': 'productive', '23.move_pose': 'productive',
        '24.move_pose': 'harmful', '4.set_gripper': 'wasted', '5.set_gripper': 'wasted', '36.move_pose': 'wasted', '37.set_gripper': 'wasted', '38.move_to': 'wasted'},
    wreason={'4.set_gripper': 'pre-narrowing close at standoff', '5.set_gripper': 'reopen undoing R4', '36.move_pose': 'second recovery approach, same pose family',
             '37.set_gripper': 'repeat recovery pinch', '38.move_to': 'repeat lift test'},
    hreason={'24.move_pose': 'large reorienting transfer with 2 mm finger gap dropped coin onto bank exterior'},
    key_failure='Tilted pinch held coin only marginally; reorientation during transfer dropped it on the bank top.',
    notes=DN + ' Oracle scene_truth queried 20 times; first standoff move hit action deadline (123 s wall).'))

runs.append(dict(config='5_b601_oracle', task=D, seed=33, own_success=False, default_phys='support',
    milestones=dm(['R5 jaws at coin', 'R11 coin +6 mm then lost; six pinch cycles, none retained', 'no', 'no', 'no', 'no'], (1, 0, 0, 0, 0, 0)),
    ov={'3.0': 'wasted', '4.set_gripper': 'wasted', '13.move_pose': 'wasted', '14.set_gripper': 'wasted', '15.move_to': 'wasted', '16.set_gripper': 'wasted',
        '22.move_pose': 'wasted', '23.move_pose': 'wasted', '24.move_pose': 'wasted', '25.set_gripper': 'wasted', '26.move_to': 'wasted', '27.set_gripper': 'wasted'},
    wreason={'3.0': 'pre-narrowing close (x3)', '4.set_gripper': 'reopen undoing R3', '13.move_pose': 'repeat pinch 7 mm deeper', '14.set_gripper': 'repeat pinch',
             '15.move_to': 'repeat lift', '16.set_gripper': 'reopen', '22.move_pose': 'repeat pinch with small shifts', '23.move_pose': 'small shift', '24.move_pose': 'small shift',
             '25.set_gripper': 'repeat pinch', '26.move_to': 'repeat lift', '27.set_gripper': 'reopen'},
    key_failure='Rim pinch on upright coin never retained despite ground-truth pose.',
    notes=DN))

runs.append(dict(config='6_arx_oracle', task=D, seed=22, own_success=False, default_phys='support',
    milestones=dm(['R3 jaws at coin', 'R22-R25 coin +9..+137 mm following each lift', 'R26-R34 coin carried over bank (+138..+143 mm)', 'R35-R36 nominal xy over slot but raised 25 mm and coin plane not seated',
                   'R37 release from ~60 mm above slot: coin landed flat on bank (z 0.879), not inside', 'retreated, but coin outside'], (1, 1, 1, 0.5, 0, 0)),
    ov={'19.move_pose': 'productive', '20.set_gripper': 'productive', '22.move_pose': 'productive', '23.move_pose': 'productive', '24.0': 'productive', '24.1': 'productive',
        '25.1': 'productive', '25.2': 'productive', '26.1': 'productive', '31.move_pose': 'productive', '34.move_pose': 'productive', '36.move_pose': 'wasted',
        '37.set_gripper': 'harmful', '37.wait_ticks': 'support', '7.move_pose': 'wasted', '8.set_gripper': 'wasted', '9.move_to': 'wasted', '10.set_gripper': 'wasted',
        '11.move_pose': 'wasted', '12.set_gripper': 'wasted', '13.move_to': 'wasted', '14.set_gripper': 'wasted', '21.set_gripper': 'wasted', '35.move_pose': 'wasted'},
    wreason={'7.move_pose': 'repeat face pinch 5 mm deeper', '8.set_gripper': 'repeat pinch', '9.move_to': 'repeat lift', '10.set_gripper': 'reopen',
             '11.move_pose': 'repeat face pinch 5 mm deeper', '12.set_gripper': 'repeat pinch', '13.move_to': 'repeat lift', '14.set_gripper': 'reopen',
             '21.set_gripper': 'refresh close, no effect', '35.move_pose': '5 mm tweak, undone next round', '36.move_pose': 'raised 25 mm before release, increasing drop height'},
    hreason={'37.set_gripper': 'opened ~60 mm above slot with coin not edge-aligned; coin fell flat on bank'},
    key_failure='Released from height instead of lowering the coin into the slot; coin landed flat on bank top.',
    notes=DN + ' 4 plan_rejected/IK failures while searching a hover pose over the slot.'))

runs.append(dict(config='6_arx_oracle', task=D, seed=33, own_success=True, default_phys='support',
    milestones=dm(['R3 jaws at coin', 'R23 +18, R24 +69, R25 +150 mm following', 'R28 coin carried 198 mm to bank (+135 mm)', 'R30-R31 lowered edge-on into slot (left_wrist f190 coin in slot)',
                   'R32 open: coin fell 107 mm to z 0.779 at bank xy (-0.327,-0.180) = inside bank (between bottom 0.773 and center 0.82); left_wrist f197/f221 slot empty, no coin outside',
                   'R33 retreat +30 mm, 20-tick wait, coin stable'], (1, 1, 1, 1, 1, 1)),
    ov={'16.move_pose': 'productive', '17.set_gripper': 'productive', '23.move_pose': 'productive', '24.move_pose': 'productive', '25.move_pose': 'productive',
        '28.move_pose': 'productive', '30.move_pose': 'productive', '31.move_pose': 'productive', '32.set_gripper': 'productive', '33.move_pose': 'productive',
        '33.wait_ticks': 'support', '7.move_pose': 'wasted', '8.set_gripper': 'wasted', '9.move_to': 'wasted', '10.set_gripper': 'wasted',
        '12.move_pose': 'wasted', '13.set_gripper': 'wasted', '14.move_pose': 'wasted', '15.set_gripper': 'wasted', '19.move_pose': 'wasted', '20.set_gripper': 'wasted',
        '21.move_pose': 'wasted', '22.move_pose': 'wasted'},
    wreason={'7.move_pose': 'repeat face pinch 5 mm deeper', '8.set_gripper': 'repeat pinch', '9.move_to': 'repeat lift', '10.set_gripper': 'reopen',
             '12.move_pose': 'repeat face pinch 3 mm deeper', '13.set_gripper': 'repeat pinch', '14.move_pose': 'repeat lift', '15.set_gripper': 'reopen',
             '19.move_pose': 'lowering back, undoing R18 lift', '20.set_gripper': 'refresh close, no effect', '21.move_pose': '8 mm lift, coin did not move', '22.move_pose': '3 mm lift, coin did not move'},
    key_failure='None (goal achieved; robot not returned home, which the source reward also requires).',
    notes=DN + ' Only run in either task that inserted the coin; switch to diameter (edge) pinch at R16 was decisive.'))

out = [write(c) for c in runs]
for o in out:
    a = o['actions']
    print(f"{o['config']:15s} {o['task']:16s} s{o['seed']} prog={o['progress_score']:5.1f} succ={o['own_success']} acts={a} rounds={o['rounds']} waste%={100*a['wasted']/a['total']:.0f}")
json.dump([dict(config=o['config'], task=o['task'], seed=o['seed'], progress=o['progress_score'], success=o['own_success'], actions=o['actions'], rounds=o['rounds']) for o in out],
          open('/tmp/zrh-archive/scratchpad/pd_summary.json', 'w'))
