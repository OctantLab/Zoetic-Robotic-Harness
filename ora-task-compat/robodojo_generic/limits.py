"""Execution limits of a task run: where each comes from, and the sentence that tells the model which are in force.

User, 2026-11-13: the limits fall into two groups and the model is told which ones apply.

* Rules of the original RoboDojo benchmark: the length of a control tick, the task's tick budget and the
  gripper's per-tick travel. The tick budget was set for policies that output one action per tick; ``--task-time-limit``
  keeps it, replaces it with a number of seconds, or removes it. The gripper rule lives in RoboDojo's own control code
  and is not switchable here yet.
* Limits this harness adds: length and speed of one straight move, the deadline of one action, the workspace box, the
  program limits. They are fixed values of the modules named below.

Nothing here is a scoring or completion condition.
"""
TICK_S = .04
NO_LIMIT_TICKS = 2_000_000      # 'none': about 22 hours of simulated motion; the round and wall-time limits end a run long before
POLICY_MODEL_MODES = ('formal', 'smoke')     # launcher modes in which a policy model is called (v0.4.23, Codex review R7)
MODEL_RUN_DEFAULT_FACTOR = 4.0  # the default of v0.4.22 to v0.4.41 (user 2026-11-13); give --task-time-limit 4x to pair a run with those versions
MODEL_RUN_DEFAULT = 'none'      # user 2026-11-16: the total time limit of a task run is the model's own running time
                                # (--policy-time-limit-s); simulated time is not part of the limit. The private readout still
                                # records whether the task was done within the original limit


def resolve(config, original_ticks):
    """Tick budget applied in this run and where it comes from."""
    rule = (config.get('task_time_limit') or {}).get('rule', 'robodojo'); scale = float(config.get('native_step_limit_scale', 1.0))
    if rule == 'custom': applied = int((config['task_time_limit'])['ticks'])
    elif rule == 'none': applied = NO_LIMIT_TICKS
    elif rule == 'multiple': applied = int(round(original_ticks*float(config['task_time_limit']['factor'])))
    else: applied = int(round(original_ticks*scale))
    return {'rule': rule if (rule != 'robodojo' or scale == 1.0) else 'robodojo_scaled', 'original_ticks': int(original_ticks),
            'applied_ticks': applied, 'applied_seconds': round(applied*TICK_S, 2), 'scale': scale,
            'deviation_from_original_episode_length': applied != int(original_ticks)}


def table(session):
    """Every limit as data, for the run manifest (motion-options.json)."""
    config = session.config; original = int(getattr(session, 'original_native_step_limit', 0) or 0)
    budget = resolve(config, original) if original else None
    out = {'tick_seconds': TICK_S, 'task_budget': budget, 'set_by_original_robodojo': ['tick length', 'task tick budget (when rule is robodojo)', 'gripper travel per tick'],
           'gripper_fraction_of_stroke_per_tick': .2, 'workspace_bounds_m': config.get('workspace_bounds_m')}
    if config.get('toolset') == 'composite':
        import formal_execution
        out['action_deadline'] = {'ticks': formal_execution.ACTION_TICK_LIMIT, 'wall_s': formal_execution.ACTION_WALL_LIMIT_S}
    if config.get('line_motion'):
        import line_motion as lm
        fast = lm.SPEED_RAD_PER_TICK; gentle = max(1, int(round(fast*.5/lm.DENSE_RAD)))*lm.DENSE_RAD
        out['straight_move'] = {'max_length_m': round(lm.MAX_HOPS*lm.HOP_M, 3), 'max_turn_rad': round(lm.MAX_HOPS*lm.HOP_RAD, 3),
                                'joint_rad_per_tick': fast, 'joint_rad_per_tick_gentle': round(gentle, 4)}
    if config.get('program_tool'):
        import program_tools as pt
        out['run_program'] = {'tool_calls': pt.MAX_CALLS, 'compute_s_between_calls': pt.THINK_TIMEOUT_S, 'wall_s': pt.WALL_LIMIT_S}
    return out


def sentence(session):
    """Plain facts for the model's manual (identical in clean mode)."""
    t = table(session); b = t['task_budget']; parts = ['Limits in force in this run. One control tick is 0.04 s of simulation; physics is paused while you think.']
    if b:
        if b['rule'] == 'robodojo':
            parts.append(f"Task budget: {b['applied_ticks']} ticks ({b['applied_seconds']:g} s of robot motion), the original RoboDojo limit for this task.")
        elif b['rule'] == 'none':
            parts.append(f"Task budget: none (the original RoboDojo limit for this task, {b['original_ticks']} ticks, is not applied in this run).")
        else:
            parts.append(f"Task budget: {b['applied_ticks']} ticks ({b['applied_seconds']:g} s of robot motion), set for this run; the original RoboDojo "
                         f"limit for this task ({b['original_ticks']} ticks) is not applied.")
        if b['rule'] != 'none': parts.append('When the budget is used up the running action stops where it is and no further action is accepted.')
    if 'action_deadline' in t: parts.append(f"One action may last at most {t['action_deadline']['ticks']} ticks.")
    if 'straight_move' in t:
        m = t['straight_move']
        parts.append(f"A single-arm straight move may be at most {m['max_length_m']:g} m or {m['max_turn_rad']:g} rad long (longer requests are refused "
                     f"before moving); arm joints are commanded at up to {m['joint_rad_per_tick']:g} rad per tick, {m['joint_rad_per_tick_gentle']:g} rad per tick "
                     'in the gentle moves of carry_to, grasp_and_verify and place_and_release.')
    w = t.get('workspace_bounds_m')
    if w: parts.append('Position targets outside x [%g, %g], y [%g, %g], z [%g, %g] m are refused.' % (*w['x'], *w['y'], *w['z']))
    parts.append('A gripper target moves at most 20% of the stroke per tick (original RoboDojo control rule).')
    if 'run_program' in t:
        p = t['run_program']
        parts.append(f"run_program: at most {p['tool_calls']} tool calls, {p['compute_s_between_calls']} s of computation between calls, {p['wall_s']} s in total.")
    parts.append('The tick length, the gripper rule and a task budget named as original come from the RoboDojo benchmark; the other limits are set by this harness.')
    return ' '.join(parts)
