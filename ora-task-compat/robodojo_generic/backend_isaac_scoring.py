"""Original task scoring of the Isaac Sim / RoboDojo backend, host private (T2 step 7).

The class below is the one that lived in formal_execution.py until v0.4.18, moved here without a change (a test pins its
text). It belongs to the simulator backend: it wraps the RoboDojo reward manager and the session's receipt writer. The
coordinator reaches it only through ``IsaacHostPrivate.start_scoring()``; it is never passed to the tool layer.
"""
import private_marker
from formal_io import save


def applied_limit(env):
    try:return int(env.step_lim)
    except Exception:return None


def within_original_limit(limit,steps_at_end,at_limit,success_at_end,applied):
    """Would the task have counted as done when its ORIGINAL tick limit ran out?  (answer, how it was decided)

    True / False only where the record decides it; None otherwise. Under the original rules the episode ends at the limit
    and the reward is read then: every sequential and triggered group gone, every counter exactly at its required number,
    the environment not marked failed, and the end-only groups passing at that moment.
    """
    if not limit:return None,'the original tick limit of this task is not known'
    if at_limit is None or steps_at_end<=int(limit):
        # The run did not go beyond the original limit, so its final readout is the readout at (or before) that limit.
        if success_at_end:return True,'the run did not go beyond the original limit and the final readout is success'
        if applied is not None and applied<int(limit) and steps_at_end>=applied:
            return None,'the run was given fewer ticks than the original limit and used them up without success'
        return False,'the run did not go beyond the original limit and the final readout is not success'
    if 'error' in at_limit:return None,'the state at the original limit could not be read: '+str(at_limit['error'])
    values=[at_limit.get(k) for k in ('sequential_groups_left','triggered_groups_left','end_only_groups_left','counters_required_and_counted',
        'triggered_counters_required_and_counted','environment_marked_failed')]
    if any(v is None for v in values):return None,'part of the state at the original limit could not be read'
    groups,triggered,end_only,counters,triggered_counters,failed=values
    if failed:return False,'the environment was marked failed when the original limit was reached'
    if groups or triggered:return False,'condition groups were still unmet when the original limit was reached'
    if any(required!=counted for required,counted in counters+triggered_counters):
        return False,'a counter was not at its required number when the original limit was reached'
    if end_only:return None,('all groups and counters were satisfied at the original limit, but this task also has end-only conditions; '
        'they are evaluated once, at the end of this longer run, so whether they held at the original limit was not measured')
    return True,'at the original limit no group was left, every counter stood at its required number and the task has no end-only condition'


def label(check):
    """One condition as text: its name and arguments as registered by the task."""
    return ' '.join(str(x) for x in check)[:240] if isinstance(check,(tuple,list)) else str(check)[:240]


class OfflineEvaluation:
    """Original task scoring kept private: transitions are recorded every tick,
    nothing is exposed to the policy and success never ends the episode early.
    The original final score is read once, after all policy activity."""
    def __init__(self,session):
        self.session=session;self.env=session.environment
        self.reward=self.env.reward_manager
        self.original_get=self.reward.get_reward
        self.steps=0;self.blocked=0;self.closed=False
        original_step=self.reward.step
        self.first_met_tick=None;self.groups_at_start=None;self.score_defined=None
        # v0.4.23 (Codex review R6): what the manager held on the tick the task's ORIGINAL limit was reached. Plain reads of its
        # lists and counters, no condition is evaluated. first_met_tick alone looks only at sequential and triggered groups; a
        # task that also needs a counter to stand at an exact value, or an end-only condition, was reported as "met within
        # the original limit" from that tick although the complete task condition came later (or was not known).
        self.at_original_limit=None
        def snapshot():
            r=self.reward
            def left(name):
                try:return len(getattr(r,name)[0])
                except Exception:return None
            def counts(name,aim,count):
                try:return [[q[aim],q[count]] for q in getattr(r,name)[0]]
                except Exception:return None
            try:failed=not bool(self.env.success[0])
            except Exception:failed=None
            try:native=int(self.env.take_action_cnt[0])
            except Exception:native=None
            return {'private_steps':self.steps,'native_ticks':native,'sequential_groups_left':left('check_list'),
                'triggered_groups_left':left('trigger_check_list'),'end_only_groups_left':left('final_check_list'),
                'counters_required_and_counted':counts('query_list',1,2),'triggered_counters_required_and_counted':counts('trigger_query_list',4,5),
                'environment_marked_failed':failed}
        def groups():
            # v0.4.21: ordinary and triggered groups; the manager removes either kind on the tick it is met. Until v0.4.20
            # only check_list was counted, so a task with triggered groups only never got a first-met tick. Groups of
            # final_check_list are evaluated once at the end and have no tick.
            total=None
            for name in ('check_list','trigger_check_list'):
                try:total=(total or 0)+len(getattr(self.reward,name)[0])
                except Exception:pass
            return total
        def private_step(*a,**k):
            if self.groups_at_start is None:
                self.groups_at_start=groups()
                try:self.score_defined=bool(self.reward.score_list[0])
                except Exception:self.score_defined=None
            self.steps+=1
            out=original_step(*a,**k)
            # v0.4.8: the original manager removes a condition group on the tick it is met. Remember the first tick at which
            # none is left, so the readout can say whether success came inside the task's original tick limit.
            if self.first_met_tick is None and self.groups_at_start and groups()==0:self.first_met_tick=self.steps
            original=getattr(self.session,'original_native_step_limit',None)
            if self.at_original_limit is None and original and self.steps>=int(original):
                try:self.at_original_limit=snapshot()
                except Exception as exc:self.at_original_limit={'error':repr(exc)[:160]}
            return out
        def deny(*a,**k):
            self.blocked+=1
            raise RuntimeError('private evaluator unavailable during online execution')
        self.reward.step=private_step;self.reward.get_reward=deny
        # v0.4.22: listen to the manager's own evaluation of each condition (no additional evaluation, so the score cannot
        # change): last result, how often it was asked, the first and last tick it held. The readout until v0.4.21 named
        # only the first entry of each remaining group, and of an either-or condition only its first alternative.
        self.seen={}
        original_call=getattr(self.reward,'call_func_parser',None)
        def heard(check,env_idx,*a,**k):
            value=original_call(check,env_idx,*a,**k)
            try:
                # v0.4.23: one row per registered condition (the manager passes the registered tuple itself). Until v0.4.22 rows
                # were kept per condition text, so two groups with the same condition shared their counts and ticks.
                row=self.seen.setdefault(id(check),{'registered':check,'evaluations':0,'changes':0,'last_value':None,'first_tick_positive':None,'last_tick_positive':None})
                number=None if value is None else float(value);positive=number is not None and number>0
                if row['evaluations'] and (row['last_value'] is not None and row['last_value']>0)!=positive:row['changes']+=1
                row['evaluations']+=1;row['last_value']=number;row['last_tick_evaluated']=self.steps
                if positive:
                    row['last_tick_positive']=self.steps
                    if row['first_tick_positive'] is None:row['first_tick_positive']=self.steps
            except Exception:pass
            return value
        if original_call is not None:self.reward.call_func_parser=heard
        self.plain_call=original_call     # v0.4.44: the readout without arms-home evaluates conditions without touching self.seen
        def public_budget_only():
            if int(self.env.take_action_cnt[0])>=int(self.env.step_lim):
                self.session._fault('native_action_budget_exhausted')
            return None
        self.env.advance_official_terminal=public_budget_only
        self.session.official_terminal=None
        persist=session._persist_receipt
        def projected_metadata(receipt,**kwargs):
            receipt['official_evaluator_queried']=False
            return persist(receipt,**kwargs)
        session._persist_receipt=projected_metadata

    def without_arms_home(self):
        """v0.4.44 (user 2026-11-17: a host-side reading "by the task sentence", reported beside the original scoring).

        The instruction a task gives does not ask for the arms to go back to their start pose, the original scoring of
        most tasks does (all_robot_back_to_origin). This reads every original condition that is still listed, with that
        one left out, once more on the final state. It runs after the original reward and score were read, with the
        listener taken off, so neither the original result nor the rows of `explained` can change. held is True, False or
        None (not known). Limits, written into the result: the manager works through its sequential groups one per tick
        while this reads them in order on the final state; triggered groups that are still listed are not evaluated;
        all_robot_back_to_origin inside an either-or cannot be left out. Nothing of this is shown to the model.

        v0.4.46 (Codex review 2026-11-17, item 07): conditions that compare with a stored state are not evaluated a second time.

        v0.4.50 (Codex review of v0.4.49, item 07): the reading follows the short-circuit order of the manager's check_once
        exactly. An either-or stops at its first member above 0, an all-of at its first member below 1, a group at its first
        check that does not hold, and the groups are read in order up to the first that does not hold. A member the original
        rules would skip is never evaluated. Until v0.4.49 every member of a list was evaluated first and combined after; an
        update_object_state skipped by the original either-or then rewrote the stored pose and a later is_lift read 0 for an
        object lifted 40 mm. A member the manager evaluated on the last tick is not evaluated again: its own result is used.
        Conditions that write stored state (STORED) are never evaluated here. When a member is not known, the members after
        it are read from the manager's last-tick results only (whether the original rules would reach them is not known);
        one without such a result makes its list not known. The result is combined from the group results; reasons are
        collected only for members on the path the original rules take."""
        HOME='all_robot_back_to_origin'
        # every original condition that writes func_parser state when evaluated (pre_state or joint_ratio_transition_state)
        STORED=('is_moved','is_not_moved','is_functional_point_moved','is_functional_point_not_moved','is_joint_position_change',
            'is_joint_position_ratio_change_from_above_to_below','update_object_state')
        stores=lambda c:isinstance(c,tuple) and bool(c) and (str(c[0]) in STORED or 'moved' in str(c[0]) or 'update' in str(c[0]))
        def value(condition,live):
            """(known, the manager's number, reason when not known). live=False: only the manager's own last-tick result."""
            row=self.seen.get(id(condition))
            if row and row.get('last_tick_evaluated')==self.steps:return True,row.get('last_value'),None
            if not live:return False,None,(f'{label(condition)}: an earlier member of its list is not known, so whether the original rules '
                'reach this one is not known; the manager did not evaluate it on the last tick and it is not evaluated here')
            if stores(condition):return False,None,(f'{label(condition)}: compares with or writes a state stored at its previous evaluation; '
                'the manager did not evaluate it on the last tick, and evaluating it here would change that stored state')
            try:return True,self.reward.call_func_parser(condition,0),None
            except Exception as exc:return False,None,f'{label(condition)}: could not be evaluated ({repr(exc)[:120]})'
        def holds(check,either=True,live=True):
            """(True / False / None, reasons) with the rules and the order of the manager's check_once: a lone condition holds
            at 1 or more; an either-or stops at its first member above 0; an all-of stops at its first member below 1; a member
            that returns no number neither satisfies an either-or nor fails an all-of."""
            if isinstance(check,tuple):
                known,number,why=value(check,live)
                if not known:return None,[why]
                if number is None:return None,[f'{label(check)}: returned no number']
                return number>=1,[]
            reasons=[];open_=False
            for member in check:
                if isinstance(member,list):
                    result,why=holds(member,not either,live and not open_);reasons+=why
                    known=result is not None;number=(1 if result else 0) if known else None
                else:
                    known,number,why=value(member,live and not open_)
                    if not known:reasons.append(why)
                if not known:
                    open_=True;continue
                if either and number is not None and number>0:return True,reasons
                if not either and number is not None and number<1:return False,reasons
            return (None if open_ else (not either)),reasons
        is_home=lambda c:isinstance(c,tuple) and bool(c) and str(c[0])==HOME
        def text(check,either=True,top=True):
            if isinstance(check,tuple):return label(check)
            if isinstance(check,list):
                inner=(' or ' if either else ' and ').join(text(c,not either,False) for c in check) or '?'
                return inner if top else f'({inner})'
            return str(check)[:240]
        def strip(check,either=True):
            """(the check without the home condition, whether the home condition was in it, whether it was one side of an either-or).
            v0.4.50: an all-of that held nothing but the home condition, inside an either-or, also makes that home condition one side of it."""
            if isinstance(check,tuple):return (None,True,False) if is_home(check) else (check,False,False)
            if not isinstance(check,list):return check,False,False
            kept=[];found=False;side=False
            for member in check:
                if is_home(member):
                    found=True;side=side or either
                    continue
                inner,had,inner_side=strip(member,not either) if isinstance(member,list) else (member,False,False)
                found=found or had;side=side or inner_side
                if inner is not None and inner!=[]:kept.append(inner)
                elif had and either:side=True
            return kept,found,side
        def read(group,reached):
            """One group = checks that must all hold, in order. (True / False / None, rows, the home condition was in it, reasons)."""
            rows=[];asked=False;reasons=[];open_=False;stopped=None if reached else 'an earlier group does not hold or is not known'
            for check in group:
                inner,had,side=strip(check);asked=asked or had
                if inner is None or inner==[]:
                    if side and stopped is None:
                        rows.append({'condition':text(check),'held':None});open_=True
                        reasons.append(f'{text(check)}: all_robot_back_to_origin is one side of an either-or with nothing else in it')
                    continue
                if stopped is not None:
                    rows.append({'condition':text(inner),'held':None,'not_reached':stopped});continue
                held,why=holds(inner,True,not open_);reasons+=why
                if side and held is False:
                    # the original either-or could also be met by the arms being home; without that side it cannot be said to fail
                    held=None;reasons.append(f'{text(inner)}: all_robot_back_to_origin is the other side of this either-or and cannot be left out')
                rows.append({'condition':text(inner),'held':held})
                if held is None:open_=True
                if held is False:stopped='an earlier condition of this group does not hold'
            if not reached:return None,rows,asked,[]
            return (False if stopped else (None if open_ else True)),rows,asked,reasons
        listener=getattr(self.reward,'call_func_parser',None)
        if self.plain_call is not None:self.reward.call_func_parser=self.plain_call
        try:
            parts={};not_held=[];asked=False;unknown=[];results=[]
            for name,key in (('check_list','sequential_groups'),('final_check_list','end_only_groups')):
                rows=[];reached=True;said=False
                for group in getattr(self.reward,name)[0]:
                    if not reached and results[-1] is None and not said:
                        said=True
                        unknown.append(f'{key}: the groups after one that is not known are not read (the original manager reaches a group only after the one before it held)')
                    ok,conditions,had,why=read(group,reached);asked=asked or had;unknown+=why
                    if reached:results.append(ok)
                    if ok is not True:reached=False
                    rows.append({'held':ok,'conditions':conditions});not_held+=[c['condition'] for c in conditions if c['held'] is False]
                parts[key]=rows
            triggered=[{'when':[text(c) for c in entry[0]],'then':[text(c) for c in entry[1]],'mode':str(entry[2])} for entry in self.reward.trigger_check_list[0]]
            if triggered:unknown.append(f'{len(triggered)} triggered group(s) still listed; they are not evaluated on the final state')
            counters=[[q[1],q[2]] for q in self.reward.query_list[0]]+[[q[4],q[5]] for q in self.reward.trigger_query_list[0]]
            failed=not bool(self.env.success[0])
        finally:
            if listener is not None:self.reward.call_func_parser=listener
        counters_ok=all(allowed==counted for allowed,counted in counters)
        if False in results or not counters_ok or failed:held=False
        elif None in results or triggered:held=None
        else:held=True
        return {'rule':'the original conditions still listed at the end, without all_robot_back_to_origin, read once more on the final state by the host '
                'in the original short-circuit order; sequential groups are read in order up to the first that does not hold (the original manager '
                'reaches one group per tick)',
            'left_out':HOME,'held':held,'arms_home_was_among_the_remaining_conditions':asked,'conditions_not_held':not_held,
            **parts,'triggered_groups_not_evaluated':triggered,'counters_allowed_and_counted':counters,'counters_at_their_number':counters_ok,
            'environment_marked_failed':failed,
            # v0.4.46: when the reading is "not held" for a definite reason, what could not be read elsewhere is listed apart
            'not_known_because':[] if held is not None else unknown,'other_parts_not_known':unknown if held is False else [],
            'movement_conditions':'conditions that write a stored state are never evaluated here: the manager\'s own result from the last tick, or not known',
            'short_circuit':'v0.4.50: members the original rules skip are not evaluated; members the manager evaluated on the last tick use its own result',
            'shown_to_the_model':False}
    def finish(self):
        if self.closed:raise RuntimeError('offline evaluation already completed')
        self.closed=True
        self.reward.get_reward=self.original_get
        error=None;reward=None;pending={};native_score=None
        def remaining():
            out={}
            for name in ('check_list','final_check_list','trigger_check_list'):
                try:out[name]=[[str(c[0]) if isinstance(c,(tuple,list)) and c else str(c) for c in group] for group in getattr(self.reward,name)[0]]
                except Exception:pass
            return out
        def explain(check,either=True):
            """One registered check with what the manager last found. A tuple is a single condition; a list alternates
            between either-or (outermost) and all-of, as in the manager's check_once."""
            if isinstance(check,tuple):
                row=self.seen.get(id(check))
                return {'condition':label(check),**({k:v for k,v in row.items() if k!='registered'} if row else {'evaluations':0,'note':'never evaluated: an earlier condition of its group, or an earlier group, was not met'})}
            if isinstance(check,list):return {'any_of' if either else 'all_of':[explain(c,not either) if isinstance(c,list) else explain(c) for c in check]}
            return {'condition':str(check)[:240]}
        def met(row):
            if 'condition' in row:return row.get('last_value') is not None and row['last_value']>=1
            if 'any_of' in row:return any((r.get('last_value') or 0)>0 if 'condition' in r else met(r) for r in row['any_of'])
            return all(met(r) for r in row['all_of'])
        def explained():
            out={'how_to_read':'sequential_groups are checked one at a time in order: only the first is evaluated on a tick, its conditions in order '
                'until one fails, and the group is removed on the tick all hold. last_value is the manager\'s own last result for that condition '
                '(1 = held; an either-or branch counts when above 0); conditions it did not reach on its last tick keep an older value or none.'}
            try:
                groups=[]
                for position,group in enumerate(self.reward.check_list[0]):
                    rows=[explain(c) for c in group];first=next((r for r in rows if not met(r)),None)
                    groups.append({'position':position,'being_checked':position==0,'conditions':rows,
                        'first_condition_not_met':(first.get('condition') or first) if (first is not None and position==0) else None})
                out['sequential_groups']=groups
            except Exception as exc:out['sequential_groups_error']=repr(exc)[:160]
            try:out['triggered']=[{'when':[explain(c) for c in entry[0]],'then':[explain(c) for c in entry[1]],'mode':str(entry[2])} for entry in self.reward.trigger_check_list[0]]
            except Exception as exc:out['triggered_error']=repr(exc)[:160]
            try:out['at_the_end']=[[explain(c) for c in group] for group in self.reward.final_check_list[0]]
            except Exception as exc:out['at_the_end_error']=repr(exc)[:160]
            try:out['counters']=[{'conditions':[explain(c) for c in q[0]],'allowed':q[1],'counted':q[2]} for q in self.reward.query_list[0]]
            except Exception as exc:out['counters_error']=repr(exc)[:160]
            # v0.4.43 (Codex review 2026-11-17, R05): counters registered with trigger_query (pour_by_language, fold_clothes,
            # fold_clothes_random) were not written. A reader then saw no counter at all and reported "counters satisfied,
            # only the arms are not home" although the manager gave reward 0 for a triggered counter off its number.
            # An entry of trigger_query_list is (when, conditions, mode, previous state, allowed, counted).
            try:out['triggered_counters']=[{'when':[explain(c) for c in q[0]],'conditions':[explain(c) for c in q[1]],'mode':str(q[2]),'allowed':q[4],'counted':q[5]} for q in self.reward.trigger_query_list[0]]
            except Exception as exc:out['triggered_counters_error']=repr(exc)[:160]
            return out
        try:
            # The original conditions were registered once at reset and are evaluated (and removed when met) on every native
            # tick. They must NOT be registered again here: until v0.4.1 this method called env.run_reward() first, which appended a
            # fresh unmet group, so original_reward read 0.0 for every run regardless of what happened (found 2026-11-11).
            pending['before_final_check']=remaining()
            reward=[float(x) for x in self.reward.get_reward(final_check=True)]
            pending['after_final_check']=remaining()
            try:pending['explained']=explained()
            except Exception as exc:pending['explained']={'error':repr(exc)[:160]}
            try:
                score=self.reward.get_score(reward)
                native_score=[float(x) if x is not None else None for x in score]
            except Exception as exc:native_score={'unavailable':repr(exc)[:160]}
        except Exception as exc:error=repr(exc)
        try:sentence=self.without_arms_home()
        except Exception as exc:sentence={'held':None,'not_known_because':['could not be evaluated: '+repr(exc)[:160]]}
        limit=getattr(self.session,'original_native_step_limit',None)
        within,basis=within_original_limit(limit,self.steps,self.at_original_limit,bool(reward and reward[0]>=1.0),applied_limit(self.env))
        value={'task':self.session.config['task'],'online_private_reward_steps':self.steps,'online_reward_reads_blocked':self.blocked,
            'evaluation_phase':'after all model/execution activity','original_reward':reward,
            'original_final_task_condition':bool(reward and reward[0]>=1.0),'error':error,
            'original_conditions_still_unmet':pending,
            'task_sentence_readout':sentence,
            # v0.4.8: tasks that register no process score always returned 0.0 here, which read like a failure.
            'original_native_score':native_score if self.score_defined is not False else None,
            'original_native_score_defined':self.score_defined,
            'first_tick_all_condition_groups_met':self.first_met_tick,
            'original_tick_limit':limit,
            'met_within_original_tick_limit':within,'met_within_original_tick_limit_basis':basis,
            'state_at_original_tick_limit':self.at_original_limit,'private_steps_at_end':self.steps,'applied_tick_limit':applied_limit(self.env),
            'environment_success_flag':bool(self.env.success[0]) if hasattr(self.env,'success') else None,
            'evaluator_readout':'v0.4.2: conditions are not re-registered before the final read; v0.4.8: first-met tick and original limit recorded; '
                'v0.4.21: the first-met tick counts ordinary and triggered condition groups (final-check groups are read only at the end); '
                'v0.4.22: original_conditions_still_unmet.explained lists every remaining condition with the manager\'s own last result '
                '(v0.4.43: also the counters registered with trigger_query, as triggered_counters). '
                'v0.4.23: first_tick_all_condition_groups_met is the first tick with no sequential or triggered group left; counters and '
                'end-only conditions are not part of it. met_within_original_tick_limit is decided from the manager\'s state on the tick '
                'the original limit was reached (state_at_original_tick_limit) and is null when that state cannot decide it; '
                'explained keeps one row per registered condition. '
                'environment_success_flag is the simulator\'s "not failed" flag, not task success: read original_final_task_condition. '
                'v0.4.44: task_sentence_readout is the host\'s second reading, the original conditions without all_robot_back_to_origin '
                'on the final state; it is reported beside the original result and never replaces it',
            'scoring':'original RoboDojo reward manager; transitions recorded privately every tick, read once at the end',
            'not_official_benchmark':True}
        task = self.session.config['task']
        physical_modules = {
            'hang_mugs': 'mug_evaluation', 'hang_mugs_random': 'mug_evaluation',
            'insert_tubes': 'tube_evaluation', 'pour_liquid_into_cup': 'liquid_evaluation',
            'play_stacking_toy': 'stacking_toy_evaluation', 'fill_pen_holder': 'pen_holder_evaluation',
            'classify_objects': 'classify_evaluation',
            'stack_blocks': 'stack_evaluation', 'stack_bowls': 'stack_evaluation',
        }
        if task in physical_modules:
            try:
                from importlib import import_module
                evaluate = import_module(physical_modules[task]).evaluate
                value['physical_task_readout'] = evaluate(self.session)
            except Exception as exc:
                value['physical_task_readout'] = {'available': False, 'error': repr(exc)}
        if task == 'pour_liquid_into_cup':
            independent = value.get('physical_task_readout', {})
            source = independent.get('particle_input', {'available': False, 'code': 'particle_input_not_verified'})
            value['original_particle_input'] = source
            value['original_particle_dependent_score_usable'] = bool(source['available'])
            value['usable_particle_dependent_reward'] = value['original_reward'] if source['available'] else None
        private_marker.tag(value,'offline_evaluation');save(self.session.output_root/'private-offline-evaluation.json',value)
        return value
