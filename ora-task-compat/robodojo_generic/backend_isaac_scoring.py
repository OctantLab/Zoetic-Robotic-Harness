"""Original task scoring of the Isaac Sim / RoboDojo backend, host private (T2 step 7).

The class below is the one that lived in formal_execution.py until v0.4.18, moved here without a change (a test pins its
text). It belongs to the simulator backend: it wraps the RoboDojo reward manager and the session's receipt writer. The
coordinator reaches it only through ``IsaacHostPrivate.start_scoring()``; it is never passed to the tool layer.
"""
import private_marker
from formal_io import save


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
            return out
        def deny(*a,**k):
            self.blocked+=1
            raise RuntimeError('private evaluator unavailable during online execution')
        self.reward.step=private_step;self.reward.get_reward=deny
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
        try:
            # The original conditions were registered once at reset and are evaluated (and removed when met) on every native
            # tick. They must NOT be registered again here: until v0.4.1 this method called env.run_reward() first, which appended a
            # fresh unmet group, so original_reward read 0.0 for every run regardless of what happened (found 2026-11-11).
            pending['before_final_check']=remaining()
            reward=[float(x) for x in self.reward.get_reward(final_check=True)]
            pending['after_final_check']=remaining()
            try:
                score=self.reward.get_score(reward)
                native_score=[float(x) if x is not None else None for x in score]
            except Exception as exc:native_score={'unavailable':repr(exc)[:160]}
        except Exception as exc:error=repr(exc)
        limit=getattr(self.session,'original_native_step_limit',None)
        value={'task':self.session.config['task'],'online_private_reward_steps':self.steps,'online_reward_reads_blocked':self.blocked,
            'evaluation_phase':'after all model/execution activity','original_reward':reward,
            'original_final_task_condition':bool(reward and reward[0]>=1.0),'error':error,
            'original_conditions_still_unmet':pending,
            # v0.4.8: tasks that register no process score always returned 0.0 here, which read like a failure.
            'original_native_score':native_score if self.score_defined is not False else None,
            'original_native_score_defined':self.score_defined,
            'first_tick_all_condition_groups_met':self.first_met_tick,
            'original_tick_limit':limit,
            'met_within_original_tick_limit':(self.first_met_tick<=limit) if (self.first_met_tick and limit) else (False if limit and reward and reward[0]<1.0 else None),
            'environment_success_flag':bool(self.env.success[0]) if hasattr(self.env,'success') else None,
            'evaluator_readout':'v0.4.2: conditions are not re-registered before the final read; v0.4.8: first-met tick and original limit recorded; '
                'v0.4.21: the first-met tick counts ordinary and triggered condition groups (final-check groups are read only at the end)',
            'scoring':'original RoboDojo reward manager; transitions recorded privately every tick, read once at the end',
            'not_official_benchmark':True}
        private_marker.tag(value,'offline_evaluation');save(self.session.output_root/'private-offline-evaluation.json',value)
        return value
