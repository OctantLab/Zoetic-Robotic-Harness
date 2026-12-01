"""Single-seed task coordinator. Host diagnostics and public policy stay separate."""
from pathlib import Path
import argparse
import concurrent.futures
import json
import os
import sys
import time
import traceback
from formal_io import ROOT,HERE,save,Publisher
sys.path[:0]=[str(ROOT/'work'),str(ROOT/'work/ora-b601-pickup'),str(ROOT/'ORA')]
from isaac_storage import require_data_path


def record_task_instruction(run,session,instruction,report):
    receipt={'task':session.config['task'],'instruction':instruction,'source':'original RoboDojo obs_manager.instruction'}
    definition=getattr(session,'task_definition',None)
    if definition is not None:
        if instruction!=definition['instruction']:
            raise RuntimeError('task instruction readback differs from the active task definition')
        receipt.update(source='harness four-placement task definition via RoboDojo obs_manager.instruction',
                       task_definition_id=definition['variant'],effective_task_sha256=definition['effective_task_sha256'])
        report['task_definition']=dict(definition)
    save(run/'task-instruction.json',receipt)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--mode',choices=('mechanism','smoke','formal','cloth_bench','v2check','acceptance','calibration'),required=True);args=parser.parse_args()
    run=require_data_path(args.run)
    import faulthandler
    faulthandler.enable(all_threads=True)
    from bootstrap import bind_process_paths
    save(run/'process-paths.json',bind_process_paths(run/'runtime'))
    denied=[]
    def audit(event,values):
        if event=='import' and str(values[0]).startswith(('sam3','contact_graspnet')):
            denied.append({'event':event,'module':str(values[0])});raise RuntimeError('forbidden model import')
        if event=='socket.connect' and isinstance(values[1],tuple) and len(values[1])>1 and values[1][1] in (8114,8115):
            denied.append({'event':event,'port':values[1][1]});raise RuntimeError('forbidden perception service')
        if event=='open' and str(values[0]).lower().endswith(('.pt','.pth','.ckpt','.safetensors')) and any(x in str(values[0]).lower() for x in ('sam3','contact_graspnet')):
            denied.append({'event':event});raise RuntimeError('forbidden model checkpoint')
    sys.addaudithook(audit)
    from formal_cli import fingerprint,policy_call,tool_entry
    robot_id=json.loads((run/'config.json').read_text()).get('robot')
    initial_fingerprint=fingerprint(robot_id);save(run/'source-fingerprint.json',initial_fingerprint)
    import budget;budget.bind(run)
    import prompt_mode;prompt_mode.configure(json.loads((run/'config.json').read_text()))   # before any tool or manual text is built
    import backend_isaac;backend_isaac.prepare_process(run)   # start-gate cache in this run's folder (T2: in the backend)
    import private_marker
    if json.loads((run/'config.json').read_text()).get('private_marker_test'):private_marker.enable(run)
    from adapter import make_session
    from formal_execution import ActionChannel,Recorder
    from formal_tools import TaskTools
    egg_audit=None;session=None;recorder=None;guard=None;_host_backend=None;calls=[];asked=[];code=1;report={'mode':args.mode,'passed':False}
    closing={}   # v0.4.35 (Codex review R02): the timing and progress fields of a model run, also written when it ends on an error
    try:
        session=make_session(json.loads((run/'config.json').read_text()),run);session.start()
        # T2 backend, forwarding only; attached before any harness object exists (steps 2-3 read time/budget/robot state through it). Host face stays here.
        import backend_isaac;_policy_backend,_host_backend=backend_isaac.attach(session,run,args.mode)
        guard=None if session.config.get("egg_events_only") else _host_backend.start_scoring();recorder=Recorder(run,session,_host_backend)
        from common_task_archive import capture_scene
        capture_scene(run,session)
        if session.config.get('egg_events_only'):
            from egg_event_archive import prepare
            try:
                prepare(run, session)
            except Exception:
                save(run/'private-egg-events/setup-error.json', {'error': traceback.format_exc()})
        elif session.config.get('task') == 'fill_egg_holder' and robot_id == 'b601' and session.config.get('contact_diagnostics', True):
            try:
                from egg_audit import LiveEggAudit
                egg_audit = LiveEggAudit(run, session, _host_backend, lambda: recorder.active)
                recorder.egg_audit = egg_audit
            except Exception:
                save(run/'private-egg-audit-error.json', {'stage':'setup', 'error':traceback.format_exc()})
        channel=ActionChannel(run,session);channel.capture=recorder
        # v0.4 host-side motion options. Robot-only; the table plane comes from workstation.py (scene only in a truth run).
        _cfg=session.config;_motion={'line_motion':None}
        _original_limit=int(session.backend.budget().ticks_allowed);session.original_native_step_limit=_original_limit;_scale=float(_cfg.get('native_step_limit_scale',1.0))
        # v0.4.22 (user 2026-11-13): the task time limit is a switch. 'robodojo' keeps the task's original tick budget (it was
        # set for policies that output one action per tick), a number of seconds replaces it, 'none' removes it.
        import limits as _limits;_budget=_limits.resolve(_cfg,_original_limit)
        if _budget['applied_ticks']!=_original_limit:
            # The session keeps its own copies of the limit (native ticks and physics steps); all three must move together.
            # v0.4.0 scaled only environment.step_lim and episodes still ended at the original tick count.
            _host_backend.set_episode_ticks(int(_budget['applied_ticks']))
        _motion['native_step_limit']={'original':_original_limit,'scale':_scale,**_host_backend.episode_limits(),
            'deviation_from_original_episode_length':_budget['deviation_from_original_episode_length'],'rule':_budget['rule']}
        _motion['limits_in_force']=_limits.table(session)
        if _cfg.get('line_motion'):
            import line_motion,robot_profile as _rp
            _p=_rp.load(_cfg.get('robot') or 'b601')
            _motion['line_motion']=line_motion.install(session,{'approach_axis':_p.get('approach_axis_local',[1,0,0]),
                'symmetric_jaw':bool((_p.get('line_motion_options') or {}).get('symmetric_jaw',True))})
        save(run/'motion-options.json',_motion)
        import formal_io
        formal_io.MISSION=session.backend.task_instruction()
        formal_io.ROBOT=session.config.get('robot') or 'b601'
        record_task_instruction(run,session,formal_io.MISSION,report)
        publisher=Publisher(run,session);publisher.publish()
        from task_instruments import TASKS, ButtonTravel, bind_observation, capture_scene as capture_task_scene
        if session.config.get("task") in TASKS:
            import omni.usd
            from egg_pose_audit import _fixed_basket
            from tube_evaluation import visible_mesh
            task = session.config["task"]
            if task == "press_by_number":
                recorder.button_travel = ButtonTravel(session.environment.scene_manager.layout_manager)
            capture_task_scene(run, session.environment, task, session.backend.physics_step,
                               omni.usd.get_context().get_stage(), visible_mesh, _fixed_basket,
                               session.robots, buttons=getattr(recorder, "button_travel", None),
                               marker=private_marker.tag)
            packet = publisher.current
            bind_observation(run, round(packet["simulation_seconds"] / .004), packet["observation_id"], packet)
        # v0.4.9 (E1): table plane estimated from the first published head depth image; host record, used for the dip
        # rule only when the run asked for it (--table-plane depth_estimate) and is not a truth run.
        import workstation as _ws
        save(run/'table-plane-estimate.json',_ws.apply_estimate(session,publisher.public/'observations'/publisher.current['observation_id']/'head'))
        os.chdir(ROOT/'ORA')
        tools=private_marker.wrap(TaskTools(run,publisher,session,channel))
        if args.mode=='cloth_bench':
            from cloth_bench import run_bench
            cfg=json.loads((run/'config.json').read_text())
            report.update(bench=run_bench(run,session,publisher,tools,channel,recorder,cfg['bench_gripper_effort_N'],cfg.get('bench_trials')),passed=True)
        elif args.mode=='calibration':
            from calibration_bench import run_calibration
            cfg=json.loads((run/'config.json').read_text())
            result=run_calibration(run,session,publisher,tools,channel,recorder,cfg)
            import calibration_bench as _cb;report.update(calibration_plans=cfg['calibration_plans'],**_cb.outcome(cfg['calibration_plans'],result),meta=result.get('_meta'))   # v0.4.32 (Codex review F07): was passed=True whatever happened
        elif args.mode in ('v2check','acceptance'):
            from acceptance_checks import scenario
            checks=scenario(run,session,publisher,tools,channel,recorder)
            report.update(checks=checks,passed=all(v.get('passed') is True for v in checks.values()))
        elif args.mode=='mechanism':
            from mechanism_checks import run_checks
            checks=run_checks(run,session,publisher,tools,channel,recorder)
            required=('disabled_tools','fresh_observe','public_numeric_tools','artifact_boundaries','decision_step_90s',
                'cancelled_close_and_idempotency','public_motion_tool','stale_action','physical_probe_admission','physical_approach',
                'physical_grasp_carry','physical_release_retreat','home_after_mechanism')
            report.update(checks=checks,passed=all(checks.get(x,{}).get('passed') is True for x in required))
        else:
            started=time.monotonic();feedback=[];reason='model_call_budget';waits=[];executed=[];tool_checks=[];digest=[]
            BUDGET_S=int(session.config.get('policy_time_limit_s') or 10**9)   # None with --run-all-rounds (v0.4.37): no thinking-time limit
            ALL_ROUNDS=bool(session.config.get('run_all_rounds'))
            #      # --policy-time-limit-s (v0.4.24)
            # Policy time (round_rules.PolicyClock). v0.4.29 (user 2026-11-15): by default only the model's own time counts;
            # --policy-time-counts wall keeps the rule of v0.4.24-v0.4.28 (tool execution counted too).
            import round_rules
            clock=round_rules.PolicyClock(session.config.get('policy_time_counts','model'),budget.credited,reply_credited=budget.credited_reply,scope=budget.scope);elapsed=clock.elapsed
            closing['timing']=lambda:dict(elapsed_wall_s=time.monotonic()-started,elapsed_policy_s=elapsed(),budget_credit_s=budget.credited(),
                budget_credit_reply_s=budget.credited_reply(),budget_wait_uncredited_s=budget.uncredited(),
                elapsed_model_s=clock.model_s,policy_time_counts=clock.counts,policy_seconds_allowed=BUDGET_S,
                policy_time_told=bool(session.config.get('tell_policy_time')))
            closing['progress']=lambda:dict(idle_waits=waits,tools_executed=executed,tool_checks=tool_checks,task_success_not_inferred_from_model_declaration=True)
            closing['open_wait']=clock.close_open_wait
            guard_obj=getattr(tools,'composite',None) or getattr(tools,'primitives',None)
            composite=guard_obj
            def progress(state,turn):
                save(run/'trial-status.json',{'state':state,'round':turn,'elapsed_wall_s':time.monotonic()-started,
                    'elapsed_policy_s':elapsed(),'elapsed_model_s':clock.model_s,'policy_time_counts':clock.counts,
                    'model_calls':len(calls),'tools_executed':len(executed)})
            import memory_modes
            conversation=memory_modes.Conversation(run) if memory_modes.switches(session.config)[memory_modes.SINGLE] else None
            tool_lineage={}
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                for turn in range(40):
                    tools.collection_round = turn
                    if elapsed()>=BUDGET_S:reason='new_call_time_budget';break
                    if session.is_terminal:
                        reason='native_action_budget_exhausted' if session.abort_reason=='native_action_budget_exhausted' else 'runtime_fault'
                        break
                    before=session.backend.physics_step();captures=recorder.count
                    episode=session.backend.budget()
                    # v0.4.31: the thinking time is not shown to the model unless --tell-policy-time (round_rules.run_status)
                    context={'run_status':round_rules.run_status(turn,episode,clock,BUDGET_S,bool(session.config.get('tell_policy_time'))),
                        'earlier_rounds':digest}
                    clock.asked();asked.append(turn)   # v0.4.32 (Codex review F05): started, whether or not a reply comes back
                    future=pool.submit(policy_call,run,publisher,tools,turn,feedback,args.mode=='smoke',context,conversation)
                    progress('waiting_for_cli',turn)
                    _headless=bool(session.config.get('headless',True))
                    while not future.done():
                        if not _headless:session.backend.idle_pump(None)
                        time.sleep(.05)
                    response=future.result();calls.append(response['message'])
                    waited,own=clock.answered()
                    waits.append({'round':turn,'physics_delta':session.backend.physics_step()-before,'periodic_frames':recorder.count-captures,
                        'reply_wait_s':round(waited,2),'model_s':round(own,2)})
                    if session.backend.physics_step()!=before:raise RuntimeError('idle model wait advanced physics')
                    output=response['output'];feedback=[];rejected=False
                    # v0.4.7: a provider without enforced output schema (DeepSeek) can return a reply that is not the required
                    # JSON object. That used to end the run with KeyError('tool_calls'); now no tool runs this round and the
                    # model is told what was wrong so it can send the reply again.
                    if not(isinstance(output,dict) and isinstance(output.get('report'),dict) and isinstance(output.get('tool_calls'),list)):
                        text=str(output.get('text','') if isinstance(output,dict) else output);where=0
                        try:json.loads(text);why='the reply is JSON but has no report object and tool_calls list'
                        except ValueError as exc:why='the reply is not valid JSON: '+str(exc);where=getattr(exc,'pos',0)
                        save(run/'private-tool-errors'/f'{turn:03d}-reply.json',{'error':why,'reply_chars':len(text)})
                        feedback=[{'name':'reply_format','arguments':{},'result':{'success':False,'code':'reply_not_valid_json','error':why,
                            'near':text[max(0,where-160):where+160],'physics_advanced':False,
                            'note':'None of the tool calls of that round was run. Send the round again as one valid JSON object. '
                                   'A tool call\'s arguments field is a JSON string inside JSON: escape its quotes exactly once more, '
                                   'or keep long programs short and use single-quoted Python strings inside them.'}}]
                        tool_checks.append({'name':'reply_format','returned':False,'error_code':'reply_not_valid_json'})
                        output={'report':{'judgement':'(reply rejected by the host: not valid JSON)','next_action':'send the round again'},'tool_calls':[]}
                        rejected=True
                    # The rule forbids *starting* a call after the budget; a call that was already in flight
                    # still has its tool calls executed (v0.2 discarded them, losing final release/home/finish).
                    late=elapsed()>=BUDGET_S
                    # v0.4.29: no further round can start after this one (time limit reached during the reply, or the last round).
                    last_round=late or turn==39
                    if composite is not None:composite.interrupt_round=None
                    round_lineage=[]
                    for tool_call in output['tool_calls']:
                        call_index=len(feedback)
                        name,arguments,problem=tool_entry(tool_call)
                        if problem:
                            value={'success':False,'error':'tool_call_malformed','code':'tool_call_malformed','detail':problem,'physics_advanced':False,
                                   'note':'this item was not run; the other tool calls of the round were handled normally'}
                            feedback.append({'name':name,'arguments':arguments,'result':value})
                            tool_checks.append({'name':name,'returned':False,'error_code':'tool_call_malformed'})
                            continue
                        tick_before=session.backend.physics_step()
                        # Calls written after one that did not finish as asked (round_rules.skip_reason; v0.4.29: observe is
                        # still run, finish_episode is held back unless no further round can start).
                        why=round_rules.skip_reason(name,composite.interrupt_round if composite is not None else None,last_round or elapsed()>=BUDGET_S or session.is_terminal)   # v0.4.32 (F09): the time is read again
                        if why:
                            value={'skipped':True,'reason':why,'physics_advanced':False}
                            feedback.append({'name':name,'arguments':arguments,'result':value});tool_checks.append({'name':name,'returned':False,'skipped':True})
                            continue
                        tools.last_issued_action_ids=[]
                        try:
                            # Malformed model JSON is a refused call, not a run fault.
                            arguments=json.loads(arguments)
                            value=tools.invoke(name,arguments)
                            tool_checks.append({'name':name,'returned':True,'success':value.get('success') is not False,
                                                'execution_status':round_rules.execution_status(value)})
                        except Exception as exc:
                            delta=session.backend.physics_step()-tick_before
                            save(run/'private-tool-errors'/f'{turn:03d}-{len(feedback):02d}.json',{'name':name,'error':repr(exc),'physics_delta':delta})
                            tool_checks.append({'name':name,'returned':False,'error_code':getattr(exc,'code',type(exc).__name__),
                                                'physics_delta':delta})
                            value={'success':False,'error':'tool_refused; check published schema, approved paths and current observation',
                                   'code':str(getattr(exc,'code','tool_refused')),'field':str(getattr(exc,'field','')),
                                   'physics_advanced':bool(delta),
                                   **({'note':'the tool failed after physics advanced'+prompt_mode.guide('; observe before continuing')} if delta else {})}
                        round_lineage.append({'index':call_index,'name':name,
                            'issued_action_ids':list(getattr(tools,'last_issued_action_ids',())),
                            'program_id':value.get('program_id') if isinstance(value,dict) else None})
                        feedback.append({'name':name,'arguments':arguments,'result':value});executed.append(name)
                    tool_lineage[str(turn)]=round_lineage
                    save(run/'private-tool-lineage.json',tool_lineage)
                    publisher.history({'round':turn,'report':output['report'],'tool_results':feedback})
                    # v0.4.3: a short digest of every finished round goes into the next prompts (models that never opened /history
                    # repeated the same queries for 26-39 rounds in the v0.4.1 batch).
                    import program_tools as _pt
                    digest.append({'round':turn,'judgement':str(output['report'].get('judgement',''))[:220],
                        'next_action':str(output['report'].get('next_action',''))[:220],
                        'tools':[_pt._brief(f['name'],f['result']) for f in feedback][:12]})
                    save(run/'token-usage.json',calls)
                    recorder.flush()
                    progress('round_done',turn)
                    if (tools.control/'policy-finish.json').exists():reason='policy_declaration';break
                    if late:reason='budget_after_inflight_call';break
                    if not output['tool_calls'] and not rejected and not ALL_ROUNDS:reason='model_stopped';break
            report.update(closing['timing']())
            report.update(model_calls=len(calls),termination=reason,idle_waits=waits,tools_executed=executed,
                passed=(args.mode=='formal' and bool(calls) and reason in ('policy_declaration','model_stopped','model_call_budget','new_call_time_budget','budget_after_inflight_call','native_action_budget_exhausted')) or
                (args.mode=='smoke' and all(round_rules.smoke_checks(tool_checks,(tools.control/'policy-finish.json').exists(),reason).values())),
                task_success_not_inferred_from_model_declaration=True)
            # v0.4.46 (Codex review item 04): the self-test is decided on what each required tool actually returned
            if args.mode=='smoke':report['smoke_checks']=round_rules.smoke_checks(tool_checks,(tools.control/'policy-finish.json').exists(),reason)
            report['tool_checks']=tool_checks
            if args.mode=='smoke' and tools.models_enabled:
                successful={v['name'] for v in tool_checks if v.get('returned') and v.get('success')}
                report['model_tools_passed']=all(n in successful for n in ('vision_ground','vision_segment','grasp_plan'))
                report['stale_grasp_refused']=any(v['name']=='grasp_execute' and not v.get('returned') and v.get('physics_delta')==0
                    and 'stale' in str(v.get('error_code','')).lower() for v in tool_checks)
                skill_receipts=[json.loads(p.read_text()) for p in (run/'private-skill-receipts').glob('*.json')]
                report['skill_execution_validated']=any(s.get('dispatched_stage_actions',0)>0 and s.get('status') in ('completed','aborted','stopped') for s in skill_receipts)
                report['passed']=report['passed'] and report['model_tools_passed'] and report['stale_grasp_refused'] and report['skill_execution_validated']
        recorder.flush()  # the scorer reads the final object/hand samples from the active gzip writer
        report['offline_evaluation']=guard.finish() if guard is not None else {}
        report['source_unchanged']=fingerprint(robot_id)==initial_fingerprint
        report['passed']=report['passed'] and report['source_unchanged'] and not denied
        # v0.4.20: "passed" is about this harness run (it started, the model was called, the stop reason is an expected one,
        # sources unchanged); it says nothing about the task. The same value is stored under a name that says so.
        report['harness_checks_passed']=report['passed']
        report['passed_means']='harness run checks only (started, model called, expected stop reason, sources unchanged); NOT task success - the task outcome is in offline_evaluation'
        code=0 if report['passed'] else 2
    except BaseException:
        report['error']=traceback.format_exc();print(report['error'],flush=True)
        # A crash must not lose the original evaluation of whatever was achieved (v0.2 lost ~30 runs' results).
        if guard is not None and not guard.closed:
            try:
                if recorder:recorder.flush()
                report['offline_evaluation']=dict(guard.finish(),after_run_error=True)
            except BaseException:report['offline_evaluation_error']=traceback.format_exc()
        report.setdefault('termination','run_error')
        # v0.4.35 (Codex review R02): until v0.4.34 the timing, the tool list and the source check were written on the normal
        # path only, so an interrupted task run (formal-04027fb9, round 37) had no elapsed_* field in its report. The wait of
        # a call that never returned is closed first and counted; each part is guarded so that none can hide the error above.
        for part in ('open_wait','timing','progress'):
            if part not in closing:continue
            try:
                value=closing[part]()
                if part=='open_wait':
                    if value is not None:report['call_without_reply_wait_s']={'waited':value[0],'model_own':value[1]}
                else:report.update(value)
            except BaseException:report.setdefault('fields_after_run_error_incomplete',[]).append(part)
        try:report['source_unchanged']=fingerprint(robot_id)==initial_fingerprint
        except BaseException:report['source_unchanged']=None
        # v0.4.50 (Codex review of v0.4.49, item 05): passed set by the run before the error (for example by the closing
        # check before the offline evaluation failed to save) is cleared here; a run_error run is never written as passed.
        report['passed']=False;report['harness_checks_passed']=False
        report['passed_means']='harness run checks only (started, model called, expected stop reason, sources unchanged); NOT task success - the task outcome is in offline_evaluation'
    finally:
        if recorder:recorder.close()
        if session:
            try:
                final_clock = session.backend.clock()
                report['final_source_clock'] = {'physics_step': final_clock.physics_step,
                                                'simulation_seconds': final_clock.backend_s}
            except (AttributeError, RuntimeError, ValueError):
                report['final_source_clock'] = None
            diagnostics_flushed = True
            egg_status = 'setup_failed' if (run/'private-egg-audit-error.json').is_file() else 'not_requested'
            try:
                import backend_isaac as _bi;(_host_backend or _bi.IsaacHostPrivate(session)).close_diagnostics()
            except BaseException:
                diagnostics_flushed = False
                report['passed'] = False
                report['diagnostics_close_error'] = traceback.format_exc()[-1500:]
                traceback.print_exc()
            if session.config.get('egg_events_only'):
                from egg_event_archive import finish
                finish(run, session.config)
            if egg_audit:
                try:
                    egg_audit.publish(final=True)
                    egg_status = 'published'
                except Exception:
                    egg_status = 'failed'
                    report['passed'] = False
                    save(run/'private-egg-audit-error.json', {'stage':'final', 'error':traceback.format_exc()})
            if (run/'private-common-physics/metadata.json').is_file():
                from common_task_archive import evaluate_run
                common_result=evaluate_run(run)
                private_marker.tag(common_result,'common_physics_result')
                save(run/'private-common-physics/audit.json',common_result)
        if private_marker.STATE['marker']:
            # v0.4.46 (Codex review item 05): a scan that raises counts as not passed
            try:report['private_marker_test']=private_marker.scan(run)
            except BaseException:report['private_marker_test']={'passed':False,'error':traceback.format_exc()[-1500:]}
            try:save(run/'private-marker-scan.json',report['private_marker_test'])
            except Exception:pass
            if not report['private_marker_test'].get('passed'):report['passed']=False
        # v0.4.46 (Codex review 2026-11-17, item 05): harness_checks_passed and the exit code were fixed before the closing
        # checks above. A failed private-marker check then set passed false while harness_checks_passed stayed true and the
        # process left with 0. Both pass fields and the exit code are settled here, after every closing check.
        # v0.4.50 (item 05): only a run that reached the end of the try (code 0) without an error can be written as passed.
        if code!=0 or report.get('error'):report['passed']=False
        report['passed']=bool(report.get('passed'));report['harness_checks_passed']=report['passed']
        if not report['passed'] and code==0:code=2
        cfg_now=json.loads((run/'config.json').read_text())
        report.update(fingerprint=initial_fingerprint,fingerprint_scope={'format':2,'robot':robot_id or 'all','files':len(initial_fingerprint)},model_calls=len(calls),model_calls_started=len(asked),forbidden_operations=denied,
                      raw_evidence_retained=True,formal_benchmark=False,
                      harness_release=cfg_now.get('harness_release'),harness_commit=cfg_now.get('harness_commit'),
                      robot=cfg_now.get('robot'),toolset=cfg_now.get('toolset'),protocol_notes=cfg_now.get('protocol_notes'),
                      admission_waived=(run/'admission-waiver.json').exists())
        save(run/({'mechanism':'mechanism','cloth_bench':'cloth-bench','v2check':'acceptance','acceptance':'acceptance','calibration':'calibration'}.get(args.mode,'trial')+'-report.json'),report)
        print('RESULT',json.dumps({k:v for k,v in report.items() if k not in ('fingerprint','fingerprint_scope','checks','offline_evaluation')})[:2200],flush=True)
        # v0.4.32 (Codex review F05): the two summaries below are written for every task run in which a model call was
        # started. Until v0.4.31 they were skipped when no call had returned (first call failed), which left such a run
        # with raw audit files and no entry saying what was attempted and what is missing.
        attempts={'model_calls_started':len(asked),'model_calls_returned':len(calls),'rounds_started':list(asked),
                  'round_without_reply':asked[-1] if len(asked)>len(calls) else None,'termination':report.get('termination'),
                  'run_error':bool(report.get('error'))}
        if asked:
            try:save(run/'model-attempts.json',attempts)
            except Exception:pass
        if calls or asked:
            # Per-round ledger of a model run (host file under ledger/; reads the records only). A failure here never changes the run's result.
            try:
                try:
                    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'));import run_ledger
                    _ledger=run_ledger.build(run);save(run/'ledger-status.json',{'built':True,'checks':_ledger['checks'],'totals':_ledger['totals'],**attempts})
                except Exception:save(run/'ledger-status.json',{'built':False,'error':traceback.format_exc()[-1500:],**attempts})
            except Exception:pass
            # Experience records of this task run (v0.4.27; one per round in eight parts, host file under experience-records/, not in
            # the model's sandbox). Reads this run's own non-private records only. A failure here never changes the run's result.
            if cfg_now.get('experience_records',True):
                try:
                    try:
                        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'));import experience_records
                        save(run/'experience-records-status.json',dict(experience_records.write(run,run/'experience-records'),built=True,**attempts))
                    except Exception:save(run/'experience-records-status.json',{'built':False,'error':traceback.format_exc()[-1500:],**attempts})
                except Exception:pass
        if session:
            # Kit/omni.syntheticdata.plugin can deadlock the C++ GIL on session.close(); exit via os._exit(code) after
            # all recorder/diagnostics/ledger/experience records are flushed above.
            save(run/'shutdown-status.json',{'state':'process_exit_fast_teardown','seconds':0,
                'evidence_flushed':diagnostics_flushed and egg_status in ('published','not_requested'),
                'egg_audit_status':egg_status,'egg_processes':getattr(egg_audit,'shutdown',None),'experiment_completed_before_teardown':not report.get('error'),
                'termination':report.get('termination')})
    return code


if __name__=='__main__':
    code=main();sys.stdout.flush();sys.stderr.flush();os._exit(code)
