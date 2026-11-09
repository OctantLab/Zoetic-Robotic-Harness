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


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--mode',choices=('mechanism','smoke','formal'),required=True);args=parser.parse_args()
    run=require_data_path(args.run)
    import faulthandler
    faulthandler.enable(all_threads=True)
    from bootstrap import bind_process_paths
    save(run/'process-paths.json',bind_process_paths(run/'runtime'))
    denied=[]
    from formal_cli import fingerprint,policy_call
    initial_fingerprint=fingerprint();save(run/'source-fingerprint.json',initial_fingerprint)
    from ora.environment.backends.robodojo import start_gate
    cache=run/'runtime/cache/start-gate';cache.mkdir(parents=True,exist_ok=True);start_gate.root=lambda:cache
    from adapter import make_session
    from formal_execution import ActionChannel,Recorder,OfflineEvaluation
    from formal_tools import TaskTools
    session=None;recorder=None;contact=None;guard=None;calls=[];code=1;report={'mode':args.mode,'passed':False}
    try:
        session=make_session(json.loads((run/'config.json').read_text()),run);session.start()
        guard=OfflineEvaluation(session);recorder=Recorder(run,session)
        from contact_audit import ContactAudit
        contact=ContactAudit(session,run)
        from observed_clearance import install as install_clearance
        install_clearance(session,run)
        channel=ActionChannel(run,session);channel.capture=recorder
        publisher=Publisher(run,session);publisher.publish()
        os.chdir(ROOT/'ORA')
        tools=TaskTools(run,publisher,session,channel)
        if args.mode=='mechanism':
            from mechanism_checks import run_checks
            checks=run_checks(run,session,publisher,tools,channel,recorder,contact)
            required=('public_arrival_contract','fresh_observe','public_numeric_tools','private_evaluator_disabled','decision_step',
                'cancelled_close_and_idempotency','strict_convergence','stale_action','low_path',
                'positive_contacts','isolated_services','action_terminal_audit')
            report.update(checks=checks,passed=all(checks.get(x,{}).get('passed') is True for x in required))
        else:
            started=time.monotonic();feedback=[];reason='model_call_budget';waits=[];executed=[]
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                for turn in range(40):
                    if time.monotonic()-started>=3600:reason='new_call_time_budget';break
                    if session.is_terminal:
                        reason='native_action_budget_exhausted' if session.abort_reason=='native_action_budget_exhausted' else 'runtime_fault'
                        break
                    before=session._clock();captures=recorder.count
                    future=pool.submit(policy_call,run,publisher,tools,turn,feedback,args.mode=='smoke')
                    save(run/'trial-status.json',{'state':'waiting_for_cli','round':turn,'elapsed':time.monotonic()-started})
                    while not future.done():session.environment.render();time.sleep(.05)
                    response=future.result();calls.append(response['message'])
                    waits.append({'round':turn,'physics_delta':session._clock()-before,'periodic_frames':recorder.count-captures})
                    if session._clock()!=before:raise RuntimeError('idle model wait advanced physics')
                    output=response['output'];feedback=[]
                    if time.monotonic()-started>=3600:reason='budget_after_inflight_call';break
                    for tool_call in output['tool_calls']:
                        name=tool_call['name'];arguments=json.loads(tool_call['arguments'])
                        try:value=tools.invoke(name,arguments)
                        except Exception as exc:
                            save(run/'private-tool-errors'/f'{turn:03d}-{len(feedback):02d}.json',{'name':name,'error':repr(exc)})
                            value={'success':False,'error':'tool_refused; check published schema, approved paths and current observation'}
                        feedback.append({'name':name,'arguments':arguments,'result':value});executed.append(name)
                    publisher.history({'round':turn,'report':output['report'],'tool_results':feedback})
                    save(run/'token-usage.json',calls)
                    if (tools.control/'policy-finish.json').exists():reason='policy_declaration';break
                    if not output['tool_calls']:reason='model_stopped';break
            report.update(model_calls=len(calls),termination=reason,idle_waits=waits,tools_executed=executed,
                passed=(args.mode=='formal' and bool(calls) and reason in ('policy_declaration','model_stopped','model_call_budget','new_call_time_budget','budget_after_inflight_call','native_action_budget_exhausted')) or
                (args.mode=='smoke' and all(x in executed for x in ('observe','compute','finish_episode'))
                and any(x in executed for x in ('move_pose','move_to'))
                and any(v['public'].get('result',{}).get('execution_status')=='reached' for v in channel.states.values())),
                task_success_not_inferred_from_model_declaration=True)
        report['offline_evaluation']=guard.finish()
        report['private_contact_recording']=contact.summary()
        session.finalize_operator_video()
        report['capture']=json.loads((run/'execution-capture/manifest.json').read_text())
        report['source_unchanged']=fingerprint()==initial_fingerprint
        report['passed']=report['passed'] and report['source_unchanged'] and not denied and report['capture']['status']=='complete'
        code=0 if report['passed'] else 2
    except BaseException:
        report['error']=traceback.format_exc();print(report['error'],flush=True)
    finally:
        if recorder:recorder.close()
        if contact:contact.close()
        report.update(fingerprint=initial_fingerprint,model_calls=len(calls),forbidden_operations=denied,
                      raw_evidence_retained=True,formal_benchmark=False)
        save(run/(('mechanism' if args.mode=='mechanism' else 'trial')+'-report.json'),report)
        print('RESULT',json.dumps({k:v for k,v in report.items() if k not in ('fingerprint','checks','offline_evaluation')})[:2200],flush=True)
        if session:
            # Kit can hang in extension teardown after evidence is flushed.
            # Bound teardown only; never interrupt an in-flight model call.
            import threading
            def shutdown_deadline():
                save(run/'shutdown-status.json',{'state':'process_exit_after_teardown_deadline','seconds':45,
                    'evidence_flushed':True,'experiment_completed_before_teardown':True})
                os._exit(code)
            timer=threading.Timer(45,shutdown_deadline);timer.daemon=True;timer.start()
            try:
                if getattr(session,'drive_diagnostics',None):session.drive_diagnostics.close()
                session.close()
            except BaseException:traceback.print_exc()
            finally:timer.cancel()
    return code


if __name__=='__main__':
    code=main();sys.stdout.flush();sys.stderr.flush();os._exit(code)
