"""Guarded single-run coordinator; requires separately authorized native proof."""
import argparse,concurrent.futures,json,os,sys,time,traceback
from pathlib import Path
from formal_io import ROOT,HERE,save,Publisher
sys.path[:0]=[str(ROOT/'work'),str(ROOT/'work/ora-b601-pickup'),str(ROOT/'ORA')]
from isaac_storage import require_data_path


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--mode',choices=('smoke','formal'),required=True);args=p.parse_args();run=require_data_path(args.run)
    permission=json.loads((run/'explicit-model-qualification-authorization.json').read_text())
    if permission.get('authorized') is not True or args.mode not in permission.get('modes',[]):raise RuntimeError('mode not authorized')
    from compat_session import StackB601Session
    from bootstrap import bind_process_paths
    save(run/'process-paths.json',bind_process_paths(run/'runtime'))
    from formal_cli import fingerprint,policy_call
    from formal_execution import ActionChannel
    from formal_tools import TaskTools
    from private_evaluation import PrivateEvaluation
    initial=fingerprint();save(run/'source-fingerprint.json',initial)
    denied=[]
    def audit(event,values):
        if event=='import' and any(x in str(values[0]).lower() for x in ('sam3','contact_grasp','grounding_grasp')):
            denied.append({'event':event,'module':str(values[0])});raise RuntimeError('forbidden perception model')
        if event=='socket.connect' and isinstance(values[1],tuple) and len(values[1])>1 and values[1][1] in (8114,8115):
            denied.append({'event':event,'port':values[1][1]});raise RuntimeError('forbidden perception service')
    sys.addaudithook(audit)
    s=None;private=None;calls=[];code=1;report={'mode':args.mode,'passed':False,'formal_benchmark':False}
    try:
        s=StackB601Session(json.loads((run/'config.json').read_text()),run);s.start()
        recorder=s._execution_recorder;capture=recorder.capture;last=[time.monotonic()]
        recorder.due=lambda **kw:time.monotonic()-last[0]>=.1
        def completed_capture(*a,**kw):
            value=capture(*a,**kw)
            if value:last[0]=time.monotonic()
            return value
        recorder.capture=completed_capture
        private=PrivateEvaluation(run,s);channel=ActionChannel(run,s);channel.capture=private
        if args.mode=='smoke':
            from smoke_limits import bind
            bind(channel,s)
        publisher=Publisher(run,s);publisher.publish();os.chdir(ROOT/'ORA');tools=TaskTools(run,publisher,s,channel)
        started=time.monotonic();feedback=[];reason='model_call_budget';waits=[];executed=[];grasp_plans=[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            for turn in range(4 if args.mode=='smoke' else 40):
                if time.monotonic()-started>=3600:reason='new_call_time_budget';break
                if s.is_terminal:reason=s.abort_reason or 'runtime_fault';break
                before=s._clock();future=pool.submit(policy_call,run,publisher,tools,turn,feedback,args.mode=='smoke')
                save(run/'trial-status.json',{'state':'waiting_for_cli','round':turn})
                # No model-call hard timeout; no physics or periodic capture.
                while not future.done():s.environment.render();time.sleep(.05)
                response=future.result();calls.append(response['message'])
                waits.append({'round':turn,'physics_delta':s._clock()-before})
                if s._clock()!=before:raise RuntimeError('model wait advanced physics')
                if time.monotonic()-started>=3600:reason='new_call_time_budget';break
                output=response['output'];feedback=[]
                for tool in output['tool_calls']:
                    name=tool['name'];arguments=json.loads(tool['arguments'])
                    try:value=tools.invoke(name,arguments)
                    except Exception as exc:
                        save(run/'private-tool-errors'/f'{turn:03d}-{len(feedback):02d}.json',{'name':name,'error':repr(exc)})
                        value={'success':False,'error':'tool_refused','detail':tools.project(str(exc))[:1500]}
                    feedback.append({'name':name,'arguments':arguments,'result':value});executed.append(name)
                    if name=='grasp_plan':
                        grasp_plans.append({'success':value.get('success') is True,'status':value.get('status'),
                            'candidate_count':len(value.get('candidates',[])),
                            'reachable_candidate_count':sum(c.get('ik_reachability',{}).get('reachable') is True
                                for c in value.get('candidates',[]))})
                publisher.history({'round':turn,'report':output['report'],'tool_results':feedback});save(run/'token-usage.json',calls)
                if (tools.control/'policy-finish.json').exists():reason='policy_declaration';break
                if not output['tool_calls']:reason='model_stopped';break
        report.update(model_calls=len(calls),termination=reason,idle_waits=waits,tools_executed=executed,
            task_success_not_inferred_from_model_declaration=True,
            passed=bool(calls) and reason in ('policy_declaration','model_stopped','model_call_budget','new_call_time_budget','native_action_budget_exhausted'))
        if args.mode=='smoke':
            report['passed']=report['passed'] and all(x in executed for x in ('observe','compute','finish_episode')) and any(
                v['public'].get('result',{}).get('execution_status')=='reached' for v in channel.states.values())
            requests=[]
            for path in sorted((run/'model-requests').glob('*/input.json')):
                request=json.loads(path.read_text());boundary=path.parent/'output/boundary.json'
                requests.append({'family':request['family'],'route':request['route'],
                    'passed':boundary.exists() and json.loads(boundary.read_text()).get('passed') is True})
            report['isolated_model_requests']=requests
            report['grasp_plans']=grasp_plans
            if tools.models_enabled:
                report['passed']=report['passed'] and all(any(x['family']==family and x['passed'] for x in requests) for family in ('sam3','grasp'))
                report['passed']=report['passed'] and any(x['success'] and x['reachable_candidate_count']>0 for x in grasp_plans)
        report['offline_evaluation']=private.finish();report['source_unchanged']=fingerprint()==initial
        report['passed']=report['passed'] and report['source_unchanged'] and not denied;code=0 if report['passed'] else 2
    except BaseException:report['error']=traceback.format_exc();print(report['error'],flush=True)
    finally:
        cm=sys.modules.get('ora.agent.tools.compute')
        if cm and getattr(cm,'_SHARED',None):cm._SHARED.close()
        if private:private.close()
        if s and getattr(s,'drive_diagnostics',None):s.drive_diagnostics.close()
        if s and getattr(s,'started',False):s._capture_execution_boundary('terminal')
        if s and getattr(s,'_execution_recorder',None):s._execution_recorder.close()
        report.update(model_calls=len(calls),forbidden_operations=denied,raw_evidence_retained=True,fingerprint=initial)
        save(run/'trial-report.json',report);sys.stdout.flush();sys.stderr.flush();os._exit(code)


if __name__=='__main__':main()
