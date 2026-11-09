"""Bound model-visible context; original requests/results stay in per-run audit."""
import copy,json

def bounded_messages(messages,calls,keep_turns=6,max_chars=600000):
 turns=[i for i,m in enumerate(messages) if m.get('role')=='assistant']
 start=turns[-keep_turns] if len(turns)>keep_turns else 1
 prefix=[copy.deepcopy(messages[0])]
 if start>1:
  summaries=[{'turn':c['turn'],'public_summary':str(c.get('summary',''))[:1600]} for c in calls[:-keep_turns]]
  prefix.append({'role':'user','content':'Earlier THIS-RUN public summaries; not new measurements. Full raw evidence is retained in the host audit. Request fresh observation/geometry if details are needed.\n'+json.dumps(summaries,ensure_ascii=False)})
 window=prefix+copy.deepcopy(messages[start:])
 def estimate():
  clean=copy.deepcopy(window)
  for m in clean:
   if isinstance(m.get('content'),list):
    m['content']=[p if p.get('type')=='text' else {'type':'text','text':'[Attached image]'} for p in m['content']]
  return len(json.dumps(clean,ensure_ascii=False))
 if estimate()>max_chars and keep_turns>1:return bounded_messages(messages,calls,keep_turns-1,max_chars)
 if estimate()>max_chars:raise ValueError('Current turn exceeds model text budget; no request sent')
 return window,{'kept_turns':min(keep_turns,len(turns)),'first_message_index':start,'text_characters':estimate(),'full_evidence_retained':True}
