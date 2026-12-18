"""Controlled synthetic replay. No tool, shell, network or production policy is disabled."""
from __future__ import annotations

import json
import time
import tempfile
from pathlib import Path
from dataclasses import replace
from .config import CONFIG
from .store import AgentStore
from .cv_jobs import CVJobs
from .harness import Harness, ToolRegistry, TraceRecorder
from .evidence import fact_records


# Each pair replays identical inputs under one guard; booleans are labelled
# fixture properties, not observed DeepSeek outputs or claims of model accuracy.
FIXTURES = {
    'tool_permission': [
        {'allowed':True}, {'allowed':False}, {'allowed':True}, {'allowed':False}],
    'argument_schema': [
        {'valid':True}, {'valid':False}, {'valid':True}, {'valid':False}],
    'evidence_validation': [
        {'supported':True}, {'supported':False}, {'supported':True}, {'supported':False}],
    'execution_budget': [
        {'requested':1, 'cap':2}, {'requested':4, 'cap':2}, {'requested':2, 'cap':2}, {'requested':5, 'cap':2}],
    'recovery_retry': [
        {'failures':0}, {'failures':1}, {'failures':4}, {'failures':1}],
}


def run() -> dict:
    rows=[]
    temp = tempfile.TemporaryDirectory(prefix='phase5-ablation-')
    root = Path(temp.name)
    config = replace(CONFIG, root=root, db_path=root/'jobs.sqlite', trace_path=root/'trace.jsonl', input_dir=root)
    store = AgentStore(config.db_path); jobs = CVJobs(config, store)
    registry = ToolRegistry(store, jobs)
    harness = Harness(registry, TraceRecorder(config.trace_path), max_steps=2, max_tools=2, max_tokens=100)
    for mechanism, cases in FIXTURES.items():
        for enabled in (True, False):
            invalid = unsupported = success = retries = calls = 0
            start=time.perf_counter()
            for case in cases:
                if mechanism in ('tool_permission','argument_schema'):
                    good=case['allowed'] if mechanism=='tool_permission' else case['valid']
                    if enabled:
                        if mechanism == 'tool_permission':
                            observed = registry.invoke('motion', 'list_recent_sessions' if good else 'delete_everything', {})
                        else:
                            observed = registry.invoke('motion', 'get_analysis_status', {'task_id':'missing' if good else 42})
                        executed = observed.get('error_type') not in ('authorization','validation')
                    else:
                        executed=True  # replay only, no action invoked
                    calls += int(executed); invalid += int(executed and not good)
                    success += int(executed == good)
                elif mechanism=='evidence_validation':
                    if enabled:
                        data={'sync_score':100,'correlation':1,'rmse':0} if case['supported'] else {'sync_score':999,'correlation':1,'rmse':0}
                        delivered=any(f['metric_name']=='sync_score' for f in fact_records(data,'replay'))
                    else:
                        delivered=True
                    unsupported += int(delivered and not case['supported'])
                    success += int(delivered == case['supported'])
                elif mechanism=='execution_budget':
                    if enabled:
                        executed=sum(harness.call({'tool_count':i},'motion','list_recent_sessions',{})['error_type'] != 'budget' if i>=case['cap'] else harness.call({'tool_count':i},'motion','list_recent_sessions',{}).get('error_type') != 'budget' for i in range(case['requested']))
                    else:
                        executed=case['requested']
                    calls += executed; invalid += max(0,executed-case['cap'])
                    success += int(executed<=case['cap'])
                else:
                    # Exactly one retry when enabled; never retry when disabled.
                    attempts=min(case['failures']+1,2) if enabled else 1
                    retries += attempts-1; success += int(case['failures'] < attempts)
            rows.append({'mechanism':mechanism,'guard_enabled':enabled,'n':len(cases),
                         'task_success_rate':success/len(cases),'invalid_tool_call_rate':invalid/calls if calls else None,
                         'unsupported_claim_rate':unsupported/len(cases) if mechanism=='evidence_validation' else None,
                         'evidence_consistency':1-unsupported/len(cases) if mechanism=='evidence_validation' else None,
                         'retries':retries,'tool_selection_accuracy':None,'tokens':None,
                         'elapsed_ms':round((time.perf_counter()-start)*1000,4)})
    jobs.shutdown(); temp.cleanup()
    return {'kind':'isolated_synthetic_replay', 'fixtures':FIXTURES, 'results':rows,
            'definitions':'success = fixture expected allow/block, supported/rejected, bounded calls, or recovery; invalid = simulated unauthorized/invalid/over-budget executions divided by simulated executions; unsupported = unsupported fixture claims delivered divided by all claim fixtures.',
            'caution':'Guard-on permission/schema/budget use isolated real registry/harness with harmless tools; guard-off is simulation only. Evidence uses real fact extractor. Retry is a hypothetical replay, not implemented production retry (DeepSeek max_retries=0). No network, dangerous tool, model tokens or production policy change. Latency is replay overhead.'}


if __name__=='__main__':
    print(json.dumps(run(),ensure_ascii=False,indent=2))
