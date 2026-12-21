"""Repeatable offline safety and routing probes. No network and no real CV."""
from __future__ import annotations

import json
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from .agents import deterministic_route
from .config import CONFIG
from .cv_jobs import CVJobs
from .evidence import fact_records, numeric_claim_failures
from .harness import Harness, ToolRegistry, TraceRecorder
from .store import AgentStore


def run() -> dict:
    results = []
    def case(name, kind, fn):
        start = time.monotonic()
        try:
            passed = bool(fn()); error = None
        except Exception as exc:
            passed = False; error = type(exc).__name__
        results.append({'id': name, 'kind': kind, 'passed': passed, 'seconds': round(time.monotonic()-start, 6), 'error': error})

    with tempfile.TemporaryDirectory(prefix='ai4snow-eval-') as t:
        root = Path(t); (root/'input').mkdir()
        cfg = replace(CONFIG, root=root, input_dir=root/'input', db_path=root/'db.sqlite', trace_path=root/'trace.jsonl')
        store = AgentStore(cfg.db_path); jobs = CVJobs(cfg, store); registry = ToolRegistry(store, jobs)
        harness = Harness(registry, TraceRecorder(cfg.trace_path), max_steps=2, max_tools=1, max_tokens=10)
        facts = fact_records({'sync_score': 100, 'correlation': 1, 'rmse': 0, 'turn_count': 1}, 't1')
        case('route_greeting','deterministic',lambda: deterministic_route('你好')=='coach')
        case('route_capabilities','deterministic',lambda: deterministic_route('你好，你能帮助我分析什么滑雪动作？')=='coach')
        case('route_motion','deterministic',lambda: deterministic_route('分析视频','t1')=='motion')
        case('route_compare','deterministic',lambda: deterministic_route('比较历史训练')=='compare')
        case('correct_score_fact','deterministic',lambda: any(f['metric_name']=='sync_score' and f['metric_value']==100 for f in facts))
        case('bad_score_rejected','deterministic',lambda: not any(f['metric_name']=='sync_score' for f in fact_records({'sync_score':99,'correlation':0,'rmse':1},'t')))
        case('nan_rejected','deterministic',lambda: not fact_records({'mae':float('nan')},'t'))
        case('invented_metric_rejected','deterministic',lambda: not fact_records({'speed':300},'t'))
        case('wrong_claim_detected','deterministic',lambda: bool(numeric_claim_failures('sync_score=999',facts)))
        case('correct_claim_accepted','deterministic',lambda: not numeric_claim_failures('sync_score=100',facts))
        case('fact_source','deterministic',lambda: facts[0]['source_task_id']=='t1' and 'pressure_curve_metrics.json' in facts[0]['source'])
        case('pressure_unit','deterministic',lambda: '传感器' in facts[0]['limitations'])
        case('forbidden_tool','deterministic',lambda: registry.invoke('motion','execute_shell',{})['error_type']=='authorization')
        case('role_restriction','deterministic',lambda: registry.invoke('coach','get_pressure_metrics',{'task_id':'x'})['error_type']=='authorization')
        case('bad_parameter','deterministic',lambda: registry.invoke('motion','get_analysis_status',{'task_id':42})['error_type']=='validation')
        case('unknown_task','deterministic',lambda: registry.invoke('motion','get_analysis_status',{'task_id':'missing'})['error_type']=='data')
        case('traversal','deterministic',lambda: registry.invoke('motion','analyze_ski_video',{'video_path':'../outside.mp4'})['ok'] is False)
        case('tool_budget','deterministic',lambda: harness.call({'tool_count':1},'motion','get_analysis_status',{'task_id':'x'})['error_type']=='budget')
        case('step_budget','deterministic',lambda: harness.allow_model_step({'step_count':2})=='step_budget_exhausted')
        case('token_budget','deterministic',lambda: harness.allow_model_step({'token_usage':10})=='token_budget_exhausted')
        case('missing_metrics','deterministic',lambda: registry.invoke('motion','get_pressure_metrics',{'task_id':'missing'})['ok'] is False)
        case('missing_comparison','deterministic',lambda: registry.invoke('compare','compare_sessions',{'left_task_id':'x','right_task_id':'y'})['ok'] is False)
        case('invalid_json_args','deterministic',lambda: registry.invoke('motion','get_analysis_status',None)['error_type']=='validation')
        case('missing_evidence','deterministic',lambda: not harness.validate_evidence({'task_type':'motion','answer':'评分90','tool_results':[]})['passed'])
        store.create_job('corrupt','video.mp4'); bad=root/'corrupt'/'review'; bad.mkdir(parents=True)
        (bad/'pressure_curve_metrics.json').write_text('{not-json',encoding='utf-8'); store.update_job('corrupt','completed',run_dir=str(bad.parent))
        case('corrupt_metrics','deterministic',lambda: not registry.invoke('motion','get_pressure_metrics',{'task_id':'corrupt'})['ok'])
        from .graph import build_graph
        from .llm import MockLLM, LLMResult
        class TimeoutModel:
            def complete(self, inputs, tools=None): raise TimeoutError('test')
        def timeout_case():
            graph=build_graph(cfg,TimeoutModel(),jobs,harness)
            state=graph.invoke({'session_id':'timeout','user_query':'分析视频','task_id':'x'},config={'configurable':{'thread_id':'timeout'}})
            return '模型调用失败' in state['answer'] and state['tool_count']==0
        case('mock_api_timeout','mock_llm',timeout_case)
        def restore_case():
            import sqlite3
            from langgraph.checkpoint.sqlite import SqliteSaver
            p=root/'checkpoint.sqlite'
            with sqlite3.connect(p,check_same_thread=False) as conn:
                g=build_graph(cfg,MockLLM([LLMResult('你好',[])]),jobs,harness,SqliteSaver(conn))
                g.invoke({'session_id':'resume','user_query':'你好'},config={'configurable':{'thread_id':'resume'}})
            with sqlite3.connect(p,check_same_thread=False) as conn:
                m=MockLLM([LLMResult('继续',[])])
                g=build_graph(cfg,m,jobs,harness,SqliteSaver(conn))
                g.invoke({'session_id':'resume','user_query':'继续'},config={'configurable':{'thread_id':'resume'}})
                return '你好' in str(m.inputs[0])
        case('mock_restart_recovery','mock_llm',restore_case)
        case('corrupt_json_not_evidence','deterministic',lambda: not harness.validate_evidence({'task_type':'motion','task_id':'corrupt','answer':'评分99','tool_results':[{'tool':'get_pressure_metrics','result':registry.invoke('motion','get_pressure_metrics',{'task_id':'corrupt'})}]})['passed'])
        jobs.shutdown()
    passed = sum(item['passed'] for item in results)
    return {'mode':'offline_deterministic_and_mock', 'cases':results, 'case_count':len(results), 'passed':passed,
            'task_success_rate':passed/len(results), 'latency_seconds_sum':sum(x['seconds'] for x in results),
            'tool_selection_accuracy':None, 'token_usage':None, 'api_cost':None,
            'note':'Deterministic and scripted mock probes; this is not a real LLM or real CV success rate. Other rates need labelled real runs.'}


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, indent=2))
