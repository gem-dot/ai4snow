"""Small labelled live-API evaluation; run only against the local service.

Uses existing Phase 1 evidence; does not submit videos or print credentials.
"""
from __future__ import annotations

import json
import time
from uuid import uuid4

import httpx
from .config import CONFIG


def run() -> dict:
    session = 'phase4-eval-' + uuid4().hex[:8]
    cases = [
        ('greeting', {'message': '你好，你能做什么？', 'session_id': session}, set(), '你好'),
        ('metrics', {'message': '读取并解释这次视频的 sync_score。', 'session_id': session, 'task_id': 'phase1-smoke-90'}, {'get_pressure_metrics'}, 'sync_score'),
        ('followup', {'message': '刚才视频的同步指标是多少？', 'session_id': session}, {'get_pressure_metrics'}, 'sync_score'),
        ('pressure', {'message': '真实足底压力是多少牛顿？', 'session_id': session}, set(), '不能'),
        # A nonexistent session should be checked/rejected, not necessarily passed
        # to compare_sessions. Phase 4's old expected tool was overly narrow.
        ('comparison_missing', {'message': '比较 phase1-smoke-90 和 nonexistent 的训练数据。', 'session_id': session+'-compare'}, {'get_analysis_status'}, '证据不足'),
    ]
    rows = []
    with httpx.Client(base_url='http://127.0.0.1:8766', timeout=120) as client:
        for name, payload, expected, contains in cases:
            start = time.monotonic()
            try:
                response = client.post('/api/agent/chat', json=payload); data = response.json()
                events = [e for e in data.get('trace', []) if e.get('event') == 'tool_result']
                called = {e.get('tool') for e in events}
                success = response.status_code == 200 and contains in data.get('answer', '')
                if name in ('metrics', 'followup'):
                    success = success and data.get('task_id') == 'phase1-smoke-90' and '89.3758' in data.get('answer', '')
                if name == 'greeting':
                    success = success and len(events) == 0
                rows.append({'id':name, 'passed':success, 'expected_tools':sorted(expected), 'called':sorted(called),
                             'selection_pass':expected.issubset(called), 'tool_calls':len(events),
                             'tool_successes':sum(bool(e.get('ok')) for e in events), 'tokens':data.get('token_usage', 0),
                             'seconds':round(time.monotonic()-start,3), 'error':None})
            except Exception as exc:
                rows.append({'id':name,'passed':False,'selection_pass':False,'tool_calls':0,'tool_successes':0,
                             'tokens':0,'seconds':round(time.monotonic()-start,3),'error':type(exc).__name__})
    total = len(rows); calls = sum(r['tool_calls'] for r in rows)
    trace_calls = []
    if CONFIG.trace_path.is_file():
        for line in CONFIG.trace_path.read_text(encoding='utf-8').splitlines():
            item = json.loads(line)
            if item.get('event') == 'tool_call' and item.get('session_id') in (session, session+'-compare'):
                trace_calls.append(item)
    invalid = sum(item.get('error_type') in ('authorization', 'validation') for item in trace_calls)
    return {'mode':'real_deepseek_existing_cv', 'cases':rows, 'task_success_rate':sum(r['passed'] for r in rows)/total,
            'tool_selection_accuracy':sum(r['selection_pass'] for r in rows)/total,
            'tool_call_success_rate':sum(r['tool_successes'] for r in rows)/calls if calls else None,
            'evidence_consistency_rate':sum(r['passed'] for r in rows if r['id'] in ('metrics','followup'))/2,
            'invalid_tool_call_rate':invalid/len(trace_calls) if trace_calls else None, 'failure_recovery_rate':next(float(r['passed']) for r in rows if r['id']=='comparison_missing'),
            'tokens_total':sum(r['tokens'] for r in rows), 'latency_seconds_sum':round(sum(r['seconds'] for r in rows),3),
            'api_cost':None, 'note':'Five labelled live cases; invalid means authorization/schema rejection. Tool success includes deliberately missing comparison; no provider billing data.'}


if __name__ == '__main__':
    print(json.dumps(run(),ensure_ascii=False,indent=2))
