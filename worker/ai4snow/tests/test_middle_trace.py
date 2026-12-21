"""Synthetic offline capture tests. No network, live DB or real CV used here."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from agent.config import Config
from agent.graph import build_graph
from agent.harness import Harness, ToolRegistry, TraceRecorder
from agent.llm import LLMResult, MockLLM, ToolCall
from agent.middle_trace import MiddleTrace, clean
from agent.store import AgentStore


class NoNewCV:
    def submit(self, *_args):
        raise AssertionError('CV must not run during this test')


class MiddleTraceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = replace(Config(), root=self.root, db_path=self.root/'db.sqlite',
                              trace_path=self.root/'trace.jsonl')
        self.store = AgentStore(self.config.db_path)
        self.jobs = NoNewCV()
        self.harness = Harness(ToolRegistry(self.store, self.jobs), TraceRecorder(self.config.trace_path),
                               max_steps=6, max_tools=8, max_tokens=14000)
        self.folder = self.root/'output/runs/synthetic/review'
        self.folder.mkdir(parents=True)
        self.metrics = {'sync_score': 85.8, 'correlation': .8, 'rmse': .2, 'mae': .1,
                        'turn_count': 1, 'analysis_window_start': 0, 'analysis_window_end': 89}
        self.path = self.folder/'pressure_curve_metrics.json'
        self.path.write_text(json.dumps(self.metrics))
        (self.folder/'pressure_curve_timeseries.csv').write_text(
            'frame,time_sec,turn_id,is_apex,deviation\n0,0,1,0,0.1\n45,1.5,1,1,0.2\n89,2.9667,1,0,0.05\n')
        self.store.create_job('synthetic', '/synthetic/clip.mp4')
        self.store.update_job('synthetic', 'completed', run_dir=str(self.folder.parent))

    def run_graph(self, query='请分析这个视频的练习建议', enabled=True, handoff=False):
        llm = MockLLM([LLMResult('', [ToolCall('test-call', 'get_pressure_metrics', '{"task_id":"synthetic"}')], 10),
                       LLMResult('rmse: 0.2；只能定位候选片段。', [], 11),
                       LLMResult('观察候选转弯，不能据此确诊动作错误。', [], 12)])
        if handoff:
            llm = MockLLM([LLMResult('候选转弯供回看，安全练习。', [], 12)])
        with patch.dict(os.environ, {'MIDDLE_TEST_ENABLED': '1' if enabled else '0',
                                     'MIDDLE_TEST_PROVENANCE': 'synthetic_unit_test'}):
            graph = build_graph(self.config, llm, self.jobs, self.harness)
            state = {'user_query': query, 'task_id': 'synthetic', 'session_id': 'test-session'}
            if handoff:
                state['handoff_id'] = 'synthetic-request'
            result = graph.invoke(state, {'configurable': {'thread_id': 'synthetic-thread'}})
        return result

    def load(self, result, section, name):
        return json.loads((self.root/'middle_test'/section/result['middle_run_id']/name).read_text())

    def test_real_fields_link_through_all_stages_and_sources(self):
        result = self.run_graph()
        spec = self.load(result, '01_specialist', '05_specialist_output.json')
        coach = self.load(result, '02_coach', '01_coach_input.json')
        validator = self.load(result, '03_validate', '01_validate_input.json')
        final = self.load(result, 'runs', 'final_response.json')
        for stage in (spec, coach, validator, final):
            self.assertEqual(stage['run_id'], result['middle_run_id'])
            self.assertEqual(stage['thread_id'], 'synthetic-thread')
            self.assertEqual(stage['analysis_task_id'], 'synthetic')
            self.assertEqual(stage['provenance'], 'synthetic_unit_test')
            self.assertEqual(stage['model_adapter'], 'agent.llm.MockLLM')
        self.assertTrue(spec['facts_match_raw_source'])
        self.assertTrue(coach['transport_facts_match_export_view'])
        self.assertEqual(spec['observations'], coach['transport']['facts'])
        for fact in spec['observations']:
            self.assertEqual(self.metrics[fact['metric_name']], fact['metric_value'])
            self.assertTrue(fact['source'])
            self.assertEqual(fact['source_task_id'], 'synthetic')
        self.assertEqual(validator['actual_state']['tool_results'], result['tool_results'])
        self.assertEqual(final['answer'], result['answer'])
        self.assertEqual(final['model_call_count'], 3)
        self.assertEqual(final['model_tokens'], 33)
        calls = self.load(result, '01_specialist', '02_tool_calls.json')['calls']
        self.assertEqual(calls[0]['call_id'], 'test-call')
        self.assertFalse(calls[0]['retry_triggered'])
        for path in (self.root/'middle_test').rglob('*.json'):
            json.loads(path.read_text())

    def test_event_bounds_artifact_existence_and_unknown_checks(self):
        result = self.run_graph()
        validation = self.load(result, '03_validate', '02_validate_output.json')
        self.assertEqual(validation['checks']['time_range_validity'], 'pass')
        self.assertEqual(validation['checks']['question_relevance'], 'unknown')
        artifacts = self.load(result, '01_specialist', '04_cv_artifacts.json')['artifacts']
        for artifact in artifacts:
            if artifact['exists_at_capture']:
                self.assertTrue(Path(artifact['path']).is_file())
            else:
                self.assertEqual(artifact['status'], 'missing')
        self.metrics['analysis_window_end'] = 20
        self.path.write_text(json.dumps(self.metrics))
        result2 = self.run_graph()
        self.assertEqual(self.load(result2, '03_validate', '02_validate_output.json')['checks']['time_range_validity'], 'fail')

    def test_reexport_frozen_and_repeated_runs_distinct(self):
        result = self.run_graph()
        old = self.load(result, '01_specialist', '03_cv_raw_output.json')
        self.path.write_text('{"changed_after_capture":true}')
        MiddleTrace(self.config).export(result['middle_run_id'])
        self.assertEqual(old, self.load(result, '01_specialist', '03_cv_raw_output.json'))
        result2 = self.run_graph(query='你好')
        self.assertNotEqual(result['middle_run_id'], result2['middle_run_id'])
        index = json.loads((self.root/'middle_test/run_index.json').read_text())
        self.assertEqual(len(index), 2)
        with self.assertRaises(ValueError):
            MiddleTrace(self.config).export('../bad')

    def test_export_failure_does_not_change_business_result(self):
        baseline = self.run_graph(enabled=False)
        with patch('agent.middle_trace.write', side_effect=OSError('synthetic disk full')):
            observed = self.run_graph()
        for field in ('answer', 'validation', 'tool_results', 'token_usage', 'step_count'):
            self.assertEqual(baseline[field], observed[field])

    def test_default_off_and_route_edges_unchanged(self):
        with patch.dict(os.environ, {}, clear=True):
            graph = build_graph(self.config, MockLLM([]), self.jobs, self.harness)
            result = graph.invoke({'user_query': '你好', 'session_id': 's'}, {'configurable': {'thread_id': 't'}})
        with patch.dict(os.environ, {'MIDDLE_TEST_ENABLED': '1'}):
            observed_graph = build_graph(self.config, MockLLM([]), self.jobs, self.harness)
        self.assertEqual(graph.get_graph().draw_mermaid(), observed_graph.get_graph().draw_mermaid())
        self.assertNotIn('middle_run_id', result)
        self.assertFalse((self.root/'middle_test').exists())

    def test_training_and_handoff_both_reach_coach_with_distinct_paths(self):
        direct = self.run_graph(query='这段视频下一次重点练什么？')
        coach = self.load(direct, '02_coach', '01_coach_input.json')
        self.assertEqual(coach['status'], 'observed')
        self.assertEqual(coach['transport']['review']['choices'], [1])
        self.assertEqual(self.load(direct, '01_specialist', '05_specialist_output.json')['specialist_status'], 'observed')
        handoff = self.run_graph(query='这段视频下一次重点练什么？', handoff=True)
        self.assertEqual(self.load(handoff, '02_coach', '01_coach_input.json')['status'], 'observed')
        self.assertEqual(self.load(handoff, '01_specialist', '05_specialist_output.json')['specialist_status'], 'not_executed')
        self.assertEqual(self.load(handoff, 'runs', 'final_response.json')['request_id'], 'synthetic-request')

    def test_redaction_nested_tokens_and_nonfinite(self):
        secret = 'sk-'+'a'*32
        data = clean({'api_key': secret, 'nested': {'token': 'value', 'cookie': 'auth=42'},
                      'text': 'Bearer abcdefghijklmnop person@example.com 13800138000 '+secret,
                      'json_string': '{"api_key":"plain-text-credential"}',
                      'total_tokens': 42, 'score': float('nan'), 'bytes': b'video'})
        dump = json.dumps(data)
        self.assertNotIn(secret, dump)
        self.assertNotIn('person@example.com', dump)
        self.assertNotIn('13800138000', dump)
        self.assertNotIn('plain-text-credential', dump)
        self.assertEqual(data['nested']['token'], '[REDACTED]')
        self.assertEqual(data['total_tokens'], 42)
        self.assertEqual(data['score'], {'invalid_numeric': 'nan'})

    def test_tool_error_and_model_failure_capture(self):
        llm = MockLLM([LLMResult('', [ToolCall('bad-call', 'missing_tool', '{}')]), LLMResult('不足', [])])
        with patch.dict(os.environ, {'MIDDLE_TEST_ENABLED': '1', 'MIDDLE_TEST_PROVENANCE': 'synthetic_unit_test'}):
            graph = build_graph(self.config, llm, self.jobs, self.harness)
            result = graph.invoke({'user_query': '分析这个视频', 'task_id': 'synthetic'}, {'configurable': {'thread_id': 'err'}})
        calls = self.load(result, '01_specialist', '02_tool_calls.json')['calls']
        self.assertEqual(calls[0]['status'], 'failed')
        self.assertEqual(calls[0]['result']['error_type'], 'authorization')
        class FailingLLM:
            def complete(self, *_args):
                raise TimeoutError('synthetic failure')
        with patch.dict(os.environ, {'MIDDLE_TEST_ENABLED': '1'}):
            result = build_graph(self.config, FailingLLM(), self.jobs, self.harness).invoke(
                {'user_query': '分析这个视频', 'task_id': 'synthetic'}, {'configurable': {'thread_id': 'timeout'}})
        trace = self.load(result, 'runs', 'execution_trace.json')
        self.assertTrue(any(r.get('kind') == 'model' and r.get('error_type') == 'TimeoutError' for r in trace['records']))
        self.assertEqual(self.load(result, 'runs', 'final_response.json')['status'], 'fail')


if __name__ == '__main__':
    unittest.main()
