from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient

from agent.api import create_app
from agent.config import Config
from agent.cv_jobs import CVJobs
from agent.graph import build_graph
from agent.harness import Harness, ToolRegistry, TraceRecorder
from agent.llm import LLMResult, MockLLM, ToolCall
from agent.store import AgentStore


class AgentCoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.input_dir = self.root / "input"
        self.input_dir.mkdir()
        self.config = Config(root=self.root, input_dir=self.input_dir, db_path=self.root / "runtime" / "agent.sqlite",
                             trace_path=self.root / "runtime" / "trace.jsonl", cv_python=sys.executable,
                             max_steps=6, max_tool_calls=4, max_tokens=1000, cv_timeout_seconds=10)
        self.store = AgentStore(self.config.db_path)
        self.jobs = CVJobs(self.config, self.store)
        self.registry = ToolRegistry(self.store, self.jobs)
        self.harness = Harness(self.registry, TraceRecorder(self.config.trace_path), max_steps=6, max_tools=4, max_tokens=1000)
        self.addCleanup(self.jobs.shutdown)

    def completed_job(self, job_id="done", score=73.5):
        folder = self.root / "runs" / job_id / "review"
        folder.mkdir(parents=True)
        (folder / "pressure_curve_metrics.json").write_text(json.dumps({"sync_score": score, "correlation": 1.0, "rmse": (100-score)/42, "turn_count": 2}), encoding="utf-8")
        (folder / "pressure_curve_timeseries.csv").write_text("turn_id,deviation\n1,0.2\n1,-0.3\n", encoding="utf-8")
        self.store.create_job(job_id, str(self.input_dir / "test.mp4"))
        self.store.update_job(job_id, "completed", run_dir=str(folder.parent))

    def test_rejects_unauthorized_unknown_and_bad_arguments(self):
        self.assertFalse(self.registry.invoke("coach", "get_pressure_metrics", {"task_id": "x"})["ok"])
        self.assertFalse(self.registry.invoke("motion", "not_a_tool", {})["ok"])
        self.assertFalse(self.registry.invoke("motion", "get_analysis_status", {"task_id": "x", "extra": "x"})["ok"])

    def test_atomic_active_video_deduplication_and_resubmit(self):
        first, created = self.store.create_or_get_active("first", "/tmp/video.mp4")
        second, created_again = self.store.create_or_get_active("second", "/tmp/video.mp4")
        self.assertTrue(created)
        self.assertFalse(created_again)
        self.assertEqual(first["id"], second["id"])
        self.store.update_job("first", "completed")
        third, created_after = self.store.create_or_get_active("third", "/tmp/video.mp4")
        self.assertTrue(created_after)
        self.assertEqual(third["id"], "third")

    def test_path_sandbox_blocks_traversal_and_absolute_files(self):
        outside = self.root / "outside.mp4"
        outside.write_bytes(b"x")
        self.assertRaises(ValueError, self.jobs.resolve_video, "../outside.mp4")
        self.assertRaises(ValueError, self.jobs.resolve_video, str(outside))
        inside = self.input_dir / "clip.MOV"
        inside.write_bytes(b"x")
        self.assertEqual(self.jobs.resolve_video("clip.MOV"), inside.resolve())

    def test_video_list_excludes_external_symlink_and_nonvideo(self):
        (self.input_dir / 'clip.mp4').write_bytes(b'x')
        (self.input_dir / 'note.txt').write_text('x')
        outside = self.root / 'outside.mp4'
        outside.write_bytes(b'x')
        (self.input_dir / 'escape.mp4').symlink_to(outside)
        with TestClient(create_app(self.config, MockLLM([]))) as client:
            names = [x['name'] for x in client.get('/api/agent/videos').json()['videos']]
            self.assertEqual(names, ['clip.mp4'])

    def test_insufficient_space_prevents_job_submission(self):
        from unittest.mock import patch
        from collections import namedtuple
        (self.input_dir/'clip.mp4').write_bytes(b'x')
        usage = namedtuple('usage', 'total used free')(10, 9, 1)
        with patch('agent.cv_jobs.shutil.disk_usage', return_value=usage):
            self.assertRaisesRegex(ValueError, '磁盘可用空间不足', self.jobs.submit, 'clip.mp4')
        self.assertEqual(self.store.recent_jobs(), [])

    def test_event_extraction_reports_actual_frames_without_pressure_claims(self):
        from agent.motion_report import extract_events, render_events
        csv_path = self.root / 'events.csv'
        csv_path.write_text('frame,time_sec,turn_id,is_apex,deviation\n0,0.0,1,0,0.1\n30,1.0,1,1,-0.4\n60,2.0,1,0,0.2\n', encoding='utf-8')
        events = extract_events(csv_path)
        self.assertEqual(events[0]['apex_sec'], 1.0)
        self.assertEqual(events[0]['max_abs_deviation_sec'], 1.0)
        self.assertIn('不证明动作有误', render_events(events))

    def test_video_endpoint_rejects_run_dir_outside_output(self):
        self.store.create_job('external', str(self.input_dir/'clip.mp4'))
        self.store.update_job('external','completed',run_dir=str(self.root/'outside'))
        # App startup points to the same test database and preserves completed jobs.
        with TestClient(create_app(self.config, MockLLM([]))) as client:
            self.assertEqual(client.get('/api/agent/tasks/external/video').status_code, 403)

    def test_metrics_never_uses_default_score(self):
        self.store.create_job("missing", str(self.input_dir / "none.mp4"))
        self.store.update_job("missing", "completed", run_dir=str(self.root / "missing"))
        result = self.registry.invoke("motion", "get_pressure_metrics", {"task_id": "missing"})
        self.assertFalse(result["ok"])
        self.assertNotIn("85", json.dumps(result))

    def test_compare_uses_only_actual_common_numeric_metrics(self):
        self.completed_job("a", 70.0)
        self.completed_job("b", 80.0)
        result = self.registry.invoke("compare", "compare_sessions", {"left_task_id": "a", "right_task_id": "b"})
        self.assertTrue(result["ok"])
        self.assertEqual(result["data"]["deltas"]["sync_score"]["delta"], 10.0)

    def test_langgraph_tool_loop_and_evidence_handoff(self):
        self.completed_job()
        mock = MockLLM([
            LLMResult("", [ToolCall("call1", "get_pressure_metrics", '{"task_id":"done"}')], 11),
            LLMResult("指标已读取。", [], 8),
            LLMResult("基于已读取的视觉代理指标，建议下一次保持相同机位再练习稳定转弯。", [], 7),
        ])
        graph = build_graph(self.config, mock, self.jobs, self.harness)
        result = graph.invoke({"session_id": "s1", "user_query": "分析视频动作", "task_id": "done"},
                              config={"configurable": {"thread_id": "s1"}})
        self.assertTrue(result["validation"]["passed"])
        self.assertEqual(result["tool_count"], 1)
        self.assertIn("sync_score：73.5", result["answer"])
        self.assertEqual(len(mock.inputs), 3)

    def test_second_turn_has_fresh_tool_context_and_retains_task(self):
        self.completed_job()
        mock = MockLLM([
            LLMResult("", [ToolCall("first", "get_pressure_metrics", '{"task_id":"done"}')]),
            LLMResult("已读取。", []), LLMResult("已取得指标。", []),
            LLMResult("", [ToolCall("second", "get_pressure_metrics", '{"task_id":"done"}')]),
            LLMResult("指标已查。", []), LLMResult("这是视频代理指标。", []),
        ])
        graph = build_graph(self.config, mock, self.jobs, self.harness)
        cfg = {"configurable": {"thread_id": "conversation"}}
        graph.invoke({"session_id": "conversation", "user_query": "分析视频", "task_id": "done"}, config=cfg)
        result = graph.invoke({"session_id": "conversation", "user_query": "刚刚的同步指标呢"}, config=cfg)
        self.assertEqual(result["task_id"], "done")
        self.assertIn("刚刚的同步指标呢", str(mock.inputs[3]))
        self.assertNotIn("function_call_output", str(mock.inputs[3]))
        self.assertEqual(result["tool_count"], 1)

    def test_comparison_evidence_is_accepted(self):
        validation = self.harness.validate_evidence({"task_type": "compare", "answer": "比较见工具结果", "tool_results": [
            {"tool": "compare_sessions", "result": {"ok": True, "data": {"deltas": {"sync_score": {"delta": 1}}}}}]})
        self.assertTrue(validation["passed"])

    def test_missing_evidence_refuses_quantitative_conclusion(self):
        mock = MockLLM([LLMResult("我猜评分为 90", [], 1), LLMResult("评分为 90", [], 1)])
        graph = build_graph(self.config, mock, self.jobs, self.harness)
        result = graph.invoke({"session_id": "s2", "user_query": "分析视频动作", "task_id": "unknown"},
                              config={"configurable": {"thread_id": "s2"}})
        self.assertFalse(result["validation"]["passed"])
        self.assertIn("证据不足", result["answer"])

    def test_model_timeout_is_classified_and_does_not_loop(self):
        class TimeoutLLM:
            def complete(self, inputs, tools=None):
                raise TimeoutError("provider timeout")
        graph = build_graph(self.config, TimeoutLLM(), self.jobs, self.harness)
        result = graph.invoke({"session_id": "timeout", "user_query": "分析视频动作", "task_id": "unknown"},
                              config={"configurable": {"thread_id": "timeout"}})
        self.assertIn("模型调用失败", result["answer"])
        self.assertEqual(result["tool_count"], 0)

    def test_step_budget_stops_a_repeated_tool_loop(self):
        bounded = Harness(self.registry, TraceRecorder(self.config.trace_path), max_steps=1, max_tools=4, max_tokens=1000)
        mock = MockLLM([LLMResult("", [ToolCall("one", "get_analysis_status", '{"task_id":"unknown"}')], 1)])
        graph = build_graph(replace(self.config, max_steps=1), mock, self.jobs, bounded)
        result = graph.invoke({"session_id": "budget", "user_query": "分析视频动作", "task_id": "unknown"},
                              config={"configurable": {"thread_id": "budget"}})
        self.assertEqual(result["step_count"], 1)
        self.assertIn("证据不足", result["answer"])
        self.assertTrue(any(item["event"] == "step_budget_exhausted" for item in result["trace"]))

    def test_graph_tool_calls_enforce_authorization_validation_and_budget(self):
        bounded = Harness(self.registry, TraceRecorder(self.config.trace_path), max_steps=6, max_tools=2, max_tokens=1000)
        mock = MockLLM([LLMResult("", [
            ToolCall("bad-name", "delete_all", '{}'),
            ToolCall("bad-args", "get_analysis_status", '{"task_id":42}'),
            ToolCall("over-budget", "get_analysis_status", '{"task_id":"unknown"}'),
        ]), LLMResult("无法查询。", []), LLMResult("证据不足。", [])])
        graph = build_graph(self.config, mock, self.jobs, bounded)
        result = graph.invoke({"session_id": "safety", "user_query": "分析视频", "task_id": "unknown"},
                              config={"configurable": {"thread_id": "safety"}})
        self.assertEqual([x["result"]["error_type"] for x in result["tool_results"]], ["authorization", "validation", "budget"])
        records = [json.loads(line) for line in self.config.trace_path.read_text().splitlines()]
        self.assertEqual([x["call_id"] for x in records if x["event"] == "tool_call"], ["bad-name", "bad-args", "over-budget"])

    def test_comparison_cannot_select_unspecified_history(self):
        result=self.harness.call({'task_id':'current','user_query':'我进步了吗？','tool_count':0},
                                 'compare','compare_sessions',{'left_task_id':'current','right_task_id':'unrelated'})
        self.assertFalse(result['ok'])
        self.assertIn('未由用户明确指定',result['error'])

    def test_invalid_score_and_nonfinite_metrics_do_not_become_facts(self):
        from agent.evidence import fact_records, numeric_claim_failures
        facts = fact_records({"sync_score": 99, "correlation": 0, "rmse": 1, "mae": float('nan')}, "test")
        names = {f["metric_name"] for f in facts}
        self.assertNotIn("sync_score", names)
        self.assertNotIn("mae", names)
        self.assertEqual(numeric_claim_failures('correlation = 0.5', facts)[0]['metric'], 'correlation')

    def test_model_fabricated_metric_is_not_delivered(self):
        self.completed_job()
        mock = MockLLM([LLMResult('', [ToolCall('c', 'get_pressure_metrics', '{"task_id":"done"}')]),
                        LLMResult('已读取', []), LLMResult('sync_score = 999；足底压力 800 牛顿', [])])
        result = build_graph(self.config, mock, self.jobs, self.harness).invoke(
            {'session_id': 'badfact', 'user_query': '分析视频', 'task_id': 'done'},
            config={'configurable': {'thread_id': 'badfact'}})
        self.assertNotIn('999', result['answer'])
        self.assertNotIn('800', result['answer'])
        self.assertEqual(result['validation']['numeric_claim_failures'][0]['metric'], 'sync_score')

    def test_sqlite_checkpoint_survives_app_restart(self):
        first_model = MockLLM([LLMResult("你好", [])])
        with TestClient(create_app(self.config, first_model)) as client:
            self.assertEqual(client.post('/api/agent/chat', json={'message':'你好','session_id':'resume'}).status_code, 200)
        second_model = MockLLM([LLMResult("你好", [])])
        with TestClient(create_app(self.config, second_model)) as client:
            self.assertEqual(client.post('/api/agent/chat', json={'message':'继续','session_id':'resume'}).status_code, 200)
            self.assertIn('你好', str(second_model.inputs[0]))

    def test_second_service_cannot_take_over_active_jobs(self):
        with TestClient(create_app(self.config, MockLLM([]))):
            with self.assertRaises(RuntimeError):
                with TestClient(create_app(self.config, MockLLM([]))):
                    pass

    def test_stop_group_terminates_a_real_subprocess(self):
        import subprocess
        process = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)
        try:
            self.jobs._stop_group(process)
            self.assertIsNotNone(process.poll())
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

    def test_cv_timeout_retains_partial_output_but_hides_metrics(self):
        (self.root/'run_ski_pipeline.py').write_text("""import argparse,time,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('video');p.add_argument('--name');p.add_argument('--output-root');p.add_argument('--pipeline-id')
a=p.parse_args(); d=Path(a.output_root)/a.name/'review';d.mkdir(parents=True);(d/'pressure_curve_metrics.json').write_text(json.dumps({'sync_score':99}));time.sleep(30)
""")
        video=self.input_dir/'slow.mp4'; video.write_bytes(b'x')
        self.jobs.config = replace(self.config, cv_timeout_seconds=1)
        job=self.jobs.submit('slow.mp4')
        for _ in range(60):
            state=self.store.get_job(job['id'])
            if state['state'] in {'failed','completed','cancelled'}: break
            time.sleep(.1)
        self.assertEqual(state['state'],'failed')
        self.assertIn('超时',state['message'])
        self.assertTrue((Path(state['run_dir'])/'review'/'pressure_curve_metrics.json').is_file())
        self.assertFalse(self.registry.invoke('motion','get_pressure_metrics',{'task_id':job['id']})['ok'])

    def test_background_cv_adapter_and_api_status(self):
        (self.root / "run_ski_pipeline.py").write_text("""import argparse, json
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('video'); p.add_argument('--name'); p.add_argument('--output-root'); p.add_argument('--pipeline-id')
a=p.parse_args(); d=Path(a.output_root)/a.name/'review'; d.mkdir(parents=True, exist_ok=True)
(d/'pressure_curve_metrics.json').write_text(json.dumps({'sync_score': 71.0, 'turn_count': 2}))
""", encoding="utf-8")
        (self.input_dir / "demo.mp4").write_bytes(b"fake")
        app = create_app(self.config, MockLLM([LLMResult("你好", [], 1)]))
        with TestClient(app) as client:
            created = client.post("/api/agent/analyze", json={"video_path": "demo.mp4"})
            self.assertEqual(created.status_code, 202)
            task_id = created.json()["id"]
            for _ in range(30):
                state = client.get(f"/api/agent/tasks/{task_id}").json()
                if state["state"] in {"completed", "failed"}:
                    break
                time.sleep(0.1)
            self.assertEqual(state["state"], "completed")
            self.assertEqual(client.get(f"/api/agent/tasks/{task_id}/metrics").json()["sync_score"], 71.0)
            self.assertEqual(client.post("/api/agent/analyze", json={"video_path": "../outside.mp4"}).status_code, 400)
            chat = client.post("/api/agent/chat", json={"message": "你好", "session_id": "api-demo"})
            self.assertEqual(chat.status_code, 200)
            self.assertEqual(chat.json()["agent_role"], "coach")
            self.assertEqual(client.get("/api/agent/sessions/api-demo").status_code, 200)


if __name__ == "__main__":
    unittest.main()
