"""Integration checks on isolated SQLite files. No network or model weights."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import patch

from fastapi.testclient import TestClient

from agent.api import create_app
from agent.config import CONFIG
from agent.llm import LLMResult, MockLLM


class SessionFlowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.cfg = replace(
            CONFIG,
            api_key="",
            root=root,
            input_dir=root,
            db_path=root / "jobs.sqlite",
            trace_path=root / "trace.jsonl",
        )
        for name in ("a.mov", "b.mov"):
            (root / name).write_bytes(b"fixture")

    def test_concurrent_submission_and_invalid_binding(self):
        app = create_app(self.cfg)
        data = dict(session_id="s", request_id="m", original_message="分析视频", video_path="a.mov")
        with TestClient(app) as c, patch.object(app.state.jobs.pool, "submit") as launch:
            store = app.state.store
            store.add_message("s", "m", "user", "分析视频", "a.mov")
            self.assertEqual(
                c.post("/api/agent/analyze", json={**data, "original_message": "冲突"}).status_code, 400
            )
            self.assertFalse(store.recent_jobs())
            with ThreadPoolExecutor(2) as pool:
                results = list(pool.map(lambda _: c.post("/api/agent/analyze", json=data), range(2)))
            self.assertEqual([r.status_code for r in results], [202, 202])
            self.assertEqual(launch.call_count, 1)
            tid = results[0].json()["id"]
            self.assertEqual(tid, results[1].json()["id"])
            self.assertEqual(store.message("s", "m")["task_id"], tid)
            self.assertEqual(store.analyses("s")[0]["state"], "disabled")
            self.assertEqual(
                c.post("/api/agent/analyze", json={**data, "video_path": "b.mov"}).status_code, 400
            )
            self.assertNotIn("video_path", results[1].json())
            for viewer, expected in [("s", [tid]), ("other", [])]:
                tasks = c.get("/api/agent/tasks", params={"session_id": viewer}).json()["tasks"]
                tools = app.state.harness.call({"session_id": viewer}, "motion", "list_recent_sessions", {})
                self.assertEqual([j["id"] for j in tasks], expected)
                self.assertEqual([j["id"] for j in tools["data"]], expected)
            for suffix in ("", "/video", "/metrics"):
                self.assertEqual(
                    c.get("/api/agent/tasks/" + tid + suffix + "?session_id=other").status_code, 403
                )
            self.assertEqual(c.delete("/api/agent/tasks/" + tid + "?session_id=other").status_code, 403)
            self.assertEqual(c.delete("/api/agent/tasks/" + tid + "?session_id=s").status_code, 202)
            self.assertEqual(c.post("/api/agent/analyze", json=data).json()["state"], "cancelled")
            self.assertEqual(launch.call_count, 1)

    def test_same_turn_replay_is_durable_and_other_session_remains_available(self):
        entered, release = Event(), Event()

        class Slow:
            calls = 0

            def complete(self, inputs, tools=None):
                self.calls += 1
                entered.set()
                release.wait(5)
                return LLMResult("原回复", [], 8)

        model = Slow()
        app = create_app(self.cfg, model)
        data = dict(session_id="s", message_id="m", message="你好")
        with TestClient(app) as c, ThreadPoolExecutor(3) as pool:
            app.state.store.add_message("s", "m", "user", "你好")

            def ask():
                return c.post("/api/agent/chat", json=data).json()

            first = pool.submit(ask)
            self.assertTrue(entered.wait(3))
            second = pool.submit(ask)
            try:
                other = pool.submit(
                    c.post,
                    "/api/agent/sessions/other/messages",
                    json=dict(message_id="x", role="user", content="另一会话"),
                )
                self.assertEqual(other.result(timeout=2).status_code, 200)
            finally:
                release.set()
            self.assertEqual(first.result()["answer"], second.result()["answer"])
            self.assertEqual(model.calls, 1)
        with TestClient(create_app(self.cfg, model)) as c:
            self.assertEqual(ask()["answer"], "原回复")
            self.assertEqual(model.calls, 1)
            self.assertEqual(len(c.get("/api/agent/sessions/s/messages").json()["messages"]), 2)

    def test_no_key_does_not_replay_old_questions_on_restart(self):
        app = create_app(self.cfg)
        with TestClient(app) as c, patch.object(app.state.jobs.pool, "submit"):
            data = dict(session_id="s", request_id="m", original_message="看看视频", video_path="a.mov")
            tid = c.post("/api/agent/analyze", json=data).json()["id"]
            self.assertEqual(
                c.post("/api/agent/chat", json=dict(session_id="s", message="分析进度")).json()[
                    "token_usage"
                ],
                0,
            )
            app.state.store.update_job(tid, "completed")
        model = MockLLM([])
        app = create_app(self.cfg, model)
        with TestClient(app):
            self.assertIsNone(app.state.store.claim_ready_analysis())
            self.assertFalse(model.inputs)

    def test_large_session_is_not_truncated_mid_json(self):
        app = create_app(self.cfg, MockLLM([]))
        with TestClient(app):
            value = {"answer": "雪" * 51000}
            app.state.store.save_session("s", value)
            self.assertEqual(app.state.store.get_session("s")["summary"], value)

    def test_web_assets_and_static_boundary(self):
        with TestClient(create_app(self.cfg)) as c:
            html = c.get("/").text
            for name in ("chat.css", "chat.js"):
                self.assertIn("static/" + name, html)
                self.assertEqual(c.get("/static/" + name).status_code, 200)
            self.assertEqual(c.get("/static/api.py").status_code, 404)
            self.assertEqual(c.get("/static/.env.agent").status_code, 404)

    def test_metric_followup_reads_only_current_evidence(self):
        model = MockLLM([])
        app = create_app(self.cfg, model)
        with patch("agent.store.AgentStore.claim_ready_analysis", return_value=None), TestClient(app) as c:
            store = app.state.store
            folder = self.cfg.root / "review"
            folder.mkdir()
            metrics = dict(
                sync_score=100, correlation=1, rmse=0, analysis_window_start=0, analysis_window_end=44
            )
            path = folder / "pressure_curve_metrics.json"
            path.write_text(json.dumps(metrics))
            csv_path = folder / "pressure_curve_timeseries.csv"
            csv_path.write_text(
                "frame,time_sec,turn_id,is_apex,deviation\n0,0,1,1,0.1\n44,1.5,1,0,0.2\n51,1.7,2,1,0.3\n"
            )
            store.create_job("owned", "a.mov")
            store.register_analysis("req", "owner", "owned", "分析")
            store.update_job("owned", "completed", run_dir=str(self.cfg.root))

            def ask(q):
                return c.post("/api/agent/chat", json={"session_id": "owner", "message": q}).json()

            with patch.object(app.state.jobs.pool, "submit", side_effect=AssertionError("unexpected CV")):
                result = ask("刚才视频的同步指标是多少？")
                self.assertIn("sync_score：100", result["answer"])
                self.assertEqual(result["tool_calls"], 1)
                self.assertEqual(result["token_usage"], 0)
                self.assertTrue(result["validation"]["passed"])
                events = ask("候选转弯时间点")["answer"]
                self.assertIn("候选转弯 1", events)
                self.assertNotIn("候选转弯 2", events)
                path.write_text("{broken")
                self.assertFalse(ask("sync_score")["validation"]["passed"])
                self.assertEqual(model.inputs, [])

    def test_repeated_tools_keep_one_snapshot_not_mixed_tasks(self):
        from agent.harness import Harness

        def metric(task, count):
            return {
                "tool": "get_pressure_metrics",
                "result": {"ok": True, "data": {"job_id": task, "turn_count": count}},
            }

        state = {
            "task_id": "a",
            "task_type": "motion",
            "answer": "查看指标",
            "tool_results": [metric("a", 1), metric("a", 2), metric("b", 3)],
        }
        app = create_app(self.cfg)
        with TestClient(app):
            facts = app.state.harness.validate_evidence(state)["facts"]
            self.assertEqual([(r["source_task_id"], r["metric_value"]) for r in facts], [("a", 2)])
            self.assertEqual(Harness.current_metrics({"tool_results": state["tool_results"]}), {})

    def test_checkpoint_only_history_keeps_its_ids_when_migrated(self):
        model = MockLLM([LLMResult("旧回复", [], 2)])
        with TestClient(create_app(self.cfg, model)) as c:
            c.post("/api/agent/chat", json={"session_id": "old", "message": "你好"}).raise_for_status()
            url = "/api/agent/sessions/old/messages"
            old = c.get(url).json()["messages"]
            self.assertEqual([r["content"] for r in old], ["你好", "旧回复"])
            c.post(url, json={"message_id": "new", "role": "user", "content": "继续"}).raise_for_status()
            records = c.get(url).json()["messages"]
            self.assertEqual([r["message_id"] for r in records], [r["message_id"] for r in old] + ["new"])

    def test_greeting_omits_history_without_erasing_it(self):
        model = MockLLM([LLMResult(text, [], 1) for text in ("旧的训练安排", "你好", "继续")])
        with TestClient(create_app(self.cfg, model)) as c:
            for message in ("请讲讲单板落叶飘", "你好", "那我下次怎么练"):
                c.post("/api/agent/chat", json={"session_id": "s", "message": message}).raise_for_status()
            self.assertNotIn("旧的训练安排", str(model.inputs[1]))
            self.assertNotIn("tool_results", str(model.inputs[1]))
            self.assertIn("旧的训练安排", str(model.inputs[2]))
