"""Video teaching acceptance tests with isolated SQLite, synthetic curves and scripted models."""

import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from agent.api import create_app
from agent.coaching import update_profile
from agent.config import CONFIG
from agent.llm import LLMResult, MockLLM
from agent.video_coach import check_plan, retrieve_lessons, review_packet

QUESTION = "出弯和下一个弯之间有没有短暂停顿？"
HIT = dict(
    id="jsba-manual-zh-21",
    system="JSBA",
    kind="manual",
    lang="zh",
    section="转弯",
    title="弯的形成",
    printed=21,
    pdf_page=9,
    text="回转期和换刃期连接不同阶段，测试私有内容。",
)


def suggestion(**fields):
    plan = dict(focus="rhythm", turn_id=2, question=QUESTION, ids=[HIT["id"]])
    return LLMResult(json.dumps({**plan, **fields}, ensure_ascii=False), [], 25)


class VideoCoachTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = replace(
            CONFIG,
            root=self.root,
            api_key="",
            db_path=self.root / "jobs.sqlite",
            trace_path=self.root / "trace",
            input_dir=self.root,
            rag_mode="local",
        )
        self.review = self.root / "run" / "review"
        self.review.mkdir(parents=True)
        self.metrics = {
            "analysis_window_start": 0,
            "analysis_window_end": 90,
            "sync_score": 100,
            "correlation": 1,
            "rmse": 0,
        }
        (self.review / "pressure_curve_metrics.json").write_text(json.dumps(self.metrics))
        (self.review / "pressure_curve_timeseries.csv").write_text(
            "frame,time_sec,turn_id,is_apex,deviation\n0,0,1,0,0.99\n20,2,1,1,0.1\n"
            "21,2.1,2,0,0.2\n30,3,2,1,0.7\n40,4,2,0,0.4\n41,4.1,3,0,0.1\n60,6,3,1,0.3\n"
            "90,9,4,0,0.2\n120,12,4,1,1\n"
        )
        self.model = MockLLM([suggestion(), suggestion(), suggestion()])
        self.query = "我是单板初学者，结合 JSBA 看看这段视频，下次重点练什么？"
        retrieval = patch("agent.teaching_rag.lookup", return_value={"mode": "bm25", "hits": [HIT]})
        self.lookup = retrieval.start()
        self.addCleanup(retrieval.stop)

    def upload(self, query=None, tid="a"):
        with TestClient(create_app(self.cfg, self.model)) as c:
            store = c.app.state.store
            store.create_job(tid, "demo.mov")
            store.update_job(tid, "running", run_dir=str(self.review.parent))
            store.add_message("s", "m" + tid, "user", query or self.query, "demo.mov")
            store.register_analysis("m" + tid, "s", tid, query or self.query, "demo.mov")
            store.update_job(tid, "completed")
            for _ in range(60):
                req = store.analyses("s")[-1]
                if req["state"] in ("completed", "failed"):
                    break
                time.sleep(0.05)
            self.assertEqual(req["state"], "completed")
            return req["answer"]

    def ask(self, q, tid="a"):
        with TestClient(create_app(self.cfg, self.model)) as c:
            r = c.post("/api/agent/chat", json={"session_id": "s", "task_id": tid, "message": q})
            r.raise_for_status()
            return r.json()

    @patch("agent.pose_evidence._run")
    def test_pose_evidence_flows_through_harness_and_scoped_followup(self, reader):
        from agent.pose_evidence import summarize

        tid = "a123456789000000"
        run = self.root / "output" / "runs" / tid
        run.mkdir(parents=True)
        self.review = self.review.rename(run / "review")
        (run / (tid + "_rtmpose_keypoints.pt")).write_bytes(b"mock")
        (self.review / "pressure_curve_timeseries.csv").write_text(
            "frame,time_sec,turn_id,is_apex,deviation\n"
            + "".join(f"{i},{i / 30},2,0,0.2\n" for i in range(30, 60))
        )
        reader.return_value = json.dumps(
            {"2": summarize([[155, 160]] * 10 + [[95, 100]] * 10 + [[150, 165]] * 10)}
        )
        self.model.results[0] = suggestion(focus="balance", question="膝盖已经过度弯曲，是否需要改正？")
        answer = self.upload("我是单板初学者，第二弯屈膝够吗？", tid)
        self.assertIn("可能对应中段屈腿", answer)
        self.assertNotIn("已经过度", answer)
        self.assertIn("1.33–1.63 秒", answer)
        self.assertIn("smaller_middle", str(self.model.inputs))
        self.assertNotIn(str(self.root), str(self.model.inputs))
        result = self.ask("我是不是重心后坐？", tid)
        self.assertIn("无法确定身体重心", result["answer"])
        self.assertEqual(result["validation"]["review"]["pose"]["task_id"], tid)
        self.assertEqual(self.ask("那我下次怎么练？", tid)["validation"]["review"]["focus"], "balance")
        reader.reset_mock()
        self.ask("sync_score是多少？", tid)
        with TestClient(create_app(self.cfg, self.model)) as c:
            d = c.post(
                "/api/agent/chat", json={"session_id": "other", "task_id": tid, "message": "分析我的视频"}
            )
            self.assertEqual(d.status_code, 403)
        reader.assert_not_called()

    def test_handoff_and_restarted_followup(self):
        answer = self.upload()
        self.assertIn("第 2 个候选弯", answer)
        self.assertIn("3.00 秒", answer)
        self.assertIn("第 3 段", answer)
        self.assertIn(QUESTION, answer)
        self.assertIn("书页 21", answer)
        self.assertNotIn("12.00", answer)
        self.assertNotIn("测试私有内容", str(self.model.inputs))
        self.assertNotIn("测试私有内容", self.cfg.trace_path.read_text())
        self.assertNotIn("视频", self.lookup.call_args.args[1])
        result = self.ask("那我下次怎么练？")
        self.assertIn("练习顺序", result["answer"])
        self.assertIn("JSBA", self.lookup.call_args.args[1])
        self.assertEqual(result["validation"]["review"]["turn_id"], 2)
        self.assertEqual(result["validation"]["review"]["rejected"], [])
        self.assertNotIn("Observed Facts", str(self.model.inputs[-1]))
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(len(self.model.inputs), 2)

    def test_no_video_does_not_search_other_tasks(self):
        result = self.ask("这段视频该怎么练？", None)
        self.assertIn("还没有关联视频", result["answer"])
        self.assertEqual((result["tool_calls"], result["token_usage"]), (0, 0))

    def test_default_anchor_is_deterministic_and_distinct_from_contrast(self):
        self.model.results[0] = suggestion(turn_id=3)
        self.assertIn("第 2 个候选弯", self.upload())
        d = self.ask("重新看这段视频，建议怎么练？")
        review = d["validation"]["review"]
        self.assertEqual(review["turn_id"], 2)
        self.assertIsNone(review["contrast_id"])
        d = self.ask("分析一下这段视频")
        review = d["validation"]["review"]
        self.assertEqual((review["turn_id"], review["contrast_id"]), (2, 3))

    def test_reject_bad_fields_independently(self):
        self.model.results[0] = suggestion(turn_id=4, ids=["nonexistent"])
        text = self.upload()
        self.assertIn(QUESTION, text)
        self.assertNotIn("书页 21", text)
        self.assertIn("第 2 个候选弯", text)
        self.model.results[0] = suggestion(question="你的刃角已经达到六十度，应该高速换刃吗？")
        result = self.ask("第二个弯怎么样？")
        self.assertIn("question", result["validation"]["review"]["rejected"])
        self.assertNotIn("六十度", result["answer"])
        self.assertIn("书页 21", result["answer"])

    def test_explicit_turn_and_missing_turn_do_not_default_to_largest(self):
        self.upload()
        d = self.ask("第三个弯怎么样？")
        self.assertIn("第 3 个候选弯", d["answer"])
        self.assertEqual(d["validation"]["review"]["turn_id"], 3)
        unknown = self.ask("第九个弯呢？")
        self.assertIn("没有找到第 9", unknown["answer"])
        self.assertFalse(unknown["validation"]["review"]["sources"])
        self.assertEqual(unknown["token_usage"], 0)
        self.assertNotIn("候选转弯 2", unknown["answer"])

    def test_bare_board_answer_and_normalized_question(self):
        self.upload("分析这段视频，重点练什么？")
        self.model.results[0] = suggestion(question="回看第二个弯时，你能否看清出弯到换刃的衔接是否连贯？")
        d = self.ask("单板")
        self.assertEqual(d["validation"]["review"]["discipline"], "snowboard")
        self.assertIn("能否看清出弯到换刃", d["answer"])
        self.assertNotIn("单板还是双板", d["answer"])
        self.assertIn("练习顺序", d["answer"])

    def test_learner_feedback_is_not_a_diagnosis_and_can_be_corrected(self):
        self.upload()
        d = self.ask("我回看了，出弯时有停顿")
        self.assertEqual(d["validation"]["review"]["learner_report"], "pause")
        self.assertIn("你回看时提到", d["answer"])
        d = self.ask("再看一遍，没有停顿")
        self.assertEqual(d["validation"]["review"]["learner_report"], "smooth")
        self.assertIn("保留这个节奏", d["answer"])

    def test_do_not_progress_if_learner_cannot_stop(self):
        self.upload()
        stopped = self.ask("我还停不稳")
        self.assertIn("暂停连续转弯", stopped["answer"])
        self.assertEqual(stopped["validation"]["review"]["rejected"], [])
        self.assertEqual(stopped["token_usage"], 0)
        self.assertNotIn("连接两个弯", self.ask("那下次怎么练？")["answer"].split("Observed Facts")[0])
        self.assertIn("练习顺序", self.ask("我现在能停稳了")["answer"])

    def test_metric_detour_and_new_topic(self):
        self.upload()
        self.ask("sync_score是多少？")
        self.assertIn("练习顺序", self.ask("那我怎么练？")["answer"])
        separate = self.ask("JSBA 压力小回转怎么练？")
        self.assertEqual(separate["tool_calls"], 0)
        self.assertNotIn("第 2 段", separate["answer"])

    def test_changed_priority_overrides_older_goal(self):
        self.upload("我是单板初学者，帮我看看视频里的落叶飘")
        d = self.ask("这段视频我不想再练落叶飘，想改善换刃，应该怎么练？")
        self.assertEqual(d["validation"]["review"]["focus"], "edge")
        self.assertNotIn("落叶飘", d["answer"])

    def test_conversation_before_handoff_completes(self):
        with TestClient(create_app(self.cfg, self.model)) as c:
            store = c.app.state.store
            store.create_job("a", "demo.mov")
            store.update_job("a", "running", run_dir=str(self.review.parent))
            store.add_message("s", "ma", "user", self.query, "demo.mov")
            store.register_analysis("ma", "s", "a", self.query, "demo.mov")
            c.post(
                "/api/agent/chat", json={"session_id": "s", "task_id": "a", "message": "我的前刃角度是多少？"}
            ).raise_for_status()
            store.update_job("a", "completed")
            for _ in range(60):
                if store.analyses("s")[0]["state"] == "completed":
                    break
                time.sleep(0.05)
        d = self.ask("那我怎么练？")
        self.assertIn("练习顺序", d["answer"])
        self.assertEqual(d["validation"]["review"]["systems"], ["JSBA"])

    def test_non_snowboard_does_not_inherit_material(self):
        self.upload()
        self.lookup.reset_mock()
        answer = self.upload("我是双板初学者，分析我的视频", "b")
        self.assertIn("双板", answer)
        self.assertNotIn("JSBA", answer)
        self.lookup.assert_not_called()

    def test_missing_csv_and_invalid_draft(self):
        (self.review / "pressure_curve_timeseries.csv").unlink()
        self.model.results[0] = LLMResult("你重心后坐，刃角 90 度", [], 7)
        answer = self.upload("帮我分析一下视频")
        self.assertIn("只有汇总指标", answer)
        self.assertIn("单板还是双板", answer)
        self.assertNotIn("后坐", answer)
        self.lookup.assert_not_called()

    def test_failure_keeps_measurements_without_unsupported_citations(self):
        self.lookup.return_value = {"mode": "unavailable", "hits": []}
        with patch.object(self.model, "complete", side_effect=TimeoutError):
            answer = self.upload()
        self.assertIn("教练服务暂不可用", answer)
        self.assertIn("sync_score", answer)
        self.assertNotIn("书页", answer)

    def test_badge_is_never_an_instruction(self):
        self.lookup.return_value = {"mode": "badge", "hits": [dict(HIT, kind="badge")]}
        packet = review_packet(
            dict(user_query=self.query, task_id="a", coach_profile=update_profile({}, self.query)), {}
        )
        self.assertFalse(retrieve_lessons(self.cfg, packet)[0])
        for raw in ("[1]", '{"focus":[],"turn_id":true,"question":1,"ids":[{}]}', '{"turn_id":900}'):
            plan = check_plan(raw, packet, [])
            self.assertEqual(plan["rejected"][0] in ("focus", "format"), True)
            self.assertIsNone(plan["turn_id"])
            self.assertFalse(plan["refs"])

    def test_rag_disabled_keeps_coach_but_skips_retrieval(self):
        self.cfg = replace(self.cfg, rag_mode="off")
        self.assertIn(QUESTION, self.upload())
        self.lookup.assert_not_called()
        d = self.ask("我的前刃角度是多少？")
        self.assertEqual((d["tool_calls"], d["token_usage"]), (0, 0))
        self.assertIn("不能", d["answer"])
