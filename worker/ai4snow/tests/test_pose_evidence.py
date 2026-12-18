"""Synthetic pose geometry, source validation and Coach handoff. No torch required."""

import json
import math
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent.coaching import update_profile
from agent.motion_report import extract_events, review_events
from agent.pose_evidence import annotate, frame_angles, summarize, verified_pose
from agent.video_coach import (
    check_plan,
    personal_pose_question,
    pose_details,
    prompt_for,
    render_review,
    review_packet,
)

TASK = "abcdef1234567890"
POINTS = [[10, 10, 0.8], [30, 10, 0.8], [10, 20, 0.8], [30, 20, 0.8], [20, 20, 0.8], [40, 20, 0.8]]


def sequence(mid):
    return [[145, 151]] * 10 + [mid] * 10 + [[155, 165]] * 10


def event(turn, mid):
    start = turn * 30
    return dict(
        turn_id=turn,
        start_frame=start,
        end_frame=start + 29,
        start_sec=start / 30,
        end_sec=(start + 29) / 30,
        apex_sec=None,
        max_abs_deviation_sec=(start + 8) / 30,
        max_abs_deviation=1 / turn,
        continuous=True,
        pose={
            **summarize(sequence(mid)),
            "task_id": TASK,
            "turn_id": turn,
            "frames": [start, start + 29],
            "source": TASK + "_rtmpose_keypoints.pt",
        },
    )


class PoseTests(unittest.TestCase):
    def setUp(self):
        self.profile = update_profile({}, "我是单板初学者")
        self.data = dict(
            job_id=TASK,
            analysis_window_start=0,
            analysis_window_end=92,
            motion_events=[event(1, None), event(2, [90, 95])],
        )
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.folder = self.root / "output" / "runs" / TASK
        self.folder.mkdir(parents=True)
        self.job = dict(id=TASK, state="completed", run_dir=str(self.folder))
        self.cfg = SimpleNamespace(root=self.root, cv_python="unused")
        self.path = self.folder / (TASK + "_rtmpose_keypoints.pt")

    def packet(self, query="分析这段滑行", prior=None):
        return review_packet(
            dict(user_query=query, coach_profile=self.profile, task_id=TASK, prior_review=prior or {}),
            self.data,
        )

    def test_projection(self):
        self.assertEqual(frame_angles(POINTS, POINTS, True, False), [90, 90])
        self.assertIsNone(frame_angles(POINTS, POINTS, False, False))
        self.assertIsNone(frame_angles(POINTS, POINTS, True, True))

    def test_reject_weak_nonfinite_short_and_unstable_joints(self):
        for bad in ([10, 30, 0.8], [11, 20, 0.8], [20, 20, 0.01], [math.nan, 20, 0.8]):
            points = POINTS[:4] + [bad, POINTS[5]]
            self.assertIsNone(frame_angles(points, POINTS, True, False))
            self.assertIsNone(frame_angles(POINTS, points, True, False))

    def test_bilateral_pattern_and_quality(self):
        for mid, pattern in (
            ([120, 125], "smaller_middle"),
            ([175, 179], "larger_middle"),
            ([108, 158], "mixed"),
        ):
            self.assertEqual(summarize(sequence(mid))["pattern"], pattern)
        self.assertEqual(summarize([[120, 140]] * 14)["status"], "insufficient")
        self.assertNotIn("phases", summarize(sequence(None)))

    def test_mismatch_tampering_and_nan(self):
        for k, v in (
            ("task_id", "other"),
            ("frames", [1, 2]),
            ("turn_id", 4),
            ("source", "other.pt"),
            ("pattern", "mixed"),
        ):
            e = event(2, [90, 95])
            e["pose"][k] = v
            self.assertIsNone(verified_pose(TASK, e))
        for k, v in (("valid", 100), ("frames", 1), ("median_deg", [math.nan, 80])):
            e = event(2, [90, 95])
            e["pose"]["phases"][1][k] = v
            self.assertIsNone(verified_pose(TASK, e))

    def test_default_replay_avoids_bad_pose(self):
        p = self.packet()
        self.assertEqual(p["choices"], [2])
        self.assertEqual(p["options"], ["balance"])
        self.assertIn("smaller_middle", prompt_for(p, []))
        self.assertNotIn("insufficient", prompt_for(p, []))
        self.assertIn("有效 10/10", pose_details(p))

    def test_named_weak_turn_stays_weak(self):
        p = self.packet("第一弯屈膝够吗？")
        self.assertEqual(p["choices"], [1])
        plan = check_plan('{"turn_id":2,"focus":"balance","question":"膝盖已经受伤，是否应该跳？"}', p, [])
        text = render_review(p, plan, self.profile)
        self.assertIn("中段缺少可靠", text)
        self.assertNotIn("受伤", text)
        self.assertNotIn("°", pose_details(p))
        self.assertIn("turn_id", plan["rejected"])

    def test_hypothesis_and_ambiguous_projection(self):
        for mid, meaning in (
            ([90, 95], "可能对应中段屈腿"),
            ([168, 175], "可能对应中段伸腿"),
            ([125, 160], "暂时无法判断"),
        ):
            self.data["motion_events"] = [event(2, mid)]
            p = self.packet("第二弯是不是重心后坐？")
            answer = render_review(p, check_plan("{}", p, []), self.profile)
            self.assertIn(meaning, answer)
            self.assertIn("不能据此确认后坐", answer)

    def test_balance_focus_survives_followup(self):
        p = self.packet("那下次怎么练？", dict(turn_id=2, discipline="snowboard", focus="balance"))
        self.assertEqual(p["options"], ["balance"])
        self.assertTrue(personal_pose_question("膝盖弯得够吗？", True))
        self.assertFalse(personal_pose_question("我想学屈伸怎么练？", True))

    def test_window_clock_and_gap(self):
        path = self.root / "series.csv"
        path.write_text("frame,time_sec,turn_id,is_apex,deviation\n30,0,1,0,0\n31,0.1,1,1,1\n32,0.2,1,0,0\n")
        e = extract_events(path, window_start=30)[0]
        self.assertTrue(e["continuous"])
        self.assertAlmostEqual(e["apex_sec"], 3.1)
        path.write_text(path.read_text() + "34,0.4,1,0,0\n")
        self.assertFalse(extract_events(path, window_start=30)[0]["continuous"])

    @patch("agent.pose_evidence._run")
    def test_no_untrusted_cache_or_pending_job(self, run):
        self.path.symlink_to(self.root / "outside.pt")
        (self.root / "outside.pt").write_bytes(b"bad")
        evs = review_events(self.data)
        self.assertEqual(annotate(self.cfg, self.job, self.data, evs), "unavailable")
        self.path.unlink()
        self.path.write_bytes(b"bad")
        for job in (
            dict(self.job, id="other"),
            dict(self.job, state="cancelled"),
            dict(self.job, run_dir=str(self.root)),
        ):
            self.assertEqual(annotate(self.cfg, job, self.data, evs), "unavailable")
        run.assert_not_called()

    @patch("agent.pose_evidence._run")
    def test_read_failure_is_local_and_does_not_erase_metrics(self, run):
        self.path.write_bytes(b"bad")
        evs = review_events(self.data)
        for e in evs:
            e.pop("pose")
        for err, status in ((subprocess.TimeoutExpired("cv", 15), "timeout"), (OSError(), "read_error")):
            run.side_effect = err
            self.assertEqual(annotate(self.cfg, self.job, self.data, evs), status)
            self.assertIsNone(self.packet()["pose"])
            self.assertEqual(len(review_events(self.data)), 2)
        run.side_effect = None
        run.return_value = json.dumps({"1": summarize(sequence(None)), "2": summarize(sequence([90, 95]))})
        self.assertEqual(annotate(self.cfg, self.job, self.data, evs), "ok")
        self.assertEqual(self.packet()["choices"], [2])
