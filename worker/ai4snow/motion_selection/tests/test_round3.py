from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

from evaluators.base import EvaluatorContext
from evaluators.casi_evaluator import CASIEvaluator
from evaluators.common import adapt_keypoints_to_dict
from motion_selection.round2.adapter import TemporalRange
from motion_selection.round3.fast_path import evaluate_selected_evidence


def _pose(frame_count: int = 90) -> dict[str, np.ndarray]:
    timestamps = np.arange(frame_count, dtype=np.float64) / 30.0
    keypoints = np.zeros((frame_count, 17, 3), dtype=np.float32)
    base_x = np.asarray([50, 48, 52, 46, 54, 42, 58, 38, 62, 34, 66, 44, 56, 43, 57, 42, 58], dtype=np.float32)
    base_y = np.asarray([20, 18, 18, 19, 19, 38, 38, 52, 52, 63, 63, 65, 65, 83, 83, 101, 101], dtype=np.float32)
    phase = np.linspace(0.0, 4.0 * np.pi, frame_count, dtype=np.float32)
    keypoints[:, :, 0] = base_x[None, :] + 2.0 * np.sin(phase)[:, None]
    keypoints[:, :, 1] = base_y[None, :] + 1.5 * np.cos(phase)[:, None]
    keypoints[:, :, 2] = 0.9
    return {
        "keypoints": keypoints,
        "timestamps": timestamps,
        "source_frame_index": np.arange(frame_count, dtype=np.int64),
    }


def _context(review_dir: Path) -> EvaluatorContext:
    return EvaluatorContext(
        run_name="round3_test",
        pipeline_id="casi",
        analysis_style="default",
        input_path=review_dir / "input.mp4",
        keypoint_cache_path=review_dir / "pose.pt",
        overlay_path=review_dir / "overlay.mp4",
        compare_path=review_dir / "compare.mp4",
        review_dir=review_dir,
        output_dir=review_dir,
        python_bin=sys.executable,
        fps=30.0,
        frame_count=90,
    )


def _processed_evaluator(context: EvaluatorContext, keypoints: np.ndarray) -> CASIEvaluator:
    evaluator = CASIEvaluator(context)
    for row in keypoints:
        evaluator.process_frame(None, adapt_keypoints_to_dict(row))
    return evaluator


def test_compute_metrics_matches_research_finalize_without_writing(tmp_path: Path) -> None:
    pose = _pose()
    compute_dir = tmp_path / "compute_only"
    compute_evaluator = _processed_evaluator(_context(compute_dir), pose["keypoints"])
    compute_metrics = compute_evaluator.compute_metrics()
    assert not compute_dir.exists()

    artifact_dir = tmp_path / "research"
    research_evaluator = _processed_evaluator(_context(artifact_dir), pose["keypoints"])
    artifacts = research_evaluator.finalize()
    persisted_metrics = json.loads(Path(artifacts["metrics_path"]).read_text(encoding="utf-8"))
    assert compute_metrics == persisted_metrics
    assert (artifact_dir / "casi_timeseries.csv").is_file()
    assert (artifact_dir / "casi_beginner_snapshot.png").is_file()


def test_selected_evidence_returns_one_structured_aggregate_without_artifacts(tmp_path: Path, monkeypatch) -> None:
    pose = _pose()
    monkeypatch.chdir(tmp_path)
    ranges = [
        TemporalRange(0, 30, 0.0, 1.0),
        TemporalRange(30, 60, 1.0, 2.0),
        TemporalRange(60, 90, 2.0, 3.0),
    ]
    result, runtime = evaluate_selected_evidence(pose, ranges, run_name="synthetic")
    assert result["mode"] == "production_metric"
    assert not result["artifacts_enabled"]
    assert result["aggregate"]["valid"]
    assert result["aggregate"]["segment_count"] == 3
    assert result["aggregate"]["frame_count"] == 90
    assert runtime["artifact_s"] == 0.0
    assert list(tmp_path.iterdir()) == []
