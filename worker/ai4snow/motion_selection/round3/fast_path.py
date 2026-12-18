"""Artifact-free CASI path for selected temporal evidence."""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from evaluators.base import EvaluatorContext
from evaluators.casi_evaluator import CASIEvaluator
from evaluators.common import adapt_keypoints_to_dict
from motion_selection.features import CandidateWindow, SelectionConfig, compute_candidates
from motion_selection.round2.adapter import TemporalRange, slice_pose_sequence
from motion_selection.round2.protocol import aggregate_segments
from motion_selection.selector import select_segments


def _fps(timestamps: np.ndarray) -> float:
    return float(1.0 / np.median(np.diff(timestamps))) if len(timestamps) > 1 else 30.0


def compute_pose_metrics(
    keypoints: np.ndarray,
    timestamps: np.ndarray,
    *,
    run_name: str,
) -> dict[str, Any]:
    """Run the unchanged CASI numeric core without touching the filesystem."""
    placeholder = Path(".")
    context = EvaluatorContext(
        run_name=run_name,
        pipeline_id="casi",
        analysis_style="default",
        input_path=placeholder,
        keypoint_cache_path=placeholder,
        overlay_path=placeholder,
        compare_path=placeholder,
        review_dir=placeholder,
        output_dir=placeholder,
        python_bin=sys.executable,
        fps=_fps(timestamps),
        frame_count=len(keypoints),
    )
    evaluator = CASIEvaluator(context)
    for row in keypoints:
        evaluator.process_frame(None, adapt_keypoints_to_dict(row))
    return evaluator.compute_metrics()


def select_evidence_ranges(
    *,
    states: np.ndarray,
    state_timestamps: np.ndarray,
    quality_mask: np.ndarray,
    pose_timestamps: np.ndarray,
    pose_boxes: np.ndarray,
    wam_timestamps: np.ndarray,
    wam_action_probability: np.ndarray,
    config: SelectionConfig,
) -> tuple[list[TemporalRange], list[CandidateWindow]]:
    """Apply the frozen Round1 candidate and selection implementations."""
    candidates, _ = compute_candidates(
        states=states,
        timestamps=state_timestamps,
        quality_mask=quality_mask,
        pose_timestamps=pose_timestamps,
        pose_boxes=pose_boxes,
        wam_timestamps=wam_timestamps,
        wam_action_probability=wam_action_probability,
        config=config,
    )
    selected = select_segments(candidates, config)
    ranges = [
        TemporalRange(
            start_state_frame=window.start,
            stop_state_frame=window.stop,
            start_sec=window.start_sec,
            end_sec=window.end_sec,
        )
        for window in selected
    ]
    return ranges, selected


def evaluate_selected_evidence(
    pose: dict[str, np.ndarray],
    ranges: list[TemporalRange],
    *,
    run_name: str,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Slice three windows, compute each local temporal metric, then aggregate once."""
    slice_started = time.perf_counter()
    slices = [slice_pose_sequence(pose, temporal_range) for temporal_range in ranges]
    pose_slice_s = float(time.perf_counter() - slice_started)

    metric_started = time.perf_counter()
    segments = [
        {
            "segment": index,
            "range": temporal_range.to_dict(),
            "pose_frame_start": int(sliced["source_frame_index"][0]),
            "pose_frame_end_inclusive": int(sliced["source_frame_index"][-1]),
            "metrics": compute_pose_metrics(
                sliced["keypoints"],
                sliced["timestamps"],
                run_name=f"{run_name}_segment_{index}",
            ),
        }
        for index, (temporal_range, sliced) in enumerate(zip(ranges, slices), start=1)
    ]
    metric_core_s = float(time.perf_counter() - metric_started)

    aggregation_started = time.perf_counter()
    aggregate = aggregate_segments(segments)
    aggregation_s = float(time.perf_counter() - aggregation_started)
    return {
        "mode": "production_metric",
        "artifacts_enabled": False,
        "ranges": [temporal_range.to_dict() for temporal_range in ranges],
        "segments": segments,
        "aggregate": aggregate,
    }, {
        "pose_slice_s": pose_slice_s,
        "metric_core_s": metric_core_s,
        "aggregation_s": aggregation_s,
        "artifact_s": 0.0,
    }
