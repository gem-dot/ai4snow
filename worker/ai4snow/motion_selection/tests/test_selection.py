from __future__ import annotations

from dataclasses import replace

import numpy as np

from motion_selection.features import CandidateWindow, SelectionConfig, generate_window_starts, quality_gate, robust_activity
from motion_selection.selector import deterministic_random_baseline, select_segments, summarize_set


def _candidate(start: int, score: float, descriptor: float = 0.0, gate: bool = True) -> CandidateWindow:
    config = SelectionConfig()
    components = {field: score for field in config.component_weights}
    return CandidateWindow(
        start=start,
        stop=start + config.window_frames,
        start_sec=start / config.target_fps,
        end_sec=(start + config.window_frames) / config.target_fps,
        quality_gate_pass=gate,
        quality_gate_reasons=[] if gate else ["synthetic rejection"],
        quality_score=0.9,
        raw=dict(components),
        normalized=dict(components),
        motion_value_score=score,
        descriptor=np.full(14, descriptor, dtype=np.float64),
    )


def test_window_generation_is_fixed_and_complete() -> None:
    config = replace(SelectionConfig(), window_frames=30, stride_frames=3)
    assert generate_window_starts(35, config).tolist() == [0, 3]
    assert generate_window_starts(29, config).size == 0


def test_quality_gate_rejects_bad_pose_and_accepts_stable_pose() -> None:
    config = SelectionConfig()
    passed, reasons = quality_gate(0.10, 0.70, 0.80, 0.90, config)
    assert passed and not reasons
    passed, reasons = quality_gate(0.30, 0.40, 0.20, 0.30, config)
    assert not passed and len(reasons) == 4


def test_selected_segments_obey_temporal_separation() -> None:
    config = replace(SelectionConfig(), min_start_separation_frames=45)
    selected = select_segments([_candidate(0, 1.0), _candidate(20, 0.95), _candidate(50, 0.90)], config)
    assert len(selected) == 2
    assert all(abs(left.start - right.start) >= 45 for left in selected for right in selected if left is not right)


def test_diversity_can_outweigh_a_near_duplicate() -> None:
    config = replace(SelectionConfig(), segment_count=2, min_start_separation_frames=45, diversity_weight=0.50)
    candidates = [_candidate(0, 1.0, 0.0), _candidate(50, 0.92, 0.0), _candidate(100, 0.86, 5.0)]
    selected = select_segments(candidates, config)
    assert [item.start for item in selected] == [0, 100]


def test_random_baseline_is_deterministic_and_quality_gated() -> None:
    config = replace(SelectionConfig(), min_start_separation_frames=30)
    candidates = [_candidate(start, 0.5) for start in range(0, 300, 30)] + [_candidate(600, 1.0, gate=False)]
    first = deterministic_random_baseline(candidates, config, "test-case")
    second = deterministic_random_baseline(candidates, config, "test-case")
    assert [item.start for item in first] == [item.start for item in second]
    assert len(first) == config.segment_count
    assert all(item.quality_gate_pass for item in first)


def test_robust_activity_suppresses_single_frame_spike() -> None:
    one_spike = np.zeros(30, dtype=np.float64)
    one_spike[14] = 100.0
    sustained = np.full(30, 2.0, dtype=np.float64)
    assert robust_activity(one_spike, clip_limit=5.0) < robust_activity(sustained, clip_limit=5.0)


def test_three_segments_have_exact_three_second_target_duration() -> None:
    config = SelectionConfig()
    summary = summarize_set([_candidate(0, 0.8), _candidate(60, 0.7), _candidate(120, 0.6)], config)
    assert summary["segment_count"] == 3
    assert summary["duration_s"] == 3.0
