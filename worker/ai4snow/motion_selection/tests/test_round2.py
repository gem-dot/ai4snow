from __future__ import annotations

import numpy as np

from motion_selection.round2.adapter import TemporalRange, deterministic_random_ranges, overlap_state_frames, slice_pose_sequence
from motion_selection.round2.protocol import aggregate_segments, compare_groups, final_pass, normalized_error


def _metrics(value: float, frames: int = 30) -> dict[str, float | int]:
    return {
        "frame_count": frames,
        "alignment_score": value,
        "alignment_rate": value,
        "knee_lock_ratio": value,
        "mean_knee_angle_deg": value,
        "trunk_stability_score": value,
        "trunk_compensation_ratio": value,
    }


def _manifest() -> dict:
    candidates = []
    for start in range(0, 360, 30):
        candidates.append({
            "start": start, "stop": start + 30,
            "start_sec": start / 30.0, "end_sec": (start + 30) / 30.0,
            "quality_gate_pass": True,
        })
    return {
        "video_id": "synthetic",
        "config": {"segment_count": 3, "min_start_separation_frames": 45, "random_seed": 20260825},
        "segments": [
            {"state_frame_start": 0, "state_frame_end_exclusive": 30, "start_sec": 0.0, "end_sec": 1.0},
            {"state_frame_start": 120, "state_frame_end_exclusive": 150, "start_sec": 4.0, "end_sec": 5.0},
            {"state_frame_start": 240, "state_frame_end_exclusive": 270, "start_sec": 8.0, "end_sec": 9.0},
        ],
        "all_candidates": candidates,
    }


def test_round2_random_is_deterministic_separated_and_zero_overlap() -> None:
    manifest = _manifest()
    first, info1 = deterministic_random_ranges(manifest)
    second, info2 = deterministic_random_ranges(manifest)
    assert first == second and info1 == info2
    assert info1["selected_overlap_state_frames"] == 0
    assert all(abs(left.start_state_frame - right.start_state_frame) >= 45 for i, left in enumerate(first) for right in first[i + 1:])


def test_overlap_uses_half_open_state_ranges() -> None:
    left = TemporalRange(0, 30, 0.0, 1.0)
    touching = TemporalRange(30, 60, 1.0, 2.0)
    overlapping = TemporalRange(20, 50, 2.0 / 3.0, 5.0 / 3.0)
    assert overlap_state_frames(left, touching) == 0
    assert overlap_state_frames(left, overlapping) == 10


def test_pose_slice_uses_source_time_and_preserves_rows() -> None:
    timestamps = np.arange(0.0, 3.0, 0.1)
    pose = {
        "timestamps": timestamps,
        "keypoints": np.zeros((len(timestamps), 17, 3), dtype=np.float32),
        "source_frame_index": np.arange(len(timestamps)),
    }
    sliced = slice_pose_sequence(pose, TemporalRange(10, 20, 1.0, 2.0))
    assert len(sliced["keypoints"]) == 10
    assert sliced["source_frame_index"].tolist() == list(range(10, 20))


def test_segment_aggregation_is_frame_weighted() -> None:
    segments = [{"metrics": _metrics(10.0, 10)}, {"metrics": _metrics(20.0, 20)}]
    aggregate = aggregate_segments(segments)
    assert aggregate["valid"]
    assert aggregate["frame_count"] == 30
    assert abs(aggregate["metrics"]["alignment_score"] - (50.0 / 3.0)) < 1e-12


def test_normalized_error_and_utility_comparison_are_transparent() -> None:
    full = _metrics(0.0)
    selected = {"valid": True, "valid_segment_count": 3, "frame_count": 90, "metrics": _metrics(10.0)}
    random = {"valid": True, "valid_segment_count": 3, "frame_count": 90, "metrics": _metrics(20.0)}
    comparison = compare_groups(selected, random, full)
    assert comparison["selected_better"]
    assert comparison["selected_normalized_error"] < comparison["random_normalized_error"]
    assert comparison["selected_utility"] > comparison["random_utility"]
    assert normalized_error(_metrics(0.0), full) == 0.0


def test_final_pass_requires_all_preregistered_conditions() -> None:
    passing = {
        "case_count": 5, "valid_case_count": 5, "selected_win_count": 4,
        "mean_error_reduction_percent": 10.0, "valid_output_no_regression": True,
    }
    assert final_pass(passing, determinism_pass=True)
    assert not final_pass({**passing, "selected_win_count": 3}, determinism_pass=True)
    assert not final_pass({**passing, "mean_error_reduction_percent": 9.99}, determinism_pass=True)
    assert not final_pass(passing, determinism_pass=False)
