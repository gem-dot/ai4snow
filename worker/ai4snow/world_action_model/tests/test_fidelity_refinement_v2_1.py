from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

AI4SNOW_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AI4SNOW_ROOT))

from world_action_model.fidelity_refinement_v2_1 import build_ablation_variants, evaluate_variants
from world_action_model.motion_refinement import (
    RefinementConfig,
    detect_short_length_outliers,
    seam_blend,
    soft_geometry_outlier_correction,
)


def _pose_segments() -> np.ndarray:
    pose = np.zeros((3, 30, 17, 2), dtype=np.float32)
    pose[:, :, 5] = (-0.4, -1.0); pose[:, :, 6] = (0.4, -1.0)
    pose[:, :, 11] = (-0.2, 0.0); pose[:, :, 12] = (0.2, 0.0)
    phase = np.linspace(0.0, 2.0 * np.pi, 30, dtype=np.float32)
    for segment in range(3):
        bend = 0.12 * np.sin(phase + 0.3 * segment)
        pose[segment, :, 5:7, 0] += (0.1 * np.sin(phase + 0.2 * segment))[:, None]
        pose[segment, :, 7] = np.column_stack((-0.7 + bend, np.full(30, -0.4)))
        pose[segment, :, 8] = np.column_stack((0.7 + bend, np.full(30, -0.4)))
        pose[segment, :, 9] = np.column_stack((-0.95 + bend, np.full(30, 0.2)))
        pose[segment, :, 10] = np.column_stack((0.95 + bend, np.full(30, 0.2)))
        pose[segment, :, 13] = np.column_stack((-0.3 + bend, 0.75 + 0.08 * np.cos(phase)))
        pose[segment, :, 14] = np.column_stack((0.3 - bend, 0.75 + 0.08 * np.cos(phase)))
        pose[segment, :, 15] = np.column_stack((-0.4 + bend, 1.55 + 0.12 * np.cos(phase)))
        pose[segment, :, 16] = np.column_stack((0.4 - bend, 1.55 + 0.12 * np.cos(phase)))
        pose[segment, :, 0] = np.column_stack((0.05 * np.sin(phase), np.full(30, -1.45)))
        pose[segment, :, 1:5] = pose[segment, :, 0:1]
    return pose


def _states() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pose = _pose_segments()
    raw = np.zeros((3, 30, 131), dtype=np.float32)
    raw[..., :34] = pose.reshape(3, 30, 34)
    phase = np.linspace(0.0, 2.0 * np.pi, 30, dtype=np.float32)
    raw[..., 128] = np.cos(phase)[None]
    raw[..., 129] = np.sin(phase)[None]
    ground_truth = raw.copy()
    valid = np.ones((3, 30), dtype=bool)
    return raw, ground_truth, valid


def test_no_hard_2d_bone_lock_in_soft_geometry() -> None:
    pose = _pose_segments()[0]
    phase = np.linspace(0.0, 2.0 * np.pi, 30, dtype=np.float32)
    pose[:, 9] = pose[:, 7] + np.column_stack((0.45 + 0.08 * np.sin(phase), np.zeros(30)))
    corrected, diagnostics = soft_geometry_outlier_correction(pose)
    lengths = np.linalg.norm(corrected[:, 9] - corrected[:, 7], axis=-1)
    assert diagnostics["hard_bone_lock"] is False
    assert diagnostics["correction_count"] == 0
    assert np.ptp(lengths) > 0.1


def test_outlier_only_geometry_correction_moves_only_spike_toward_local_length() -> None:
    pose = _pose_segments()[0]
    direction = pose[10, 9] - pose[10, 7]
    direction /= np.linalg.norm(direction)
    pose[10, 9] = pose[10, 7] + direction * 2.0
    corrected, diagnostics = soft_geometry_outlier_correction(pose)
    before = np.linalg.norm(pose[10, 9] - pose[10, 7])
    after = np.linalg.norm(corrected[10, 9] - corrected[10, 7])
    reference = 0.5 * (
        np.linalg.norm(pose[9, 9] - pose[9, 7]) + np.linalg.norm(pose[11, 9] - pose[11, 7])
    )
    assert diagnostics["correction_count"] >= 1
    assert abs(after - reference) < abs(before - reference)
    np.testing.assert_array_equal(corrected[9], pose[9])
    np.testing.assert_array_equal(corrected[11], pose[11])


def test_progressive_foreshortening_is_preserved() -> None:
    lengths = np.concatenate((np.linspace(1.0, 0.45, 10), np.full(10, 0.45), np.linspace(0.45, 1.0, 10)))
    mask, _, _ = detect_short_length_outliers(lengths.astype(np.float32))
    pose = _pose_segments()[0]
    pose[:, 9] = pose[:, 7] + np.column_stack((lengths, np.zeros(30)))
    corrected, diagnostics = soft_geometry_outlier_correction(pose)
    assert not mask.any()
    assert diagnostics["correction_count"] == 0
    np.testing.assert_array_equal(corrected, pose)


def test_seam_continuity_bridge_reduces_14_to_15_jump() -> None:
    values = np.zeros((30, 4), dtype=np.float32)
    values[15:] = 0.8
    refined = seam_blend(values, seam=15, radius=2)
    assert np.linalg.norm(refined[15] - refined[14]) < np.linalg.norm(values[15] - values[14])
    np.testing.assert_array_equal(refined[:13], values[:13])
    np.testing.assert_array_equal(refined[17:], values[17:])


def test_temporal_plus_seam_preserves_required_motion_ranges() -> None:
    raw, ground_truth, valid = _states()
    variants, _ = build_ablation_variants(raw, ground_truth, valid, RefinementConfig())
    rows, _ = evaluate_variants(variants, ground_truth, valid, RefinementConfig())
    assert rows["TEMPORAL_PLUS_SEAM"]["all_ranges_at_least_90_percent"]


def test_fidelity_ablation_is_deterministic() -> None:
    raw, ground_truth, valid = _states()
    first, first_diagnostics = build_ablation_variants(raw, ground_truth, valid, RefinementConfig())
    second, second_diagnostics = build_ablation_variants(raw, ground_truth, valid, RefinementConfig())
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
    assert first_diagnostics == second_diagnostics
