from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

AI4SNOW_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AI4SNOW_ROOT))

from world_action_model.motion_refinement import (
    CanonicalLengths,
    RefinementConfig,
    bone_length_cv,
    correct_one_frame_spikes,
    motion_range_retention,
    project_canonical_pose,
    refine_pose_segments,
    seam_blend,
)


def _base_pose(frames: int = 30) -> np.ndarray:
    pose = np.zeros((frames, 17, 2), dtype=np.float32)
    pose[:, 5] = (-0.4, -1.0); pose[:, 6] = (0.4, -1.0)
    pose[:, 11] = (-0.2, 0.0); pose[:, 12] = (0.2, 0.0)
    pose[:, 7] = (-0.7, -0.4); pose[:, 8] = (0.7, -0.4)
    pose[:, 9] = (-0.9, 0.2); pose[:, 10] = (0.9, 0.2)
    pose[:, 13] = (-0.3, 0.8); pose[:, 14] = (0.3, 0.8)
    pose[:, 15] = (-0.4, 1.6); pose[:, 16] = (0.4, 1.6)
    pose[:, 0] = (0.0, -1.4); pose[:, 1] = (-0.05, -1.45); pose[:, 2] = (0.05, -1.45)
    pose[:, 3] = (-0.1, -1.4); pose[:, 4] = (0.1, -1.4)
    return pose


def test_bone_length_projection_produces_fixed_canonical_lengths() -> None:
    pose = _base_pose()
    pose[:, 9, 0] += np.linspace(0.0, 0.35, len(pose))
    pose[:, 15, 1] += np.linspace(-0.2, 0.3, len(pose))
    pelvis_before = 0.5 * (pose[:, 11] + pose[:, 12])
    lengths = CanonicalLengths(0.8, 0.4, 1.0, 0.7, 0.65, 0.85, 0.8)
    projected, _ = project_canonical_pose(pose, lengths)
    pelvis_after = 0.5 * (projected[:, 11] + projected[:, 12])
    metrics = bone_length_cv(projected[None])
    np.testing.assert_allclose(pelvis_after, pelvis_before, rtol=0, atol=1e-6)
    assert metrics["mean_cv"] < 1e-6


def test_seam_blending_reduces_jump_and_is_local() -> None:
    values = np.zeros((30, 2), dtype=np.float32)
    values[15:] = 1.0
    refined = seam_blend(values, seam=15, radius=2)
    raw_jump = np.linalg.norm(values[15] - values[14])
    refined_jump = np.linalg.norm(refined[15] - refined[14])
    assert refined_jump < raw_jump
    np.testing.assert_array_equal(refined[:13], values[:13])
    np.testing.assert_array_equal(refined[17:], values[17:])


def test_anti_jitter_corrects_isolated_distal_joint_spike() -> None:
    pose = _base_pose()
    pose[10, 9] += (4.0, -3.0)
    corrected, rows = correct_one_frame_spikes(pose)
    expected = 0.5 * (pose[9, 9] + pose[11, 9])
    np.testing.assert_allclose(corrected[10, 9], expected, rtol=0, atol=1e-6)
    assert any(row["frame"] == 10 and row["joint"] == 9 for row in rows)


def test_range_retention_gate_accepts_identical_motion() -> None:
    pose = np.stack([_base_pose() for _ in range(3)])
    phase = np.linspace(0.0, 2.0 * np.pi, 30, dtype=np.float32)
    pose[:, :, 13, 0] += 0.15 * np.sin(phase)[None]
    pose[:, :, 14, 0] -= 0.15 * np.sin(phase)[None]
    pose[:, :, 5:7, 0] += 0.1 * np.sin(phase)[None, :, None]
    states = np.zeros((3, 30, 131), dtype=np.float32)
    states[..., :34] = pose.reshape(3, 30, 34)
    states[..., 128] = np.cos(phase)[None]
    retention = motion_range_retention(states, states.copy())
    assert retention["all_required_ranges_at_least_90_percent"]
    for name in ("knee", "torso", "root"):
        np.testing.assert_allclose(retention[name]["retention_percent_per_segment"], 100.0, atol=1e-5)


def test_refinement_is_deterministic() -> None:
    rng = np.random.default_rng(20260826)
    pose = np.stack([_base_pose() for _ in range(3)])
    pose += rng.normal(0.0, 0.015, size=pose.shape).astype(np.float32)
    lengths = CanonicalLengths(0.8, 0.4, 1.0, 0.7, 0.65, 0.85, 0.8)
    first, first_diagnostics, _, _ = refine_pose_segments(pose, lengths, RefinementConfig())
    second, second_diagnostics, _, _ = refine_pose_segments(pose, lengths, RefinementConfig())
    np.testing.assert_array_equal(first, second)
    assert first_diagnostics == second_diagnostics
