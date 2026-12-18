from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


STAGE3B_ROOT = Path(__file__).resolve().parents[1]
if str(STAGE3B_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGE3B_ROOT))

from motion_cleanup import CleanupConfig, cleanup_motion
from motion_export import export_avatar_motion, validate_avatar_motion
from motion_loader import infer_window_boundaries
from retarget_solver import (
    quat_from_two_vectors,
    quat_rotate,
    retarget_motion,
)
from skeleton_definition import (
    EDGES,
    REST_DIRECTIONS,
    CanonicalSkeleton,
    enforce_bone_lengths,
)


def synthetic_skeleton(frames: int = 40) -> tuple[np.ndarray, CanonicalSkeleton]:
    lengths = np.asarray(
        [0.0, 0.16, 0.42, 0.40, 0.16, 0.42, 0.40, 0.22, 0.22,
         0.14, 0.16, 0.24, 0.28, 0.25, 0.24, 0.28, 0.25],
        dtype=np.float64,
    )
    skeleton = CanonicalSkeleton(lengths, REST_DIRECTIONS * lengths[:, None])
    skeleton.validate()
    joints = np.zeros((frames, 17, 3), dtype=np.float64)
    for parent, child in EDGES:
        joints[:, child] = joints[:, parent] + skeleton.rest_offsets[child]
    phase = np.linspace(0.0, 2.0 * np.pi, frames)
    # Add smooth skiing-like flexion without changing the topology contract.
    joints[:, 2, 2] += 0.05 * np.sin(phase)
    joints[:, 3, 2] += 0.10 * np.sin(phase)
    joints[:, 5, 2] -= 0.05 * np.sin(phase)
    joints[:, 6, 2] -= 0.10 * np.sin(phase)
    return joints, skeleton


class SkeletonTests(unittest.TestCase):
    def test_fixed_length_projection(self) -> None:
        joints, skeleton = synthetic_skeleton()
        joints[:, 3] *= 1.15
        fixed = enforce_bone_lengths(joints, skeleton)
        for parent, child in EDGES:
            lengths = np.linalg.norm(fixed[:, child] - fixed[:, parent], axis=1)
            self.assertLess(float(np.max(np.abs(lengths - skeleton.bone_lengths[child]))), 1e-6)

    def test_quaternion_maps_vectors(self) -> None:
        source = np.asarray([1.0, 0.0, 0.0])
        target = np.asarray([0.0, 0.0, 1.0])
        q = quat_from_two_vectors(source, target)
        np.testing.assert_allclose(quat_rotate(q, source), target, atol=1e-7)
        self.assertAlmostEqual(float(np.linalg.norm(q)), 1.0, places=7)


class CleanupRetargetTests(unittest.TestCase):
    def test_cleanup_repairs_spike_and_locks_lengths(self) -> None:
        joints, _ = synthetic_skeleton()
        confidence = np.full(joints.shape[:2], 0.9, dtype=np.float64)
        timestamps = np.arange(len(joints), dtype=np.float64) / 30.0
        joints[15, 3] += np.asarray([0.8, 0.0, 0.0])
        confidence[15, 3] = 0.1
        result = cleanup_motion(
            joints,
            confidence,
            np.zeros((len(joints), 3)),
            timestamps,
            [12, 24],
            CleanupConfig(),
        )
        self.assertGreaterEqual(result.diagnostics["isolated_outliers_repaired"], 1)
        self.assertLess(result.clean_metrics["bone_length_cv"], 1e-6)
        self.assertTrue(np.isfinite(result.joints_3d).all())

    def test_retarget_and_export_schema(self) -> None:
        joints, skeleton = synthetic_skeleton(frames=12)
        clean = enforce_bone_lengths(joints, skeleton)
        root_rotation = np.zeros((len(clean), 4), dtype=np.float32)
        root_rotation[:, 0] = 1.0
        retarget = retarget_motion(
            clean,
            np.zeros((len(clean), 3), dtype=np.float32),
            root_rotation,
            skeleton,
        )
        all_rotations = np.stack(list(retarget.local_rotations.values()), axis=1)
        np.testing.assert_allclose(np.linalg.norm(all_rotations, axis=2), 1.0, atol=1e-6)

        confidence = np.full(clean.shape[:2], 0.9, dtype=np.float32)
        timestamps = np.arange(len(clean), dtype=np.float64) / 30.0
        cleanup = cleanup_motion(
            clean, confidence, np.zeros((len(clean), 3)), timestamps, [], CleanupConfig()
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "avatar_motion.npz"
            export_avatar_motion(path, timestamps, np.arange(len(clean)), cleanup, retarget)
            validation = validate_avatar_motion(path)
            self.assertTrue(validation["required_schema_keys_present"])
            self.assertEqual(validation["frames"], len(clean))

    def test_motionbert_boundaries_match_stage2b(self) -> None:
        boundaries = infer_window_boundaries(479, {"window": 243, "stride": 81})
        self.assertEqual(boundaries, [81, 162, 243])


if __name__ == "__main__":
    unittest.main()

