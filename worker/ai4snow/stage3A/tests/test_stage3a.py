from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


STAGE3A_ROOT = Path(__file__).resolve().parents[1]
if str(STAGE3A_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGE3A_ROOT))

from motion_cleanup import CleanupConfig, cleanup_motion, motion_metrics, motion_preservation  # noqa: E402
from motion_export import export_avatar_motion  # noqa: E402
from motion_loader import load_pose3d  # noqa: E402
from retarget_solver import retarget  # noqa: E402
from skeleton_definition import BONE_NAMES, JOINT_NAMES  # noqa: E402


def synthetic_motion(frames: int = 61) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pose = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.16, -0.04, 0.0], [0.18, -0.56, 0.04], [0.18, -1.08, 0.02],
            [-0.16, -0.04, 0.0], [-0.18, -0.56, -0.04], [-0.18, -1.08, -0.02],
            [0.0, 0.30, 0.0], [0.0, 0.62, 0.0], [0.0, 0.78, 0.01], [0.0, 0.96, 0.01],
            [-0.28, 0.61, 0.0], [-0.56, 0.50, 0.03], [-0.80, 0.38, 0.05],
            [0.28, 0.61, 0.0], [0.56, 0.50, -0.03], [0.80, 0.38, -0.05],
        ],
        dtype=np.float64,
    )
    motion = np.repeat(pose[None], frames, axis=0)
    phase = np.linspace(0.0, 2.0 * np.pi, frames)
    motion[:, 2, 2] += 0.14 * np.sin(phase)
    motion[:, 3, 2] += 0.20 * np.sin(phase)
    motion[:, 5, 2] -= 0.14 * np.sin(phase)
    motion[:, 6, 2] -= 0.20 * np.sin(phase)
    confidence = np.full((frames, 17), 0.95, dtype=np.float64)
    timestamps = np.arange(frames, dtype=np.float64) / 30.0
    return motion, confidence, timestamps


class Stage3ATests(unittest.TestCase):
    def test_loader_accepts_stage2a_timestamp_alias(self) -> None:
        joints, confidence, timestamps = synthetic_motion(9)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pose3d.npz"
            np.savez_compressed(
                path,
                timestamp=timestamps,
                source_frame_index=np.arange(len(timestamps)),
                joints_3d=joints,
                confidence=confidence,
                root_joint_index=np.int64(0),
                root_joint_name=np.array("pelvis"),
                body_scale=np.float32(0.4),
                model_name=np.array("MotionAGFormer-XS"),
            )
            loaded = load_pose3d(path)
        self.assertEqual(loaded.frame_count, 9)
        self.assertAlmostEqual(loaded.fps, 30.0)
        self.assertEqual(loaded.root_joint_name, "pelvis")

    def test_cleanup_repairs_corruption_and_fixes_bone_lengths(self) -> None:
        joints, confidence, timestamps = synthetic_motion()
        joints[20, 5] += np.array([1.5, -0.8, 0.9])
        joints[30, 1], joints[30, 4] = joints[30, 4].copy(), joints[30, 1].copy()
        joints[40, 13] = np.nan
        confidence[40, 13] = 0.0
        cleaned = cleanup_motion(joints, confidence, CleanupConfig())
        metrics = motion_metrics(cleaned.joints_3d, timestamps)
        self.assertTrue(np.isfinite(cleaned.joints_3d).all())
        self.assertLess(metrics["bone_length_cv"]["max"], 1e-5)
        self.assertEqual(metrics["left_right"]["abrupt_flip_count"], 0)
        self.assertGreater(cleaned.stats["invalid_or_low_confidence_samples_repaired"], 0)
        self.assertGreater(cleaned.stats["outlier_samples_repaired"], 0)

    def test_motion_curves_are_preserved(self) -> None:
        joints, confidence, _ = synthetic_motion()
        cleaned = cleanup_motion(joints, confidence)
        preservation = motion_preservation(joints, cleaned.joints_3d)
        self.assertGreater(preservation["summary"]["minimum_correlation"], 0.95)
        self.assertGreater(preservation["summary"]["minimum_range_retention_ratio"], 0.80)

    def test_retarget_and_export_schema(self) -> None:
        joints, confidence, timestamps = synthetic_motion(21)
        cleaned = cleanup_motion(joints, confidence)
        avatar = retarget(cleaned.joints_3d, cleaned.confidence)
        self.assertEqual(avatar.root_rotation.shape, (21, 4))
        self.assertEqual(avatar.joint_rotations.shape, (21, len(JOINT_NAMES), 4))
        np.testing.assert_allclose(np.linalg.norm(avatar.root_rotation, axis=1), 1.0, atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(avatar.joint_rotations, axis=2), 1.0, atol=1e-6)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "avatar_motion.npz"
            export_avatar_motion(
                path,
                timestamps=timestamps,
                source_frame_index=np.arange(21),
                root_translation=avatar.root_translation,
                root_rotation=avatar.root_rotation,
                joint_rotations=avatar.joint_rotations,
                clean_joints_3d=cleaned.joints_3d,
                canonical_bone_lengths=cleaned.canonical_bone_lengths,
                model_source="MotionAGFormer-XS",
            )
            with np.load(path, allow_pickle=False) as archive:
                self.assertEqual(archive["left_knee_rotation"].shape, (21, 4))
                self.assertEqual(archive["canonical_bone_lengths"].shape, (len(BONE_NAMES),))
                definition = json.loads(str(archive["skeleton_definition"].item()))
                self.assertEqual(definition["quaternion_order"], "wxyz")


if __name__ == "__main__":
    unittest.main()
