from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


STAGE2A_ROOT = Path(__file__).resolve().parents[1]
if str(STAGE2A_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGE2A_ROOT))

from canonicalizer import build_quality_metrics, canonicalize  # noqa: E402


def rigid_h36m_sequence(frames: int = 32) -> np.ndarray:
    pose = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.22, -0.05, 0.0], [0.25, -0.65, 0.08], [0.27, -1.22, 0.02],
            [-0.22, -0.05, 0.0], [-0.25, -0.65, -0.08], [-0.27, -1.22, -0.02],
            [0.0, 0.32, 0.0], [0.0, 0.68, 0.0], [0.0, 0.86, 0.02], [0.0, 1.08, 0.02],
            [-0.30, 0.66, 0.0], [-0.62, 0.52, 0.04], [-0.89, 0.36, 0.08],
            [0.30, 0.66, 0.0], [0.62, 0.52, -0.04], [0.89, 0.36, -0.08],
        ],
        dtype=np.float32,
    )
    sequence = np.repeat(pose[None], frames, axis=0)
    phase = np.linspace(0.0, 2.0 * np.pi, frames, endpoint=False)
    sequence[:, 3, 2] += 0.08 * np.sin(phase)
    sequence[:, 6, 2] -= 0.08 * np.sin(phase)
    return sequence


class CanonicalizerTests(unittest.TestCase):
    def test_canonical_shape_root_and_quality_metrics(self) -> None:
        joints = rigid_h36m_sequence()
        confidence = np.full((len(joints), 17), 0.9, dtype=np.float32)
        result = canonicalize(joints, confidence)
        self.assertEqual(result.joints_3d.shape, joints.shape)
        np.testing.assert_allclose(result.joints_3d[:, 0], 0.0, atol=1e-7)
        self.assertGreater(result.body_scale, 0.0)
        self.assertTrue(np.isfinite(result.joints_3d).all())
        timestamps = np.arange(len(joints), dtype=np.float64) / 30.0
        observed = joints[..., :2]
        metrics = build_quality_metrics(result, timestamps, observed, confidence)
        self.assertEqual(metrics["weak_perspective_reprojection"]["valid_frames"], len(joints))
        self.assertTrue(metrics["left_right_stability"]["summary"]["stable"])

    def test_varying_bone_length_is_stabilized(self) -> None:
        joints = rigid_h36m_sequence()
        joints[:, 13, 0] += np.linspace(-0.18, 0.18, len(joints))
        confidence = np.ones((len(joints), 17), dtype=np.float32)
        result = canonicalize(joints, confidence, stabilization_cv_threshold=0.001)
        before = result.bone_length_before["bones"]["left_elbow_wrist"]["coefficient_of_variation"]
        after = result.bone_length_after["bones"]["left_elbow_wrist"]["coefficient_of_variation"]
        self.assertTrue(result.stabilization_applied)
        self.assertGreater(before, 0.01)
        self.assertLess(after, 1e-5)


if __name__ == "__main__":
    unittest.main()
