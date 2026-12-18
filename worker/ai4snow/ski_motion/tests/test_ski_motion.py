from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch


MODULE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE))

from board_model import board_terms  # noqa: E402
from camera_model import initialize_scale_translation, initialize_view_rotation  # noqa: E402
from skeleton import JOINT_NAMES, forward_kinematics, make_rest_offsets  # noqa: E402


class SkiMotionTests(unittest.TestCase):
    def test_fk_fixed_bone_lengths(self) -> None:
        names = np.array([
            "pelvis_right_hip", "right_hip_knee", "right_knee_ankle", "pelvis_left_hip",
            "left_hip_knee", "left_knee_ankle", "pelvis_spine", "spine_chest", "chest_neck",
            "neck_head", "chest_left_shoulder", "left_shoulder_elbow", "left_elbow_wrist",
            "chest_right_shoulder", "right_shoulder_elbow", "right_elbow_wrist",
        ])
        lengths = np.linspace(0.1, 0.4, 16, dtype=np.float32)
        offsets = make_rest_offsets(names, lengths, dtype=torch.float32, device=torch.device("cpu"))
        identity = torch.zeros((3, 4)); identity[:, 0] = 1
        local = torch.zeros((3, len(JOINT_NAMES), 4)); local[..., 0] = 1
        positions, _ = forward_kinematics(identity, local, offsets)
        self.assertEqual(tuple(positions.shape), (3, 17, 3))
        self.assertTrue(torch.isfinite(positions).all())

    def test_camera_initialization_recovers_similarity(self) -> None:
        rng = np.random.default_rng(4)
        joints = rng.normal(size=(5, 17, 3)).astype(np.float32)
        observed = 2.5 * joints[..., :2] + np.array([0.2, -0.4], dtype=np.float32)
        scale, translation = initialize_scale_translation(joints, observed, np.ones((5, 17), dtype=np.float32))
        np.testing.assert_allclose(scale, 2.5, atol=1e-5)
        np.testing.assert_allclose(translation, np.tile([0.2, -0.4], (5, 1)), atol=1e-5)

    def test_board_penalizes_separation_change(self) -> None:
        joints = torch.zeros((4, 17, 3))
        joints[:, 3, 0] = torch.tensor([1.0, 1.0, 1.5, 1.0])
        terms = board_terms(joints, torch.tensor(1.0))
        self.assertGreater(float(terms["board_distance"]), 0.0)

    def test_view_initialization_returns_finite_rotvec(self) -> None:
        rng = np.random.default_rng(8)
        joints = rng.normal(size=(8, 17, 3)).astype(np.float32)
        observed = joints[..., [2, 1]]
        rotvec = initialize_view_rotation(joints, observed, np.ones((8, 17), dtype=np.float32))
        self.assertEqual(rotvec.shape, (3,))
        self.assertTrue(np.isfinite(rotvec).all())


if __name__ == "__main__":
    unittest.main()
