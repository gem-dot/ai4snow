from __future__ import annotations

import sys
from pathlib import Path
import unittest

import numpy as np


MODULE = Path(__file__).resolve().parents[1]
AI4SNOW = MODULE.parent
sys.path.insert(0, str(MODULE))

from motion_loader import JOINT_NAMES, load_motion, validate_compatible
from rig_adapter import RIG_MAPPING, basis_correct_quaternion, matrix_to_quaternion, quaternion_to_matrix


class MotionContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = load_motion(AI4SNOW / "stage3A/output/test1/avatar_motion.npz")
        cls.b = load_motion(AI4SNOW / "stage3B/output/test1/avatar_motion.npz")

    def test_a_b_share_contract(self):
        validate_compatible(self.a, self.b)
        self.assertEqual(self.a.frame_count, 479)
        self.assertEqual(self.b.frame_count, 479)

    def test_common_preview_resampling(self):
        a = self.a.sample(2.3, 6.0, 30.0)
        b = self.b.sample(2.3, 6.0, 30.0)
        self.assertEqual(a.frame_count, 180)
        self.assertEqual(a.frame_count, b.frame_count)
        self.assertLess(np.max(np.abs(np.linalg.norm(a.root_rotation, axis=1) - 1.0)), 1e-5)

    def test_one_mapping_covers_all_motion_bones(self):
        self.assertEqual(set(RIG_MAPPING), {"root", *JOINT_NAMES})


class BasisConversionTests(unittest.TestCase):
    def test_matrix_quaternion_round_trip(self):
        q = np.asarray([0.82, -0.13, 0.31, 0.46], dtype=np.float64)
        q /= np.linalg.norm(q)
        recovered = matrix_to_quaternion(quaternion_to_matrix(q))
        self.assertAlmostEqual(abs(float(np.dot(q, recovered))), 1.0, places=6)

    def test_identity_stays_rest_pose_for_arbitrary_bone_basis(self):
        basis = quaternion_to_matrix(np.asarray([0.5, 0.5, 0.5, 0.5]))
        converted = basis_correct_quaternion(np.asarray([1.0, 0.0, 0.0, 0.0]), basis)
        self.assertTrue(np.allclose(converted, [1.0, 0.0, 0.0, 0.0], atol=1e-7))


if __name__ == "__main__":
    unittest.main()

