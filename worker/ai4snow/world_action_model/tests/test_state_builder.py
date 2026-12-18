from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR))

from dataset import constant_velocity
from state_builder import FEATURE_NAMES, FEATURE_SLICES, _angle


def test_state_schema_has_required_groups() -> None:
    assert len(FEATURE_NAMES) == 131
    assert FEATURE_SLICES["pose2d_norm"] == [0, 34]
    assert FEATURE_SLICES["pose_confidence"] == [34, 51]
    assert FEATURE_SLICES["pose_velocity"] == [51, 85]
    assert FEATURE_SLICES["pose_acceleration"] == [85, 119]


def test_angle_is_pi_for_straight_joint() -> None:
    a = np.asarray([[0.0, 0.0]], dtype=np.float32)
    b = np.asarray([[1.0, 0.0]], dtype=np.float32)
    c = np.asarray([[2.0, 0.0]], dtype=np.float32)
    np.testing.assert_allclose(_angle(a, b, c), np.pi, atol=1e-6)


def test_constant_velocity_linear_extrapolation() -> None:
    past = np.arange(8, dtype=np.float32)[:, None]
    result = constant_velocity(past, future_frames=3, velocity_frames=4)
    np.testing.assert_allclose(result[:, 0], [8.0, 9.0, 10.0])
