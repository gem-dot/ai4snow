"""Canonical body-comparison coordinates independent of camera/world recovery."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class CanonicalizationResult:
    joints_3d: np.ndarray
    root_joint: np.ndarray
    body_scale: float
    yaw_radians: np.ndarray
    orientation_reliable: np.ndarray
    orientation_reliable_fraction: float


def _moving_average(values: np.ndarray, width: int = 9) -> np.ndarray:
    if len(values) < 3:
        return values.copy()
    width = min(width, len(values) if len(values) % 2 == 1 else len(values) - 1)
    width = max(width, 3)
    padding = width // 2
    padded = np.pad(values, (padding, padding), mode="edge")
    return np.convolve(padded, np.ones(width) / width, mode="valid")


def _body_scale(joints: np.ndarray) -> float:
    torso = np.linalg.norm(joints[:, 8] - joints[:, 0], axis=-1)
    right_leg = np.linalg.norm(joints[:, 2] - joints[:, 1], axis=-1) + np.linalg.norm(
        joints[:, 3] - joints[:, 2], axis=-1
    )
    left_leg = np.linalg.norm(joints[:, 5] - joints[:, 4], axis=-1) + np.linalg.norm(
        joints[:, 6] - joints[:, 5], axis=-1
    )
    scale = float(np.median(torso + (right_leg + left_leg) / 2.0))
    if not np.isfinite(scale) or scale <= 1e-6:
        raise ValueError(f"invalid canonical body scale: {scale}")
    return scale


def canonicalize_pose(
    joints_native: np.ndarray,
    confidence: np.ndarray,
) -> CanonicalizationResult:
    """Center pelvis, normalize body scale, and stabilize body-relative yaw.

    Native image y points down, so canonical y is flipped upward.  The yaw is
    inferred from left/right hip and shoulder axes only when they have useful
    horizontal extent and confidence.  No claim of gravity/world recovery is
    made.
    """

    native = np.asarray(joints_native, dtype=np.float32)
    conf = np.asarray(confidence, dtype=np.float32)
    if native.ndim != 3 or native.shape[1:] != (17, 3):
        raise ValueError(f"joints_native must be [T,17,3], got {native.shape}")
    if conf.shape != native.shape[:2]:
        raise ValueError("confidence must be [T,17]")

    axes = native.copy()
    axes[..., 1] *= -1.0
    centered = axes - axes[:, 0:1]

    hip_lateral = centered[:, 1] - centered[:, 4]
    shoulder_lateral = centered[:, 14] - centered[:, 11]
    lateral = (hip_lateral + shoulder_lateral) / 2.0
    horizontal_extent = np.linalg.norm(lateral[:, [0, 2]], axis=-1)
    full_extent = np.linalg.norm(lateral, axis=-1)
    lateral_conf = np.min(conf[:, [1, 4, 11, 14]], axis=1)
    reliable = (
        (horizontal_extent > 1e-4)
        & (horizontal_extent / np.maximum(full_extent, 1e-6) > 0.25)
        & (lateral_conf > 0.1)
    )

    raw_yaw = np.arctan2(lateral[:, 2], lateral[:, 0])
    indices = np.arange(len(native))
    if np.any(reliable):
        reliable_indices = indices[reliable]
        reliable_yaw = np.unwrap(raw_yaw[reliable])
        yaw = np.interp(indices, reliable_indices, reliable_yaw)
        yaw = _moving_average(yaw)
    else:
        yaw = np.zeros(len(native), dtype=np.float64)

    cos_yaw = np.cos(yaw)[:, None]
    sin_yaw = np.sin(yaw)[:, None]
    x = centered[..., 0]
    z = centered[..., 2]
    rotated = centered.copy()
    rotated[..., 0] = cos_yaw * x + sin_yaw * z
    rotated[..., 2] = -sin_yaw * x + cos_yaw * z

    scale = _body_scale(rotated)
    canonical = rotated / scale
    canonical[:, 0] = 0.0
    return CanonicalizationResult(
        joints_3d=canonical.astype(np.float32),
        root_joint=np.zeros((len(native), 3), dtype=np.float32),
        body_scale=scale,
        yaw_radians=yaw.astype(np.float32),
        orientation_reliable=reliable,
        orientation_reliable_fraction=float(np.mean(reliable)),
    )

