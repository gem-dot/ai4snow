"""Motion activity score used to relax smoothing during real ski events."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def _quat_velocity(quaternions: np.ndarray) -> np.ndarray:
    dot = np.abs(np.sum(quaternions[1:] * quaternions[:-1], axis=-1))
    angle = 2.0 * np.arccos(np.clip(dot, 0.0, 1.0))
    return np.concatenate(([angle[0] if len(angle) else 0.0], angle))


def _normalize(values: np.ndarray) -> np.ndarray:
    data = np.asarray(values, dtype=np.float64)
    low, high = np.percentile(data, [20, 95])
    return np.clip((data - low) / max(high - low, 1e-8), 0.0, 1.0)


def activity_score(
    local_rotations: np.ndarray,
    root_rotation: np.ndarray,
    root_translation: np.ndarray,
    board_rotation: np.ndarray,
) -> np.ndarray:
    joint_indices = [11, 12, 14, 15, 1, 2]
    joint_velocity = np.mean(np.stack([_quat_velocity(local_rotations[:, index]) for index in joint_indices]), axis=0)
    root_angular = _quat_velocity(root_rotation)
    board_angular = _quat_velocity(board_rotation)
    root_speed = np.concatenate(([0.0], np.linalg.norm(np.diff(root_translation, axis=0), axis=-1)))
    activity = 0.45 * _normalize(joint_velocity) + 0.20 * _normalize(root_angular) + 0.15 * _normalize(board_angular) + 0.20 * _normalize(root_speed)
    return np.clip(gaussian_filter1d(activity, sigma=1.2, mode="nearest"), 0.0, 1.0).astype(np.float32)


def smoothness_weight(activity: np.ndarray, minimum: float = 0.22) -> np.ndarray:
    return (1.0 - (1.0 - minimum) * np.asarray(activity, dtype=np.float32)).astype(np.float32)

