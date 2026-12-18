"""Differentiable weak-perspective camera with a global view rotation."""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from skeleton import quat_to_matrix, rotvec_to_quat


def initialize_view_rotation(joints: np.ndarray, observed: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    """Weighted orthographic Procrustes estimate of one global camera view."""

    source = np.asarray(joints, dtype=np.float64)
    target = np.asarray(observed, dtype=np.float64)
    weights = np.clip(np.asarray(confidence, dtype=np.float64), 0.0, 1.0) ** 2
    weight_sum = np.sum(weights, axis=1, keepdims=True).clip(min=1e-8)
    source_centered = source - np.sum(source * weights[..., None], axis=1, keepdims=True) / weight_sum[..., None]
    target_centered = target - np.sum(target * weights[..., None], axis=1, keepdims=True) / weight_sum[..., None]
    covariance = np.einsum("tji,tjk,tj->ik", target_centered, source_centered, weights)
    left, _singular, right_t = np.linalg.svd(covariance, full_matrices=True)
    first_two_rows = left @ np.eye(2, 3) @ right_t
    third_row = np.cross(first_two_rows[0], first_two_rows[1])
    rotation = np.vstack((first_two_rows, third_row))
    return Rotation.from_matrix(rotation).as_rotvec().astype(np.float32)


def initialize_scale_translation(joints: np.ndarray, observed: np.ndarray, confidence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    prediction = np.asarray(joints, dtype=np.float64)[..., :2]
    scales = np.ones(len(prediction), dtype=np.float32)
    translations = np.zeros((len(prediction), 2), dtype=np.float32)
    for frame in range(len(prediction)):
        weights = np.clip(confidence[frame], 0.0, 1.0) ** 2
        valid = weights > 0.01
        if np.sum(valid) < 4:
            continue
        w = weights[valid, None]
        pred = prediction[frame, valid]
        obs = observed[frame, valid]
        pred_center = np.sum(w * pred, axis=0) / np.sum(w)
        obs_center = np.sum(w * obs, axis=0) / np.sum(w)
        p0, o0 = pred - pred_center, obs - obs_center
        denominator = float(np.sum(w * p0.square())) if hasattr(p0, "square") else float(np.sum(w * p0 * p0))
        scale = max(float(np.sum(w * p0 * o0) / max(denominator, 1e-8)), 1e-3)
        scales[frame] = scale
        translations[frame] = obs_center - scale * pred_center
    return scales, translations


def project_weak_perspective(
    joints: torch.Tensor,
    log_scale: torch.Tensor,
    translation: torch.Tensor,
    camera_rotvec: torch.Tensor,
) -> torch.Tensor:
    rotation = quat_to_matrix(rotvec_to_quat(camera_rotvec))
    camera_points = torch.matmul(joints, rotation.transpose(-1, -2))
    return torch.exp(log_scale)[:, None, None] * camera_points[..., :2] + translation[:, None, :]
