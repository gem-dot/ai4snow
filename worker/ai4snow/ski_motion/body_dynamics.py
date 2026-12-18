"""Lightweight COM and whole-body motion features for natural skiing."""

from __future__ import annotations

import numpy as np
import torch


COM_WEIGHTS = np.asarray(
    [0.16, 0.05, 0.045, 0.025, 0.05, 0.045, 0.025, 0.08, 0.20,
     0.025, 0.075, 0.025, 0.02, 0.015, 0.025, 0.02, 0.015], dtype=np.float32,
)
COM_WEIGHTS /= COM_WEIGHTS.sum()


def _angle_torch(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    cosine = torch.sum(first * second, dim=-1) / (
        torch.linalg.vector_norm(first, dim=-1) * torch.linalg.vector_norm(second, dim=-1)
    ).clamp_min(1e-8)
    return torch.acos(torch.clamp(cosine, -1 + 1e-6, 1 - 1e-6))


def approximate_com_torch(joints: torch.Tensor) -> torch.Tensor:
    weights = torch.as_tensor(COM_WEIGHTS, dtype=joints.dtype, device=joints.device)
    return torch.sum(joints * weights[None, :, None], dim=1)


def approximate_com_numpy(joints: np.ndarray) -> np.ndarray:
    return np.sum(np.asarray(joints) * COM_WEIGHTS[None, :, None], axis=1).astype(np.float32)


def motion_features_torch(joints: torch.Tensor, board_matrices: torch.Tensor) -> dict[str, torch.Tensor]:
    torso = joints[:, 8] - joints[:, 0]
    up = torch.zeros(3, dtype=joints.dtype, device=joints.device); up[1] = 1.0
    left_knee = _angle_torch(joints[:, 4] - joints[:, 5], joints[:, 6] - joints[:, 5])
    right_knee = _angle_torch(joints[:, 1] - joints[:, 2], joints[:, 3] - joints[:, 2])
    left_hip = _angle_torch(torso, -(joints[:, 5] - joints[:, 4]))
    right_hip = _angle_torch(torso, -(joints[:, 2] - joints[:, 1]))
    torso_lean = _angle_torch(torso, up.expand_as(torso))
    shoulder_axis = joints[:, 14] - joints[:, 11]
    hip_axis = joints[:, 1] - joints[:, 4]
    shoulder_tilt = torch.atan2(shoulder_axis[:, 1], torch.linalg.vector_norm(shoulder_axis[:, [0, 2]], dim=-1).clamp_min(1e-8))
    hip_tilt = torch.atan2(hip_axis[:, 1], torch.linalg.vector_norm(hip_axis[:, [0, 2]], dim=-1).clamp_min(1e-8))
    board_normal = board_matrices[:, :, 2]
    board_tilt = _angle_torch(board_normal, up.expand_as(board_normal))
    return {
        "left_knee_flexion": torch.pi - left_knee,
        "right_knee_flexion": torch.pi - right_knee,
        "left_hip_flexion": left_hip,
        "right_hip_flexion": right_hip,
        "pelvis_height": joints[:, 0, 1],
        "pelvis_lateral": joints[:, 0, 0],
        "torso_lean": torso_lean,
        "shoulder_tilt": shoulder_tilt,
        "hip_axis_tilt": hip_tilt,
        "board_tilt": board_tilt,
    }


def motion_features_numpy(joints: np.ndarray, board_matrices: np.ndarray) -> dict[str, np.ndarray]:
    tensor_joints = torch.as_tensor(joints, dtype=torch.float32)
    tensor_board = torch.as_tensor(board_matrices, dtype=torch.float32)
    return {name: values.numpy() for name, values in motion_features_torch(tensor_joints, tensor_board).items()}

