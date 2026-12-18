"""Explicit Round2 snowboard rigid transform and virtual boot bindings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from skeleton import apply_delta, quat_to_matrix


LEFT_KNEE, LEFT_ANKLE = 5, 6
RIGHT_KNEE, RIGHT_ANKLE = 2, 3


@dataclass(frozen=True)
class BoardInitialization:
    translation: np.ndarray
    rotation: np.ndarray
    binding_positions: np.ndarray
    stance_distance: float
    virtual_boot_offset: float


def virtual_boots_numpy(joints: np.ndarray, offset: float) -> np.ndarray:
    boots = []
    for knee, ankle in ((LEFT_KNEE, LEFT_ANKLE), (RIGHT_KNEE, RIGHT_ANKLE)):
        lower_leg = joints[:, ankle] - joints[:, knee]
        lower_leg /= np.maximum(np.linalg.norm(lower_leg, axis=-1, keepdims=True), 1e-8)
        boots.append(joints[:, ankle] + offset * lower_leg)
    return np.stack(boots, axis=1).astype(np.float32)


def virtual_boots_torch(joints: torch.Tensor, offset: float) -> torch.Tensor:
    boots = []
    for knee, ankle in ((LEFT_KNEE, LEFT_ANKLE), (RIGHT_KNEE, RIGHT_ANKLE)):
        lower_leg = joints[:, ankle] - joints[:, knee]
        lower_leg = lower_leg / torch.linalg.vector_norm(lower_leg, dim=-1, keepdim=True).clamp_min(1e-8)
        boots.append(joints[:, ankle] + offset * lower_leg)
    return torch.stack(boots, dim=1)


def initialize_board(joints: np.ndarray, virtual_boot_offset: float = 0.06) -> BoardInitialization:
    boots = virtual_boots_numpy(joints, virtual_boot_offset)
    vector = boots[:, 1] - boots[:, 0]
    distance = np.linalg.norm(vector, axis=-1)
    x_axis = vector / np.maximum(distance[:, None], 1e-8)
    center = np.mean(boots, axis=1)
    rider_up = joints[:, 0] - center
    z_axis = rider_up - np.sum(rider_up * x_axis, axis=-1, keepdims=True) * x_axis
    z_axis /= np.maximum(np.linalg.norm(z_axis, axis=-1, keepdims=True), 1e-8)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.maximum(np.linalg.norm(y_axis, axis=-1, keepdims=True), 1e-8)
    z_axis = np.cross(x_axis, y_axis)
    matrices = np.stack((x_axis, y_axis, z_axis), axis=-1)
    xyzw = Rotation.from_matrix(matrices).as_quat()
    quaternions = np.concatenate((xyzw[:, 3:4], xyzw[:, :3]), axis=1).astype(np.float32)
    for frame in range(1, len(quaternions)):
        if np.dot(quaternions[frame - 1], quaternions[frame]) < 0:
            quaternions[frame] *= -1
    stance = float(np.median(distance))
    bindings = np.asarray([[-0.5 * stance, 0.0, 0.0], [0.5 * stance, 0.0, 0.0]], dtype=np.float32)
    return BoardInitialization(center.astype(np.float32), quaternions, bindings, stance, virtual_boot_offset)


def board_binding_positions(
    initial_rotation: torch.Tensor,
    delta_rotvec: torch.Tensor,
    translation: torch.Tensor,
    local_bindings: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rotation = apply_delta(initial_rotation, delta_rotvec)
    matrices = quat_to_matrix(rotation)
    predicted = torch.einsum("tij,bj->tbi", matrices, local_bindings) + translation[:, None]
    return predicted, rotation, matrices

