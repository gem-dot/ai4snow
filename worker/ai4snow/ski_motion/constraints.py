"""Loss assembly for observations, priors, temporal motion, and camera."""

from __future__ import annotations

import math

import torch

from board_model import board_terms
from joint_limits import bend_loss, limit_loss
from skeleton import quat_to_matrix


JOINT_OBSERVATION_WEIGHTS = torch.tensor(
    [1.4, 1.6, 1.8, 1.9, 1.6, 1.8, 1.9, 1.35, 1.45, 0.85, 0.85, 1.0, 0.9, 0.72, 1.0, 0.9, 0.72],
    dtype=torch.float32,
)


def rotation_distance(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    dot = torch.abs(torch.sum(first * second, dim=-1)).clamp(max=1.0)
    return 1.0 - dot.square()


def assemble_losses(
    *,
    projected: torch.Tensor,
    observed: torch.Tensor,
    confidence: torch.Tensor,
    positions_h36m: torch.Tensor,
    root_rotation: torch.Tensor,
    local_rotations: torch.Tensor,
    initial_root: torch.Tensor,
    initial_local: torch.Tensor,
    initial_positions: torch.Tensor,
    target_stance: torch.Tensor,
    log_scale: torch.Tensor,
    initial_log_scale: torch.Tensor,
    translation: torch.Tensor,
    initial_translation: torch.Tensor,
    camera_rotvec: torch.Tensor,
    initial_camera_rotvec: torch.Tensor,
) -> dict[str, torch.Tensor]:
    joint_weight = JOINT_OBSERVATION_WEIGHTS.to(projected.device, projected.dtype)
    weights = confidence.square() * joint_weight[None]
    residual_sq = torch.sum((projected - observed).square(), dim=-1)
    # Smooth L1 in normalized screen coordinates aligns the optimized target
    # with the reported mean/median pixel error instead of letting a few large
    # residuals trade away many already-good joints as squared error can.
    robust_distance = torch.sqrt(residual_sq + 1e-6)
    obs = torch.sum(weights * robust_distance) / weights.sum().clamp_min(1e-8)

    init_rotation = torch.mean(rotation_distance(root_rotation, initial_root)) + torch.mean(
        rotation_distance(local_rotations, initial_local)
    )
    init_position = torch.mean((positions_h36m - initial_positions).square())
    init = init_rotation + 0.35 * init_position

    matrices = torch.cat((quat_to_matrix(root_rotation)[:, None], quat_to_matrix(local_rotations)), dim=1)
    rotation_velocity = torch.mean((matrices[1:] - matrices[:-1]).square())
    rotation_acceleration = torch.mean((matrices[2:] - 2 * matrices[1:-1] + matrices[:-2]).square())
    position_velocity = torch.mean((positions_h36m[1:] - positions_h36m[:-1]).square())
    position_acceleration = torch.mean((positions_h36m[2:] - 2 * positions_h36m[1:-1] + positions_h36m[:-2]).square())
    temporal = 0.20 * rotation_velocity + 0.45 * rotation_acceleration + 0.25 * position_velocity + 0.10 * position_acceleration

    joint = limit_loss(local_rotations) + 0.5 * bend_loss(positions_h36m)
    board = board_terms(positions_h36m, target_stance)
    torso = positions_h36m[:, 8] - positions_h36m[:, 0]
    torso_unit = torso / torch.linalg.vector_norm(torso, dim=-1, keepdim=True).clamp_min(1e-7)
    max_lean_cosine = math.cos(math.radians(78.0))
    upright = torch.mean(torch.relu(max_lean_cosine - torso_unit[:, 1]).square())
    torso_continuity = torch.mean((torso_unit[1:] - torso_unit[:-1]).square())
    orientation = upright + torso_continuity

    camera_prior = torch.mean((log_scale - initial_log_scale).square()) + torch.mean(
        (translation - initial_translation).square()
    ) + 0.25 * torch.mean((camera_rotvec - initial_camera_rotvec).square())
    camera_smooth = torch.mean((log_scale[2:] - 2 * log_scale[1:-1] + log_scale[:-2]).square()) + torch.mean(
        (translation[2:] - 2 * translation[1:-1] + translation[:-2]).square()
    )
    camera = camera_prior + 2.0 * camera_smooth
    return {
        "obs_2d": obs,
        "init_motion": init,
        "temporal": temporal,
        "joint_limits": joint,
        "board": board["board"],
        "orientation": orientation,
        "camera": camera,
        "board_distance": board["board_distance"],
        "board_axis_velocity": board["board_axis_velocity"],
        "board_axis_acceleration": board["board_axis_acceleration"],
    }
