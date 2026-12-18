"""Soft rigid-snowboard constraints supported by two ankle observations."""

from __future__ import annotations

import torch


LEFT_ANKLE = 6
RIGHT_ANKLE = 3


def board_terms(joints_h36m: torch.Tensor, target_stance: torch.Tensor) -> dict[str, torch.Tensor]:
    vector = joints_h36m[:, RIGHT_ANKLE] - joints_h36m[:, LEFT_ANKLE]
    distance = torch.linalg.vector_norm(vector, dim=-1).clamp_min(1e-6)
    axis = vector / distance[:, None]
    distance_loss = torch.mean(((distance - target_stance) / target_stance.clamp_min(1e-6)).square())
    axis_velocity = torch.mean((axis[1:] - axis[:-1]).square()) if len(axis) > 1 else distance_loss * 0.0
    axis_acceleration = torch.mean((axis[2:] - 2 * axis[1:-1] + axis[:-2]).square()) if len(axis) > 2 else distance_loss * 0.0
    return {
        "board_distance": distance_loss,
        "board_axis_velocity": axis_velocity,
        "board_axis_acceleration": axis_acceleration,
        "board": distance_loss + 0.35 * axis_velocity + 0.65 * axis_acceleration,
    }

