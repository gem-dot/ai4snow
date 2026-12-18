"""Interpretable soft limits for the swing-only AI4Snow joint representation."""

from __future__ import annotations

import math

import torch

from skeleton import JOINT_NAMES


MAX_SWING_DEG = {
    "pelvis": 35.0, "spine": 45.0, "chest": 55.0, "neck": 65.0, "head": 55.0,
    "left_shoulder": 165.0, "right_shoulder": 165.0,
    "left_elbow": 155.0, "right_elbow": 155.0,
    "left_wrist": 80.0, "right_wrist": 80.0,
    "left_hip": 130.0, "right_hip": 130.0,
    "left_knee": 155.0, "right_knee": 155.0,
    "left_ankle": 65.0, "right_ankle": 65.0,
}


def quaternion_angle(q: torch.Tensor) -> torch.Tensor:
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-8)
    return 2.0 * torch.atan2(torch.linalg.vector_norm(q[..., 1:], dim=-1), torch.abs(q[..., 0]).clamp_min(1e-7))


def limit_loss(local_rotations: torch.Tensor) -> torch.Tensor:
    limits = torch.as_tensor([math.radians(MAX_SWING_DEG[name]) for name in JOINT_NAMES],
                             dtype=local_rotations.dtype, device=local_rotations.device)
    excess = torch.relu(quaternion_angle(local_rotations) - limits[None])
    return torch.mean(excess.square())


def bend_loss(joints: torch.Tensor) -> torch.Tensor:
    """Avoid implausibly collapsed or perfectly locked knee/elbow chains."""

    chains = ((1, 2, 3, 20.0, 178.0), (4, 5, 6, 20.0, 178.0),
              (11, 12, 13, 8.0, 179.0), (14, 15, 16, 8.0, 179.0))
    penalties = []
    for parent, center, child, minimum, maximum in chains:
        first = joints[:, parent] - joints[:, center]
        second = joints[:, child] - joints[:, center]
        cosine = torch.sum(first * second, dim=-1) / (
            torch.linalg.vector_norm(first, dim=-1) * torch.linalg.vector_norm(second, dim=-1)
        ).clamp_min(1e-7)
        angle = torch.acos(torch.clamp(cosine, -1 + 1e-6, 1 - 1e-6))
        penalties.append(torch.relu(math.radians(minimum) - angle).square())
        penalties.append(torch.relu(angle - math.radians(maximum)).square())
    return torch.mean(torch.stack(penalties))

