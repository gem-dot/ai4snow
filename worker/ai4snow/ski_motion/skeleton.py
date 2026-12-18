"""Fixed AI4Snow skeleton, quaternion operations, and differentiable FK."""

from __future__ import annotations

import numpy as np
import torch


H36M_NAMES = (
    "pelvis", "right_hip", "right_knee", "right_ankle", "left_hip",
    "left_knee", "left_ankle", "spine", "chest", "neck", "head",
    "left_shoulder", "left_elbow", "left_wrist", "right_shoulder",
    "right_elbow", "right_wrist",
)
JOINT_NAMES = (
    "pelvis", "spine", "chest", "neck", "head",
    "left_shoulder", "left_elbow", "left_wrist",
    "right_shoulder", "right_elbow", "right_wrist",
    "left_hip", "left_knee", "left_ankle",
    "right_hip", "right_knee", "right_ankle",
)
PARENTS = np.array([-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 12, 0, 14, 15], dtype=np.int64)
AVATAR_TO_H36M = np.array([H36M_NAMES.index(name) for name in JOINT_NAMES], dtype=np.int64)

BONES = (
    ("pelvis_right_hip", "pelvis", "right_hip", (1.0, 0.0, 0.0)),
    ("right_hip_knee", "right_hip", "right_knee", (0.0, -1.0, 0.0)),
    ("right_knee_ankle", "right_knee", "right_ankle", (0.0, -1.0, 0.0)),
    ("pelvis_left_hip", "pelvis", "left_hip", (-1.0, 0.0, 0.0)),
    ("left_hip_knee", "left_hip", "left_knee", (0.0, -1.0, 0.0)),
    ("left_knee_ankle", "left_knee", "left_ankle", (0.0, -1.0, 0.0)),
    ("pelvis_spine", "pelvis", "spine", (0.0, 1.0, 0.0)),
    ("spine_chest", "spine", "chest", (0.0, 1.0, 0.0)),
    ("chest_neck", "chest", "neck", (0.0, 1.0, 0.0)),
    ("neck_head", "neck", "head", (0.0, 1.0, 0.0)),
    ("chest_left_shoulder", "chest", "left_shoulder", (-1.0, 0.0, 0.0)),
    ("left_shoulder_elbow", "left_shoulder", "left_elbow", (-1.0, 0.0, 0.0)),
    ("left_elbow_wrist", "left_elbow", "left_wrist", (-1.0, 0.0, 0.0)),
    ("chest_right_shoulder", "chest", "right_shoulder", (1.0, 0.0, 0.0)),
    ("right_shoulder_elbow", "right_shoulder", "right_elbow", (1.0, 0.0, 0.0)),
    ("right_elbow_wrist", "right_elbow", "right_wrist", (1.0, 0.0, 0.0)),
)


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-8)


def quat_multiply(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = first.unbind(-1)
    bw, bx, by, bz = second.unbind(-1)
    return torch.stack((
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ), dim=-1)


def quat_rotate(q: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    q = quat_normalize(q)
    xyz = q[..., 1:]
    uv = torch.linalg.cross(xyz, vector, dim=-1)
    uuv = torch.linalg.cross(xyz, uv, dim=-1)
    return vector + 2.0 * (q[..., :1] * uv + uuv)


def rotvec_to_quat(rotvec: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.vector_norm(rotvec, dim=-1, keepdim=True)
    half = 0.5 * angle
    scale = torch.where(
        angle > 1e-6,
        torch.sin(half) / angle.clamp_min(1e-8),
        0.5 - angle.square() / 48.0,
    )
    return quat_normalize(torch.cat((torch.cos(half), rotvec * scale), dim=-1))


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    q = quat_normalize(q)
    w, x, y, z = q.unbind(-1)
    return torch.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ), dim=-1).reshape(q.shape[:-1] + (3, 3))


def apply_delta(initial: torch.Tensor, delta_rotvec: torch.Tensor) -> torch.Tensor:
    return quat_normalize(quat_multiply(rotvec_to_quat(delta_rotvec), initial))


def make_rest_offsets(
    bone_names: np.ndarray,
    bone_lengths: np.ndarray,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    lengths = {str(name): float(length) for name, length in zip(bone_names, bone_lengths, strict=True)}
    offsets = np.zeros((len(JOINT_NAMES), 3), dtype=np.float32)
    name_to_index = {name: index for index, name in enumerate(JOINT_NAMES)}
    for bone_name, _parent, child, direction in BONES:
        if bone_name not in lengths:
            raise ValueError(f"missing fixed bone length: {bone_name}")
        offsets[name_to_index[child]] = np.asarray(direction, dtype=np.float32) * lengths[bone_name]
    return torch.as_tensor(offsets, dtype=dtype, device=device)


def forward_kinematics(
    root_rotation: torch.Tensor,
    local_rotations: torch.Tensor,
    offsets: torch.Tensor,
    root_translation: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Avatar-order positions and global rotations."""

    frame_count = root_rotation.shape[0]
    if root_translation is None:
        root_translation = torch.zeros((frame_count, 3), dtype=root_rotation.dtype, device=root_rotation.device)
    positions: list[torch.Tensor] = []
    globals_: list[torch.Tensor] = []
    for index, parent in enumerate(PARENTS):
        if parent < 0:
            positions.append(root_translation)
            globals_.append(quat_normalize(quat_multiply(root_rotation, local_rotations[:, index])))
        else:
            positions.append(positions[int(parent)] + quat_rotate(globals_[int(parent)], offsets[index].expand(frame_count, -1)))
            globals_.append(quat_normalize(quat_multiply(globals_[int(parent)], local_rotations[:, index])))
    return torch.stack(positions, dim=1), torch.stack(globals_, dim=1)


def avatar_to_h36m(avatar_positions: torch.Tensor) -> torch.Tensor:
    inverse = np.argsort(AVATAR_TO_H36M)
    return avatar_positions[:, torch.as_tensor(inverse, device=avatar_positions.device)]

