"""Single source of truth for AI4Snow-to-Blender rig and basis conversion."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


RIG_MAPPING = {
    "root": "root",
    "pelvis": "pelvis",
    "spine": "spine",
    "chest": "chest",
    "neck": "neck",
    "head": "head",
    "left_shoulder": "left_shoulder",
    "left_elbow": "left_elbow",
    "left_wrist": "left_wrist",
    "right_shoulder": "right_shoulder",
    "right_elbow": "right_elbow",
    "right_wrist": "right_wrist",
    "left_hip": "left_hip",
    "left_knee": "left_knee",
    "left_ankle": "left_ankle",
    "right_hip": "right_hip",
    "right_knee": "right_knee",
    "right_ankle": "right_ankle",
}

# Stage3: right-handed, +X subject-right, +Y up, +Z forward.
# Blender: right-handed, +X subject-right, +Z up; subject-forward is -Y.
STAGE_TO_BLENDER = np.asarray(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
    dtype=np.float64,
)


def quaternion_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    w, x, y, z = q
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


def matrix_to_quaternion(matrix: np.ndarray) -> np.ndarray:
    m = np.asarray(matrix, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        q = np.asarray([0.25 * scale, (m[2, 1] - m[1, 2]) / scale,
                        (m[0, 2] - m[2, 0]) / scale, (m[1, 0] - m[0, 1]) / scale])
    else:
        index = int(np.argmax(np.diag(m)))
        if index == 0:
            scale = np.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-12)) * 2.0
            q = np.asarray([(m[2, 1] - m[1, 2]) / scale, 0.25 * scale,
                            (m[0, 1] + m[1, 0]) / scale, (m[0, 2] + m[2, 0]) / scale])
        elif index == 1:
            scale = np.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1e-12)) * 2.0
            q = np.asarray([(m[0, 2] - m[2, 0]) / scale, (m[0, 1] + m[1, 0]) / scale,
                            0.25 * scale, (m[1, 2] + m[2, 1]) / scale])
        else:
            scale = np.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1e-12)) * 2.0
            q = np.asarray([(m[1, 0] - m[0, 1]) / scale, (m[0, 2] + m[2, 0]) / scale,
                            (m[1, 2] + m[2, 1]) / scale, 0.25 * scale])
    q /= max(float(np.linalg.norm(q)), 1e-12)
    return q.astype(np.float64)


def stage_vector_to_blender(vector: np.ndarray) -> np.ndarray:
    return STAGE_TO_BLENDER @ np.asarray(vector, dtype=np.float64)


def basis_correct_quaternion(source_wxyz: np.ndarray, avatar_bone_basis: np.ndarray) -> np.ndarray:
    """Convert a Stage3 local rotation into a Blender bone's rotation_basis.

    Stage joint frames are axis-aligned in the T-pose. Blender edit bones each
    have their own local basis (local +Y lies along the bone). If B maps the
    bone-local rest basis into armature space, the required basis rotation is
    B^-1 C R_stage C^-1 B. This preserves the rest pose at identity and handles
    the differing local bone axes without per-renderer special cases.
    """

    basis = np.asarray(avatar_bone_basis, dtype=np.float64)
    source_rotation = quaternion_to_matrix(source_wxyz)
    armature_rotation = STAGE_TO_BLENDER @ source_rotation @ STAGE_TO_BLENDER.T
    local_rotation = basis.T @ armature_rotation @ basis
    return matrix_to_quaternion(local_rotation)


def write_mapping(path: str | Path, bone_hierarchy: dict[str, str | None]) -> None:
    payload = {
        "schema": "AI4SnowAvatarRigMapping-v1",
        "source_coordinate_system": "right-handed; +X subject-right, +Y up, +Z forward",
        "avatar_coordinate_system": "Blender right-handed; +X subject-right, +Z up, -Y forward",
        "quaternion_input": "[w,x,y,z], Hamilton, parent-relative",
        "basis_conversion": "R_basis = B_avatar^-1 * C * R_stage * C^-1 * B_avatar",
        "root_translation": "fixed at avatar origin in Stage4 Round1",
        "swing_only_policy": "unobserved axial twist remains at the avatar rest twist",
        "mapping": RIG_MAPPING,
        "avatar_parent": bone_hierarchy,
    }
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
