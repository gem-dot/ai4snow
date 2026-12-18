"""Canonical AI4Snow avatar skeleton and H36M17 mapping."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np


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

H36M_INDEX = {name: index for index, name in enumerate(H36M_NAMES)}
AVATAR_TO_H36M = np.array([H36M_INDEX[name] for name in JOINT_NAMES], dtype=np.int64)

# Parent indices in JOINT_NAMES. The root transform is external to the pelvis.
PARENTS = np.array(
    [-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 12, 0, 14, 15],
    dtype=np.int64,
)


@dataclass(frozen=True)
class Bone:
    name: str
    parent: int
    child: int
    side: str


# H36M indices, ordered root-to-leaf for forward reconstruction.
BONES = (
    Bone("pelvis_right_hip", 0, 1, "right"),
    Bone("right_hip_knee", 1, 2, "right"),
    Bone("right_knee_ankle", 2, 3, "right"),
    Bone("pelvis_left_hip", 0, 4, "left"),
    Bone("left_hip_knee", 4, 5, "left"),
    Bone("left_knee_ankle", 5, 6, "left"),
    Bone("pelvis_spine", 0, 7, "center"),
    Bone("spine_chest", 7, 8, "center"),
    Bone("chest_neck", 8, 9, "center"),
    Bone("neck_head", 9, 10, "center"),
    Bone("chest_left_shoulder", 8, 11, "left"),
    Bone("left_shoulder_elbow", 11, 12, "left"),
    Bone("left_elbow_wrist", 12, 13, "left"),
    Bone("chest_right_shoulder", 8, 14, "right"),
    Bone("right_shoulder_elbow", 14, 15, "right"),
    Bone("right_elbow_wrist", 15, 16, "right"),
)

BONE_NAMES = tuple(bone.name for bone in BONES)

# Enforce one symmetric avatar even when monocular source limb scales disagree.
SYMMETRIC_BONE_PAIRS = (
    ("pelvis_left_hip", "pelvis_right_hip"),
    ("left_hip_knee", "right_hip_knee"),
    ("left_knee_ankle", "right_knee_ankle"),
    ("chest_left_shoulder", "chest_right_shoulder"),
    ("left_shoulder_elbow", "right_shoulder_elbow"),
    ("left_elbow_wrist", "right_elbow_wrist"),
)

# A joint rotation drives this outgoing bone. Pelvis/root orientation is solved
# from the body frame, so pelvis local rotation is intentionally identity.
ROTATION_CHILD = {
    "spine": "chest",
    "chest": "neck",
    "neck": "head",
    "left_shoulder": "left_elbow",
    "left_elbow": "left_wrist",
    "right_shoulder": "right_elbow",
    "right_elbow": "right_wrist",
    "left_hip": "left_knee",
    "left_knee": "left_ankle",
    "right_hip": "right_knee",
    "right_knee": "right_ankle",
}

# Rest directions in each joint's local frame. They define a compact T-pose.
REST_DIRECTIONS = {
    "spine": np.array([0.0, 1.0, 0.0]),
    "chest": np.array([0.0, 1.0, 0.0]),
    "neck": np.array([0.0, 1.0, 0.0]),
    "left_shoulder": np.array([-1.0, 0.0, 0.0]),
    "left_elbow": np.array([-1.0, 0.0, 0.0]),
    "right_shoulder": np.array([1.0, 0.0, 0.0]),
    "right_elbow": np.array([1.0, 0.0, 0.0]),
    "left_hip": np.array([0.0, -1.0, 0.0]),
    "left_knee": np.array([0.0, -1.0, 0.0]),
    "right_hip": np.array([0.0, -1.0, 0.0]),
    "right_knee": np.array([0.0, -1.0, 0.0]),
}


def skeleton_definition_json() -> str:
    """Return a portable, allow_pickle=False-safe skeleton description."""

    payload = {
        "name": "AI4SnowAvatarSkeleton-v1",
        "joint_names": list(JOINT_NAMES),
        "parents": PARENTS.tolist(),
        "source_convention": "H36M17",
        "source_mapping": {name: int(H36M_INDEX[name]) for name in JOINT_NAMES},
        "root_transform": "external; pelvis-origin source has zero translation",
        "quaternion_order": "wxyz",
        "coordinate_system": "right-handed; +X subject-right, +Y up, +Z forward",
        "rest_pose": "T-pose directions; lengths stored separately",
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
