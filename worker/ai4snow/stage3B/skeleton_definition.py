"""Canonical AI4Snow avatar skeleton shared by cleanup and retargeting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


JOINT_NAMES = (
    "pelvis",
    "right_hip",
    "right_knee",
    "right_ankle",
    "left_hip",
    "left_knee",
    "left_ankle",
    "spine",
    "chest",
    "neck",
    "head",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
)
H36M_INDEX = {name: index for index, name in enumerate(JOINT_NAMES)}
AVATAR_JOINT_NAMES = (
    "pelvis", "spine", "chest", "neck", "head",
    "left_shoulder", "left_elbow", "left_wrist",
    "right_shoulder", "right_elbow", "right_wrist",
    "left_hip", "left_knee", "left_ankle",
    "right_hip", "right_knee", "right_ankle",
)
AVATAR_PARENTS = (-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 12, 0, 14, 15)

# H36M17 parent indices. Pelvis is attached to the virtual root in the avatar.
PARENT_INDEX = np.asarray(
    [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15],
    dtype=np.int64,
)
EDGES = tuple((int(parent), child) for child, parent in enumerate(PARENT_INDEX) if parent >= 0)
BONE_SPECS = (
    ("pelvis_right_hip", 0, 1),
    ("right_hip_knee", 1, 2),
    ("right_knee_ankle", 2, 3),
    ("pelvis_left_hip", 0, 4),
    ("left_hip_knee", 4, 5),
    ("left_knee_ankle", 5, 6),
    ("pelvis_spine", 0, 7),
    ("spine_chest", 7, 8),
    ("chest_neck", 8, 9),
    ("neck_head", 9, 10),
    ("chest_left_shoulder", 8, 11),
    ("left_shoulder_elbow", 11, 12),
    ("left_elbow_wrist", 12, 13),
    ("chest_right_shoulder", 8, 14),
    ("right_shoulder_elbow", 14, 15),
    ("right_elbow_wrist", 15, 16),
)
BONE_NAMES = tuple(name for name, _, _ in BONE_SPECS)

PRIMARY_CHILD = {
    0: 7,
    1: 2,
    2: 3,
    4: 5,
    5: 6,
    7: 8,
    8: 9,
    9: 10,
    11: 12,
    12: 13,
    14: 15,
    15: 16,
}

# Offsets are expressed in the local rest frame of each parent. Their norms are
# replaced by robust subject-specific median lengths at runtime.
REST_DIRECTIONS = np.asarray(
    [
        [0.0, 0.0, 0.0],
        [1.0, -0.08, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [-1.0, -0.08, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)
REST_DIRECTIONS[1:] /= np.linalg.norm(REST_DIRECTIONS[1:], axis=1, keepdims=True)

SYMMETRIC_BONE_PAIRS = (
    (1, 4),
    (2, 5),
    (3, 6),
    (11, 14),
    (12, 15),
    (13, 16),
)


@dataclass(frozen=True, slots=True)
class CanonicalSkeleton:
    """A fixed-length H36M17-compatible avatar skeleton."""

    bone_lengths: np.ndarray
    rest_offsets: np.ndarray

    def validate(self) -> None:
        if self.bone_lengths.shape != (17,) or self.rest_offsets.shape != (17, 3):
            raise ValueError("canonical skeleton arrays have invalid shapes")
        if not np.isfinite(self.bone_lengths).all() or not np.isfinite(self.rest_offsets).all():
            raise ValueError("canonical skeleton contains non-finite values")
        if self.bone_lengths[0] != 0.0 or np.any(self.bone_lengths[1:] <= 0.0):
            raise ValueError("canonical skeleton requires positive non-root bone lengths")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": "AI4SnowAvatarSkeleton-v1",
            "joint_names": list(AVATAR_JOINT_NAMES),
            "parents": list(AVATAR_PARENTS),
            "source_convention": "H36M17",
            "source_mapping": {name: int(H36M_INDEX[name]) for name in AVATAR_JOINT_NAMES},
            "root_transform": "external; pelvis-origin source has zero translation",
            "quaternion_order": "wxyz",
            "coordinate_system": "right-handed; +X subject-right, +Y up, +Z forward",
            "rest_pose": "T-pose directions; lengths stored separately",
        }

    def ordered_bone_lengths(self) -> np.ndarray:
        return np.asarray(
            [self.bone_lengths[child] for _, _, child in BONE_SPECS], dtype=np.float32
        )


def estimate_canonical_skeleton(
    joints: np.ndarray,
    confidence: np.ndarray,
    *,
    confidence_threshold: float = 0.10,
) -> CanonicalSkeleton:
    """Estimate one robust length per bone, then enforce bilateral symmetry."""

    xyz = np.asarray(joints, dtype=np.float64)
    conf = np.asarray(confidence, dtype=np.float64)
    if xyz.ndim != 3 or xyz.shape[1:] != (17, 3) or conf.shape != xyz.shape[:2]:
        raise ValueError("expected joints [T,17,3] and confidence [T,17]")

    lengths = np.zeros(17, dtype=np.float64)
    for parent, child in EDGES:
        samples = np.linalg.norm(xyz[:, child] - xyz[:, parent], axis=1)
        valid = (
            np.isfinite(samples)
            & (samples > 1e-5)
            & (conf[:, parent] > confidence_threshold)
            & (conf[:, child] > confidence_threshold)
        )
        if not np.any(valid):
            valid = np.isfinite(samples) & (samples > 1e-5)
        if not np.any(valid):
            raise ValueError(f"cannot estimate bone length for {JOINT_NAMES[child]}")
        selected = samples[valid]
        lo, hi = np.percentile(selected, [5.0, 95.0])
        trimmed = selected[(selected >= lo) & (selected <= hi)]
        lengths[child] = float(np.median(trimmed if len(trimmed) else selected))

    # A fixed avatar should not encode noisy left/right length differences.
    for right, left in SYMMETRIC_BONE_PAIRS:
        shared = float(np.median([lengths[right], lengths[left]]))
        lengths[right] = shared
        lengths[left] = shared

    offsets = REST_DIRECTIONS * lengths[:, None]
    skeleton = CanonicalSkeleton(lengths, offsets)
    skeleton.validate()
    return skeleton


def enforce_bone_lengths(joints: np.ndarray, skeleton: CanonicalSkeleton) -> np.ndarray:
    """Project every frame onto the fixed skeleton without changing bone directions."""

    source = np.asarray(joints, dtype=np.float64)
    if source.ndim != 3 or source.shape[1:] != (17, 3):
        raise ValueError("joints must have shape [T,17,3]")
    result = np.empty_like(source)
    result[:, 0] = source[:, 0]
    previous_direction = REST_DIRECTIONS.copy()
    for parent, child in EDGES:
        vectors = source[:, child] - source[:, parent]
        norms = np.linalg.norm(vectors, axis=1)
        directions = np.empty_like(vectors)
        for frame in range(len(source)):
            if np.isfinite(norms[frame]) and norms[frame] > 1e-8:
                directions[frame] = vectors[frame] / norms[frame]
                previous_direction[child] = directions[frame]
            else:
                directions[frame] = previous_direction[child]
        result[:, child] = result[:, parent] + directions * skeleton.bone_lengths[child]
    return result.astype(np.float32)
