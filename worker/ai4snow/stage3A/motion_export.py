"""Portable Stage3A NPZ export helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from skeleton_definition import BONE_NAMES, JOINT_NAMES, skeleton_definition_json


def export_clean_motion(
    path: Path,
    *,
    timestamps: np.ndarray,
    source_frame_index: np.ndarray,
    clean_joints_3d: np.ndarray,
    confidence: np.ndarray,
    source_pose3d: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        timestamps=np.asarray(timestamps, dtype=np.float64),
        source_frame_index=np.asarray(source_frame_index, dtype=np.int64),
        clean_joints_3d=np.asarray(clean_joints_3d, dtype=np.float32),
        confidence=np.asarray(confidence, dtype=np.float32),
        joint_convention=np.array("H36M17"),
        coordinate_system=np.array("canonical_body_space_root_relative_unit_torso"),
        source_pose3d=np.array(str(source_pose3d)),
    )


def export_avatar_motion(
    path: Path,
    *,
    timestamps: np.ndarray,
    source_frame_index: np.ndarray,
    root_translation: np.ndarray,
    root_rotation: np.ndarray,
    joint_rotations: np.ndarray,
    clean_joints_3d: np.ndarray,
    canonical_bone_lengths: dict[str, float],
    model_source: str,
) -> None:
    if joint_rotations.shape[1:] != (len(JOINT_NAMES), 4):
        raise ValueError(f"joint_rotations has unexpected shape: {joint_rotations.shape}")
    payload: dict[str, Any] = {
        "timestamps": np.asarray(timestamps, dtype=np.float64),
        "source_frame_index": np.asarray(source_frame_index, dtype=np.int64),
        "root_translation": np.asarray(root_translation, dtype=np.float32),
        "root_rotation": np.asarray(root_rotation, dtype=np.float32),
        "canonical_bone_lengths": np.array(
            [canonical_bone_lengths[name] for name in BONE_NAMES], dtype=np.float32
        ),
        "canonical_bone_names": np.asarray(BONE_NAMES),
        "skeleton_definition": np.array(skeleton_definition_json()),
        "model_source": np.array(model_source),
        "quaternion_order": np.array("wxyz"),
        "clean_joints_3d": np.asarray(clean_joints_3d, dtype=np.float32),
        "world_coordinates_recovered": np.array(False),
    }
    for index, name in enumerate(JOINT_NAMES):
        payload[f"{name}_rotation"] = np.asarray(joint_rotations[:, index], dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
