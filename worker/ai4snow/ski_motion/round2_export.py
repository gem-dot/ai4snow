"""Round2 portable motion, root, board, and debug schema exports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from skeleton import JOINT_NAMES


def export_round2(
    output_dir: Path,
    *,
    timestamps: np.ndarray,
    source_timestamps: np.ndarray,
    source_frame_index: np.ndarray,
    confidence: np.ndarray,
    positions: np.ndarray,
    relative_positions: np.ndarray,
    root_translation: np.ndarray,
    root_rotation: np.ndarray,
    local_rotations: np.ndarray,
    board_translation: np.ndarray,
    board_rotation: np.ndarray,
    binding_local: np.ndarray,
    com_position: np.ndarray,
    camera_scale: np.ndarray,
    camera_translation: np.ndarray,
    camera_rotvec: np.ndarray,
    activity: np.ndarray,
    smoothness_weight: np.ndarray,
    bone_names: np.ndarray,
    bone_lengths: np.ndarray,
    skeleton_definition: str,
    model_source: str,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    clean = output_dir / "optimized_clean_motion.npz"
    avatar = output_dir / "optimized_avatar_motion.npz"
    root = output_dir / "root_motion.npz"
    board = output_dir / "board_motion.npz"
    common = {
        "timestamps": timestamps.astype(np.float64), "source_timestamps": source_timestamps.astype(np.float64),
        "source_frame_index": source_frame_index.astype(np.int64), "solver_version": np.array("stage5_round2"),
    }
    np.savez_compressed(
        clean, **common, clean_joints_3d=positions.astype(np.float32),
        root_relative_joints_3d=relative_positions.astype(np.float32), root_translation=root_translation.astype(np.float32),
        confidence=confidence.astype(np.float32), joint_convention=np.array("H36M17"),
        coordinate_system=np.array("relative_canonical_ski_space_nonmetric;+X lateral,+Y up,+Z fore-aft"),
    )
    payload: dict[str, Any] = {
        **common, "root_translation": root_translation.astype(np.float32), "root_rotation": root_rotation.astype(np.float32),
        "board_translation": board_translation.astype(np.float32), "board_rotation": board_rotation.astype(np.float32),
        "left_binding_transform": binding_local[0].astype(np.float32), "right_binding_transform": binding_local[1].astype(np.float32),
        "com_position": com_position.astype(np.float32), "camera_scale": camera_scale.astype(np.float32),
        "camera_tx": camera_translation[:, 0].astype(np.float32), "camera_ty": camera_translation[:, 1].astype(np.float32),
        "camera_view_rotvec": camera_rotvec.astype(np.float32), "motion_activity": activity.astype(np.float32),
        "adaptive_smoothness_weight": smoothness_weight.astype(np.float32),
        "canonical_bone_lengths": bone_lengths.astype(np.float32), "canonical_bone_names": bone_names,
        "skeleton_definition": np.array(skeleton_definition), "model_source": np.array(f"{model_source}+NaturalSkiMotion"),
        "quaternion_order": np.array("wxyz"), "clean_joints_3d": positions.astype(np.float32),
        "root_relative_joints_3d": relative_positions.astype(np.float32), "world_coordinates_recovered": np.array(False),
        "trajectory_semantics": np.array("relative canonical ski motion; not metric world trajectory"),
        "board_axis_convention": np.array("local +X longitudinal/binding axis,+Y lateral,+Z board normal"),
    }
    for index, name in enumerate(JOINT_NAMES):
        payload[f"{name}_rotation"] = local_rotations[:, index].astype(np.float32)
    np.savez_compressed(avatar, **payload)
    np.savez_compressed(
        root, **common, root_translation=root_translation.astype(np.float32), root_rotation=root_rotation.astype(np.float32),
        pelvis_position=positions[:, 0].astype(np.float32), com_position=com_position.astype(np.float32),
        trajectory_semantics=np.array("relative canonical ski motion; zero-mean nonmetric trajectory"),
    )
    np.savez_compressed(
        board, **common, board_translation=board_translation.astype(np.float32), board_rotation=board_rotation.astype(np.float32),
        left_binding_transform=binding_local[0].astype(np.float32), right_binding_transform=binding_local[1].astype(np.float32),
        quaternion_order=np.array("wxyz"),
        axis_convention=np.array("local +X longitudinal/binding axis,+Y lateral,+Z board normal"),
    )
    return {"optimized_clean_motion.npz": clean, "optimized_avatar_motion.npz": avatar,
            "root_motion.npz": root, "board_motion.npz": board}

