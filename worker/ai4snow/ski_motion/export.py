"""Portable Stage5 motion exports and quantitative before/after metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from skeleton import H36M_NAMES, JOINT_NAMES


def _summary(values: np.ndarray) -> dict[str, float]:
    data = np.asarray(values, dtype=np.float64).reshape(-1)
    return {"mean": float(np.mean(data)), "median": float(np.median(data)),
            "p95": float(np.percentile(data, 95)), "max": float(np.max(data))}


def _quat_angle_deg(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    dot = np.abs(np.sum(first * second, axis=-1))
    return np.degrees(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))


def compute_metrics(
    positions: np.ndarray,
    projected: np.ndarray,
    observed: np.ndarray,
    confidence: np.ndarray,
    root_rotation: np.ndarray,
    local_rotations: np.ndarray,
    width: int,
    target_stance: float,
) -> dict[str, Any]:
    residual_pixels = np.linalg.norm(projected - observed, axis=-1) * (width / 2.0)
    mask = confidence > 0.05
    reprojection = _summary(residual_pixels[mask])
    reprojection["confidence_weighted_mean"] = float(np.sum(confidence[mask] * residual_pixels[mask]) / np.sum(confidence[mask]))
    jump = np.linalg.norm(np.diff(positions, axis=0), axis=-1)
    quaternions = np.concatenate((root_rotation[:, None], local_rotations), axis=1)
    angular_velocity = _quat_angle_deg(quaternions[1:], quaternions[:-1])
    angular_acceleration = np.abs(np.diff(angular_velocity, axis=0))
    foot_vector = positions[:, 3] - positions[:, 6]
    foot_distance = np.linalg.norm(foot_vector, axis=-1)
    foot_axis = foot_vector / np.maximum(foot_distance[:, None], 1e-8)
    foot_axis_jump = np.degrees(np.arccos(np.clip(np.sum(foot_axis[1:] * foot_axis[:-1], axis=-1), -1.0, 1.0)))
    torso = positions[:, 8] - positions[:, 0]
    torso /= np.maximum(np.linalg.norm(torso, axis=-1, keepdims=True), 1e-8)
    torso_jump = np.degrees(np.arccos(np.clip(np.sum(torso[1:] * torso[:-1], axis=-1), -1.0, 1.0)))
    return {
        "reprojection_error_pixels": reprojection,
        "motion_stability": {
            "frame_jump_body_units_per_frame": _summary(jump),
            "angular_velocity_deg_per_frame": _summary(angular_velocity),
            "angular_acceleration_jump_deg_per_frame2": _summary(angular_acceleration),
        },
        "ski_constraints": {
            "target_stance_distance": float(target_stance),
            "foot_relative_distance": {**_summary(foot_distance), "std": float(np.std(foot_distance)),
                                       "coefficient_of_variation": float(np.std(foot_distance) / max(np.mean(foot_distance), 1e-8))},
            "foot_to_board_binding_rms": float(np.sqrt(np.mean((foot_distance - target_stance) ** 2))),
            "foot_axis_angular_jump_deg_per_frame": _summary(foot_axis_jump),
        },
        "torso_continuity_deg_per_frame": _summary(torso_jump),
    }


def export_outputs(
    output_dir: Path,
    *,
    timestamps: np.ndarray,
    source_frame_index: np.ndarray,
    confidence: np.ndarray,
    positions_h36m: np.ndarray,
    root_translation: np.ndarray,
    root_rotation: np.ndarray,
    local_rotations: np.ndarray,
    bone_names: np.ndarray,
    bone_lengths: np.ndarray,
    skeleton_definition: str,
    model_source: str,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    clean_path = output_dir / "optimized_clean_motion.npz"
    avatar_path = output_dir / "optimized_avatar_motion.npz"
    rebased = timestamps - timestamps[0]
    np.savez_compressed(
        clean_path, timestamps=rebased.astype(np.float64), source_timestamps=timestamps.astype(np.float64),
        source_frame_index=source_frame_index.astype(np.int64), clean_joints_3d=positions_h36m.astype(np.float32),
        confidence=confidence.astype(np.float32), joint_convention=np.array("H36M17"),
        coordinate_system=np.array("canonical_body_space_root_relative_unit_torso"),
        solver=np.array("AI4Snow-SkiMotionSolver-Stage5Round1"),
    )
    payload: dict[str, Any] = {
        "timestamps": rebased.astype(np.float64), "source_timestamps": timestamps.astype(np.float64),
        "source_frame_index": source_frame_index.astype(np.int64), "root_translation": root_translation.astype(np.float32),
        "root_rotation": root_rotation.astype(np.float32), "canonical_bone_lengths": bone_lengths.astype(np.float32),
        "canonical_bone_names": bone_names, "skeleton_definition": np.array(skeleton_definition),
        "model_source": np.array(f"{model_source}+SkiMotionSolver"), "quaternion_order": np.array("wxyz"),
        "clean_joints_3d": positions_h36m.astype(np.float32), "world_coordinates_recovered": np.array(False),
    }
    for index, name in enumerate(JOINT_NAMES):
        payload[f"{name}_rotation"] = local_rotations[:, index].astype(np.float32)
    np.savez_compressed(avatar_path, **payload)
    return clean_path, avatar_path


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

