"""Round1/Round2 natural-motion, camera, board, COM, and preservation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np

from board_kinematics import initialize_board
from body_dynamics import approximate_com_numpy, motion_features_numpy


def summary(values: np.ndarray) -> dict[str, float]:
    data = np.asarray(values, dtype=np.float64).reshape(-1)
    return {"mean": float(np.mean(data)), "median": float(np.median(data)),
            "p95": float(np.percentile(data, 95)), "max": float(np.max(data))}


def quaternion_velocity_deg(quaternions: np.ndarray) -> np.ndarray:
    dot = np.abs(np.sum(quaternions[1:] * quaternions[:-1], axis=-1))
    return np.degrees(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))


def reprojection_metrics(projected: np.ndarray, observed: np.ndarray, confidence: np.ndarray, source_width: int) -> dict[str, float]:
    error = np.linalg.norm(projected - observed, axis=-1) * source_width / 2.0
    valid = confidence > 0.05
    result = summary(error[valid])
    result["confidence_weighted_mean"] = float(np.sum(error[valid] * confidence[valid]) / np.sum(confidence[valid]))
    return result


def camera_motion_metrics(scale: np.ndarray, translation: np.ndarray) -> dict[str, Any]:
    delta_scale = np.abs(np.diff(scale))
    delta_translation = np.abs(np.diff(translation, axis=0))
    return {
        "mean_abs_delta_scale": float(np.mean(delta_scale)),
        "scale_std": float(np.std(scale)),
        "scale_coefficient_of_variation": float(np.std(scale) / max(np.mean(scale), 1e-8)),
        "mean_abs_delta_tx": float(np.mean(delta_translation[:, 0])),
        "mean_abs_delta_ty": float(np.mean(delta_translation[:, 1])),
        "translation_velocity_norm": summary(np.linalg.norm(np.diff(translation, axis=0), axis=-1)),
    }


def root_motion_metrics(root: np.ndarray) -> dict[str, Any]:
    velocity = np.linalg.norm(np.diff(root, axis=0), axis=-1)
    acceleration = np.linalg.norm(np.diff(root, n=2, axis=0), axis=-1)
    return {
        "lateral_range": float(np.ptp(root[:, 0])),
        "vertical_range": float(np.ptp(root[:, 1])),
        "fore_aft_range": float(np.ptp(root[:, 2])),
        "translation_range_norm": float(np.linalg.norm(np.ptp(root, axis=0))),
        "velocity": summary(velocity),
        "acceleration_jump": summary(acceleration),
    }


def motion_metrics(positions: np.ndarray, root_rotation: np.ndarray, local_rotations: np.ndarray) -> dict[str, Any]:
    frame_jump = np.linalg.norm(np.diff(positions, axis=0), axis=-1)
    quaternions = np.concatenate((root_rotation[:, None], local_rotations), axis=1)
    angular_velocity = quaternion_velocity_deg(quaternions)
    angular_acceleration = np.abs(np.diff(angular_velocity, axis=0))
    return {
        "frame_jump": summary(frame_jump),
        "angular_velocity_deg_per_frame": summary(angular_velocity),
        "angular_acceleration_jump_deg_per_frame2": summary(angular_acceleration),
    }


def board_metrics(
    board_translation: np.ndarray,
    board_rotation: np.ndarray,
    bindings: np.ndarray,
    boots: np.ndarray,
) -> dict[str, Any]:
    error = np.linalg.norm(bindings - boots, axis=-1)
    binding_distance = np.linalg.norm(bindings[:, 1] - bindings[:, 0], axis=-1)
    angular = quaternion_velocity_deg(board_rotation)
    return {
        "binding_rms": float(np.sqrt(np.mean(error ** 2))),
        "binding_error": summary(error),
        "binding_distance_std": float(np.std(binding_distance)),
        "board_angular_velocity_deg_per_frame": summary(angular),
        "board_angular_velocity_jump_deg_per_frame2": summary(np.abs(np.diff(angular))),
        "board_translation_velocity": summary(np.linalg.norm(np.diff(board_translation, axis=0), axis=-1)),
    }


def com_metrics(com: np.ndarray) -> dict[str, Any]:
    velocity = np.linalg.norm(np.diff(com, axis=0), axis=-1)
    acceleration = np.linalg.norm(np.diff(com, n=2, axis=0), axis=-1)
    return {"velocity": summary(velocity), "acceleration_jump": summary(acceleration),
            "lateral_range": float(np.ptp(com[:, 0])), "vertical_range": float(np.ptp(com[:, 1]))}


def _correlation(first: np.ndarray, second: np.ndarray) -> float | None:
    if np.std(first) < 1e-8 or np.std(second) < 1e-8:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def coordination_metrics(features: dict[str, np.ndarray]) -> dict[str, float | None]:
    pelvis = features["pelvis_height"]
    knees = 0.5 * (features["left_knee_flexion"] + features["right_knee_flexion"])
    hips = 0.5 * (features["left_hip_flexion"] + features["right_hip_flexion"])
    return {
        "knee_pelvis_correlation": _correlation(knees, pelvis),
        "hip_pelvis_correlation": _correlation(hips, pelvis),
        "torso_pelvis_velocity_correlation": _correlation(np.diff(features["torso_lean"]), np.diff(pelvis)),
        "shoulder_hip_tilt_correlation": _correlation(features["shoulder_tilt"], features["hip_axis_tilt"]),
    }


def _curve_comparison(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float | None]:
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    ref_range = float(np.ptp(reference))
    candidate_range = float(np.ptp(candidate))
    ref_peak = int(np.argmax(np.abs(reference - np.median(reference))))
    candidate_peak = int(np.argmax(np.abs(candidate - np.median(candidate))))
    return {
        "correlation": _correlation(reference, candidate),
        "reference_range": ref_range,
        "candidate_range": candidate_range,
        "range_retention": float(candidate_range / ref_range) if ref_range > 1e-8 else None,
        "peak_timing_shift_frames": float(candidate_peak - ref_peak),
    }


def motion_preservation(
    stage3_positions: np.ndarray,
    round1_positions: np.ndarray,
    round2_positions: np.ndarray,
    round2_board_matrices: np.ndarray,
) -> dict[str, Any]:
    stage3_board = initialize_board(stage3_positions)
    round1_board = initialize_board(round1_positions)
    from scipy.spatial.transform import Rotation
    def matrices(quaternions: np.ndarray) -> np.ndarray:
        xyzw = np.concatenate((quaternions[:, 1:], quaternions[:, :1]), axis=1)
        return Rotation.from_quat(xyzw).as_matrix().astype(np.float32)
    features = {
        "stage3": motion_features_numpy(stage3_positions, matrices(stage3_board.rotation)),
        "round1": motion_features_numpy(round1_positions, matrices(round1_board.rotation)),
        "round2": motion_features_numpy(round2_positions, round2_board_matrices),
    }
    names = ("left_knee_flexion", "right_knee_flexion", "left_hip_flexion", "right_hip_flexion",
             "torso_lean", "pelvis_height")
    return {
        name: {
            "stage3_to_round1": _curve_comparison(features["stage3"][name], features["round1"][name]),
            "round1_to_round2": _curve_comparison(features["round1"][name], features["round2"][name]),
        }
        for name in names
    }


def round1_board_proxy(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    initialization = initialize_board(positions)
    from scipy.spatial.transform import Rotation
    xyzw = np.concatenate((initialization.rotation[:, 1:], initialization.rotation[:, :1]), axis=1)
    matrices = Rotation.from_quat(xyzw).as_matrix().astype(np.float32)
    bindings = np.einsum("tij,bj->tbi", matrices, initialization.binding_positions) + initialization.translation[:, None]
    from board_kinematics import virtual_boots_numpy
    boots = virtual_boots_numpy(positions, initialization.virtual_boot_offset)
    return initialization.translation, initialization.rotation, bindings, boots

