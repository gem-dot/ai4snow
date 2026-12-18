"""Bounded Stage2B quality statistics; not a full evaluation framework."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from pose3d_sequence import Pose3DSequence


BONES = {
    "right_hip_to_knee": (1, 2),
    "right_knee_to_ankle": (2, 3),
    "left_hip_to_knee": (4, 5),
    "left_knee_to_ankle": (5, 6),
    "left_shoulder_to_elbow": (11, 12),
    "left_elbow_to_wrist": (12, 13),
    "right_shoulder_to_elbow": (14, 15),
    "right_elbow_to_wrist": (15, 16),
    "pelvis_to_spine": (0, 7),
}


def bone_length_statistics(sequence: Pose3DSequence) -> dict[str, object]:
    details: dict[str, dict[str, float]] = {}
    cvs: list[float] = []
    for name, (first, second) in BONES.items():
        lengths = np.linalg.norm(
            sequence.joints_3d[:, second] - sequence.joints_3d[:, first], axis=-1
        )
        valid = (
            sequence.confidence[:, first] > 0.05
        ) & (sequence.confidence[:, second] > 0.05)
        selected = lengths[valid]
        if len(selected) == 0:
            details[name] = {"mean": 0.0, "std": 0.0, "cv": 0.0, "samples": 0}
            continue
        mean = float(np.mean(selected))
        std = float(np.std(selected))
        cv = std / mean if mean > 1e-8 else 0.0
        details[name] = {
            "mean": mean,
            "std": std,
            "cv": cv,
            "samples": int(len(selected)),
        }
        cvs.append(cv)
    return {
        "bones": details,
        "mean_bone_cv": float(np.mean(cvs)) if cvs else 0.0,
        "max_bone_cv": float(np.max(cvs)) if cvs else 0.0,
    }


def temporal_statistics(sequence: Pose3DSequence) -> dict[str, float]:
    dt = np.diff(sequence.timestamps)
    displacement = np.linalg.norm(np.diff(sequence.joints_3d, axis=0), axis=-1)
    velocity = displacement / dt[:, None]
    velocity_vectors = np.diff(sequence.joints_3d, axis=0) / dt[:, None, None]
    acceleration_vectors = np.diff(velocity_vectors, axis=0) / dt[1:, None, None]
    acceleration = np.linalg.norm(acceleration_vectors, axis=-1)
    frame_jump = np.mean(displacement, axis=1)
    return {
        "mean_joint_velocity": float(np.mean(velocity)),
        "mean_joint_acceleration": float(np.mean(acceleration)),
        "mean_frame_jump": float(np.mean(frame_jump)),
        "p95_joint_jump": float(np.percentile(displacement, 95)),
        "p95_frame_jump": float(np.percentile(frame_jump, 95)),
        "max_frame_jump": float(np.max(frame_jump)),
    }


def left_right_statistics(sequence: Pose3DSequence) -> dict[str, object]:
    pairs = {
        "hip": (1, 4),
        "knee": (2, 5),
        "ankle": (3, 6),
    }
    details: dict[str, dict[str, float]] = {}
    violations = []
    for name, (right, left) in pairs.items():
        separation = sequence.joints_3d[:, right, 0] - sequence.joints_3d[:, left, 0]
        valid = (
            sequence.confidence[:, right] > 0.05
        ) & (sequence.confidence[:, left] > 0.05)
        selected = separation[valid]
        violation = float(np.mean(selected <= 0.0)) if len(selected) else 1.0
        details[name] = {
            "median_right_minus_left_x": float(np.median(selected)) if len(selected) else 0.0,
            "order_violation_rate": violation,
            "samples": int(len(selected)),
        }
        violations.append(violation)
    return {
        "pairs": details,
        "mean_order_violation_rate": float(np.mean(violations)),
    }


def window_boundary_statistics(
    sequence: Pose3DSequence,
    window_slices: Sequence[slice],
) -> dict[str, object]:
    jumps = np.mean(
        np.linalg.norm(np.diff(sequence.joints_3d, axis=0), axis=-1), axis=1
    )
    boundaries = [clip.start for clip in window_slices[1:] if 0 < clip.start < len(sequence.timestamps)]
    boundary_values = [float(jumps[index - 1]) for index in boundaries]
    local_ratios = []
    details = []
    for index, value in zip(boundaries, boundary_values):
        lo = max(0, index - 6)
        hi = min(len(jumps), index + 5)
        local = np.concatenate((jumps[lo : index - 1], jumps[index:hi]))
        baseline = float(np.median(local)) if len(local) else float(np.median(jumps))
        ratio = value / max(baseline, 1e-8)
        local_ratios.append(ratio)
        details.append(
            {
                "frame_index": int(index),
                "jump": value,
                "local_median_jump": baseline,
                "ratio_to_local_median": ratio,
            }
        )
    return {
        "boundaries": details,
        "mean_boundary_jump": float(np.mean(boundary_values)) if boundary_values else 0.0,
        "max_boundary_jump": float(np.max(boundary_values)) if boundary_values else 0.0,
        "mean_ratio_to_local_median": float(np.mean(local_ratios)) if local_ratios else 0.0,
        "max_ratio_to_local_median": float(np.max(local_ratios)) if local_ratios else 0.0,
        "global_p95_frame_jump": float(np.percentile(jumps, 95)),
        "all_boundaries_below_global_p95": bool(
            all(value <= np.percentile(jumps, 95) for value in boundary_values)
        ),
    }


def weak_perspective_reprojection(
    joints_native: np.ndarray,
    target_h36m17_normalized: np.ndarray,
    normalized_unit_px: float,
) -> dict[str, float | int]:
    source = np.asarray(joints_native, dtype=np.float64)[..., :2]
    target = np.asarray(target_h36m17_normalized, dtype=np.float64)[..., :2]
    confidence = np.asarray(target_h36m17_normalized, dtype=np.float64)[..., 2]
    frame_rmse = []
    for frame in range(len(source)):
        valid = confidence[frame] > 0.05
        if np.count_nonzero(valid) < 4:
            continue
        p = source[frame, valid]
        q = target[frame, valid]
        weights = confidence[frame, valid]
        weights = weights / np.sum(weights)
        p_center = np.sum(p * weights[:, None], axis=0)
        q_center = np.sum(q * weights[:, None], axis=0)
        p_zero = p - p_center
        q_zero = q - q_center
        denominator = np.sum(weights[:, None] * p_zero * p_zero)
        scale = np.sum(weights[:, None] * p_zero * q_zero) / max(denominator, 1e-12)
        translation = q_center - scale * p_center
        projected = scale * p + translation
        squared = np.sum((projected - q) ** 2, axis=1)
        frame_rmse.append(float(np.sqrt(np.sum(weights * squared))))
    mean_rmse = float(np.mean(frame_rmse)) if frame_rmse else float("nan")
    return {
        "valid_frames": len(frame_rmse),
        "mean_rmse_normalized": mean_rmse,
        "p95_rmse_normalized": float(np.percentile(frame_rmse, 95)) if frame_rmse else float("nan"),
        "mean_rmse_pixel_proxy": mean_rmse * normalized_unit_px,
    }

