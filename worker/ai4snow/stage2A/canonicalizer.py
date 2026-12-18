"""Lightweight canonical body space and Stage2A quality metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


H36M_NAMES = (
    "pelvis", "right_hip", "right_knee", "right_ankle", "left_hip",
    "left_knee", "left_ankle", "spine", "thorax", "nose", "head",
    "left_shoulder", "left_elbow", "left_wrist", "right_shoulder",
    "right_elbow", "right_wrist",
)

# Ordered root-to-leaf so one forward pass can stabilize lengths without
# changing the direction of any source bone.
BONES = (
    ("pelvis_right_hip", 0, 1, "right"),
    ("right_hip_knee", 1, 2, "right"),
    ("right_knee_ankle", 2, 3, "right"),
    ("pelvis_left_hip", 0, 4, "left"),
    ("left_hip_knee", 4, 5, "left"),
    ("left_knee_ankle", 5, 6, "left"),
    ("pelvis_spine", 0, 7, "center"),
    ("spine_thorax", 7, 8, "center"),
    ("thorax_nose", 8, 9, "center"),
    ("nose_head", 9, 10, "center"),
    ("thorax_left_shoulder", 8, 11, "left"),
    ("left_shoulder_elbow", 11, 12, "left"),
    ("left_elbow_wrist", 12, 13, "left"),
    ("thorax_right_shoulder", 8, 14, "right"),
    ("right_shoulder_elbow", 14, 15, "right"),
    ("right_elbow_wrist", 15, 16, "right"),
)

MAJOR_BONES = {
    "right_hip_knee", "right_knee_ankle", "left_hip_knee", "left_knee_ankle",
    "left_shoulder_elbow", "left_elbow_wrist", "right_shoulder_elbow",
    "right_elbow_wrist",
}


@dataclass(frozen=True)
class CanonicalResult:
    joints_3d: np.ndarray
    raw_stabilized_joints_3d: np.ndarray
    root_joint: int
    body_scale: float
    rotation_basis: np.ndarray
    forward_reliability: float
    stabilization_applied: bool
    bone_length_before: dict[str, Any]
    bone_length_after: dict[str, Any]


def _normalize(vectors: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(vectors, axis=-1)
    normalized = np.zeros_like(vectors)
    valid = norms > eps
    normalized[valid] = vectors[valid] / norms[valid, None]
    return normalized, valid


def bone_length_stats(joints: np.ndarray) -> dict[str, Any]:
    data = np.asarray(joints, dtype=np.float64)
    per_bone: dict[str, dict[str, float]] = {}
    major_cvs: list[float] = []
    all_cvs: list[float] = []
    for name, parent, child, _ in BONES:
        lengths = np.linalg.norm(data[:, child] - data[:, parent], axis=-1)
        mean = float(np.mean(lengths))
        std = float(np.std(lengths))
        cv = float(std / mean) if mean > 1e-8 else 0.0
        per_bone[name] = {
            "mean": mean,
            "std": std,
            "coefficient_of_variation": cv,
            "min": float(np.min(lengths)),
            "max": float(np.max(lengths)),
        }
        all_cvs.append(cv)
        if name in MAJOR_BONES:
            major_cvs.append(cv)
    return {
        "bones": per_bone,
        "summary": {
            "mean_cv_all": float(np.mean(all_cvs)),
            "max_cv_all": float(np.max(all_cvs)),
            "mean_cv_major": float(np.mean(major_cvs)),
            "max_cv_major": float(np.max(major_cvs)),
        },
    }


def stabilize_bone_lengths(joints: np.ndarray) -> np.ndarray:
    """Set every bone to its temporal median while preserving bone directions."""

    source = np.asarray(joints, dtype=np.float64)
    targets = {
        name: float(np.median(np.linalg.norm(source[:, child] - source[:, parent], axis=-1)))
        for name, parent, child, _ in BONES
    }
    output = np.zeros_like(source)
    output[:, 0] = source[:, 0]
    previous_direction: dict[str, np.ndarray] = {}
    for name, parent, child, _ in BONES:
        vectors = source[:, child] - source[:, parent]
        directions, valid = _normalize(vectors)
        fallback = previous_direction.get(name, np.array([0.0, 1.0, 0.0]))
        for frame in range(len(source)):
            if valid[frame]:
                fallback = directions[frame]
            else:
                directions[frame] = fallback
        previous_direction[name] = fallback
        output[:, child] = output[:, parent] + directions * targets[name]
    return output.astype(np.float32)


def estimate_canonical_basis(
    joints: np.ndarray,
    confidence: np.ndarray,
) -> tuple[np.ndarray, float]:
    data = np.asarray(joints, dtype=np.float64)
    conf = np.asarray(confidence, dtype=np.float64)
    right_vectors = (data[:, 1] - data[:, 4]) + (data[:, 14] - data[:, 11])
    up_vectors = data[:, 8] - data[:, 0]
    right_unit, right_valid = _normalize(right_vectors)
    up_unit, up_valid = _normalize(up_vectors)
    valid = right_valid & up_valid
    if not np.any(valid):
        return np.eye(3, dtype=np.float32), 0.0

    weights = np.mean(conf[:, [0, 1, 4, 8, 11, 14]], axis=1)
    weights = np.where(valid, np.maximum(weights, 1e-3), 0.0)
    up = np.average(up_unit, axis=0, weights=weights)
    up /= max(np.linalg.norm(up), 1e-8)
    right = np.average(right_unit, axis=0, weights=weights)
    right -= up * np.dot(right, up)
    right /= max(np.linalg.norm(right), 1e-8)
    forward = np.cross(right, up)
    forward /= max(np.linalg.norm(forward), 1e-8)

    frame_forward = np.cross(right_unit[valid], up_unit[valid])
    frame_forward, frame_valid = _normalize(frame_forward)
    alignment = frame_forward[frame_valid] @ forward if np.any(frame_valid) else np.array([])
    reliability = float(np.mean(alignment > 0.0)) if alignment.size else 0.0
    # Columns are canonical X=subject-right, Y=up, Z=anatomical-forward axes.
    basis = np.stack((right, up, forward), axis=1)
    return basis.astype(np.float32), reliability


def canonicalize(
    joints_3d: np.ndarray,
    confidence: np.ndarray,
    *,
    stabilization_cv_threshold: float = 0.02,
) -> CanonicalResult:
    source = np.asarray(joints_3d, dtype=np.float32)
    if source.ndim != 3 or source.shape[1:] != (17, 3):
        raise ValueError(f"joints_3d must be [T,17,3], got {source.shape}")
    root_relative = source - source[:, 0:1]
    before = bone_length_stats(root_relative)
    apply_stabilization = before["summary"]["mean_cv_major"] > stabilization_cv_threshold
    stabilized = stabilize_bone_lengths(root_relative) if apply_stabilization else root_relative.copy()
    basis, reliability = estimate_canonical_basis(stabilized, confidence)
    rotated = np.einsum("tjc,ck->tjk", stabilized, basis)

    torso = np.linalg.norm(stabilized[:, 8] - stabilized[:, 0], axis=-1)
    positive_torso = torso[torso > 1e-8]
    if positive_torso.size:
        body_scale = float(np.median(positive_torso))
    else:
        all_lengths = [
            np.linalg.norm(stabilized[:, child] - stabilized[:, parent], axis=-1)
            for _, parent, child, _ in BONES
        ]
        positive = np.concatenate(all_lengths)
        positive = positive[positive > 1e-8]
        if not positive.size:
            raise ValueError("cannot estimate body scale from degenerate skeleton")
        body_scale = float(np.median(positive))
    canonical = (rotated / body_scale).astype(np.float32)
    canonical -= canonical[:, 0:1]
    after = bone_length_stats(canonical)
    return CanonicalResult(
        joints_3d=canonical,
        raw_stabilized_joints_3d=stabilized,
        root_joint=0,
        body_scale=body_scale,
        rotation_basis=basis,
        forward_reliability=reliability,
        stabilization_applied=apply_stabilization,
        bone_length_before=before,
        bone_length_after=after,
    )


def temporal_smoothness(joints: np.ndarray, timestamps: np.ndarray) -> dict[str, Any]:
    data = np.asarray(joints, dtype=np.float64)
    time = np.asarray(timestamps, dtype=np.float64)
    if len(data) != len(time):
        raise ValueError("joints/timestamps length mismatch")
    if len(data) < 2:
        return {"frame_to_frame": {}, "velocity": {}, "acceleration": {}, "per_joint": {}}
    dt = np.diff(time)
    if np.any(dt <= 0):
        raise ValueError("timestamps must be strictly increasing")
    delta = np.diff(data, axis=0)
    jump = np.linalg.norm(delta, axis=-1)
    velocity = delta / dt[:, None, None]
    speed = np.linalg.norm(velocity, axis=-1)
    if len(data) >= 3:
        acceleration_dt = 0.5 * (dt[1:] + dt[:-1])
        acceleration = np.diff(velocity, axis=0) / acceleration_dt[:, None, None]
        acceleration_norm = np.linalg.norm(acceleration, axis=-1)
    else:
        acceleration_norm = np.zeros((0, 17), dtype=np.float64)

    def summary(values: np.ndarray) -> dict[str, float]:
        if values.size == 0:
            return {"mean": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
        return {
            "mean": float(np.mean(values)),
            "p95": float(np.percentile(values, 95)),
            "p99": float(np.percentile(values, 99)),
            "max": float(np.max(values)),
        }

    per_joint = {
        name: {
            "jump": summary(jump[:, index]),
            "speed": summary(speed[:, index]),
            "acceleration": summary(acceleration_norm[:, index]),
        }
        for index, name in enumerate(H36M_NAMES)
    }
    return {
        "frame_to_frame": summary(jump),
        "velocity": summary(speed),
        "acceleration": summary(acceleration_norm),
        "per_joint": per_joint,
    }


def left_right_stability(joints: np.ndarray) -> dict[str, Any]:
    data = np.asarray(joints, dtype=np.float64)
    hip = data[:, 1] - data[:, 4]
    pairs = {
        "hip": hip,
        "knee": data[:, 2] - data[:, 5],
        "ankle": data[:, 3] - data[:, 6],
    }
    hip_norm = np.linalg.norm(hip, axis=-1)
    results: dict[str, Any] = {}
    total_inversions = 0
    total_abrupt = 0
    for name, vector in pairs.items():
        norm = np.linalg.norm(vector, axis=-1)
        alignment = np.sum(vector * hip, axis=-1) / np.maximum(norm * hip_norm, 1e-8)
        inversions = int(np.sum(alignment < 0.0)) if name != "hip" else 0
        if len(vector) > 1:
            consecutive = np.sum(vector[1:] * vector[:-1], axis=-1) / np.maximum(norm[1:] * norm[:-1], 1e-8)
            abrupt = int(np.sum(consecutive < 0.0))
            min_consecutive = float(np.min(consecutive))
        else:
            abrupt = 0
            min_consecutive = 1.0
        results[name] = {
            "inversion_frames_vs_hips": inversions,
            "abrupt_180deg_flip_count": abrupt,
            "minimum_alignment_vs_hips": float(np.min(alignment)),
            "minimum_consecutive_cosine": min_consecutive,
        }
        total_inversions += inversions
        total_abrupt += abrupt
    results["summary"] = {
        "total_inversion_frames": total_inversions,
        "total_abrupt_flip_count": total_abrupt,
        "stable": total_inversions == 0 and total_abrupt == 0,
    }
    return results


def weak_perspective_reprojection(
    raw_joints_3d: np.ndarray,
    observed_2d: np.ndarray,
    confidence: np.ndarray,
) -> dict[str, Any]:
    prediction = np.asarray(raw_joints_3d, dtype=np.float64)[..., :2]
    observed = np.asarray(observed_2d, dtype=np.float64)
    conf = np.asarray(confidence, dtype=np.float64)
    normalized_errors: list[float] = []
    raw_errors: list[float] = []
    scales: list[float] = []
    for frame in range(len(prediction)):
        weights = np.clip(conf[frame], 0.0, 1.0) ** 2
        valid = weights > 0.01
        if np.sum(valid) < 4:
            continue
        w = weights[valid]
        pred = prediction[frame, valid]
        obs = observed[frame, valid]
        w_sum = float(w.sum())
        pred_center = np.sum(pred * w[:, None], axis=0) / w_sum
        obs_center = np.sum(obs * w[:, None], axis=0) / w_sum
        pred_zero = pred - pred_center
        obs_zero = obs - obs_center
        denominator = float(np.sum(w[:, None] * pred_zero * pred_zero))
        scale = max(float(np.sum(w[:, None] * pred_zero * obs_zero) / max(denominator, 1e-8)), 0.0)
        projected = scale * pred_zero + obs_center
        residual = np.linalg.norm(projected - obs, axis=-1)
        error = float(np.sum(w * residual) / w_sum)
        extent = np.ptp(obs, axis=0)
        diagonal = max(float(np.linalg.norm(extent)), 1e-6)
        raw_errors.append(error)
        normalized_errors.append(error / diagonal)
        scales.append(scale)

    if not normalized_errors:
        return {"valid_frames": 0, "normalized_error": None, "weak_perspective_scale": None}
    values = np.asarray(normalized_errors)
    return {
        "valid_frames": len(normalized_errors),
        "normalized_error": {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "max": float(np.max(values)),
        },
        "raw_normalized_coordinate_error_mean": float(np.mean(raw_errors)),
        "weak_perspective_scale": {
            "median": float(np.median(scales)),
            "min": float(np.min(scales)),
            "max": float(np.max(scales)),
        },
        "method": "per-frame confidence-weighted scale+translation fit using raw model XY",
    }


def build_quality_metrics(
    canonical: CanonicalResult,
    timestamps: np.ndarray,
    observed_2d: np.ndarray,
    confidence: np.ndarray,
) -> dict[str, Any]:
    return {
        "bone_length_consistency": {
            "before_stabilization": canonical.bone_length_before,
            "after_stabilization_and_canonicalization": canonical.bone_length_after,
            "stabilization_applied": canonical.stabilization_applied,
        },
        "temporal_smoothness": temporal_smoothness(canonical.joints_3d, timestamps),
        "left_right_stability": left_right_stability(canonical.joints_3d),
        "weak_perspective_reprojection": weak_perspective_reprojection(
            canonical.raw_stabilized_joints_3d,
            observed_2d,
            confidence,
        ),
        "canonicalization": {
            "root_joint": 0,
            "root_joint_name": "pelvis",
            "body_scale_raw_model_units": canonical.body_scale,
            "axis_definition": {
                "x": "subject_right",
                "y": "pelvis_to_thorax_up",
                "z": "cross(subject_right, up)",
            },
            "forward_direction_reliability": canonical.forward_reliability,
            "world_coordinates_recovered": False,
        },
    }

