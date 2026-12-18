"""Confidence-aware cleanup for root-relative H36M17 motion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import savgol_filter

from skeleton_definition import BONES, H36M_INDEX, SYMMETRIC_BONE_PAIRS


EPS = 1e-8
LOWER_PAIRS = ((1, 4), (2, 5), (3, 6))
UPPER_PAIRS = ((11, 14), (12, 15), (13, 16))


@dataclass(frozen=True)
class CleanupConfig:
    confidence_threshold: float = 0.15
    outlier_mad_scale: float = 6.0
    outlier_min_residual: float = 0.045
    outlier_max_gap: int = 2
    flip_improvement_ratio: float = 0.65
    smoothing_window: int = 7
    smoothing_polyorder: int = 2
    smoothing_min_blend: float = 0.35
    smoothing_max_blend: float = 0.80


@dataclass(frozen=True)
class CleanupResult:
    joints_3d: np.ndarray
    repaired_joints_3d: np.ndarray
    confidence: np.ndarray
    canonical_bone_lengths: dict[str, float]
    stats: dict[str, Any]


def _normalize(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norm = np.linalg.norm(vector, axis=-1)
    result = np.zeros_like(vector, dtype=np.float64)
    valid = norm > EPS
    result[valid] = vector[valid] / norm[valid, None]
    return result, valid


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.pad(np.asarray(mask, dtype=np.int8), (1, 1))
    edges = np.diff(padded)
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _interpolate_masked(data: np.ndarray, mask: np.ndarray) -> np.ndarray:
    output = np.asarray(data, dtype=np.float64).copy()
    frames = np.arange(len(output), dtype=np.float64)
    for joint in range(output.shape[1]):
        bad = mask[:, joint]
        good = ~bad & np.isfinite(output[:, joint]).all(axis=1)
        if not np.any(good):
            raise ValueError(f"joint {joint} has no valid samples")
        for axis in range(3):
            output[bad, joint, axis] = np.interp(
                frames[bad], frames[good], output[good, joint, axis]
            )
    return output


def repair_invalid(
    joints: np.ndarray,
    confidence: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    invalid = ~np.isfinite(joints).all(axis=2) | ~np.isfinite(confidence) | (confidence < threshold)
    # Pelvis is the declared root; keep a finite root even when confidence is low.
    invalid[:, 0] &= ~np.isfinite(joints[:, 0]).all(axis=1)
    repaired = _interpolate_masked(joints, invalid)
    adjusted_confidence = np.nan_to_num(confidence, nan=0.0, posinf=0.0, neginf=0.0)
    adjusted_confidence = np.clip(adjusted_confidence, 0.0, 1.0)
    adjusted_confidence[invalid] = np.minimum(adjusted_confidence[invalid], threshold)
    return repaired, adjusted_confidence, int(np.sum(invalid))


def repair_short_outliers(
    joints: np.ndarray,
    confidence: np.ndarray,
    *,
    mad_scale: float,
    min_residual: float,
    max_gap: int,
) -> tuple[np.ndarray, int, list[int]]:
    source = np.asarray(joints, dtype=np.float64)
    if len(source) < 3:
        return source.copy(), 0, []
    predicted = 0.5 * (source[:-2] + source[2:])
    residual = np.linalg.norm(source[1:-1] - predicted, axis=2)
    median = np.median(residual, axis=0)
    mad = np.median(np.abs(residual - median[None]), axis=0)
    threshold = np.maximum(min_residual, median + mad_scale * 1.4826 * mad)
    candidate = residual > threshold[None]
    # A confident high-curvature sample needs twice the robust threshold before repair.
    interior_confidence = confidence[1:-1]
    candidate &= (interior_confidence < 0.85) | (residual > 2.0 * threshold[None])
    mask = np.zeros(source.shape[:2], dtype=bool)
    mask[1:-1] = candidate
    residual_full = np.zeros(source.shape[:2], dtype=np.float64)
    residual_full[1:-1] = residual
    accepted = np.zeros_like(mask)
    for joint in range(source.shape[1]):
        for start, end in _contiguous_runs(mask[:, joint]):
            if end - start <= max_gap:
                accepted[start:end, joint] = True
            elif end - start <= max_gap + 2:
                # One impulse contaminates the midpoint residual at its two
                # neighbors. Repair only the dominant center, not the run.
                values = residual_full[start:end, joint]
                peak_offset = int(np.argmax(values))
                others = np.delete(values, peak_offset)
                if others.size and values[peak_offset] > 1.5 * max(float(np.median(others)), EPS):
                    accepted[start + peak_offset, joint] = True
    accepted[:, 0] = False
    repaired = _interpolate_masked(source, accepted)
    frames = np.flatnonzero(np.any(accepted, axis=1)).astype(int).tolist()
    return repaired, int(np.sum(accepted)), frames


def _swap_pairs(frame: np.ndarray, pairs: tuple[tuple[int, int], ...]) -> np.ndarray:
    output = frame.copy()
    for first, second in pairs:
        output[[first, second]] = output[[second, first]]
    return output


def _flip_candidate(frame: np.ndarray, name: str) -> np.ndarray:
    if name == "identity":
        return frame.copy()
    if name == "swap_lower":
        return _swap_pairs(frame, LOWER_PAIRS)
    if name == "swap_upper":
        return _swap_pairs(frame, UPPER_PAIRS)
    if name == "swap_all":
        return _swap_pairs(frame, LOWER_PAIRS + UPPER_PAIRS)
    output = frame.copy()
    centered = output - output[0]
    if name == "mirror_depth":
        centered[:, 2] *= -1.0
    elif name == "yaw_180":
        centered[:, (0, 2)] *= -1.0
    else:
        raise KeyError(name)
    return centered + output[0]


def repair_left_right_and_depth_flips(
    joints: np.ndarray,
    confidence: np.ndarray,
    improvement_ratio: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    output = np.asarray(joints, dtype=np.float64).copy()
    if len(output) < 3:
        return output, {"count": 0, "frames": [], "types": {}}
    original_prediction = 0.5 * (output[:-2] + output[2:])
    original_error = np.mean(np.linalg.norm(output[1:-1] - original_prediction, axis=2), axis=1)
    error_median = float(np.median(original_error))
    error_mad = float(np.median(np.abs(original_error - error_median)))
    anomaly_threshold = max(0.035, error_median + 6.0 * 1.4826 * error_mad)
    names = ("identity", "swap_lower", "swap_upper", "swap_all", "mirror_depth", "yaw_180")
    selected: list[dict[str, Any]] = []
    for frame_index in range(1, len(output) - 1):
        expected = 0.5 * (output[frame_index - 1] + output[frame_index + 1])
        weights = np.maximum(confidence[frame_index], 0.15)
        candidates = [_flip_candidate(output[frame_index], name) for name in names]
        costs = np.array(
            [np.average(np.linalg.norm(candidate - expected, axis=1), weights=weights) for candidate in candidates]
        )
        hip_prev = output[frame_index - 1, 1] - output[frame_index - 1, 4]
        hip_now = output[frame_index, 1] - output[frame_index, 4]
        hip_cos = float(np.dot(hip_prev, hip_now) / max(np.linalg.norm(hip_prev) * np.linalg.norm(hip_now), EPS))
        anomalous = costs[0] > anomaly_threshold or hip_cos < -0.25
        best = int(np.argmin(costs))
        if anomalous and best != 0 and costs[best] < improvement_ratio * max(costs[0], EPS):
            output[frame_index] = candidates[best]
            selected.append(
                {
                    "frame": frame_index,
                    "type": names[best],
                    "identity_cost": float(costs[0]),
                    "corrected_cost": float(costs[best]),
                }
            )
    type_counts = {name: sum(item["type"] == name for item in selected) for name in names[1:]}
    return output, {
        "count": len(selected),
        "frames": [item["frame"] for item in selected],
        "types": {key: value for key, value in type_counts.items() if value},
        "details": selected,
        "anomaly_threshold": anomaly_threshold,
        "minimum_improvement_ratio": improvement_ratio,
    }


def robust_bone_lengths(joints: np.ndarray) -> dict[str, float]:
    source = np.asarray(joints, dtype=np.float64)
    lengths = {
        bone.name: float(np.median(np.linalg.norm(source[:, bone.child] - source[:, bone.parent], axis=1)))
        for bone in BONES
    }
    for left, right in SYMMETRIC_BONE_PAIRS:
        shared = float(np.median([lengths[left], lengths[right]]))
        lengths[left] = shared
        lengths[right] = shared
    return lengths


def stabilize_bone_lengths(joints: np.ndarray, lengths: dict[str, float]) -> np.ndarray:
    source = np.asarray(joints, dtype=np.float64)
    output = np.zeros_like(source)
    output[:, 0] = source[:, 0]
    lateral = (source[:, 1] - source[:, 4]) + (source[:, 14] - source[:, 11])
    if len(lateral) >= 9:
        lateral = savgol_filter(lateral, 9, 2, axis=0, mode="interp")
    lateral, lateral_valid = _normalize(lateral)
    fallback_lateral = np.array([1.0, 0.0, 0.0])
    for frame in range(len(source)):
        if lateral_valid[frame]:
            if frame and np.dot(fallback_lateral, lateral[frame]) < 0.0:
                lateral[frame] *= -1.0
            fallback_lateral = lateral[frame]
        else:
            lateral[frame] = fallback_lateral
    paired_offsets_done: set[str] = set()
    for bone in BONES:
        if bone.name in {"pelvis_right_hip", "pelvis_left_hip"}:
            if "hips" not in paired_offsets_done:
                output[:, 1] = output[:, 0] + lateral * lengths["pelvis_right_hip"]
                output[:, 4] = output[:, 0] - lateral * lengths["pelvis_left_hip"]
                paired_offsets_done.add("hips")
            continue
        if bone.name in {"chest_left_shoulder", "chest_right_shoulder"}:
            if "shoulders" not in paired_offsets_done:
                output[:, 11] = output[:, 8] - lateral * lengths["chest_left_shoulder"]
                output[:, 14] = output[:, 8] + lateral * lengths["chest_right_shoulder"]
                paired_offsets_done.add("shoulders")
            continue
        vectors = source[:, bone.child] - source[:, bone.parent]
        directions, valid = _normalize(vectors)
        valid_directions = directions[valid]
        fallback = (
            np.median(valid_directions, axis=0)
            if len(valid_directions)
            else np.array([0.0, 1.0, 0.0])
        )
        fallback /= max(np.linalg.norm(fallback), EPS)
        for frame in range(len(source)):
            if valid[frame]:
                fallback = directions[frame]
            else:
                directions[frame] = fallback
        output[:, bone.child] = output[:, bone.parent] + directions * lengths[bone.name]
    return output


def temporal_smooth(
    joints: np.ndarray,
    confidence: np.ndarray,
    *,
    window: int,
    polyorder: int,
    min_blend: float,
    max_blend: float,
) -> np.ndarray:
    source = np.asarray(joints, dtype=np.float64)
    if len(source) <= polyorder + 1:
        return source.copy()
    actual_window = min(window, len(source) if len(source) % 2 else len(source) - 1)
    actual_window = max(actual_window, polyorder + 2 + ((polyorder + 2) % 2 == 0))
    if actual_window > len(source):
        return source.copy()
    filtered = savgol_filter(source, actual_window, polyorder, axis=0, mode="interp")
    confidence_weight = np.clip(confidence, 0.0, 1.0)
    blend = min_blend + (1.0 - confidence_weight) * (max_blend - min_blend)
    blend[:, 0] = 0.0
    return source * (1.0 - blend[..., None]) + filtered * blend[..., None]


def cleanup_motion(
    joints: np.ndarray,
    confidence: np.ndarray,
    config: CleanupConfig | None = None,
) -> CleanupResult:
    cfg = config or CleanupConfig()
    invalid_repaired, repaired_confidence, invalid_count = repair_invalid(
        joints, confidence, cfg.confidence_threshold
    )
    outlier_repaired, outlier_count, outlier_frames = repair_short_outliers(
        invalid_repaired,
        repaired_confidence,
        mad_scale=cfg.outlier_mad_scale,
        min_residual=cfg.outlier_min_residual,
        max_gap=cfg.outlier_max_gap,
    )
    flip_repaired, flip_stats = repair_left_right_and_depth_flips(
        outlier_repaired, repaired_confidence, cfg.flip_improvement_ratio
    )
    lengths = robust_bone_lengths(flip_repaired)
    smoothed = temporal_smooth(
        flip_repaired,
        repaired_confidence,
        window=cfg.smoothing_window,
        polyorder=cfg.smoothing_polyorder,
        min_blend=cfg.smoothing_min_blend,
        max_blend=cfg.smoothing_max_blend,
    )
    stabilized = stabilize_bone_lengths(smoothed, lengths)
    stabilized -= stabilized[:, 0:1]
    return CleanupResult(
        joints_3d=stabilized.astype(np.float32),
        repaired_joints_3d=flip_repaired.astype(np.float32),
        confidence=repaired_confidence.astype(np.float32),
        canonical_bone_lengths=lengths,
        stats={
            "invalid_or_low_confidence_samples_repaired": invalid_count,
            "outlier_samples_repaired": outlier_count,
            "outlier_frames": outlier_frames,
            "flip_repair": flip_stats,
            "bone_length_reference": "temporal median after repairs; bilateral pairs symmetrized",
            "paired_lateral_axis_stabilization": (
                "pelvis-to-hip and chest-to-shoulder offsets use a smoothed, "
                "sign-continuous body lateral axis"
            ),
            "smoothing": {
                "method": "confidence-adaptive Savitzky-Golay blend",
                "window_frames": cfg.smoothing_window,
                "polyorder": cfg.smoothing_polyorder,
                "blend_at_confidence_1": cfg.smoothing_min_blend,
                "blend_at_confidence_0": cfg.smoothing_max_blend,
            },
        },
    )


def _summary(values: np.ndarray) -> dict[str, float]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return {"mean": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "mean": float(np.mean(finite)),
        "p95": float(np.percentile(finite, 95)),
        "p99": float(np.percentile(finite, 99)),
        "max": float(np.max(finite)),
    }


def motion_metrics(joints: np.ndarray, timestamps: np.ndarray) -> dict[str, Any]:
    source = np.asarray(joints, dtype=np.float64)
    dt = np.diff(np.asarray(timestamps, dtype=np.float64))
    bone_cvs: dict[str, float] = {}
    for bone in BONES:
        length = np.linalg.norm(source[:, bone.child] - source[:, bone.parent], axis=1)
        mean = float(np.mean(length))
        bone_cvs[bone.name] = float(np.std(length) / mean) if mean > EPS else 0.0
    jump = np.linalg.norm(np.diff(source, axis=0), axis=2)
    velocity = np.diff(source, axis=0) / dt[:, None, None] if len(source) > 1 else np.zeros((0, 17, 3))
    if len(source) > 2:
        adt = 0.5 * (dt[:-1] + dt[1:])
        acceleration = np.diff(velocity, axis=0) / adt[:, None, None]
        acceleration_norm = np.linalg.norm(acceleration, axis=2)
    else:
        acceleration_norm = np.zeros((0, 17))

    hip = source[:, 1] - source[:, 4]
    shoulder = source[:, 14] - source[:, 11]
    hip_norm = np.linalg.norm(hip, axis=1)
    inversion_frames: dict[str, list[int]] = {}
    for name, right, left in (("knee", 2, 5), ("ankle", 3, 6)):
        axis = source[:, right] - source[:, left]
        alignment = np.sum(axis * hip, axis=1) / np.maximum(np.linalg.norm(axis, axis=1) * hip_norm, EPS)
        inversion_frames[name] = np.flatnonzero(alignment < 0.0).astype(int).tolist()
    abrupt: set[int] = set()
    for axis in (hip, shoulder):
        norm = np.linalg.norm(axis, axis=1)
        cosine = np.sum(axis[1:] * axis[:-1], axis=1) / np.maximum(norm[1:] * norm[:-1], EPS)
        abrupt.update((np.flatnonzero(cosine < 0.0) + 1).astype(int).tolist())

    lateral = hip + shoulder
    up = source[:, 8] - source[:, 0]
    forward = np.cross(lateral, up)
    forward, forward_valid = _normalize(forward)
    forward_cos = np.sum(forward[1:] * forward[:-1], axis=1)
    valid_pairs = forward_valid[1:] & forward_valid[:-1]
    # Count only abrupt >120-degree reversals as orientation flips. Ordinary
    # carved turns can legitimately cross 90 degrees over the sequence.
    orientation_frames = (np.flatnonzero(valid_pairs & (forward_cos < -0.5)) + 1).astype(int).tolist()
    return {
        "bone_length_cv": {
            "mean": float(np.mean(list(bone_cvs.values()))),
            "max": float(np.max(list(bone_cvs.values()))),
            "per_bone": bone_cvs,
        },
        "frame_jump": _summary(jump),
        "joint_velocity": _summary(np.linalg.norm(velocity, axis=2)),
        "joint_acceleration": _summary(acceleration_norm),
        "left_right": {
            "abrupt_flip_count": len(abrupt),
            "abrupt_flip_frames": sorted(abrupt),
            "inversion_frame_count": sum(len(value) for value in inversion_frames.values()),
            "inversion_frames": inversion_frames,
        },
        "orientation": {
            "discontinuity_count": len(orientation_frames),
            "discontinuity_frames": orientation_frames,
        },
    }


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    cosine = np.sum(a * b, axis=1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), EPS)
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def protected_motion_curves(joints: np.ndarray) -> dict[str, np.ndarray]:
    source = np.asarray(joints, dtype=np.float64)
    torso = source[:, 8] - source[:, 0]
    curves: dict[str, np.ndarray] = {}
    for side, hip, knee, ankle in (("left", 4, 5, 6), ("right", 1, 2, 3)):
        knee_angle = _angle(source[:, hip] - source[:, knee], source[:, ankle] - source[:, knee])
        curves[f"{side}_knee_flexion_deg"] = 180.0 - knee_angle
        hip_angle = _angle(torso, source[:, knee] - source[:, hip])
        curves[f"{side}_hip_flexion_proxy_deg"] = 180.0 - hip_angle
    curves["torso_lean_deg"] = _angle(torso, np.broadcast_to(np.array([0.0, 1.0, 0.0]), torso.shape))
    return curves


def motion_preservation(raw: np.ndarray, clean: np.ndarray) -> dict[str, Any]:
    raw_curves = protected_motion_curves(raw)
    clean_curves = protected_motion_curves(clean)
    result: dict[str, Any] = {}
    correlations: list[float] = []
    range_ratios: list[float] = []
    for name in raw_curves:
        first = raw_curves[name]
        second = clean_curves[name]
        if np.std(first) > EPS and np.std(second) > EPS:
            correlation = float(np.corrcoef(first, second)[0, 1])
        else:
            correlation = 1.0
        raw_range = float(np.ptp(first))
        clean_range = float(np.ptp(second))
        range_ratio = clean_range / raw_range if raw_range > EPS else 1.0
        result[name] = {
            "correlation": correlation,
            "range_retention_ratio": float(range_ratio),
            "raw_min": float(np.min(first)),
            "raw_max": float(np.max(first)),
            "clean_min": float(np.min(second)),
            "clean_max": float(np.max(second)),
        }
        correlations.append(correlation)
        range_ratios.append(range_ratio)
    result["summary"] = {
        "minimum_correlation": float(np.min(correlations)),
        "mean_correlation": float(np.mean(correlations)),
        "minimum_range_retention_ratio": float(np.min(range_ratios)),
        "mean_range_retention_ratio": float(np.mean(range_ratios)),
    }
    return result
