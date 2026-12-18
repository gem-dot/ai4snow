"""Conservative cleanup for long-temporal MotionBERT pose sequences."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np

from retarget_solver import (
    ensure_quaternion_continuity,
    matrix_to_quaternion,
    quat_multiply,
    quat_normalize,
)
from skeleton_definition import EDGES, CanonicalSkeleton, enforce_bone_lengths, estimate_canonical_skeleton


@dataclass(frozen=True, slots=True)
class CleanupConfig:
    invalid_confidence_threshold: float = 0.051
    outlier_mad_multiplier: float = 8.0
    outlier_min_residual: float = 0.10
    outlier_hard_residual: float = 0.25
    lr_swap_improvement_ratio: float = 0.55
    lr_max_repair_run: int = 3
    smoothing_base_strength: float = 0.02
    smoothing_max_strength: float = 0.32
    orientation_max_step_degrees: float = 55.0


@dataclass(slots=True)
class CleanupResult:
    joints_3d: np.ndarray
    confidence: np.ndarray
    root_translation: np.ndarray
    root_rotation: np.ndarray
    skeleton: CanonicalSkeleton
    raw_metrics: dict[str, Any]
    clean_metrics: dict[str, Any]
    action_amplitude: dict[str, Any]
    diagnostics: dict[str, Any]
    config: CleanupConfig


def _interpolate_bad(values: np.ndarray, bad: np.ndarray) -> tuple[np.ndarray, int]:
    result = np.asarray(values, dtype=np.float64).copy()
    mask = np.asarray(bad, dtype=bool)
    frames = np.arange(len(result))
    repaired = 0
    for joint in range(result.shape[1]):
        invalid = mask[:, joint]
        if not np.any(invalid):
            continue
        valid = ~invalid & np.isfinite(result[:, joint]).all(axis=1)
        if not np.any(valid):
            raise ValueError(f"joint {joint} has no valid sample for repair")
        for axis in range(result.shape[2]):
            result[invalid, joint, axis] = np.interp(
                frames[invalid], frames[valid], result[valid, joint, axis]
            )
        repaired += int(np.count_nonzero(invalid))
    return result, repaired


def repair_invalid(
    joints: np.ndarray,
    confidence: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    xyz = np.asarray(joints, dtype=np.float64)
    conf = np.asarray(confidence, dtype=np.float64).copy()
    bad = ~np.isfinite(xyz).all(axis=2) | ~np.isfinite(conf) | (conf <= threshold)
    repaired, count = _interpolate_bad(xyz, bad)
    conf[~np.isfinite(conf)] = 0.0
    conf = np.clip(conf, 0.0, 1.0)
    return repaired, conf, count


def repair_isolated_outliers(
    joints: np.ndarray,
    confidence: np.ndarray,
    config: CleanupConfig,
) -> tuple[np.ndarray, int, list[dict[str, Any]]]:
    result = np.asarray(joints, dtype=np.float64).copy()
    repaired_records: list[dict[str, Any]] = []
    for _ in range(2):
        predicted = (result[:-2] + result[2:]) / 2.0
        residual = np.linalg.norm(result[1:-1] - predicted, axis=2)
        changed = False
        for joint in range(17):
            values = residual[:, joint]
            median = float(np.median(values))
            mad = float(np.median(np.abs(values - median)))
            threshold = max(
                config.outlier_min_residual,
                median + config.outlier_mad_multiplier * max(1.4826 * mad, 1e-6),
            )
            neighbor_gap = np.linalg.norm(result[2:, joint] - result[:-2, joint], axis=1)
            candidates = np.where(
                (values > threshold)
                & (values > 2.5 * neighbor_gap + 0.03)
                & ((confidence[1:-1, joint] < 0.35) | (values > config.outlier_hard_residual))
            )[0]
            for local_index in candidates:
                frame = int(local_index + 1)
                result[frame, joint] = predicted[local_index, joint]
                repaired_records.append(
                    {"frame": frame, "joint": joint, "residual": float(values[local_index])}
                )
                changed = True
        if not changed:
            break
    unique = {(item["frame"], item["joint"]): item for item in repaired_records}
    return result, len(unique), list(unique.values())


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    indices = np.flatnonzero(mask)
    if len(indices) == 0:
        return []
    runs = []
    start = previous = int(indices[0])
    for index in indices[1:]:
        index = int(index)
        if index != previous + 1:
            runs.append((start, previous + 1))
            start = index
        previous = index
    runs.append((start, previous + 1))
    return runs


def repair_left_right_identity(
    joints: np.ndarray,
    confidence: np.ndarray,
    config: CleanupConfig,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Repair only short, strongly evidenced swaps of both lower-limb chains."""

    result = np.asarray(joints, dtype=np.float64).copy()
    conf = np.asarray(confidence, dtype=np.float64).copy()
    if len(result) < 3:
        return result, conf, []
    channels = np.asarray([2, 3, 5, 6])
    swapped_channels = np.asarray([5, 6, 2, 3])
    prediction = (result[:-2, channels] + result[2:, channels]) / 2.0
    normal = np.mean(np.linalg.norm(result[1:-1, channels] - prediction, axis=2), axis=1)
    swapped = np.mean(
        np.linalg.norm(result[1:-1, swapped_channels] - prediction, axis=2), axis=1
    )
    robust_gate = float(np.median(normal) + 6.0 * 1.4826 * np.median(np.abs(normal - np.median(normal))))
    candidate = np.zeros(len(result), dtype=bool)
    candidate[1:-1] = (
        (swapped < config.lr_swap_improvement_ratio * normal)
        & (normal > max(robust_gate, 0.08))
    )
    repaired_frames: list[int] = []
    for start, stop in _runs(candidate):
        if stop - start > config.lr_max_repair_run:
            continue
        original = result[start:stop, channels].copy()
        original_conf = conf[start:stop, channels].copy()
        result[start:stop, channels] = original[:, [2, 3, 0, 1]]
        conf[start:stop, channels] = original_conf[:, [2, 3, 0, 1]]
        repaired_frames.extend(range(start, stop))
    return result, conf, repaired_frames


def confidence_adaptive_filter(
    joints: np.ndarray,
    confidence: np.ndarray,
    config: CleanupConfig,
) -> tuple[np.ndarray, dict[str, float]]:
    """A zero-phase three-sample confidence/curvature-adaptive filter.

    It has no causal lag and leaves high-confidence, locally linear motion almost
    untouched. This is intentionally milder than a fixed low-pass filter.
    """

    source = np.asarray(joints, dtype=np.float64)
    result = source.copy()
    if len(source) < 3:
        return result, {"mean_strength": 0.0, "max_strength": 0.0}
    local = 0.25 * source[:-2] + 0.5 * source[1:-1] + 0.25 * source[2:]
    curvature = np.linalg.norm(local - source[1:-1], axis=2)
    strength = np.zeros_like(curvature)
    for joint in range(17):
        values = curvature[:, joint]
        median = float(np.median(values))
        mad = float(1.4826 * np.median(np.abs(values - median)))
        anomaly = np.clip((values - median) / max(5.0 * mad, 1e-5), 0.0, 1.0)
        low_confidence = np.square(1.0 - np.clip(confidence[1:-1, joint], 0.0, 1.0))
        strength[:, joint] = np.clip(
            config.smoothing_base_strength + 0.18 * anomaly + 0.18 * low_confidence,
            0.0,
            config.smoothing_max_strength,
        )
    result[1:-1] += strength[..., None] * (local - source[1:-1])
    return result, {
        "mean_strength": float(np.mean(strength)),
        "max_strength": float(np.max(strength)),
    }


def _body_orientation_quaternions(
    joints: np.ndarray,
    confidence: np.ndarray,
    *,
    stabilize: bool,
    max_step_degrees: float = 55.0,
) -> tuple[np.ndarray, np.ndarray]:
    xyz = np.asarray(joints, dtype=np.float64)
    conf = np.asarray(confidence, dtype=np.float64)
    quaternions = np.zeros((len(xyz), 4), dtype=np.float64)
    reliable = np.zeros(len(xyz), dtype=bool)
    previous_matrix = np.eye(3, dtype=np.float64)
    for frame in range(len(xyz)):
        hip_axis = xyz[frame, 1] - xyz[frame, 4]
        shoulder_axis = xyz[frame, 14] - xyz[frame, 11]
        lateral = 0.6 * hip_axis + 0.4 * shoulder_axis
        up = xyz[frame, 8] - xyz[frame, 0]
        good = (
            np.linalg.norm(lateral) > 1e-5
            and np.linalg.norm(up) > 1e-5
            and float(np.min(conf[frame, [0, 1, 4, 8, 11, 14]])) > 0.05
        )
        if good:
            y_axis = up / np.linalg.norm(up)
            x_axis = lateral - y_axis * np.dot(lateral, y_axis)
            good = np.linalg.norm(x_axis) > 1e-5
        if good:
            x_axis /= np.linalg.norm(x_axis)
            z_axis = np.cross(x_axis, y_axis)
            z_axis /= max(np.linalg.norm(z_axis), 1e-12)
            y_axis = np.cross(z_axis, x_axis)
            matrix = np.column_stack((x_axis, y_axis, z_axis))
            if stabilize and frame > 0 and np.dot(matrix[:, 0], previous_matrix[:, 0]) < -0.25:
                matrix[:, 0] *= -1.0
                matrix[:, 2] *= -1.0
            reliable[frame] = True
        else:
            matrix = previous_matrix
        quaternions[frame] = matrix_to_quaternion(matrix)
        previous_matrix = matrix

    quaternions = ensure_quaternion_continuity(quaternions)
    if stabilize:
        max_step = np.deg2rad(max_step_degrees)
        for frame in range(1, len(quaternions)):
            relative = quat_multiply(
                np.asarray([quaternions[frame - 1, 0], *-quaternions[frame - 1, 1:]]),
                quaternions[frame],
            )
            angle = 2.0 * np.arccos(np.clip(abs(float(relative[0])), 0.0, 1.0))
            if angle > max_step:
                alpha = max_step / angle
                blended = (1.0 - alpha) * quaternions[frame - 1] + alpha * quaternions[frame]
                quaternions[frame] = quat_normalize(blended)
        quaternions = ensure_quaternion_continuity(quaternions)
    return quaternions.astype(np.float32), reliable


def _bone_cv(joints: np.ndarray) -> tuple[float, dict[str, float]]:
    values: dict[str, float] = {}
    cvs = []
    for parent, child in EDGES:
        lengths = np.linalg.norm(joints[:, child] - joints[:, parent], axis=1)
        mean = float(np.mean(lengths))
        cv = float(np.std(lengths) / mean) if mean > 1e-10 else 0.0
        values[f"{parent}->{child}"] = cv
        cvs.append(cv)
    return float(np.mean(cvs)), values


def _orientation_flip_count(quaternions: np.ndarray, threshold_degrees: float = 90.0) -> int:
    if len(quaternions) < 2:
        return 0
    dots = np.abs(np.sum(quaternions[1:] * quaternions[:-1], axis=1))
    angles = 2.0 * np.arccos(np.clip(dots, 0.0, 1.0))
    return int(np.count_nonzero(angles > np.deg2rad(threshold_degrees)))


def motion_metrics(
    joints: np.ndarray,
    timestamps: np.ndarray,
    confidence: np.ndarray,
    boundaries: Sequence[int],
    orientation_quaternions: np.ndarray | None = None,
) -> dict[str, Any]:
    xyz = np.asarray(joints, dtype=np.float64)
    dt = np.diff(np.asarray(timestamps, dtype=np.float64))
    displacement = np.linalg.norm(np.diff(xyz, axis=0), axis=2)
    frame_jump = np.mean(displacement, axis=1)
    velocity_vector = np.diff(xyz, axis=0) / dt[:, None, None]
    acceleration = np.linalg.norm(
        np.diff(velocity_vector, axis=0) / dt[1:, None, None], axis=2
    )
    bone_cv, bone_details = _bone_cv(xyz)
    hip_axis = xyz[:, 1] - xyz[:, 4]
    hip_norm = np.linalg.norm(hip_axis, axis=1)
    pair_violations = []
    for right, left in ((2, 5), (3, 6)):
        pair_axis = xyz[:, right] - xyz[:, left]
        alignment = np.sum(pair_axis * hip_axis, axis=1) / np.maximum(
            np.linalg.norm(pair_axis, axis=1) * hip_norm, 1e-12
        )
        pair_violations.append(alignment < 0.0)
    pair_violations = np.stack(pair_violations, axis=1)
    abrupt = np.zeros(len(xyz), dtype=bool)
    shoulder_axis = xyz[:, 14] - xyz[:, 11]
    for axis in (hip_axis, shoulder_axis):
        norm = np.linalg.norm(axis, axis=1)
        cosine = np.sum(axis[1:] * axis[:-1], axis=1) / np.maximum(
            norm[1:] * norm[:-1], 1e-12
        )
        abrupt[1:] |= cosine < 0.0
    boundary_values = [float(frame_jump[index - 1]) for index in boundaries if 0 < index < len(xyz)]
    quaternions = orientation_quaternions
    if quaternions is None:
        quaternions, _ = _body_orientation_quaternions(xyz, confidence, stabilize=False)
    return {
        "bone_length_cv": bone_cv,
        "bone_cv_by_edge": bone_details,
        "mean_frame_jump": float(np.mean(frame_jump)),
        "p95_frame_jump": float(np.percentile(frame_jump, 95)),
        "p99_frame_jump": float(np.percentile(frame_jump, 99)),
        "mean_joint_velocity": float(np.mean(displacement / dt[:, None])),
        "mean_acceleration": float(np.mean(acceleration)) if len(acceleration) else 0.0,
        "left_right_inversion_frames": int(np.count_nonzero(np.any(pair_violations, axis=1))),
        "left_right_inversion_pair_count": int(np.count_nonzero(pair_violations)),
        "left_right_abrupt_flip_count": int(np.count_nonzero(abrupt)),
        "orientation_flip_count": _orientation_flip_count(quaternions),
        "boundary_jump": float(np.mean(boundary_values)) if boundary_values else 0.0,
        "boundary_jump_max": float(np.max(boundary_values)) if boundary_values else 0.0,
        "boundary_indices": [int(value) for value in boundaries],
    }


def _angle(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    denominator = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    cosine = np.sum(first * second, axis=1) / np.maximum(denominator, 1e-12)
    return np.arccos(np.clip(cosine, -1.0, 1.0))


def action_amplitudes(joints: np.ndarray) -> dict[str, float]:
    xyz = np.asarray(joints, dtype=np.float64)
    torso = xyz[:, 8] - xyz[:, 0]
    knee_flexions = []
    hip_flexions = []
    for hip, knee, ankle in ((1, 2, 3), (4, 5, 6)):
        knee_angle = _angle(xyz[:, hip] - xyz[:, knee], xyz[:, ankle] - xyz[:, knee])
        knee_flexions.append(np.pi - knee_angle)
        hip_angle = _angle(torso, xyz[:, knee] - xyz[:, hip])
        hip_flexions.append(np.pi - hip_angle)
    torso_lean = _angle(torso, np.broadcast_to(np.asarray([0.0, 1.0, 0.0]), torso.shape))
    return {
        "knee_flexion_p95_degrees": float(np.rad2deg(np.percentile(np.concatenate(knee_flexions), 95))),
        "hip_flexion_p95_degrees": float(np.rad2deg(np.percentile(np.concatenate(hip_flexions), 95))),
        "torso_lean_p95_degrees": float(np.rad2deg(np.percentile(torso_lean, 95))),
    }


def cleanup_motion(
    joints: np.ndarray,
    confidence: np.ndarray,
    root_joint: np.ndarray,
    timestamps: np.ndarray,
    boundaries: Sequence[int],
    config: CleanupConfig | None = None,
) -> CleanupResult:
    cfg = config or CleanupConfig()
    raw_xyz = np.asarray(joints, dtype=np.float64)
    raw_conf = np.asarray(confidence, dtype=np.float64)
    raw_orientation, raw_reliable = _body_orientation_quaternions(raw_xyz, raw_conf, stabilize=False)
    raw_metrics = motion_metrics(raw_xyz, timestamps, raw_conf, boundaries, raw_orientation)

    repaired, clean_conf, invalid_count = repair_invalid(raw_xyz, raw_conf, cfg.invalid_confidence_threshold)
    repaired, outlier_count, outlier_records = repair_isolated_outliers(repaired, clean_conf, cfg)
    repaired, clean_conf, swap_frames = repair_left_right_identity(repaired, clean_conf, cfg)

    skeleton = estimate_canonical_skeleton(repaired, clean_conf)
    fixed = enforce_bone_lengths(repaired, skeleton)
    filtered, smoothing = confidence_adaptive_filter(fixed, clean_conf, cfg)
    clean = enforce_bone_lengths(filtered, skeleton)
    clean_orientation, clean_reliable = _body_orientation_quaternions(
        clean, clean_conf, stabilize=True, max_step_degrees=cfg.orientation_max_step_degrees
    )

    root = np.asarray(root_joint, dtype=np.float64).copy()
    if not np.isfinite(root).all():
        bad = ~np.isfinite(root).all(axis=1)
        frames = np.arange(len(root))
        valid = ~bad
        for axis in range(3):
            root[bad, axis] = np.interp(frames[bad], frames[valid], root[valid, axis])
    clean_metrics = motion_metrics(clean, timestamps, clean_conf, boundaries, clean_orientation)

    raw_amplitude = action_amplitudes(raw_xyz)
    clean_amplitude = action_amplitudes(clean)
    amplitude = {
        key: {
            "raw": raw_amplitude[key],
            "clean": clean_amplitude[key],
            "retention_ratio": clean_amplitude[key] / max(raw_amplitude[key], 1e-8),
        }
        for key in raw_amplitude
    }
    diagnostics = {
        "invalid_or_low_confidence_repaired": invalid_count,
        "isolated_outliers_repaired": outlier_count,
        "outlier_records": outlier_records,
        "left_right_swap_frames": swap_frames,
        "raw_orientation_reliable_fraction": float(np.mean(raw_reliable)),
        "clean_orientation_reliable_fraction": float(np.mean(clean_reliable)),
        "smoothing": smoothing,
        "cleanup_config": asdict(cfg),
    }
    return CleanupResult(
        joints_3d=clean.astype(np.float32),
        confidence=clean_conf.astype(np.float32),
        root_translation=root.astype(np.float32),
        root_rotation=clean_orientation.astype(np.float32),
        skeleton=skeleton,
        raw_metrics=raw_metrics,
        clean_metrics=clean_metrics,
        action_amplitude=amplitude,
        diagnostics=diagnostics,
        config=cfg,
    )
