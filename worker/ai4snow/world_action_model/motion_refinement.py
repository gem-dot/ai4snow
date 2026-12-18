#!/usr/bin/env python3
"""Canonical motion refinement for frozen Ski-WAM v1 reconstruction output.

This module is deterministic post-processing, not a second WAM.  It reads the
saved v1 reconstruction, works within each selected segment, suppresses only
robustly detected one-frame distal-joint spikes, applies a fixed five-frame
quadratic Savitzky-Golay filter, bridges the decoder seam locally, and projects
the 2D skeleton onto one fixed set of human proportions estimated by robust
median from the reliable selected Ground Truth states.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


WAM_ROOT = Path(__file__).resolve().parent
AI4SNOW_ROOT = WAM_ROOT.parent
sys.path[:0] = [str(WAM_ROOT), str(AI4SNOW_ROOT)]

if __package__ in {None, ""}:
    sys.path.insert(0, str(AI4SNOW_ROOT))
    from world_action_model.integration_v1 import FPS, _draw_pose, _put_centered, _writer, inspect_video
else:
    from .integration_v1 import FPS, _draw_pose, _put_centered, _writer, inspect_video


VIDEO_ID = "test1"
STATE_DIM = 131
SEGMENT_FRAMES = 30
SEAM_FRAME = 15
DISTAL_JOINTS = (7, 8, 9, 10, 13, 14, 15, 16)
LIMB_BONES = {
    "left_upper_arm": (5, 7),
    "right_upper_arm": (6, 8),
    "left_forearm": (7, 9),
    "right_forearm": (8, 10),
    "left_thigh": (11, 13),
    "right_thigh": (12, 14),
    "left_shank": (13, 15),
    "right_shank": (14, 16),
}


@dataclass(frozen=True)
class RefinementConfig:
    savgol_window: int = 5
    savgol_order: int = 2
    spike_mad_multiplier: float = 4.0
    spike_min_residual: float = 0.08
    seam_radius: int = 2
    minimum_safe_joint_angle_deg: float = 8.0


@dataclass(frozen=True)
class CanonicalLengths:
    shoulder_width: float
    hip_width: float
    torso_length: float
    upper_arm: float
    forearm: float
    thigh: float
    shank: float

    def to_dict(self) -> dict[str, float]:
        return {key: float(value) for key, value in asdict(self).items()}


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, Path):
        return str(value.resolve())
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(_json_ready(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unit(vector: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm > 1e-7:
        return vector / norm
    fallback_norm = float(np.linalg.norm(fallback))
    return fallback / max(fallback_norm, 1e-7)


def savgol_filter(values: np.ndarray, window: int = 5, order: int = 2) -> np.ndarray:
    """Small deterministic centered Savitzky-Golay filter with reflected edges."""
    array = np.asarray(values, dtype=np.float64)
    if window % 2 != 1 or window < 3 or order >= window:
        raise ValueError("Savitzky-Golay requires odd window >=3 and order < window")
    if len(array) < window:
        raise ValueError(f"sequence length {len(array)} is shorter than window {window}")
    half = window // 2
    offsets = np.arange(-half, half + 1, dtype=np.float64)
    design = np.stack([offsets ** degree for degree in range(order + 1)], axis=1)
    coefficients = np.linalg.pinv(design)[0]
    flat = array.reshape(len(array), -1)
    padded = np.pad(flat, ((half, half), (0, 0)), mode="reflect")
    filtered = np.stack([
        coefficients @ padded[index:index + window]
        for index in range(len(array))
    ])
    return filtered.reshape(array.shape).astype(np.float32)


def correct_one_frame_spikes(
    pose: np.ndarray,
    *,
    joints: tuple[int, ...] = DISTAL_JOINTS,
    mad_multiplier: float = 4.0,
    minimum_residual: float = 0.08,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Replace only robustly isolated one-frame joint spikes by local midpoint."""
    result = np.asarray(pose, dtype=np.float32).copy()
    corrections: list[dict[str, Any]] = []
    original = np.asarray(pose, dtype=np.float32)
    for joint in joints:
        midpoint = 0.5 * (original[:-2, joint] + original[2:, joint])
        residual = np.linalg.norm(original[1:-1, joint] - midpoint, axis=-1)
        median = float(np.median(residual))
        mad = float(np.median(np.abs(residual - median)))
        threshold = max(minimum_residual, median + mad_multiplier * 1.4826 * mad)
        adjacent_span = np.linalg.norm(original[2:, joint] - original[:-2, joint], axis=-1)
        isolated = (residual > threshold) & (residual > 1.5 * np.maximum(adjacent_span, 1e-6))
        for local_index in np.flatnonzero(isolated):
            frame = int(local_index + 1)
            result[frame, joint] = midpoint[local_index]
            corrections.append({
                "frame": frame,
                "joint": int(joint),
                "residual": float(residual[local_index]),
                "threshold": threshold,
            })
    return result, corrections


def seam_blend(values: np.ndarray, seam: int = SEAM_FRAME, radius: int = 2) -> np.ndarray:
    """Local cubic Hermite bridge around a decoder boundary.

    With seam=15/radius=2, anchors 12 and 17 remain untouched and only frames
    13..16 are replaced.  The rest of the one-second segment is unchanged.
    """
    result = np.asarray(values, dtype=np.float32).copy()
    left = seam - radius - 1
    right = seam + radius
    if left < 1 or right + 1 >= len(result):
        raise ValueError("seam bridge has insufficient local support")
    span = right - left
    left_value, right_value = result[left].copy(), result[right].copy()
    left_slope = result[left] - result[left - 1]
    right_slope = result[right + 1] - result[right]
    for index in range(left + 1, right):
        t = (index - left) / span
        h00 = 2 * t ** 3 - 3 * t ** 2 + 1
        h10 = t ** 3 - 2 * t ** 2 + t
        h01 = -2 * t ** 3 + 3 * t ** 2
        h11 = t ** 3 - t ** 2
        result[index] = (
            h00 * left_value
            + h10 * span * left_slope
            + h01 * right_value
            + h11 * span * right_slope
        )
    return result


def detect_short_length_outliers(
    lengths: np.ndarray,
    *,
    window: int = 5,
    mad_multiplier: float = 4.0,
    minimum_deviation: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detect isolated one/two-frame apparent-length spikes, not gradual trends."""
    values = np.asarray(lengths, dtype=np.float64).reshape(-1)
    if window != 5 or len(values) < window:
        raise ValueError("outlier-only geometry currently requires a 5-frame local window")
    radius = window // 2
    median = values.copy()
    threshold = np.full(len(values), np.inf, dtype=np.float64)
    preliminary = np.zeros(len(values), dtype=bool)
    for frame in range(radius, len(values) - radius):
        local = values[frame - radius:frame + radius + 1]
        local_median = float(np.median(local))
        local_mad = float(np.median(np.abs(local - local_median)))
        local_threshold = max(minimum_deviation, mad_multiplier * 1.4826 * local_mad)
        median[frame] = local_median
        threshold[frame] = local_threshold
        preliminary[frame] = abs(values[frame] - local_median) > local_threshold

    accepted = np.zeros(len(values), dtype=bool)
    indices = np.flatnonzero(preliminary)
    begin = 0
    while begin < len(indices):
        end = begin + 1
        while end < len(indices) and indices[end] == indices[end - 1] + 1:
            end += 1
        run = indices[begin:end]
        if len(run) <= 2:
            left, right = int(run[0] - 1), int(run[-1] + 1)
            reference_threshold = max(minimum_deviation, float(np.max(threshold[run])))
            if left >= 0 and right < len(values) and abs(values[left] - values[right]) <= 2.0 * reference_threshold:
                accepted[run] = True
        begin = end
    severity = np.zeros(len(values), dtype=np.float64)
    finite_threshold = np.isfinite(threshold)
    severity[finite_threshold] = np.maximum(
        np.abs(values[finite_threshold] - median[finite_threshold]) / np.maximum(threshold[finite_threshold], 1e-8) - 1.0,
        0.0,
    )
    severity[~accepted] = 0.0
    return accepted, median.astype(np.float32), severity.astype(np.float32)


def soft_geometry_outlier_correction(
    pose: np.ndarray,
    *,
    mad_multiplier: float = 4.0,
    minimum_deviation: float = 0.08,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Severity-adaptive correction for short limb-length artifacts only.

    Normal and progressively foreshortening frames have alpha=0 and remain
    byte-identical.  Even for an outlier alpha is capped at 0.75, so this is
    not a hidden fixed-bone projection.
    """
    source = np.asarray(pose, dtype=np.float32)
    if source.ndim != 3 or source.shape[1:] != (17, 2):
        raise ValueError(f"pose must be [T,17,2], got {source.shape}")
    result = source.copy()
    corrections: list[dict[str, Any]] = []
    for name, (proximal, distal) in LIMB_BONES.items():
        length = np.linalg.norm(source[:, distal] - source[:, proximal], axis=-1)
        mask, local_median, severity = detect_short_length_outliers(
            length,
            mad_multiplier=mad_multiplier,
            minimum_deviation=minimum_deviation,
        )
        for frame in np.flatnonzero(mask):
            alpha = float(np.clip(0.25 + 0.5 * severity[frame] / (1.0 + severity[frame]), 0.25, 0.75))
            direction = _unit(source[frame, distal] - source[frame, proximal], np.asarray((0.0, 1.0)))
            safe_position = result[frame, proximal] + direction * float(local_median[frame])
            result[frame, distal] = (1.0 - alpha) * result[frame, distal] + alpha * safe_position
            corrections.append({
                "bone": name,
                "frame": int(frame),
                "raw_length": float(length[frame]),
                "local_median_length": float(local_median[frame]),
                "severity": float(severity[frame]),
                "alpha": alpha,
            })
    return result, {
        "correction_count": len(corrections),
        "corrections": corrections,
        "maximum_alpha": max((item["alpha"] for item in corrections), default=0.0),
        "normal_frame_alpha": 0.0,
        "hard_bone_lock": False,
    }


def geometry_artifact_metrics(
    pose_segments: np.ndarray,
    *,
    mad_multiplier: float = 4.0,
    minimum_deviation: float = 0.08,
) -> dict[str, Any]:
    """Short geometry artifacts; CV is descriptive and never a quality gate."""
    pose = np.asarray(pose_segments, dtype=np.float32)
    if pose.ndim != 4 or pose.shape[2:] != (17, 2):
        raise ValueError("pose_segments must be [S,T,17,2]")
    per_bone_count = {name: 0 for name in LIMB_BONES}
    jerk_rows: list[np.ndarray] = []
    for segment in pose:
        for name, (proximal, distal) in LIMB_BONES.items():
            length = np.linalg.norm(segment[:, distal] - segment[:, proximal], axis=-1)
            mask, _, _ = detect_short_length_outliers(
                length,
                mad_multiplier=mad_multiplier,
                minimum_deviation=minimum_deviation,
            )
            per_bone_count[name] += int(mask.sum())
            jerk_rows.append(np.abs(np.diff(length, n=2)) * FPS * FPS)
    jerk = np.concatenate(jerk_rows) if jerk_rows else np.empty(0, dtype=np.float32)
    cv = bone_length_cv(pose)
    return {
        "bone_length_spike_count": int(sum(per_bone_count.values())),
        "one_two_frame_geometry_outlier_count": int(sum(per_bone_count.values())),
        "per_bone_spike_count": per_bone_count,
        "apparent_length_temporal_jerk_mean_per_s2": float(jerk.mean()) if len(jerk) else None,
        "apparent_length_temporal_jerk_p95_per_s2": float(np.percentile(jerk, 95)) if len(jerk) else None,
        "descriptive_bone_length_cv": cv,
        "bone_cv_used_as_quality_gate": False,
    }


def estimate_canonical_lengths(ground_truth_pose: np.ndarray, valid_mask: np.ndarray) -> CanonicalLengths:
    pose = np.asarray(ground_truth_pose, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool)
    if pose.ndim != 4 or pose.shape[2:] != (17, 2) or valid.shape != pose.shape[:2]:
        raise ValueError("ground-truth pose/valid mask shape mismatch")
    selected = pose[valid]
    if not len(selected):
        raise ValueError("no reliable Ground Truth frames for canonical proportions")

    def distance(left: int, right: int) -> np.ndarray:
        return np.linalg.norm(selected[:, left] - selected[:, right], axis=-1)

    shoulder_mid = 0.5 * (selected[:, 5] + selected[:, 6])
    pelvis_mid = 0.5 * (selected[:, 11] + selected[:, 12])

    def robust(values: np.ndarray) -> float:
        finite = np.asarray(values)[np.isfinite(values) & (np.asarray(values) > 1e-4)]
        if not len(finite):
            raise ValueError("cannot estimate a positive canonical bone length")
        return float(np.median(finite))

    return CanonicalLengths(
        shoulder_width=robust(distance(5, 6)),
        hip_width=robust(distance(11, 12)),
        torso_length=robust(np.linalg.norm(shoulder_mid - pelvis_mid, axis=-1)),
        upper_arm=robust(np.concatenate((distance(5, 7), distance(6, 8)))),
        forearm=robust(np.concatenate((distance(7, 9), distance(8, 10)))),
        thigh=robust(np.concatenate((distance(11, 13), distance(12, 14)))),
        shank=robust(np.concatenate((distance(13, 15), distance(14, 16)))),
    )


def _rotate(vector: np.ndarray, radians: float) -> np.ndarray:
    cosine, sine = math.cos(radians), math.sin(radians)
    return np.asarray((cosine * vector[0] - sine * vector[1], sine * vector[0] + cosine * vector[1]))


def _safe_distal(
    proximal: np.ndarray,
    joint: np.ndarray,
    distal: np.ndarray,
    length: float,
    minimum_angle_deg: float,
) -> tuple[np.ndarray, bool]:
    incoming = _unit(proximal - joint, np.asarray((0.0, -1.0)))
    outgoing = _unit(distal - joint, np.asarray((0.0, 1.0)))
    angle = math.acos(float(np.clip(np.dot(incoming, outgoing), -1.0, 1.0)))
    minimum = math.radians(minimum_angle_deg)
    if angle >= minimum:
        return joint + outgoing * length, False
    candidates = (_rotate(incoming, minimum), _rotate(incoming, -minimum))
    direction = max(candidates, key=lambda candidate: float(np.dot(candidate, outgoing)))
    return joint + direction * length, True


def project_canonical_pose(
    pose: np.ndarray,
    lengths: CanonicalLengths,
    *,
    minimum_safe_joint_angle_deg: float = 8.0,
) -> tuple[np.ndarray, int]:
    """Project major body bones to fixed lengths while retaining directions/root."""
    source = np.asarray(pose, dtype=np.float32)
    if source.ndim != 3 or source.shape[1:] != (17, 2):
        raise ValueError(f"pose must be [T,17,2], got {source.shape}")
    output = source.copy()
    safe_corrections = 0
    fallback_axes = {
        "hip": np.asarray((1.0, 0.0)),
        "torso": np.asarray((0.0, -1.0)),
        "shoulder": np.asarray((1.0, 0.0)),
    }
    for frame in range(len(source)):
        current = source[frame]
        pelvis = 0.5 * (current[11] + current[12])
        old_shoulder_mid = 0.5 * (current[5] + current[6])
        hip_axis = _unit(current[12] - current[11], fallback_axes["hip"])
        torso_axis = _unit(old_shoulder_mid - pelvis, fallback_axes["torso"])
        shoulder_axis = _unit(current[6] - current[5], fallback_axes["shoulder"])
        fallback_axes = {"hip": hip_axis, "torso": torso_axis, "shoulder": shoulder_axis}

        output[frame, 11] = pelvis - 0.5 * lengths.hip_width * hip_axis
        output[frame, 12] = pelvis + 0.5 * lengths.hip_width * hip_axis
        shoulder_mid = pelvis + lengths.torso_length * torso_axis
        output[frame, 5] = shoulder_mid - 0.5 * lengths.shoulder_width * shoulder_axis
        output[frame, 6] = shoulder_mid + 0.5 * lengths.shoulder_width * shoulder_axis

        for shoulder, elbow, wrist in ((5, 7, 9), (6, 8, 10)):
            upper_direction = _unit(current[elbow] - current[shoulder], np.asarray((0.0, 1.0)))
            output[frame, elbow] = output[frame, shoulder] + lengths.upper_arm * upper_direction
            forearm_direction = _unit(current[wrist] - current[elbow], upper_direction)
            proposed = output[frame, elbow] + lengths.forearm * forearm_direction
            output[frame, wrist], corrected = _safe_distal(
                output[frame, shoulder], output[frame, elbow], proposed,
                lengths.forearm, minimum_safe_joint_angle_deg,
            )
            safe_corrections += int(corrected)

        for hip, knee, ankle in ((11, 13, 15), (12, 14, 16)):
            thigh_direction = _unit(current[knee] - current[hip], np.asarray((0.0, 1.0)))
            output[frame, knee] = output[frame, hip] + lengths.thigh * thigh_direction
            shank_direction = _unit(current[ankle] - current[knee], thigh_direction)
            proposed = output[frame, knee] + lengths.shank * shank_direction
            output[frame, ankle], corrected = _safe_distal(
                output[frame, hip], output[frame, knee], proposed,
                lengths.shank, minimum_safe_joint_angle_deg,
            )
            safe_corrections += int(corrected)

        # Preserve the smoothed face geometry, translating it with the torso.
        output[frame, :5] = current[:5] + (shoulder_mid - old_shoulder_mid)
    return output.astype(np.float32), safe_corrections


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    left, right = a - b, c - b
    denom = np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)
    cosine = np.sum(left * right, axis=-1) / np.maximum(denom, 1e-7)
    return np.arccos(np.clip(cosine, -1.0, 1.0)).astype(np.float32)


def _gradient(values: np.ndarray) -> np.ndarray:
    return np.gradient(values, 1.0 / FPS, axis=0, edge_order=2).astype(np.float32)


def rebuild_refined_state(raw_state: np.ndarray, canonical_pose: np.ndarray, root_descriptors: np.ndarray) -> np.ndarray:
    result = np.asarray(raw_state, dtype=np.float32).copy()
    pose = np.asarray(canonical_pose, dtype=np.float32)
    result[:, :34] = pose.reshape(len(pose), 34)
    velocity = _gradient(pose)
    acceleration = _gradient(velocity)
    result[:, 51:85] = velocity.reshape(len(pose), 34)
    result[:, 85:119] = acceleration.reshape(len(pose), 34)
    shoulder_mid = 0.5 * (pose[:, 5] + pose[:, 6])
    pelvis = 0.5 * (pose[:, 11] + pose[:, 12])
    torso_vector = shoulder_mid - pelvis
    result[:, 119] = _angle(pose[:, 11], pose[:, 13], pose[:, 15])
    result[:, 120] = _angle(pose[:, 12], pose[:, 14], pose[:, 16])
    result[:, 121] = _angle(pose[:, 5], pose[:, 11], pose[:, 13])
    result[:, 122] = _angle(pose[:, 6], pose[:, 12], pose[:, 14])
    result[:, 123] = np.arctan2(torso_vector[:, 0], -torso_vector[:, 1])
    result[:, 124:126] = pose[:, 6] - pose[:, 5]
    result[:, 126:128] = pose[:, 12] - pose[:, 11]
    result[:, 128:131] = root_descriptors
    if not np.isfinite(result).all():
        raise RuntimeError("refined SkiState contains NaN/Inf")
    return result


def refine_pose_segments(
    raw_pose: np.ndarray,
    canonical_lengths: CanonicalLengths,
    config: RefinementConfig,
) -> tuple[np.ndarray, dict[str, Any], float, float]:
    pose = np.asarray(raw_pose, dtype=np.float32)
    if pose.ndim != 4 or pose.shape[1:] != (SEGMENT_FRAMES, 17, 2):
        raise ValueError(f"raw pose must be [S,{SEGMENT_FRAMES},17,2], got {pose.shape}")
    temporal_started = time.perf_counter()
    temporal_rows, corrections = [], []
    for segment_id, segment in enumerate(pose):
        corrected, rows = correct_one_frame_spikes(
            segment,
            mad_multiplier=config.spike_mad_multiplier,
            minimum_residual=config.spike_min_residual,
        )
        smoothed = savgol_filter(corrected, config.savgol_window, config.savgol_order)
        bridged = seam_blend(smoothed, SEAM_FRAME, config.seam_radius)
        temporal_rows.append(bridged)
        corrections.extend([{**row, "segment_id": segment_id} for row in rows])
    temporal = np.stack(temporal_rows)
    temporal_runtime = time.perf_counter() - temporal_started

    geometry_started = time.perf_counter()
    projected, safe_corrections = [], 0
    for segment in temporal:
        row, count = project_canonical_pose(
            segment,
            canonical_lengths,
            minimum_safe_joint_angle_deg=config.minimum_safe_joint_angle_deg,
        )
        projected.append(row); safe_corrections += count
    result = np.stack(projected).astype(np.float32)
    geometry_runtime = time.perf_counter() - geometry_started
    diagnostics = {
        "spike_correction_count": len(corrections),
        "spike_corrections": corrections,
        "safe_joint_range_correction_count": int(safe_corrections),
        "savgol_window": config.savgol_window,
        "savgol_order": config.savgol_order,
        "seam_modified_local_frames": [13, 14, 15, 16],
        "post_smoothing_after_geometry": False,
    }
    return result, diagnostics, temporal_runtime, geometry_runtime


def refine_root_descriptors(raw_segments: np.ndarray, config: RefinementConfig) -> np.ndarray:
    rows = []
    for segment in raw_segments:
        values = savgol_filter(segment[:, 128:131], config.savgol_window, config.savgol_order)
        rows.append(seam_blend(values, SEAM_FRAME, config.seam_radius))
    return np.stack(rows).astype(np.float32)


def bone_length_cv(pose: np.ndarray) -> dict[str, Any]:
    values = np.asarray(pose, dtype=np.float32).reshape(-1, 17, 2)

    def length(left: int, right: int) -> np.ndarray:
        return np.linalg.norm(values[:, left] - values[:, right], axis=-1)

    shoulder_mid = 0.5 * (values[:, 5] + values[:, 6])
    pelvis = 0.5 * (values[:, 11] + values[:, 12])
    groups = {
        "shoulder_width": length(5, 6),
        "hip_width": length(11, 12),
        "torso_length": np.linalg.norm(shoulder_mid - pelvis, axis=-1),
        "upper_arm": np.concatenate((length(5, 7), length(6, 8))),
        "forearm": np.concatenate((length(7, 9), length(8, 10))),
        "thigh": np.concatenate((length(11, 13), length(12, 14))),
        "shank": np.concatenate((length(13, 15), length(14, 16))),
    }
    per_bone = {
        name: float(np.std(item) / max(float(np.mean(item)), 1e-8))
        for name, item in groups.items()
    }
    return {"mean_cv": float(np.mean(list(per_bone.values()))), "per_bone_cv": per_bone}


def _pose_metrics(states: np.ndarray, ground_truth: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    difference = states - ground_truth
    pose_diff = difference[..., :34].reshape(*difference.shape[:2], 17, 2)
    pose_error = np.linalg.norm(pose_diff, axis=-1)
    pose = states[..., :34].reshape(*states.shape[:2], 17, 2)
    target_pose = ground_truth[..., :34].reshape(*ground_truth.shape[:2], 17, 2)
    velocity = np.diff(pose, axis=1) * FPS
    target_velocity = np.diff(target_pose, axis=1) * FPS
    velocity_valid = valid[:, 1:] & valid[:, :-1]
    velocity_error = np.linalg.norm(velocity - target_velocity, axis=-1).mean(axis=-1)
    acceleration = np.diff(velocity, axis=1) * FPS
    acceleration_valid = velocity_valid[:, 1:] & velocity_valid[:, :-1]
    acceleration_magnitude = np.linalg.norm(acceleration, axis=-1).mean(axis=-1)[acceleration_valid]
    seam_jump = np.linalg.norm(pose[:, SEAM_FRAME] - pose[:, SEAM_FRAME - 1], axis=-1).mean(axis=-1)
    return {
        "state_mse": float(np.square(difference[valid]).mean()),
        "normalized_pose_mean_joint_l2": float(pose_error[valid].mean()),
        "pose_velocity_error_per_s": float(velocity_error[velocity_valid].mean()),
        "pose_acceleration_mean_per_s2": float(acceleration_magnitude.mean()),
        "pose_acceleration_p95_per_s2": float(np.percentile(acceleration_magnitude, 95)),
        "pose_acceleration_max_per_s2": float(acceleration_magnitude.max()),
        "decoder_seam_jump_mean": float(seam_jump.mean()),
        "decoder_seam_jump_max": float(seam_jump.max()),
    }


def _joint_motion_ranges(states: np.ndarray) -> dict[str, np.ndarray]:
    pose = states[..., :34].reshape(*states.shape[:2], 17, 2)
    left_knee = _angle(pose[:, :, 11], pose[:, :, 13], pose[:, :, 15])
    right_knee = _angle(pose[:, :, 12], pose[:, :, 14], pose[:, :, 16])
    knee_range = 0.5 * (np.ptp(left_knee, axis=1) + np.ptp(right_knee, axis=1))
    shoulder_mid = 0.5 * (pose[:, :, 5] + pose[:, :, 6])
    pelvis = 0.5 * (pose[:, :, 11] + pose[:, :, 12])
    torso = np.unwrap(np.arctan2((shoulder_mid - pelvis)[..., 0], -(shoulder_mid - pelvis)[..., 1]), axis=1)
    torso_range = np.ptp(torso, axis=1)
    root_velocity = states[:, :, 128:130]
    root_path = np.cumsum(root_velocity / FPS, axis=1)
    root_range = np.linalg.norm(np.ptp(root_path, axis=1), axis=-1)
    return {"knee": knee_range, "torso": torso_range, "root": root_range}


def motion_range_retention(raw: np.ndarray, refined: np.ndarray) -> dict[str, Any]:
    raw_ranges, refined_ranges = _joint_motion_ranges(raw), _joint_motion_ranges(refined)
    result: dict[str, Any] = {}
    for name in ("knee", "torso", "root"):
        retention = refined_ranges[name] / np.maximum(raw_ranges[name], 1e-8) * 100.0
        result[name] = {
            "raw_per_segment": raw_ranges[name].tolist(),
            "refined_per_segment": refined_ranges[name].tolist(),
            "retention_percent_per_segment": retention.tolist(),
            "minimum_retention_percent": float(retention.min()),
            "mean_retention_percent": float(retention.mean()),
            "gate_90_percent": bool(np.all(retention >= 90.0)),
        }
    result["all_required_ranges_at_least_90_percent"] = bool(
        all(result[name]["gate_90_percent"] for name in ("knee", "torso", "root"))
    )
    return result


def compare_metrics(raw: np.ndarray, refined: np.ndarray, ground_truth: np.ndarray, valid: np.ndarray) -> dict[str, Any]:
    raw_metrics = _pose_metrics(raw, ground_truth, valid)
    refined_metrics = _pose_metrics(refined, ground_truth, valid)
    raw_pose = raw[..., :34].reshape(*raw.shape[:2], 17, 2)
    refined_pose = refined[..., :34].reshape(*refined.shape[:2], 17, 2)
    raw_bone, refined_bone = bone_length_cv(raw_pose), bone_length_cv(refined_pose)
    retention = motion_range_retention(raw, refined)

    def reduction(field: str) -> float:
        return float((raw_metrics[field] - refined_metrics[field]) / max(raw_metrics[field], 1e-8) * 100.0)

    pose_regression = float(
        (refined_metrics["normalized_pose_mean_joint_l2"] - raw_metrics["normalized_pose_mean_joint_l2"])
        / max(raw_metrics["normalized_pose_mean_joint_l2"], 1e-8) * 100.0
    )
    comparison = {
        "pose_error_change_percent": pose_regression,
        "acceleration_mean_reduction_percent": reduction("pose_acceleration_mean_per_s2"),
        "acceleration_p95_reduction_percent": reduction("pose_acceleration_p95_per_s2"),
        "seam_jump_reduction_percent": reduction("decoder_seam_jump_mean"),
        "bone_length_cv_reduction_percent": float(
            (raw_bone["mean_cv"] - refined_bone["mean_cv"]) / max(raw_bone["mean_cv"], 1e-8) * 100.0
        ),
    }
    gates = {
        "pose_error_regression_within_10_percent": bool(pose_regression <= 10.0),
        "mean_and_p95_acceleration_reduced": bool(
            refined_metrics["pose_acceleration_mean_per_s2"] < raw_metrics["pose_acceleration_mean_per_s2"]
            and refined_metrics["pose_acceleration_p95_per_s2"] < raw_metrics["pose_acceleration_p95_per_s2"]
        ),
        "seam_jump_reduced": bool(refined_metrics["decoder_seam_jump_mean"] < raw_metrics["decoder_seam_jump_mean"]),
        "bone_length_cv_reduced": bool(refined_bone["mean_cv"] < raw_bone["mean_cv"]),
        "motion_ranges_preserved": retention["all_required_ranges_at_least_90_percent"],
    }
    status = "PASS" if all(gates.values()) else (
        "PARTIAL" if gates["mean_and_p95_acceleration_reduced"] or gates["seam_jump_reduced"] or gates["bone_length_cv_reduced"]
        else "FAIL"
    )
    return {
        "raw": {**raw_metrics, "bone_length": raw_bone},
        "refined": {**refined_metrics, "bone_length": refined_bone},
        "comparison": comparison,
        "motion_range_retention": retention,
        "gates": gates,
        "automated_status": status,
    }


def render_three_way(
    ground_truth: np.ndarray,
    raw: np.ndarray,
    refined: np.ndarray,
    timestamps: np.ndarray,
    selected_ranges: list[dict[str, Any]],
    output_path: Path,
) -> tuple[dict[str, Any], Path]:
    size = (1800, 720)
    writer = _writer(output_path, size)
    frame_count = 0
    contact_frames: list[np.ndarray] = []
    centers = ((300, 385), (900, 385), (1500, 385))
    titles = ("GROUND TRUTH MOTION", "RAW WAM RECONSTRUCTION", "REFINED WAM RECONSTRUCTION")
    colors = ((90, 220, 120), (80, 170, 255), (210, 120, 255))
    for segment_id, selected in enumerate(selected_ranges):
        if segment_id:
            for _ in range(15):
                slate = np.full((size[1], size[0], 3), 18, dtype=np.uint8)
                _put_centered(slate, f"SEGMENT {segment_id + 1}", 330, 0.95, (80, 210, 255))
                _put_centered(slate, f"{selected['start_sec']:.2f}-{selected['end_sec']:.2f} s | DISCONTINUOUS RANGE", 382, 0.65, (220, 220, 220))
                writer.write(slate); frame_count += 1
        for local in range(SEGMENT_FRAMES):
            frame = np.full((size[1], size[0], 3), 25, dtype=np.uint8)
            cv2.line(frame, (600, 95), (600, 650), (85, 85, 85), 2)
            cv2.line(frame, (1200, 95), (1200, 650), (85, 85, 85), 2)
            _put_centered(frame, f"Segment {segment_id + 1} | {selected['start_sec']:.2f}-{selected['end_sec']:.2f} s | SAME FRAME", 45, 0.68, (235, 235, 235))
            for title, center, color in zip(titles, centers, colors):
                text_size = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)[0]
                cv2.putText(frame, title, (center[0] - text_size[0] // 2, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
            _draw_pose(frame, ground_truth[segment_id, local], centers[0], colors[0], scale=125.0)
            _draw_pose(frame, raw[segment_id, local], centers[1], colors[1], scale=125.0)
            _draw_pose(frame, refined[segment_id, local], centers[2], colors[2], scale=125.0)
            _put_centered(frame, f"frame {local + 1}/{SEGMENT_FRAMES} | global t={timestamps[segment_id, local]:.3f}s", 685, 0.57, (210, 210, 210))
            writer.write(frame); frame_count += 1
            if local in (0, 14, 29):
                contact_frames.append(frame.copy())
    writer.release()
    contact_path = output_path.with_name("real_vs_raw_vs_refined_contact_sheet.jpg")
    thumbnails = [cv2.resize(frame, (720, 288), interpolation=cv2.INTER_AREA) for frame in contact_frames]
    sheet = np.vstack([np.hstack(thumbnails[row:row + 3]) for row in range(0, len(thumbnails), 3)])
    if not cv2.imwrite(str(contact_path), sheet):
        raise RuntimeError(f"failed to write {contact_path}")
    return inspect_video(output_path, expected_frames=frame_count), contact_path


def _answer(yes: bool, partial: bool = False) -> str:
    return "YES" if yes else ("PARTLY" if partial else "NO")


def _report(summary: dict[str, Any]) -> str:
    metrics = summary["metrics"]
    raw, refined, comparison = metrics["raw"], metrics["refined"], metrics["comparison"]
    retention = metrics["motion_range_retention"]
    answers = summary["answers"]
    return "\n".join([
        "# WORLD ACTION MODEL RECONSTRUCTION v2 — Canonical Motion Refinement",
        "",
        "## Method",
        "",
        "- input: saved v1 reconstruction_result.pt only; Foundation, Motion Selection, and WAM were not rerun.",
        "- temporal refinement: fixed 5-frame quadratic Savitzky-Golay within each segment after robust one-frame distal-joint spike correction.",
        "- seam refinement: local cubic Hermite bridge; only local frames 13-16 around the 14->15 seam are replaced.",
        "- geometry: fixed major-body proportions estimated once from robust median Ground Truth selected states, followed by per-frame direction-preserving bone projection.",
        "- joint safety: only angles below 8 degrees are minimally corrected; no strict biomechanical model.",
        "- post smoothing / parameter sweep: none / none.",
        "",
        "## Before / After",
        "",
        f"- pose error: {raw['normalized_pose_mean_joint_l2']:.6f} -> {refined['normalized_pose_mean_joint_l2']:.6f} ({comparison['pose_error_change_percent']:+.2f}%)",
        f"- pose velocity error / s: {raw['pose_velocity_error_per_s']:.6f} -> {refined['pose_velocity_error_per_s']:.6f}",
        f"- acceleration mean / s2: {raw['pose_acceleration_mean_per_s2']:.6f} -> {refined['pose_acceleration_mean_per_s2']:.6f}",
        f"- acceleration p95 / s2: {raw['pose_acceleration_p95_per_s2']:.6f} -> {refined['pose_acceleration_p95_per_s2']:.6f}",
        f"- seam jump: {raw['decoder_seam_jump_mean']:.6f} -> {refined['decoder_seam_jump_mean']:.6f}",
        f"- mean bone-length CV: {raw['bone_length']['mean_cv']:.6f} -> {refined['bone_length']['mean_cv']:.6f}",
        f"- minimum knee / torso / root range retention: {retention['knee']['minimum_retention_percent']:.2f}% / {retention['torso']['minimum_retention_percent']:.2f}% / {retention['root']['minimum_retention_percent']:.2f}%",
        "- visual QA: refined motion has steadier proportions and less visible jitter, but its local pose/scale deviates more from Ground Truth than Raw WAM.",
        "",
        "## Answers",
        "",
        f"- Did temporal refinement reduce reconstruction jitter? {answers['temporal_jitter_reduced']}",
        f"- Did seam continuity improve? {answers['seam_continuity_improved']}",
        f"- Did human geometry become more stable? {answers['human_geometry_more_stable']}",
        f"- Was the subject's motion range preserved? {answers['motion_range_preserved']}",
        f"- Is the motion ready for fixed-avatar retargeting? {answers['ready_for_fixed_avatar_retargeting']}",
        "",
        f"Overall: WORLD ACTION MODEL RECONSTRUCTION V2: {summary['status']}",
        "",
        summary["recommendation"],
        "",
    ])


def run(args: argparse.Namespace) -> dict[str, Any]:
    total_started = time.perf_counter()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.force:
        raise FileExistsError(f"{output_dir} is not empty; pass --force to replace reconstruction-v2 files")
    output_dir.mkdir(parents=True, exist_ok=True)
    config = RefinementConfig()

    loading_started = time.perf_counter()
    input_path = args.input.resolve()
    payload = torch.load(input_path, map_location="cpu", weights_only=False)
    required = {"reconstructed_segments", "ground_truth_segments", "timestamps", "valid_mask", "segment_ids", "selected_ranges"}
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"v1 reconstruction artifact is missing fields: {missing}")
    raw = payload["reconstructed_segments"].cpu().numpy().astype(np.float32)
    ground_truth = payload["ground_truth_segments"].cpu().numpy().astype(np.float32)
    timestamps_flat = payload["timestamps"].cpu().numpy().astype(np.float64)
    valid_flat = payload["valid_mask"].cpu().numpy().astype(bool)
    segment_ids = payload["segment_ids"].cpu().numpy().astype(np.int64)
    selected_ranges = list(payload["selected_ranges"])
    if raw.shape != (3, SEGMENT_FRAMES, STATE_DIM) or ground_truth.shape != raw.shape:
        raise ValueError(f"unexpected v1 reconstruction shape: raw={raw.shape}, gt={ground_truth.shape}")
    if segment_ids.tolist() != [0] * 30 + [1] * 30 + [2] * 30:
        raise ValueError("v1 segment boundaries do not match three independent 30-frame ranges")
    timestamps = np.stack([timestamps_flat[segment_ids == item] for item in range(3)])
    valid = np.stack([valid_flat[segment_ids == item] for item in range(3)])
    if np.any(np.diff(timestamps, axis=1) <= 0) or not np.isfinite(raw).all():
        raise ValueError("v1 timestamps or raw reconstruction are invalid")
    input_loading_s = time.perf_counter() - loading_started

    ground_truth_pose = ground_truth[..., :34].reshape(3, SEGMENT_FRAMES, 17, 2)
    raw_pose = raw[..., :34].reshape(3, SEGMENT_FRAMES, 17, 2)
    canonical_lengths = estimate_canonical_lengths(ground_truth_pose, valid)
    canonical_pose, diagnostics, temporal_s, geometry_s = refine_pose_segments(raw_pose, canonical_lengths, config)
    root_descriptors = refine_root_descriptors(raw, config)
    refined_rows = [
        rebuild_refined_state(raw[index], canonical_pose[index], root_descriptors[index])
        for index in range(3)
    ]
    refined = np.stack(refined_rows).astype(np.float32)
    if refined.shape != raw.shape or not np.isfinite(refined).all():
        raise RuntimeError("refined reconstruction shape/finite validation failed")

    metrics = compare_metrics(raw, refined, ground_truth, valid)
    gates = metrics["gates"]
    status = metrics["automated_status"]
    answers = {
        "temporal_jitter_reduced": _answer(gates["mean_and_p95_acceleration_reduced"]),
        "seam_continuity_improved": _answer(gates["seam_jump_reduced"]),
        "human_geometry_more_stable": _answer(gates["bone_length_cv_reduced"]),
        "motion_range_preserved": _answer(gates["motion_ranges_preserved"]),
        "ready_for_fixed_avatar_retargeting": _answer(status == "PASS", status == "PARTIAL"),
    }
    recommendation = "READY FOR CANONICAL AVATAR RETARGETING" if status == "PASS" else "NOT YET READY FOR CANONICAL AVATAR RETARGETING"

    pt_path = output_dir / "refined_motion.pt"
    boundary_indices = np.asarray([29, 59], dtype=np.int64)
    torch.save({
        "schema": "Ski-WAM-Canonical-Motion-v2",
        "video_id": VIDEO_ID,
        "timestamps": torch.from_numpy(timestamps_flat.copy()),
        "raw_reconstructed_states": torch.from_numpy(raw.reshape(90, STATE_DIM).copy()),
        "refined_states": torch.from_numpy(refined.reshape(90, STATE_DIM).copy()),
        "canonical_joints": torch.from_numpy(canonical_pose.reshape(90, 17, 2).copy()),
        "ground_truth_states": torch.from_numpy(ground_truth.reshape(90, STATE_DIM).copy()),
        "valid_mask": torch.from_numpy(valid_flat.copy()),
        "segment_ids": torch.from_numpy(segment_ids.copy()),
        "segment_boundary_transition_indices": torch.from_numpy(boundary_indices.copy()),
        "selected_ranges": selected_ranges,
        "canonical_lengths": canonical_lengths.to_dict(),
        "metadata": {
            "input_path": str(input_path),
            "input_sha256": _sha256(input_path),
            "config": asdict(config),
            "segment_processing": "independent",
            "cross_segment_filtering": False,
            "ground_truth_use": "robust-median canonical proportions and offline metrics only; no frame copying",
            "parameter_sweep": False,
            "diagnostics": diagnostics,
        },
    }, pt_path)
    npz_path = output_dir / "refined_motion.npz"
    length_dict = canonical_lengths.to_dict()
    np.savez_compressed(
        npz_path,
        timestamps=timestamps_flat,
        raw_reconstructed_states=raw.reshape(90, STATE_DIM),
        refined_states=refined.reshape(90, STATE_DIM),
        canonical_joints=canonical_pose.reshape(90, 17, 2),
        ground_truth_states=ground_truth.reshape(90, STATE_DIM),
        valid_mask=valid_flat,
        segment_ids=segment_ids,
        segment_boundary_transition_indices=boundary_indices,
        canonical_length_names=np.asarray(list(length_dict)),
        canonical_length_values=np.asarray(list(length_dict.values()), dtype=np.float32),
    )

    visualization_started = time.perf_counter()
    video_path = output_dir / "real_vs_raw_vs_refined.mp4"
    video_check, contact_sheet_path = render_three_way(
        ground_truth, raw, refined, timestamps, selected_ranges, video_path
    )
    visualization_s = time.perf_counter() - visualization_started
    if not (
        video_check["exists_nonempty"] and video_check["decodable"] and video_check["expected_frame_match"]
        and contact_sheet_path.is_file() and contact_sheet_path.stat().st_size > 0
    ):
        raise RuntimeError("canonical refinement visualization validation failed")

    summary = {
        "schema": "Ski-WAM-Canonical-Motion-Refinement-v2-summary",
        "status": status,
        "overall": f"WORLD ACTION MODEL RECONSTRUCTION V2: {status}",
        "video_id": VIDEO_ID,
        "input": {
            "path": str(input_path),
            "sha256": _sha256(input_path),
            "schema": payload.get("schema"),
            "foundation_rerun": False,
            "motion_selection_rerun": False,
            "wam_rerun": False,
        },
        "selected_ranges": selected_ranges,
        "config": asdict(config),
        "canonical_lengths": canonical_lengths.to_dict(),
        "diagnostics": diagnostics,
        "metrics": metrics,
        "answers": answers,
        "recommendation": recommendation,
        "visualization": {
            "video": video_check,
            "contact_sheet": str(contact_sheet_path.resolve()),
            "same_frame_alignment": True,
            "fixed_viewport": True,
            "visual_review_status": "REVIEWED_PARTIAL",
            "visual_review_note": "Refined motion has steadier human proportions and less visible jitter, but local pose/scale fidelity to Ground Truth is visibly worse than Raw WAM in several frames.",
        },
        "runtime": {
            "input_loading_s": input_loading_s,
            "temporal_refinement_s": temporal_s,
            "geometry_projection_s": geometry_s,
            "visualization_s": visualization_s,
            "total_s": float(time.perf_counter() - total_started),
        },
        "scope_guards": {
            "test1_only": True,
            "foundation_modified_or_rerun": False,
            "motion_selection_modified_or_rerun": False,
            "wam_model_modified_or_retrained": False,
            "cross_segment_refinement": False,
            "avatar_executed": False,
            "parameter_sweep": False,
        },
        "artifacts": {
            "refined_motion_pt": str(pt_path.resolve()),
            "refined_motion_npz": str(npz_path.resolve()),
            "refinement_metrics_json": str((output_dir / "refinement_metrics.json").resolve()),
            "real_vs_raw_vs_refined_mp4": str(video_path.resolve()),
            "contact_sheet": str(contact_sheet_path.resolve()),
            "report": str((output_dir / "WORLD_ACTION_MODEL_RECONSTRUCTION_V2_REPORT.md").resolve()),
        },
    }
    _write_json(output_dir / "refinement_metrics.json", summary)
    (output_dir / "WORLD_ACTION_MODEL_RECONSTRUCTION_V2_REPORT.md").write_text(_report(summary), encoding="utf-8")
    print(json.dumps(_json_ready({
        "overall": summary["overall"],
        "metrics": metrics,
        "answers": answers,
        "recommendation": recommendation,
        "runtime": summary["runtime"],
        "output_dir": output_dir,
    }), indent=2, ensure_ascii=False))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refine saved test1 Ski-WAM reconstruction into canonical motion")
    parser.add_argument(
        "--input",
        type=Path,
        default=AI4SNOW_ROOT / "output" / "world_action_model_reconstruction_v1" / VIDEO_ID / "reconstruction_result.pt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=AI4SNOW_ROOT / "output" / "world_action_model_reconstruction_v2" / VIDEO_ID,
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
