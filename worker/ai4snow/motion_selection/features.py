"""Interpretable, robust features for one-second motion evidence windows."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SelectionConfig:
    target_fps: float = 30.0
    window_frames: int = 30
    stride_frames: int = 3
    segment_count: int = 3
    min_start_separation_frames: int = 45
    max_bad_ratio: float = 0.20
    min_good_ratio: float = 0.45
    min_mean_keypoint_confidence: float = 0.25
    min_identity_stability: float = 0.45
    robust_low_percentile: float = 10.0
    robust_high_percentile: float = 90.0
    motion_clip_percentile: float = 95.0
    acceleration_clip_percentile: float = 95.0
    diversity_weight: float = 0.25
    random_seed: int = 20260825
    baseline_min_relative_gain_percent: float = 10.0
    component_weights: dict[str, float] = field(default_factory=lambda: {
        "motion_magnitude": 0.30,
        "joint_change": 0.25,
        "torso_change": 0.15,
        "vertical_root_change": 0.10,
        "action_information": 0.10,
        "temporal_stability": 0.10,
    })

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CandidateWindow:
    start: int
    stop: int
    start_sec: float
    end_sec: float
    quality_gate_pass: bool
    quality_gate_reasons: list[str]
    quality_score: float
    raw: dict[str, float]
    normalized: dict[str, float]
    motion_value_score: float
    descriptor: np.ndarray
    selection_score: float | None = None
    diversity_score: float | None = None
    selection_rank: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "stop": self.stop,
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "quality_gate_pass": self.quality_gate_pass,
            "quality_gate_reasons": list(self.quality_gate_reasons),
            "quality_score": self.quality_score,
            "raw": dict(self.raw),
            "normalized": dict(self.normalized),
            "motion_value_score": self.motion_value_score,
            "descriptor": self.descriptor.tolist(),
            "selection_score": self.selection_score,
            "diversity_score": self.diversity_score,
            "selection_rank": self.selection_rank,
        }


def generate_window_starts(length: int, config: SelectionConfig) -> np.ndarray:
    if length < config.window_frames:
        return np.empty(0, dtype=np.int64)
    return np.arange(0, length - config.window_frames + 1, config.stride_frames, dtype=np.int64)


def robust_activity(values: np.ndarray, clip_limit: float) -> float:
    """Median/P75 activity after clipping; a single maximum cannot dominate."""
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if not len(array):
        return 0.0
    clipped = np.clip(array, 0.0, max(float(clip_limit), 1e-8))
    return float(0.6 * np.median(clipped) + 0.4 * np.percentile(clipped, 75))


def robust_range(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64)
    if not array.size:
        return 0.0
    return float(np.mean(np.percentile(array, 90, axis=0) - np.percentile(array, 10, axis=0)))


def quality_gate(
    bad_ratio: float,
    good_ratio: float,
    mean_confidence: float,
    identity_stability: float,
    config: SelectionConfig,
) -> tuple[bool, list[str]]:
    reasons = []
    if bad_ratio > config.max_bad_ratio:
        reasons.append(f"BAD ratio {bad_ratio:.3f} > {config.max_bad_ratio:.3f}")
    if good_ratio < config.min_good_ratio:
        reasons.append(f"GOOD ratio {good_ratio:.3f} < {config.min_good_ratio:.3f}")
    if mean_confidence < config.min_mean_keypoint_confidence:
        reasons.append(f"mean keypoint confidence {mean_confidence:.3f} < {config.min_mean_keypoint_confidence:.3f}")
    if identity_stability < config.min_identity_stability:
        reasons.append(f"identity stability {identity_stability:.3f} < {config.min_identity_stability:.3f}")
    return not reasons, reasons


def _nearest_indices(source_t: np.ndarray, target_t: np.ndarray) -> np.ndarray:
    right = np.searchsorted(source_t, target_t, side="left")
    right = np.clip(right, 0, len(source_t) - 1)
    left = np.clip(right - 1, 0, len(source_t) - 1)
    choose_left = np.abs(target_t - source_t[left]) <= np.abs(source_t[right] - target_t)
    return np.where(choose_left, left, right)


def _bbox_identity_stability(boxes: np.ndarray) -> tuple[float, float]:
    boxes = np.asarray(boxes, dtype=np.float64)
    center = 0.5 * (boxes[:, :2] + boxes[:, 2:])
    size = np.maximum(boxes[:, 2:] - boxes[:, :2], 1.0)
    diagonal = np.linalg.norm(size, axis=1)
    if len(boxes) < 2:
        return 1.0, 0.0
    center_jump = np.linalg.norm(np.diff(center, axis=0), axis=1)
    scale = np.maximum(0.5 * (diagonal[1:] + diagonal[:-1]), 1.0)
    normalized_jump = center_jump / scale
    p90 = float(np.percentile(normalized_jump, 90))
    stability = float(np.clip(1.0 - p90 / 0.35, 0.0, 1.0))
    return stability, p90


def _action_features(
    window_t: np.ndarray,
    wam_timestamp: np.ndarray,
    wam_probability: np.ndarray,
) -> tuple[float, float, float]:
    if not len(wam_timestamp):
        return 0.0, 0.0, 0.0
    mask = (wam_timestamp >= window_t[0] - 1e-8) & (wam_timestamp <= window_t[-1] + 1e-8)
    if not np.any(mask):
        return 0.0, 0.0, 0.0
    probability = np.asarray(wam_probability[mask], dtype=np.float64).mean(axis=1)
    probability = probability / np.maximum(probability.sum(axis=-1, keepdims=True), 1e-12)
    entropy = -(probability * np.log(np.maximum(probability, 1e-12))).sum(axis=-1) / np.log(probability.shape[-1])
    if len(probability) >= 3:
        smooth = np.stack([
            np.median(probability[max(0, index - 1):min(len(probability), index + 2)], axis=0)
            for index in range(len(probability))
        ])
    else:
        smooth = probability
    change = float(np.median(np.abs(np.diff(smooth, axis=0)).sum(axis=-1) / 2.0)) if len(smooth) > 1 else 0.0
    certainty = float(1.0 - np.mean(entropy))
    availability = float(np.mean(mask))
    return float(0.5 * certainty + 0.5 * change), certainty, availability


def _robust_normalize(values: np.ndarray, low_percentile: float, high_percentile: float) -> tuple[np.ndarray, dict[str, float]]:
    values = np.asarray(values, dtype=np.float64)
    low = float(np.percentile(values, low_percentile))
    high = float(np.percentile(values, high_percentile))
    if high - low < 1e-9:
        normalized = np.full_like(values, 0.5)
    else:
        normalized = np.clip((values - low) / (high - low), 0.0, 1.0)
    return normalized, {"p10": low, "p90": high}


def compute_candidates(
    states: np.ndarray,
    timestamps: np.ndarray,
    quality_mask: np.ndarray,
    pose_timestamps: np.ndarray,
    pose_boxes: np.ndarray,
    wam_timestamps: np.ndarray,
    wam_action_probability: np.ndarray,
    config: SelectionConfig,
) -> tuple[list[CandidateWindow], dict[str, Any]]:
    states = np.asarray(states, dtype=np.float32)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    quality_mask = np.asarray(quality_mask, dtype=np.int8)
    if states.shape != (len(timestamps), 131) or len(quality_mask) != len(states):
        raise ValueError("SkiState arrays are not aligned")
    if not np.isfinite(states).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError("SkiState contains non-finite values or non-monotonic timestamps")
    starts = generate_window_starts(len(states), config)
    pose_nearest = _nearest_indices(np.asarray(pose_timestamps), timestamps)
    aligned_boxes = np.asarray(pose_boxes, dtype=np.float32)[pose_nearest]
    joint_speed_all = np.linalg.norm(states[:, 51:85].reshape(len(states), 17, 2), axis=-1)
    acceleration_all = np.linalg.norm(states[:, 85:119].reshape(len(states), 17, 2), axis=-1)
    motion_cap = float(np.percentile(joint_speed_all, config.motion_clip_percentile))
    acceleration_cap = float(np.percentile(acceleration_all, config.acceleration_clip_percentile))
    candidates: list[CandidateWindow] = []
    for start in starts:
        stop = int(start + config.window_frames)
        window = states[start:stop]
        quality = quality_mask[start:stop]
        good_ratio = float(np.mean(quality == 2))
        bad_ratio = float(np.mean(quality == 0))
        confidence = float(np.median(np.clip(window[:, 34:51], 0.0, 1.0)))
        identity_stability, bbox_jump_p90 = _bbox_identity_stability(aligned_boxes[start:stop])
        gate_pass, gate_reasons = quality_gate(bad_ratio, good_ratio, confidence, identity_stability, config)
        quality_score = float(np.clip(
            0.30 * good_ratio
            + 0.25 * (1.0 - bad_ratio)
            + 0.25 * confidence
            + 0.20 * identity_stability,
            0.0,
            1.0,
        ))

        joint_speed = joint_speed_all[start:stop]
        root_speed = np.linalg.norm(window[:, 128:130], axis=-1)
        motion_magnitude = robust_activity(joint_speed, motion_cap) + 0.25 * robust_activity(root_speed, float(np.percentile(np.linalg.norm(states[:, 128:130], axis=-1), 95)))
        joint_change = robust_range(window[:, 119:123]) + 0.25 * float(np.mean(np.abs(window[-1, 119:123] - window[0, 119:123])))
        shoulder_angle = np.unwrap(np.arctan2(window[:, 125], window[:, 124]))
        pelvis_angle = np.unwrap(np.arctan2(window[:, 127], window[:, 126]))
        torso_change = robust_range(window[:, 123:124]) + 0.25 * robust_range(np.column_stack((shoulder_angle, pelvis_angle)))
        vertical_root_change = (
            robust_activity(np.abs(window[:, 129]), float(np.percentile(np.abs(states[:, 129]), 95)))
            + 0.5 * robust_range(np.cumsum(window[:, 129])[:, None] / config.target_fps)
            + 0.25 * robust_range(window[:, 130:131])
        )
        action_information, action_certainty, action_availability = _action_features(
            timestamps[start:stop], np.asarray(wam_timestamps), np.asarray(wam_action_probability)
        )
        acceleration = acceleration_all[start:stop]
        acceleration_outlier_fraction = float(np.mean(acceleration > acceleration_cap))
        temporal_stability = float(np.clip(
            0.55 * (1.0 - min(acceleration_outlier_fraction / 0.20, 1.0)) + 0.45 * identity_stability,
            0.0,
            1.0,
        ))
        raw = {
            "good_ratio": good_ratio,
            "bad_ratio": bad_ratio,
            "mean_keypoint_confidence": confidence,
            "identity_stability": identity_stability,
            "bbox_jump_p90_body_scales": bbox_jump_p90,
            "motion_magnitude": motion_magnitude,
            "joint_change": joint_change,
            "torso_change": torso_change,
            "vertical_root_change": vertical_root_change,
            "action_information": action_information,
            "action_certainty": action_certainty,
            "action_availability": action_availability,
            "temporal_stability": temporal_stability,
            "acceleration_outlier_fraction": acceleration_outlier_fraction,
        }
        descriptor = np.asarray([
            np.mean(window[:, 119]), np.mean(window[:, 120]), np.mean(window[:, 121]), np.mean(window[:, 122]),
            np.mean(window[:, 123]), np.mean(shoulder_angle), np.mean(pelvis_angle),
            np.mean(window[:, 128]), np.mean(window[:, 129]),
            motion_magnitude, joint_change, torso_change, vertical_root_change, action_information,
        ], dtype=np.float64)
        candidates.append(CandidateWindow(
            start=int(start), stop=stop,
            start_sec=float(timestamps[start]),
            end_sec=float(timestamps[start] + config.window_frames / config.target_fps),
            quality_gate_pass=gate_pass,
            quality_gate_reasons=gate_reasons,
            quality_score=quality_score,
            raw=raw,
            normalized={},
            motion_value_score=0.0,
            descriptor=descriptor,
        ))

    valid = [candidate for candidate in candidates if candidate.quality_gate_pass]
    if not valid:
        return candidates, {
            "normalization": {}, "candidate_count": len(candidates), "valid_candidate_count": 0,
            "motion_clip": motion_cap, "acceleration_clip": acceleration_cap,
        }
    normalization: dict[str, Any] = {}
    for field in config.component_weights:
        values = np.asarray([candidate.raw[field] for candidate in valid], dtype=np.float64)
        normalized, stats = _robust_normalize(values, config.robust_low_percentile, config.robust_high_percentile)
        normalization[field] = stats
        for candidate, value in zip(valid, normalized):
            candidate.normalized[field] = float(value)
    descriptor_matrix = np.stack([candidate.descriptor for candidate in valid])
    descriptor_median = np.median(descriptor_matrix, axis=0)
    descriptor_scale = np.maximum(1.4826 * np.median(np.abs(descriptor_matrix - descriptor_median), axis=0), 1e-3)
    for candidate in valid:
        candidate.descriptor = np.clip((candidate.descriptor - descriptor_median) / descriptor_scale, -5.0, 5.0)
        information = sum(config.component_weights[field] * candidate.normalized[field] for field in config.component_weights)
        candidate.motion_value_score = float(candidate.quality_score * information)
    return candidates, {
        "normalization": normalization,
        "candidate_count": len(candidates),
        "valid_candidate_count": len(valid),
        "valid_fraction": len(valid) / max(len(candidates), 1),
        "motion_clip": motion_cap,
        "acceleration_clip": acceleration_cap,
        "descriptor_median": descriptor_median.tolist(),
        "descriptor_scale": descriptor_scale.tolist(),
    }
