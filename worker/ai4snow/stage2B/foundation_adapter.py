"""Public Foundation API adapter; Foundation remains the only 2D source."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from experiments.motionbert_lite.adapter import (
    MotionBERTNormalization,
    coco17_to_h36m17,
    normalize_motionbert_wild,
    pack_coco17,
)


@dataclass(frozen=True, slots=True)
class PreparedFoundationSequence:
    timestamps: np.ndarray
    source_frame_index: np.ndarray
    coco17: np.ndarray
    h36m17_pixel: np.ndarray
    h36m17_normalized: np.ndarray
    normalization: MotionBERTNormalization
    tracking_found: np.ndarray
    median_dt: float
    max_dt_deviation: float


def _as_numpy(value: Any, dtype: np.dtype) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def prepare_foundation_result(result: Any) -> PreparedFoundationSequence:
    """Convert a public FoundationResult PoseSequence without new inference."""

    pose = result.pose_sequence
    xy = _as_numpy(pose.keypoints, np.float32)
    confidence = _as_numpy(pose.keypoint_confidence, np.float32)
    timestamps = _as_numpy(pose.timestamp, np.float64)
    source_frame_index = _as_numpy(pose.source_frame_index, np.int64)
    tracking_found = _as_numpy(pose.tracking_found, np.bool_)

    if xy.ndim != 3 or xy.shape[1:] != (17, 2):
        raise ValueError(f"Foundation keypoints must be [T,17,2], got {xy.shape}")
    if confidence.shape != xy.shape[:2]:
        raise ValueError("Foundation confidence shape does not match keypoints")
    if len(timestamps) != len(xy) or len(source_frame_index) != len(xy):
        raise ValueError("Foundation sequence fields have inconsistent lengths")
    if len(xy) < 2:
        raise ValueError("Foundation PoseSequence needs at least two frames")

    coco17 = pack_coco17(xy, confidence)
    coco17[~tracking_found] = 0.0
    h36m17_pixel = coco17_to_h36m17(coco17)
    normalized, normalization = normalize_motionbert_wild(h36m17_pixel)

    deltas = np.diff(timestamps)
    if np.any(deltas <= 0.0):
        raise ValueError("Foundation timestamps must be strictly increasing")
    median_dt = float(np.median(deltas))
    max_dt_deviation = float(np.max(np.abs(deltas - median_dt)))
    if max_dt_deviation > max(0.002, 0.1 * median_dt):
        raise ValueError(
            "MotionBERT requires uniformly sampled input; Foundation timestamp "
            f"deviation {max_dt_deviation:.6f}s exceeds tolerance"
        )

    return PreparedFoundationSequence(
        timestamps=timestamps,
        source_frame_index=source_frame_index,
        coco17=coco17,
        h36m17_pixel=h36m17_pixel,
        h36m17_normalized=normalized,
        normalization=normalization,
        tracking_found=tracking_found,
        median_dt=median_dt,
        max_dt_deviation=max_dt_deviation,
    )

