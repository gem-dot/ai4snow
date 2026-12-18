"""Foundation PoseSequence loading, COCO17 adaptation, and segment choice."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch


VIDEO_SUFFIXES = (".MOV", ".mov", ".mp4", ".m4v")


@dataclass(frozen=True)
class Observations:
    path: Path
    video_path: Path
    width: int
    height: int
    analysis_width: int
    analysis_height: int
    timestamps: np.ndarray
    source_frame_index: np.ndarray
    coco_xy: np.ndarray
    h36m_xy: np.ndarray
    h36m_normalized: np.ndarray
    confidence: np.ndarray

    @property
    def fps(self) -> float:
        return float(1.0 / np.median(np.diff(self.timestamps)))


def _numpy(value: object) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()  # type: ignore[union-attr]
    return np.asarray(value)


def resolve_source_video(pose_path: Path, requested: Path | None) -> Path:
    if requested is not None:
        result = requested.expanduser().resolve()
        if not result.is_file():
            raise FileNotFoundError(result)
        return result
    stage2_dir = next((parent for parent in pose_path.parents if parent.name == "stage2A"), None)
    if stage2_dir is None:
        raise ValueError("cannot infer AI4Snow root from Foundation path; pass --video")
    clip_name = pose_path.parent.parent.name
    for suffix in VIDEO_SUFFIXES:
        candidate = stage2_dir.parent / "input" / f"{clip_name}{suffix}"
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"cannot infer source video for {clip_name}; pass --video")


def coco17_to_h36m17(keypoints: np.ndarray, confidence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    coco = np.asarray(keypoints, dtype=np.float32)
    conf = np.asarray(confidence, dtype=np.float32)
    h36m = np.zeros((len(coco), 17, 2), dtype=np.float32)
    hconf = np.zeros((len(coco), 17), dtype=np.float32)
    direct = {9: 0, 11: 5, 14: 6, 12: 7, 15: 8, 13: 9, 16: 10, 4: 11, 1: 12, 5: 13, 2: 14, 6: 15, 3: 16}
    for target, source in direct.items():
        h36m[:, target] = coco[:, source]
        hconf[:, target] = conf[:, source]
    shoulder_mid = 0.5 * (coco[:, 5] + coco[:, 6])
    hip_mid = 0.5 * (coco[:, 11] + coco[:, 12])
    h36m[:, 0] = hip_mid
    hconf[:, 0] = np.mean(conf[:, [11, 12]], axis=1)
    thorax = shoulder_mid + (coco[:, 0] - shoulder_mid) / 3.0
    thorax[:, 1] -= (np.mean(coco[:, [1, 2], 1], axis=1) - coco[:, 0, 1]) * (2.0 / 3.0)
    h36m[:, 8] = thorax
    hconf[:, 8] = np.mean(conf[:, [5, 6]], axis=1)
    spine = np.mean(coco[:, [5, 6, 11, 12]], axis=1)
    spine[:, 0] += 2.0 * (spine[:, 0] - 0.5 * (hip_mid[:, 0] + thorax[:, 0]))
    h36m[:, 7] = spine
    hconf[:, 7] = np.mean(hconf[:, [0, 8]], axis=1)
    head = np.empty((len(coco), 2), dtype=np.float32)
    head[:, 0] = np.mean(coco[:, 1:5, 0], axis=1)
    head[:, 1] = coco[:, 1, 1] + coco[:, 2, 1] - coco[:, 0, 1]
    h36m[:, 10] = head
    hconf[:, 10] = np.mean(conf[:, [1, 2, 3, 4]], axis=1)
    h36m[:, 9] -= (h36m[:, 9] - shoulder_mid) / 4.0
    return h36m, np.clip(hconf, 0.0, 1.0)


def load_foundation(path: Path, video: Path | None = None) -> Observations:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    # This is a trusted, local pipeline artifact; PoseSequence contains lists as well as tensors.
    payload = torch.load(resolved, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("Foundation PoseSequence must be a dictionary")
    timestamps = _numpy(payload.get("timestamp", payload.get("timestamps"))).astype(np.float64)
    source_frames = _numpy(payload["source_frame_index"]).astype(np.int64)
    raw_keypoints = _numpy(payload["keypoints"]).astype(np.float32)
    if raw_keypoints.shape == (len(timestamps), 17, 3):
        coco_xy = raw_keypoints[..., :2]
        confidence = raw_keypoints[..., 2]
    elif raw_keypoints.shape == (len(timestamps), 17, 2):
        coco_xy = raw_keypoints
        confidence = np.ones(raw_keypoints.shape[:2], dtype=np.float32)
    else:
        raise ValueError(f"unexpected Foundation keypoints shape: {raw_keypoints.shape}")
    extra_conf = payload.get("keypoint_confidence")
    if extra_conf is not None:
        extra = _numpy(extra_conf).astype(np.float32)
        if extra.shape == confidence.shape:
            confidence *= extra
        elif extra.shape == (len(timestamps),):
            confidence *= extra[:, None]
    video_path = resolve_source_video(resolved, video)
    capture = cv2.VideoCapture(str(video_path))
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    capture.release()
    if width <= 0 or height <= 0:
        raise RuntimeError(f"cannot read video dimensions: {video_path}")
    # Foundation's public PoseSequence currently stores coordinates after its
    # long-edge-1080 resize, but does not serialize that analysis resolution.
    # Reproduce the public resize rule locally and retain source dimensions
    # separately for video overlays.
    analysis_scale = min(1.0, 1080.0 / max(width, height))
    analysis_width = max(2, int(round(width * analysis_scale)))
    analysis_height = max(2, int(round(height * analysis_scale)))
    h36m, hconf = coco17_to_h36m17(coco_xy, confidence)
    normalized = h36m / float(analysis_width) * 2.0 - np.array([1.0, analysis_height / analysis_width], dtype=np.float32)
    return Observations(resolved, video_path, width, height, analysis_width, analysis_height,
                        timestamps, source_frames, coco_xy, h36m, normalized, hconf)


def select_window(observations: Observations, duration_sec: float = 4.0) -> tuple[int, int, dict[str, float | str]]:
    """Choose a robust, motion-rich central window without selecting a single-frame failure."""

    count = max(3, int(round(duration_sec * observations.fps)))
    total = len(observations.timestamps)
    if count >= total:
        return 0, total, {"mode": "automatic_full", "score": 0.0}
    start_min = max(0, int(round(0.18 * total)))
    start_max = min(total - count, int(round(0.72 * total)))
    candidates = range(start_min, start_max + 1, max(1, int(round(0.5 * observations.fps))))
    xy = observations.h36m_normalized
    conf = observations.confidence
    best = (float("-inf"), start_min, {})
    for start in candidates:
        end = start + count
        clip = xy[start:end]
        pelvis = clip[:, 0:1]
        torso = np.linalg.norm(clip[:, 8] - clip[:, 0], axis=-1)
        scale = max(float(np.median(torso)), 1e-3)
        relative = (clip - pelvis) / scale
        speed = np.linalg.norm(np.diff(relative, axis=0), axis=-1)
        robust_motion = float(np.median(speed))
        jump = float(np.percentile(speed, 99))
        shoulder_axis = clip[:, 14] - clip[:, 11]
        angle = np.unwrap(np.arctan2(shoulder_axis[:, 1], shoulder_axis[:, 0]))
        turn_change = float(np.percentile(angle, 90) - np.percentile(angle, 10))
        knee_curve = np.linalg.norm(clip[:, 2] - clip[:, 1], axis=-1) + np.linalg.norm(clip[:, 5] - clip[:, 4], axis=-1)
        knee_change = float(np.std(knee_curve) / scale)
        confidence = float(np.mean(conf[start:end, [0, 1, 2, 3, 4, 5, 6, 7, 8]]))
        # Shoulder-axis changes above ~2.5 rad in four seconds are usually the
        # monocular left/right ambiguity we explicitly want to avoid in the
        # first solver round, rather than a useful five-radian body turn.
        turn_reward = min(turn_change, 2.2)
        ambiguity_penalty = 0.10 * max(turn_change - 2.5, 0.0)
        outlier_penalty = 0.08 * max(jump - 0.25, 0.0)
        score = confidence * (robust_motion + 0.08 * turn_reward + 0.05 * knee_change) - 0.015 * jump - ambiguity_penalty - outlier_penalty
        detail = {"score": score, "robust_motion": robust_motion, "turn_change_rad": turn_change, "confidence": confidence}
        if score > best[0]:
            best = (score, start, detail)
    return best[1], best[1] + count, {"mode": "automatic_motion_rich_central", **best[2]}
