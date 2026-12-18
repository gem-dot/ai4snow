"""Validated loader for the shared Stage3A/Stage3B avatar-motion contract."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


JOINT_NAMES = (
    "pelvis", "spine", "chest", "neck", "head",
    "left_shoulder", "left_elbow", "left_wrist",
    "right_shoulder", "right_elbow", "right_wrist",
    "left_hip", "left_knee", "left_ankle",
    "right_hip", "right_knee", "right_ankle",
)


def _normalize_continuous(quaternions: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(quaternions, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError(f"{name} must have shape [T,4], got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms < 1e-8):
        raise ValueError(f"{name} contains a zero quaternion")
    result = values / norms
    for frame in range(1, len(result)):
        if float(np.dot(result[frame - 1], result[frame])) < 0.0:
            result[frame] *= -1.0
    return result.astype(np.float32)


def _nlerp(q0: np.ndarray, q1: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    second = q1.copy()
    flip = np.sum(q0 * second, axis=1) < 0.0
    second[flip] *= -1.0
    result = q0 * (1.0 - alpha[:, None]) + second * alpha[:, None]
    result /= np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-8)
    return result.astype(np.float32)


@dataclass(frozen=True, slots=True)
class MotionClip:
    source_path: Path
    timestamps: np.ndarray
    root_translation: np.ndarray
    root_rotation: np.ndarray
    rotations: dict[str, np.ndarray]
    skeleton: dict[str, object]
    model_source: str

    @property
    def frame_count(self) -> int:
        return len(self.timestamps)

    @property
    def duration(self) -> float:
        return float(self.timestamps[-1] - self.timestamps[0])

    @property
    def source_fps(self) -> float:
        return float((self.frame_count - 1) / self.duration)

    def sample(self, start_seconds: float, duration_seconds: float, fps: float) -> "MotionClip":
        if start_seconds < 0.0 or duration_seconds <= 0.0 or fps <= 0.0:
            raise ValueError("start_seconds must be non-negative; duration_seconds and fps must be positive")
        end = min(start_seconds + duration_seconds, self.duration)
        if start_seconds >= end:
            raise ValueError(f"requested segment starts outside the clip ({self.duration:.3f}s)")
        count = max(2, int(round((end - start_seconds) * fps)))
        target = start_seconds + np.arange(count, dtype=np.float64) / fps
        target = np.minimum(target, end)
        right = np.searchsorted(self.timestamps, target, side="right")
        right = np.clip(right, 1, self.frame_count - 1)
        left = right - 1
        span = np.maximum(self.timestamps[right] - self.timestamps[left], 1e-12)
        alpha = (target - self.timestamps[left]) / span
        translation = (
            self.root_translation[left] * (1.0 - alpha[:, None])
            + self.root_translation[right] * alpha[:, None]
        ).astype(np.float32)
        rotations = {
            name: _nlerp(values[left], values[right], alpha)
            for name, values in self.rotations.items()
        }
        return MotionClip(
            source_path=self.source_path,
            timestamps=(np.arange(count, dtype=np.float64) / fps),
            root_translation=translation,
            root_rotation=_nlerp(self.root_rotation[left], self.root_rotation[right], alpha),
            rotations=rotations,
            skeleton=self.skeleton,
            model_source=self.model_source,
        )


def load_motion(path: str | Path) -> MotionClip:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    with np.load(source, allow_pickle=False) as payload:
        required = {"timestamps", "root_translation", "root_rotation", "skeleton_definition", "quaternion_order"}
        required.update(f"{name}_rotation" for name in JOINT_NAMES)
        missing = sorted(required.difference(payload.files))
        if missing:
            raise ValueError(f"{source} is missing keys: {', '.join(missing)}")
        order = str(np.asarray(payload["quaternion_order"]).item()).lower()
        if order != "wxyz":
            raise ValueError(f"unsupported quaternion_order {order!r}; expected 'wxyz'")
        timestamps = np.asarray(payload["timestamps"], dtype=np.float64)
        if timestamps.ndim != 1 or len(timestamps) < 2 or not np.all(np.diff(timestamps) > 0.0):
            raise ValueError("timestamps must be a strictly increasing 1D array")
        translation = np.asarray(payload["root_translation"], dtype=np.float32)
        if translation.shape != (len(timestamps), 3) or not np.isfinite(translation).all():
            raise ValueError(f"root_translation must have shape [{len(timestamps)},3]")
        skeleton = json.loads(str(np.asarray(payload["skeleton_definition"]).item()))
        if skeleton.get("joint_names") != list(JOINT_NAMES):
            raise ValueError("skeleton joint_names do not match AI4SnowAvatarSkeleton-v1")
        rotations = {
            name: _normalize_continuous(payload[f"{name}_rotation"], f"{name}_rotation")
            for name in JOINT_NAMES
        }
        root = _normalize_continuous(payload["root_rotation"], "root_rotation")
        if any(len(values) != len(timestamps) for values in rotations.values()):
            raise ValueError("joint rotation frame count does not match timestamps")
        model_source = str(np.asarray(payload["model_source"]).item()) if "model_source" in payload.files else "unknown"
    return MotionClip(source, timestamps, translation, root, rotations, skeleton, model_source)


def validate_compatible(first: MotionClip, second: MotionClip) -> None:
    """Require one semantic contract, while deliberately ignoring source bone lengths."""

    keys = ("name", "joint_names", "parents", "coordinate_system", "quaternion_order")
    differences = [key for key in keys if first.skeleton.get(key) != second.skeleton.get(key)]
    if differences:
        raise ValueError(f"Stage3 inputs are not rig-compatible; mismatched: {', '.join(differences)}")

