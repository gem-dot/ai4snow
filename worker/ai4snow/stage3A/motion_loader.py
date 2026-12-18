"""Strict loader and baseline audit for Stage2A Pose3DSequence archives."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Pose3DSequence:
    path: Path
    timestamps: np.ndarray
    source_frame_index: np.ndarray
    joints_3d: np.ndarray
    confidence: np.ndarray
    root_joint_index: int
    root_joint_name: str
    body_scale: float
    model_source: str
    coordinate_system: str

    @property
    def frame_count(self) -> int:
        return int(len(self.timestamps))

    @property
    def fps(self) -> float:
        dt = np.diff(self.timestamps)
        return float(1.0 / np.median(dt)) if dt.size else 0.0


def _scalar(data: Any, default: Any) -> Any:
    return data.item() if data is not None and np.asarray(data).ndim == 0 else default


def load_pose3d(path: str | Path) -> Pose3DSequence:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Pose3D archive not found: {resolved}")
    with np.load(resolved, allow_pickle=False) as archive:
        timestamp_key = "timestamps" if "timestamps" in archive else "timestamp"
        required = {timestamp_key, "source_frame_index", "joints_3d", "confidence"}
        missing = sorted(required.difference(archive.files))
        if missing:
            raise ValueError(f"Pose3D archive missing fields: {missing}")
        timestamps = np.asarray(archive[timestamp_key], dtype=np.float64)
        frame_index = np.asarray(archive["source_frame_index"], dtype=np.int64)
        joints = np.asarray(archive["joints_3d"], dtype=np.float64)
        confidence = np.asarray(archive["confidence"], dtype=np.float64)
        root_index = int(_scalar(archive.get("root_joint_index"), 0))
        root_name = str(_scalar(archive.get("root_joint_name"), "pelvis"))
        body_scale = float(_scalar(archive.get("body_scale"), 1.0))
        model = str(_scalar(archive.get("model_name"), "MotionAGFormer-XS"))
        coordinate = str(_scalar(archive.get("coordinate_system"), "unknown"))

    if timestamps.ndim != 1 or frame_index.shape != timestamps.shape:
        raise ValueError("timestamps and source_frame_index must both be [T]")
    if joints.shape != (len(timestamps), 17, 3):
        raise ValueError(f"joints_3d must be [T,17,3], got {joints.shape}")
    if confidence.shape != (len(timestamps), 17):
        raise ValueError(f"confidence must be [T,17], got {confidence.shape}")
    if len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0.0):
        raise ValueError("timestamps must be strictly increasing")
    if root_index != 0 or root_name != "pelvis":
        raise ValueError(f"Stage3A requires pelvis root at index 0, got {root_name}@{root_index}")
    if not np.isfinite(body_scale) or body_scale <= 0.0:
        raise ValueError(f"invalid body_scale: {body_scale}")
    return Pose3DSequence(
        path=resolved,
        timestamps=timestamps,
        source_frame_index=frame_index,
        joints_3d=joints,
        confidence=np.clip(confidence, 0.0, 1.0),
        root_joint_index=root_index,
        root_joint_name=root_name,
        body_scale=body_scale,
        model_source=model,
        coordinate_system=coordinate,
    )
