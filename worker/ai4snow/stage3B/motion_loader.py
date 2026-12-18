"""Load the model-independent Stage2B Pose3DSequence artifact."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


STAGE3B_ROOT = Path(__file__).resolve().parent
AI4SNOW_ROOT = STAGE3B_ROOT.parent
DEFAULT_POSE3D = AI4SNOW_ROOT / "stage2B/output/test1/pose3d/pose3d.npz"


@dataclass(slots=True)
class RawMotion:
    path: Path
    timestamps: np.ndarray
    source_frame_index: np.ndarray
    joints_3d: np.ndarray
    confidence: np.ndarray
    root_joint: np.ndarray
    body_scale: float
    model_name: str
    metadata: dict[str, Any]

    @property
    def fps(self) -> float:
        dt = np.diff(self.timestamps)
        return float(1.0 / np.median(dt))

    def validate(self) -> None:
        frames = len(self.timestamps)
        expected = {
            "source_frame_index": (frames,),
            "joints_3d": (frames, 17, 3),
            "confidence": (frames, 17),
            "root_joint": (frames, 3),
        }
        if frames < 2:
            raise ValueError("Pose3D input must contain at least two frames")
        for name, shape in expected.items():
            if np.asarray(getattr(self, name)).shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
        if not np.isfinite(self.timestamps).all() or np.any(np.diff(self.timestamps) <= 0.0):
            raise ValueError("timestamps must be finite and strictly increasing")
        if not np.isfinite(self.confidence).all():
            raise ValueError("confidence contains NaN or infinity")
        if not np.isfinite(self.body_scale) or self.body_scale <= 0.0:
            raise ValueError("body_scale must be positive")


def resolve_pose3d(requested: str | Path | None = None) -> Path:
    candidate = Path(requested).expanduser() if requested else DEFAULT_POSE3D
    search = [candidate]
    if not candidate.is_absolute():
        search.extend((Path.cwd() / candidate, AI4SNOW_ROOT / candidate))
    for item in search:
        resolved = item.resolve()
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(f"Stage2B Pose3D not found: {candidate}")


def infer_sample_name(path: Path) -> str:
    if path.parent.name == "pose3d" and path.parent.parent.name:
        return path.parent.parent.name
    return path.stem


def load_pose3d(path: str | Path) -> RawMotion:
    resolved = Path(path).expanduser().resolve()
    with np.load(resolved, allow_pickle=False) as payload:
        timestamp_key = "timestamps" if "timestamps" in payload else "timestamp"
        metadata = json.loads(str(payload["metadata_json"])) if "metadata_json" in payload else {}
        motion = RawMotion(
            path=resolved,
            timestamps=np.asarray(payload[timestamp_key], dtype=np.float64),
            source_frame_index=np.asarray(payload["source_frame_index"], dtype=np.int64),
            joints_3d=np.asarray(payload["joints_3d"], dtype=np.float32),
            confidence=np.asarray(payload["confidence"], dtype=np.float32),
            root_joint=np.asarray(payload["root_joint"], dtype=np.float32),
            body_scale=float(payload["body_scale"]),
            model_name=str(payload["model_name"]),
            metadata=metadata,
        )
    motion.validate()
    return motion


def infer_window_boundaries(frame_count: int, metadata: dict[str, Any]) -> list[int]:
    stride = int(metadata.get("stride", 0) or 0)
    window = int(metadata.get("window", 0) or 0)
    if stride <= 0 or window <= 0 or frame_count <= window:
        return []
    starts = [0]
    while starts[-1] + window < frame_count:
        starts.append(starts[-1] + stride)
    # Stage2B reports overlap entry points (81, 162, 243) for this sequence.
    return sorted({start for start in starts[1:] if 0 < start < frame_count})
