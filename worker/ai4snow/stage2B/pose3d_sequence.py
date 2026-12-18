"""Model-independent Pose3DSequence contract for Stage2B."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(slots=True)
class Pose3DSequence:
    timestamps: np.ndarray
    source_frame_index: np.ndarray
    joints_3d: np.ndarray
    confidence: np.ndarray
    root_joint: np.ndarray
    body_scale: float
    model_name: str = "MotionBERT-Lite"
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        frame_count = len(self.timestamps)
        expected = {
            "source_frame_index": (frame_count,),
            "joints_3d": (frame_count, 17, 3),
            "confidence": (frame_count, 17),
            "root_joint": (frame_count, 3),
        }
        for name, shape in expected.items():
            value = np.asarray(getattr(self, name))
            if value.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {value.shape}")
            if not np.isfinite(value).all():
                raise ValueError(f"{name} contains NaN or infinity")
        if frame_count <= 0:
            raise ValueError("Pose3DSequence is empty")
        if not np.isfinite(self.body_scale) or self.body_scale <= 0.0:
            raise ValueError("body_scale must be finite and positive")

    def save_npz(self, path: str | Path) -> Path:
        self.validate()
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output,
            timestamp=np.asarray(self.timestamps, dtype=np.float64),
            timestamps=np.asarray(self.timestamps, dtype=np.float64),
            source_frame_index=np.asarray(self.source_frame_index, dtype=np.int64),
            joints_3d=np.asarray(self.joints_3d, dtype=np.float32),
            confidence=np.asarray(self.confidence, dtype=np.float32),
            root_joint=np.asarray(self.root_joint, dtype=np.float32),
            body_scale=np.asarray(self.body_scale, dtype=np.float32),
            model_name=np.asarray(self.model_name),
            metadata_json=np.asarray(json.dumps(self.metadata, ensure_ascii=False)),
        )
        return output

    @classmethod
    def load_npz(cls, path: str | Path) -> "Pose3DSequence":
        with np.load(Path(path), allow_pickle=False) as payload:
            timestamp_key = "timestamps" if "timestamps" in payload else "timestamp"
            sequence = cls(
                timestamps=payload[timestamp_key],
                source_frame_index=payload["source_frame_index"],
                joints_3d=payload["joints_3d"],
                confidence=payload["confidence"],
                root_joint=payload["root_joint"],
                body_scale=float(payload["body_scale"]),
                model_name=str(payload["model_name"]),
                metadata=json.loads(str(payload["metadata_json"])),
            )
        sequence.validate()
        return sequence
