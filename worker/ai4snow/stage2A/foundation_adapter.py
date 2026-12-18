"""Thin Stage2A boundary around the formal Foundation public API."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np


AI4SNOW_ROOT = Path(__file__).resolve().parents[1]
if str(AI4SNOW_ROOT) not in sys.path:
    sys.path.insert(0, str(AI4SNOW_ROOT))
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v"}


@dataclass(frozen=True)
class FoundationPoseInput:
    result: Any
    video_path: Path
    width: int
    height: int
    source_fps: float
    analysis_fps: float
    source_frame_index: np.ndarray
    analysis_frame_index: np.ndarray
    timestamps: np.ndarray
    bbox: np.ndarray
    tracking_found: np.ndarray
    keypoints: np.ndarray
    confidence: np.ndarray
    pose_quality: tuple[str, ...]
    pose_source: tuple[str, ...]

    @property
    def frame_count(self) -> int:
        return int(self.keypoints.shape[0])

    def quality_summary(self) -> dict[str, Any]:
        return {
            "tracking_found_frames": int(self.tracking_found.sum()),
            "tracking_lost_frames": int((~self.tracking_found).sum()),
            "pose_quality": dict(Counter(self.pose_quality)),
            "pose_source": dict(Counter(self.pose_source)),
            "confidence_min": float(self.confidence.min()),
            "confidence_mean": float(self.confidence.mean()),
            "confidence_max": float(self.confidence.max()),
        }


def _to_numpy(value: Any, dtype: np.dtype | type | None = None) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    result = np.asarray(value)
    return result.astype(dtype, copy=False) if dtype is not None else result


def resolve_video(requested: str | Path | None) -> tuple[Path, bool]:
    """Resolve requested video, falling back to the first supported input video."""

    if requested is not None:
        candidate = Path(requested).expanduser()
        if not candidate.is_absolute():
            candidate = AI4SNOW_ROOT / candidate
        candidate = candidate.resolve()
        if candidate.is_file():
            if candidate.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
                raise ValueError(f"Unsupported video extension: {candidate}")
            return candidate, False

    input_dir = AI4SNOW_ROOT / "input"
    videos = sorted(
        (
            path.resolve()
            for path in input_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
        ),
        key=lambda path: path.name.lower(),
    )
    if not videos:
        if requested is not None:
            raise FileNotFoundError(Path(requested))
        raise FileNotFoundError(f"No supported video in {input_dir}")
    return videos[0], True


def _read_video_size(video_path: Path) -> tuple[int, int, float]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    if width <= 0 or height <= 0 or fps <= 0:
        raise RuntimeError(f"Invalid video metadata: {video_path}")
    return width, height, fps


def run_foundation(
    video_path: Path,
    output_dir: Path,
    *,
    force: bool,
    max_analysis_frames: int = 0,
) -> FoundationPoseInput:
    """Call ``foundation.analyze_video`` and validate the returned PoseSequence."""

    from foundation import FoundationResult, analyze_video

    result: FoundationResult = analyze_video(
        video_path=video_path,
        output_dir=output_dir,
        max_analysis_frames=max_analysis_frames,
        force=force,
    )
    pose = result.pose_sequence
    width, height, metadata_fps = _read_video_size(video_path)
    source_frame_index = _to_numpy(pose.source_frame_index, np.int64)
    analysis_frame_index = _to_numpy(pose.analysis_frame_index, np.int64)
    timestamps = _to_numpy(pose.timestamp, np.float64)
    bbox = _to_numpy(pose.bbox, np.float32)
    tracking_found = _to_numpy(pose.tracking_found, bool)
    keypoints = _to_numpy(pose.keypoints, np.float32)
    confidence = np.clip(_to_numpy(pose.keypoint_confidence, np.float32), 0.0, 1.0)
    frame_count = len(source_frame_index)

    expected_shapes = {
        "analysis_frame_index": (frame_count,),
        "timestamps": (frame_count,),
        "bbox": (frame_count, 4),
        "tracking_found": (frame_count,),
        "keypoints": (frame_count, 17, 2),
        "confidence": (frame_count, 17),
    }
    actual = {
        "analysis_frame_index": analysis_frame_index.shape,
        "timestamps": timestamps.shape,
        "bbox": bbox.shape,
        "tracking_found": tracking_found.shape,
        "keypoints": keypoints.shape,
        "confidence": confidence.shape,
    }
    mismatches = {name: (actual[name], shape) for name, shape in expected_shapes.items() if actual[name] != shape}
    if mismatches:
        raise ValueError(f"Foundation PoseSequence shape mismatch: {mismatches}")
    if frame_count <= 0:
        raise ValueError("Foundation returned an empty PoseSequence")
    if not all(np.isfinite(array).all() for array in (timestamps, bbox, keypoints, confidence)):
        raise ValueError("Foundation PoseSequence contains NaN or infinity")
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("Foundation timestamps are not strictly increasing")

    return FoundationPoseInput(
        result=result,
        video_path=video_path,
        width=width,
        height=height,
        source_fps=float(result.source_fps or metadata_fps),
        analysis_fps=float(result.analysis_fps),
        source_frame_index=source_frame_index,
        analysis_frame_index=analysis_frame_index,
        timestamps=timestamps,
        bbox=bbox,
        tracking_found=tracking_found,
        keypoints=keypoints,
        confidence=confidence,
        pose_quality=tuple(map(str, pose.pose_quality)),
        pose_source=tuple(map(str, pose.pose_source)),
    )
