"""Render 2D human annotations from an existing Foundation result only."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..api import FoundationResult


COCO17_SKELETON = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)
KEYPOINT_CONFIDENCE_THRESHOLD = 0.32


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps > 0.0 else 0.0


@dataclass(frozen=True, slots=True)
class AnnotationRenderResult:
    path: Path
    runtime_s: float
    frame_count: int
    fps: float
    width: int
    height: int
    duration_s: float


def probe_video(path: str | Path) -> VideoMetadata:
    """Read video container metadata without running any model."""

    resolved = Path(path).expanduser().resolve()
    cap = cv2.VideoCapture(str(resolved))
    if not cap.isOpened():
        raise RuntimeError(f'无法打开视频: {resolved}')
    try:
        metadata = VideoMetadata(
            fps=float(cap.get(cv2.CAP_PROP_FPS)),
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        cap.release()
    if metadata.fps <= 0.0 or metadata.frame_count <= 0:
        raise RuntimeError(f'视频元数据无效: {resolved}')
    if metadata.width <= 0 or metadata.height <= 0:
        raise RuntimeError(f'视频尺寸无效: {resolved}')
    return metadata


def _to_numpy(value: Any, dtype=None) -> np.ndarray:
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _validate_pose_sequence(result: FoundationResult) -> tuple[np.ndarray, ...]:
    pose = result.pose_sequence
    source_indices = _to_numpy(pose.source_frame_index, np.int64)
    boxes = _to_numpy(pose.bbox, np.float32)
    tracking_found = _to_numpy(pose.tracking_found, np.bool_)
    keypoints = _to_numpy(pose.keypoints, np.float32)
    confidence = _to_numpy(pose.keypoint_confidence, np.float32)
    frame_count = len(source_indices)
    expected_shapes = {
        'source_frame_index': (frame_count,),
        'bbox': (frame_count, 4),
        'tracking_found': (frame_count,),
        'keypoints': (frame_count, 17, 2),
        'keypoint_confidence': (frame_count, 17),
    }
    actual = {
        'source_frame_index': source_indices.shape,
        'bbox': boxes.shape,
        'tracking_found': tracking_found.shape,
        'keypoints': keypoints.shape,
        'keypoint_confidence': confidence.shape,
    }
    mismatched = [
        f'{name}: expected={expected_shapes[name]}, actual={shape}'
        for name, shape in actual.items()
        if shape != expected_shapes[name]
    ]
    if mismatched:
        raise ValueError('Foundation PoseSequence 形状无效: ' + '; '.join(mismatched))
    if frame_count <= 0 or np.any(np.diff(source_indices) <= 0):
        raise ValueError('Foundation source_frame_index 必须严格递增且非空')
    if not np.isfinite(boxes).all() or not np.isfinite(keypoints).all():
        raise ValueError('Foundation PoseSequence 包含非有限坐标')
    if not np.isfinite(confidence).all():
        raise ValueError('Foundation PoseSequence 包含非有限置信度')
    return source_indices, boxes, tracking_found, keypoints, confidence


def _nearest_pose_index(source_indices: np.ndarray, frame_index: int) -> int:
    insertion = int(np.searchsorted(source_indices, frame_index, side='left'))
    if insertion <= 0:
        return 0
    if insertion >= len(source_indices):
        return len(source_indices) - 1
    before = insertion - 1
    return insertion if source_indices[insertion] - frame_index < frame_index - source_indices[before] else before


def _draw_label(frame: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.48, min(frame.shape[:2]) / 1500.0)
    thickness = max(1, int(round(font_scale * 2.0)))
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = origin
    cv2.rectangle(
        frame,
        (x, max(0, y - text_height - baseline - 8)),
        (min(frame.shape[1] - 1, x + text_width + 12), y + 4),
        (18, 24, 38),
        -1,
    )
    cv2.putText(frame, text, (x + 6, y - 3), font, font_scale, color, thickness, cv2.LINE_AA)


def _draw_annotation(
    frame: np.ndarray,
    box: np.ndarray,
    keypoints: np.ndarray,
    confidence: np.ndarray,
    tracked: bool,
    pose_quality: str,
    pose_source: str,
    exact_source_frame: bool,
) -> np.ndarray:
    output = frame.copy()
    height, width = output.shape[:2]
    box = box.copy()
    box[[0, 2]] = np.clip(box[[0, 2]], 0, width - 1)
    box[[1, 3]] = np.clip(box[[1, 3]], 0, height - 1)
    keypoints = keypoints.copy()
    keypoints[:, 0] = np.clip(keypoints[:, 0], 0, width - 1)
    keypoints[:, 1] = np.clip(keypoints[:, 1], 0, height - 1)

    box_color = (70, 220, 120) if tracked else (70, 70, 245)
    scale = max(float(box[2] - box[0]), float(box[3] - box[1]), 1.0)
    line_width = max(2, int(round(scale / 170.0)))
    joint_radius = max(3, int(round(scale / 115.0)))
    visible = confidence >= KEYPOINT_CONFIDENCE_THRESHOLD

    for start, end in COCO17_SKELETON:
        if visible[start] and visible[end]:
            p1 = tuple(np.round(keypoints[start]).astype(int))
            p2 = tuple(np.round(keypoints[end]).astype(int))
            cv2.line(output, p1, p2, (60, 245, 255), line_width + 2, cv2.LINE_AA)
            cv2.line(output, p1, p2, (70, 215, 90), line_width, cv2.LINE_AA)
    for index, point in enumerate(keypoints):
        if visible[index]:
            center = tuple(np.round(point).astype(int))
            cv2.circle(output, center, joint_radius + 2, (40, 60, 20), -1, cv2.LINE_AA)
            cv2.circle(output, center, joint_radius, (40, 225, 245), -1, cv2.LINE_AA)

    top_left = tuple(np.round(box[:2]).astype(int))
    bottom_right = tuple(np.round(box[2:]).astype(int))
    cv2.rectangle(output, top_left, bottom_right, box_color, line_width, cv2.LINE_AA)
    track_label = 'TRACKED' if tracked else 'LOST'
    sample_label = 'FOUNDATION FRAME' if exact_source_frame else 'NEAREST FOUNDATION FRAME'
    _draw_label(output, f'TRACK: {track_label}  POSE: {pose_quality}', (12, 34), box_color)
    _draw_label(output, f'SOURCE: {pose_source}  {sample_label}', (12, 68), (225, 235, 245))
    return output


def render_human_annotation(
    result: FoundationResult,
    output_path: str | Path,
) -> AnnotationRenderResult:
    """Render bbox, COCO17 pose, and tracking state without model inference."""

    started_at = time.perf_counter()
    output_path = Path(output_path).expanduser().resolve()
    source_metadata = probe_video(result.video_path)
    foundation_metadata = probe_video(result.overlay_path)
    source_indices, boxes, tracking_found, keypoints, confidence = _validate_pose_sequence(result)
    pose_quality = tuple(str(value) for value in result.pose_sequence.pose_quality)
    pose_source = tuple(str(value) for value in result.pose_sequence.pose_source)
    if len(pose_quality) != len(source_indices) or len(pose_source) != len(source_indices):
        raise ValueError('Foundation pose_quality/pose_source 长度不一致')

    scale_x = source_metadata.width / foundation_metadata.width
    scale_y = source_metadata.height / foundation_metadata.height
    boxes = boxes * np.asarray([scale_x, scale_y, scale_x, scale_y], dtype=np.float32)
    keypoints = keypoints * np.asarray([scale_x, scale_y], dtype=np.float32)

    cap = cv2.VideoCapture(str(result.video_path))
    if not cap.isOpened():
        raise RuntimeError(f'无法打开视频: {result.video_path}')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*'mp4v'),
        source_metadata.fps,
        (source_metadata.width, source_metadata.height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f'无法初始化标注视频: {output_path}')

    written = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            pose_index = _nearest_pose_index(source_indices, written)
            annotated = _draw_annotation(
                frame,
                boxes[pose_index],
                keypoints[pose_index],
                confidence[pose_index],
                bool(tracking_found[pose_index]),
                pose_quality[pose_index],
                pose_source[pose_index],
                exact_source_frame=int(source_indices[pose_index]) == written,
            )
            writer.write(annotated)
            written += 1
    finally:
        cap.release()
        writer.release()

    if written <= 0 or not output_path.is_file() or output_path.stat().st_size <= 0:
        raise RuntimeError(f'标注视频生成失败: {output_path}')
    decoded = probe_video(output_path)
    if decoded.frame_count != written:
        raise RuntimeError(f'标注视频帧数异常: written={written}, decoded={decoded.frame_count}')
    if abs(decoded.fps - source_metadata.fps) > max(0.01, source_metadata.fps * 1e-3):
        raise RuntimeError(f'标注视频 FPS 异常: source={source_metadata.fps}, output={decoded.fps}')
    if (decoded.width, decoded.height) != (source_metadata.width, source_metadata.height):
        raise RuntimeError(
            '标注视频尺寸异常: '
            f'source={source_metadata.width}x{source_metadata.height}, '
            f'output={decoded.width}x{decoded.height}'
        )
    return AnnotationRenderResult(
        path=output_path,
        runtime_s=float(time.perf_counter() - started_at),
        frame_count=decoded.frame_count,
        fps=decoded.fps,
        width=decoded.width,
        height=decoded.height,
        duration_s=decoded.duration_s,
    )
