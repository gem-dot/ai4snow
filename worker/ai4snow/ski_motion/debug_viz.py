"""Videos for 2D reprojection evidence and before/after skeleton QA."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


BONES = ((0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8), (8, 9),
         (9, 10), (8, 11), (11, 12), (12, 13), (8, 14), (14, 15), (15, 16))


def normalized_to_pixels(points: np.ndarray, width: int, height: int) -> np.ndarray:
    result = np.empty_like(points)
    result[..., 0] = (points[..., 0] + 1.0) * width / 2.0
    result[..., 1] = (points[..., 1] + height / width) * width / 2.0
    return result


def _draw_skeleton(image: np.ndarray, points: np.ndarray, color: tuple[int, int, int], thickness: int = 2) -> None:
    xy = np.round(points).astype(int)
    for parent, child in BONES:
        cv2.line(image, tuple(xy[parent]), tuple(xy[child]), color, thickness, cv2.LINE_AA)
    for point in xy:
        cv2.circle(image, tuple(point), max(2, thickness + 1), color, -1, cv2.LINE_AA)


def render_reprojection_overlay(
    output: Path,
    *,
    video_path: Path,
    source_frames: np.ndarray,
    observed_pixels: np.ndarray,
    initial_normalized: np.ndarray,
    optimized_normalized: np.ndarray,
    fps: float,
    source_width: int,
    source_height: int,
    analysis_width: int,
    analysis_height: int,
) -> None:
    display_width = min(source_width, 1280)
    display_height = int(round(source_height * display_width / source_width))
    source_to_display = display_width / source_width
    analysis_to_display = np.array([source_width / analysis_width * source_to_display,
                                    source_height / analysis_height * source_to_display], dtype=np.float32)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (display_width, display_height))
    capture = cv2.VideoCapture(str(video_path))
    if not writer.isOpened() or not capture.isOpened():
        raise RuntimeError("cannot open reprojection video reader/writer")
    initial_pixels = normalized_to_pixels(initial_normalized, analysis_width, analysis_height)
    optimized_pixels = normalized_to_pixels(optimized_normalized, analysis_width, analysis_height)
    for index, source_frame in enumerate(source_frames):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(source_frame))
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"cannot read source video frame {source_frame}")
        frame = cv2.resize(frame, (display_width, display_height), interpolation=cv2.INTER_AREA)
        _draw_skeleton(frame, observed_pixels[index] * analysis_to_display, (60, 220, 60), 2)
        _draw_skeleton(frame, initial_pixels[index] * analysis_to_display, (50, 80, 235), 2)
        _draw_skeleton(frame, optimized_pixels[index] * analysis_to_display, (235, 210, 40), 2)
        cv2.putText(frame, "Foundation 2D", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 220, 60), 2, cv2.LINE_AA)
        cv2.putText(frame, "Before", (210, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 80, 235), 2, cv2.LINE_AA)
        cv2.putText(frame, "Optimized", (330, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 210, 40), 2, cv2.LINE_AA)
        writer.write(frame)
    capture.release()
    writer.release()


def _debug_projection(sequence: np.ndarray) -> np.ndarray:
    points = sequence.copy()
    x = points[..., 0] + 0.28 * points[..., 2]
    y = points[..., 1] - 0.10 * points[..., 2]
    return np.stack((x, y), axis=-1)


def render_solver_debug(output: Path, initial: np.ndarray, optimized: np.ndarray, fps: float) -> None:
    width, height = 1280, 720
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    before, after = _debug_projection(initial), _debug_projection(optimized)
    combined = np.concatenate((before, after), axis=0)
    extent = np.ptp(combined.reshape(-1, 2), axis=0)
    scale = min(480.0 / max(extent[0], 1e-5), 570.0 / max(extent[1], 1e-5))
    centers = [np.array([320.0, 380.0]), np.array([960.0, 380.0])]
    for frame_index in range(len(initial)):
        image = np.full((height, width, 3), 20, dtype=np.uint8)
        for points, center, color in ((before[frame_index], centers[0], (70, 100, 240)),
                                      (after[frame_index], centers[1], (235, 210, 40))):
            local = points - points[0]
            screen = np.stack((local[:, 0], -local[:, 1]), axis=-1) * scale + center
            _draw_skeleton(image, screen, color, 4)
        cv2.line(image, (640, 0), (640, height), (70, 70, 70), 2)
        cv2.putText(image, "BEFORE: Stage3A rotations", (120, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (70, 100, 240), 2)
        cv2.putText(image, "AFTER: ski-motion solver", (770, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 210, 40), 2)
        writer.write(image)
    writer.release()
