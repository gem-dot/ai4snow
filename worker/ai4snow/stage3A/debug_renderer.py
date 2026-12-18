"""Simple RAW/CLEAN skeleton renderer for Stage3A validation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from skeleton_definition import BONES


COLORS = {
    "left": (255, 170, 70),
    "right": (70, 130, 255),
    "center": (120, 230, 140),
}


def _bounds(sequences: list[np.ndarray], axes: tuple[int, int]) -> tuple[np.ndarray, float]:
    points = np.concatenate([sequence[..., list(axes)].reshape(-1, 2) for sequence in sequences], axis=0)
    center = 0.5 * (np.percentile(points, 2, axis=0) + np.percentile(points, 98, axis=0))
    extent = float(np.max(np.percentile(points, 98, axis=0) - np.percentile(points, 2, axis=0)))
    return center, max(extent, 0.5)


def _project(points: np.ndarray, center: np.ndarray, extent: float, box: tuple[int, int, int, int], axes: tuple[int, int]) -> np.ndarray:
    x, y, width, height = box
    selected = points[:, list(axes)]
    scale = 0.82 * min(width, height) / extent
    pixels = np.empty((len(points), 2), dtype=np.int32)
    pixels[:, 0] = np.rint(x + width / 2 + (selected[:, 0] - center[0]) * scale).astype(np.int32)
    pixels[:, 1] = np.rint(y + height / 2 - (selected[:, 1] - center[1]) * scale).astype(np.int32)
    return pixels


def _draw_skeleton(canvas: np.ndarray, pixels: np.ndarray, *, alpha: float = 1.0) -> None:
    layer = canvas.copy()
    for bone in BONES:
        cv2.line(layer, tuple(pixels[bone.parent]), tuple(pixels[bone.child]), COLORS[bone.side], 4, cv2.LINE_AA)
    for index, point in enumerate(pixels):
        color = (245, 245, 245) if index == 0 else (215, 215, 215)
        cv2.circle(layer, tuple(point), 5 if index else 7, color, -1, cv2.LINE_AA)
        cv2.circle(layer, tuple(point), 5 if index else 7, (45, 45, 45), 1, cv2.LINE_AA)
    cv2.addWeighted(layer, alpha, canvas, 1.0 - alpha, 0.0, canvas)


def render_debug_video(
    raw_joints: np.ndarray,
    clean_joints: np.ndarray,
    timestamps: np.ndarray,
    path: Path,
    *,
    fps: float,
) -> None:
    raw = np.asarray(raw_joints, dtype=np.float64)
    clean = np.asarray(clean_joints, dtype=np.float64)
    if raw.shape != clean.shape or raw.ndim != 3 or raw.shape[1:] != (17, 3):
        raise ValueError("raw_joints and clean_joints must share [T,17,3]")
    width, height = 960, 540
    front_center, front_extent = _bounds([raw, clean], (0, 1))
    top_center, top_extent = _bounds([clean], (0, 2))
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), max(float(fps), 1.0), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"could not open debug video writer: {path}")
    try:
        for frame in range(len(raw)):
            canvas = np.full((height, width, 3), 25, dtype=np.uint8)
            cv2.rectangle(canvas, (20, 60), (455, 515), (70, 70, 70), 1)
            cv2.rectangle(canvas, (475, 60), (940, 390), (70, 70, 70), 1)
            cv2.rectangle(canvas, (620, 400), (940, 515), (70, 70, 70), 1)
            raw_pixels = _project(raw[frame], front_center, front_extent, (20, 60, 435, 455), (0, 1))
            clean_pixels = _project(clean[frame], front_center, front_extent, (475, 60, 465, 330), (0, 1))
            top_pixels = _project(clean[frame], top_center, top_extent, (620, 400, 320, 115), (0, 2))
            _draw_skeleton(canvas, raw_pixels, alpha=0.75)
            _draw_skeleton(canvas, clean_pixels)
            _draw_skeleton(canvas, top_pixels)
            cv2.putText(canvas, "RAW Stage2A", (30, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (205, 205, 205), 2, cv2.LINE_AA)
            cv2.putText(canvas, "CLEAN fixed skeleton", (485, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (245, 245, 245), 2, cv2.LINE_AA)
            cv2.putText(canvas, "CLEAN top view", (625, 424), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"frame {frame:04d}   t={float(timestamps[frame]):6.2f}s",
                (475, 385),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (180, 180, 180),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(canvas, "L", (25, 535), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS["left"], 1, cv2.LINE_AA)
            cv2.putText(canvas, "R", (55, 535), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS["right"], 1, cv2.LINE_AA)
            writer.write(canvas)
    finally:
        writer.release()
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"debug render was not produced: {path}")
