"""Fixed-camera sphere/cylinder-impostor renderer for Pose3DSequence."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from pose3d_sequence import Pose3DSequence


BONES = (
    (0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6),
    (0, 7), (7, 8), (8, 9), (9, 10), (8, 11), (11, 12),
    (12, 13), (8, 14), (14, 15), (15, 16),
)
LEFT = {4, 5, 6, 11, 12, 13}
RIGHT = {1, 2, 3, 14, 15, 16}


def _view_rotation(azimuth_degrees: float = 32.0, elevation_degrees: float = 10.0) -> np.ndarray:
    azimuth = np.deg2rad(azimuth_degrees)
    elevation = np.deg2rad(elevation_degrees)
    ry = np.array(
        [[np.cos(azimuth), 0, np.sin(azimuth)], [0, 1, 0], [-np.sin(azimuth), 0, np.cos(azimuth)]],
        dtype=np.float32,
    )
    rx = np.array(
        [[1, 0, 0], [0, np.cos(elevation), -np.sin(elevation)], [0, np.sin(elevation), np.cos(elevation)]],
        dtype=np.float32,
    )
    return rx @ ry


def _joint_color(index: int) -> tuple[int, int, int]:
    if index in LEFT:
        return (245, 155, 70)
    if index in RIGHT:
        return (80, 120, 245)
    return (100, 225, 170)


def render_pose3d_sequence(
    sequence: Pose3DSequence,
    output_path: str | Path,
    *,
    width: int = 720,
    height: int = 720,
) -> tuple[Path, float, float]:
    """Render only the public Pose3DSequence contract, never model tensors."""

    sequence.validate()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    dt = np.diff(sequence.timestamps)
    fps = float(1.0 / np.median(dt))
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer: {output}")

    rotation = _view_rotation()
    viewed = sequence.joints_3d @ rotation.T
    xy_all = viewed[..., :2]
    extent = float(np.max(np.abs(xy_all)))
    pixels_per_unit = 0.42 * min(width, height) / max(extent, 1e-5)
    center = np.array([width / 2.0, height * 0.53], dtype=np.float32)
    started = time.perf_counter()
    try:
        for frame_index, joints in enumerate(viewed):
            canvas = np.full((height, width, 3), (20, 24, 34), dtype=np.uint8)
            projected = np.empty((17, 2), dtype=np.int32)
            projected[:, 0] = np.round(center[0] + joints[:, 0] * pixels_per_unit).astype(int)
            projected[:, 1] = np.round(center[1] - joints[:, 1] * pixels_per_unit).astype(int)

            draw_items = []
            for first, second in BONES:
                depth = float((joints[first, 2] + joints[second, 2]) / 2.0)
                draw_items.append((depth, "bone", first, second))
            for joint in range(17):
                draw_items.append((float(joints[joint, 2]), "joint", joint, joint))
            draw_items.sort(key=lambda item: item[0])

            for _, kind, first, second in draw_items:
                if kind == "bone":
                    if min(sequence.confidence[frame_index, [first, second]]) <= 0.03:
                        continue
                    color_a = np.array(_joint_color(first), dtype=np.float32)
                    color_b = np.array(_joint_color(second), dtype=np.float32)
                    color = tuple(int(x) for x in ((color_a + color_b) / 2.0))
                    cv2.line(canvas, projected[first], projected[second], (8, 10, 16), 15, cv2.LINE_AA)
                    cv2.line(canvas, projected[first], projected[second], color, 10, cv2.LINE_AA)
                    highlight = tuple(min(255, component + 55) for component in color)
                    cv2.line(canvas, projected[first], projected[second], highlight, 3, cv2.LINE_AA)
                else:
                    if sequence.confidence[frame_index, first] <= 0.03:
                        continue
                    point = tuple(projected[first])
                    color = _joint_color(first)
                    cv2.circle(canvas, point, 11, (5, 7, 12), -1, cv2.LINE_AA)
                    cv2.circle(canvas, point, 8, color, -1, cv2.LINE_AA)
                    cv2.circle(canvas, (point[0] - 2, point[1] - 2), 3, (245, 250, 255), -1, cv2.LINE_AA)

            cv2.putText(canvas, "AI4Snow Stage2B | MotionBERT-Lite", (22, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (225, 232, 245), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"t={sequence.timestamps[frame_index]:.2f}s  frame={int(sequence.source_frame_index[frame_index])}", (22, height - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 172, 195), 1, cv2.LINE_AA)
            writer.write(canvas)
    finally:
        writer.release()
    elapsed = time.perf_counter() - started
    if not output.is_file() or output.stat().st_size <= 0:
        raise RuntimeError(f"renderer produced no video: {output}")
    return output, elapsed, fps

