"""Debug-only fixed-skeleton renderer driven by retargeted rotations."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from skeleton_definition import EDGES


LEFT = {4, 5, 6, 11, 12, 13}
RIGHT = {1, 2, 3, 14, 15, 16}


def _view_rotation() -> np.ndarray:
    azimuth = np.deg2rad(32.0)
    elevation = np.deg2rad(10.0)
    ry = np.asarray(
        [[np.cos(azimuth), 0.0, np.sin(azimuth)], [0.0, 1.0, 0.0],
         [-np.sin(azimuth), 0.0, np.cos(azimuth)]], dtype=np.float32
    )
    rx = np.asarray(
        [[1.0, 0.0, 0.0], [0.0, np.cos(elevation), -np.sin(elevation)],
         [0.0, np.sin(elevation), np.cos(elevation)]], dtype=np.float32
    )
    return rx @ ry


def _color(index: int) -> tuple[int, int, int]:
    if index in LEFT:
        return (245, 155, 70)
    if index in RIGHT:
        return (80, 120, 245)
    return (100, 225, 170)


def render_retarget_debug(
    joints: np.ndarray,
    timestamps: np.ndarray,
    source_frame_index: np.ndarray,
    output_path: str | Path,
    *,
    width: int = 720,
    height: int = 720,
) -> tuple[Path, float, float]:
    xyz = np.asarray(joints, dtype=np.float32)
    if xyz.ndim != 3 or xyz.shape[1:] != (17, 3) or not np.isfinite(xyz).all():
        raise ValueError("debug joints must be finite [T,17,3]")
    fps = float(1.0 / np.median(np.diff(timestamps)))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer: {output}")

    viewed = xyz @ _view_rotation().T
    centered = viewed - np.median(viewed[:, 0:1], axis=0, keepdims=True)
    extent = float(np.percentile(np.abs(centered[..., :2]), 99.5))
    scale = 0.42 * min(width, height) / max(extent, 1e-5)
    center = np.asarray([width / 2.0, height * 0.53], dtype=np.float32)
    started = time.perf_counter()
    try:
        for frame, points in enumerate(centered):
            canvas = np.full((height, width, 3), (20, 24, 34), dtype=np.uint8)
            projected = np.empty((17, 2), dtype=np.int32)
            projected[:, 0] = np.round(center[0] + points[:, 0] * scale).astype(int)
            projected[:, 1] = np.round(center[1] - points[:, 1] * scale).astype(int)
            items = []
            for parent, child in EDGES:
                items.append(((points[parent, 2] + points[child, 2]) / 2.0, "bone", parent, child))
            for joint in range(17):
                items.append((points[joint, 2], "joint", joint, joint))
            for _, kind, first, second in sorted(items, key=lambda item: item[0]):
                if kind == "bone":
                    color = tuple(
                        int(value) for value in (np.asarray(_color(first)) + np.asarray(_color(second))) / 2.0
                    )
                    cv2.line(canvas, projected[first], projected[second], (8, 10, 16), 15, cv2.LINE_AA)
                    cv2.line(canvas, projected[first], projected[second], color, 9, cv2.LINE_AA)
                else:
                    cv2.circle(canvas, tuple(projected[first]), 9, (5, 7, 12), -1, cv2.LINE_AA)
                    cv2.circle(canvas, tuple(projected[first]), 6, _color(first), -1, cv2.LINE_AA)
            cv2.putText(canvas, "AI4Snow Stage3B | fixed skeleton + retarget rotations", (20, 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (225, 232, 245), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"t={timestamps[frame]:.2f}s  frame={int(source_frame_index[frame])}",
                        (20, height - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54,
                        (160, 172, 195), 1, cv2.LINE_AA)
            writer.write(canvas)
    finally:
        writer.release()
    elapsed = time.perf_counter() - started

    capture = cv2.VideoCapture(str(output))
    try:
        encoded_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if not output.is_file() or output.stat().st_size <= 0 or encoded_frames != len(xyz):
        raise RuntimeError(
            f"debug render verification failed: expected {len(xyz)} frames, got {encoded_frames}"
        )
    return output, elapsed, fps

