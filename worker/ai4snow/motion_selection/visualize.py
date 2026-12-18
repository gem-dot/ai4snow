"""Video and figure outputs for selected motion evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .features import CandidateWindow


COCO_EDGES = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
)
QUALITY_COLORS = {"GOOD": (60, 220, 80), "UNCERTAIN": (0, 190, 255), "BAD": (40, 40, 230)}


def _even(value: int) -> int:
    return max(2, int(value) - int(value) % 2)


def _writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"cannot create {path}")
    return writer


def _text(frame: np.ndarray, value: str, position: tuple[int, int], scale: float = 0.65, color: tuple[int, int, int] = (255, 255, 255), thickness: int = 2) -> None:
    cv2.putText(frame, value, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _draw_pose(frame: np.ndarray, keypoints: np.ndarray, color: tuple[int, int, int]) -> None:
    points = np.asarray(keypoints[:, :2], dtype=np.float32)
    confidence = np.asarray(keypoints[:, 2], dtype=np.float32)
    valid = np.isfinite(points).all(axis=1) & (confidence > 0.05)
    for left, right in COCO_EDGES:
        if valid[left] and valid[right]:
            cv2.line(frame, tuple(np.rint(points[left]).astype(int)), tuple(np.rint(points[right]).astype(int)), color, 3, cv2.LINE_AA)
    for index, point in enumerate(points):
        if valid[index]:
            cv2.circle(frame, tuple(np.rint(point).astype(int)), 4, color, -1, cv2.LINE_AA)


def _nearest_index(sorted_values: np.ndarray, value: int) -> int:
    right = int(np.searchsorted(sorted_values, value, side="left"))
    right = min(max(right, 0), len(sorted_values) - 1)
    left = max(right - 1, 0)
    return left if abs(value - int(sorted_values[left])) <= abs(int(sorted_values[right]) - value) else right


def extract_raw_segment(video_path: Path, output_path: Path, frame_start: int, frame_count: int) -> int:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_start)
    writer = _writer(output_path, fps, (_even(width), _even(height)))
    written = 0
    for _ in range(frame_count):
        ok, frame = capture.read()
        if not ok:
            break
        if frame.shape[1] != _even(width) or frame.shape[0] != _even(height):
            frame = cv2.resize(frame, (_even(width), _even(height)))
        writer.write(frame)
        written += 1
    writer.release()
    capture.release()
    if written != frame_count:
        raise RuntimeError(f"segment truncated: {written}/{frame_count} at {frame_start}")
    return written


def extract_annotated_segment(
    video_path: Path,
    output_path: Path,
    frame_start: int,
    frame_count: int,
    pose_payload: dict[str, Any],
) -> int:
    capture = cv2.VideoCapture(str(video_path))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = _even(int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = _even(int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_start)
    writer = _writer(output_path, fps, (width, height))
    source_indices = np.asarray(pose_payload["source_frame_index"], dtype=np.int64)
    boxes = np.asarray(pose_payload["boxes_xyxy"], dtype=np.float32)
    keypoints = np.asarray(pose_payload["keypoints"], dtype=np.float32)
    quality = [str(value).upper() for value in pose_payload["pose_quality"]]
    tracking = np.asarray(pose_payload["tracking_found"], dtype=bool)
    written = 0
    for offset in range(frame_count):
        ok, frame = capture.read()
        if not ok:
            break
        if frame.shape[1] != width or frame.shape[0] != height:
            frame = cv2.resize(frame, (width, height))
        index = _nearest_index(source_indices, frame_start + offset)
        label = quality[index] if tracking[index] else "BAD"
        color = QUALITY_COLORS.get(label, QUALITY_COLORS["BAD"])
        box = np.rint(boxes[index]).astype(int)
        cv2.rectangle(frame, tuple(box[:2]), tuple(box[2:]), color, 3)
        _draw_pose(frame, keypoints[index], color)
        _text(frame, f"Pose quality: {label}", (18, 34), 0.75, color, 2)
        writer.write(frame)
        written += 1
    writer.release()
    capture.release()
    if written != frame_count:
        raise RuntimeError(f"annotated segment truncated: {written}/{frame_count}")
    return written


def combine_labeled_segments(
    segment_paths: list[Path],
    windows: list[dict[str, Any]],
    output_path: Path,
) -> int:
    if not segment_paths:
        raise ValueError("no segments")
    first = cv2.VideoCapture(str(segment_paths[0]))
    fps = float(first.get(cv2.CAP_PROP_FPS))
    width = int(first.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(first.get(cv2.CAP_PROP_FRAME_HEIGHT))
    first.release()
    writer = _writer(output_path, fps, (width, height))
    card_frames = max(1, int(round(0.20 * fps)))
    written = 0
    for index, (path, window) in enumerate(zip(segment_paths, windows), start=1):
        card = np.zeros((height, width, 3), dtype=np.uint8)
        _text(card, f"Segment {index}", (max(20, width // 12), height // 2 - 20), 1.2, (255, 255, 255), 3)
        _text(card, f"{window['start_sec']:.2f}-{window['end_sec']:.2f} s", (max(20, width // 12), height // 2 + 35), 0.9, (80, 220, 255), 2)
        for _ in range(card_frames):
            writer.write(card)
            written += 1
        capture = cv2.VideoCapture(str(path))
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            _text(frame, f"Segment {index}  {window['start_sec']:.2f}-{window['end_sec']:.2f}s", (18, 34), 0.75, (255, 255, 255), 2)
            writer.write(frame)
            written += 1
        capture.release()
    writer.release()
    return written


def _letterbox(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    source_h, source_w = frame.shape[:2]
    scale = min(width / source_w, height / source_h)
    resized = cv2.resize(frame, (_even(round(source_w * scale)), _even(round(source_h * scale))), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    y = (height - resized.shape[0]) // 2
    x = (width - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


def selected_vs_random_video(
    selected_paths: list[Path],
    random_paths: list[Path],
    selected_windows: list[dict[str, Any]],
    random_windows: list[dict[str, Any]],
    output_path: Path,
) -> int:
    if len(selected_paths) != len(random_paths) or not selected_paths:
        raise ValueError("selected/random sets must have equal nonzero length")
    probe = cv2.VideoCapture(str(selected_paths[0]))
    fps = float(probe.get(cv2.CAP_PROP_FPS))
    probe.release()
    panel_w, panel_h, footer_h = 640, 720, 90
    writer = _writer(output_path, fps, (panel_w * 2, panel_h + footer_h))
    written = 0
    for rank, (selected_path, random_path) in enumerate(zip(selected_paths, random_paths), start=1):
        left = cv2.VideoCapture(str(selected_path))
        right = cv2.VideoCapture(str(random_path))
        while True:
            ok_left, frame_left = left.read()
            ok_right, frame_right = right.read()
            if not ok_left or not ok_right:
                break
            canvas = np.zeros((panel_h + footer_h, panel_w * 2, 3), dtype=np.uint8)
            canvas[:panel_h, :panel_w] = _letterbox(frame_left, panel_w, panel_h)
            canvas[:panel_h, panel_w:] = _letterbox(frame_right, panel_w, panel_h)
            _text(canvas, "SELECTED", (18, 34), 0.85, (80, 230, 120), 2)
            _text(canvas, "RANDOM (same quality-gated pool)", (panel_w + 18, 34), 0.72, (80, 190, 255), 2)
            selected = selected_windows[rank - 1]
            random = random_windows[rank - 1]
            _text(canvas, f"Pair {rank} | Selected {selected['start_sec']:.2f}-{selected['end_sec']:.2f}s | Random {random['start_sec']:.2f}-{random['end_sec']:.2f}s", (18, panel_h + 38), 0.62, (255, 255, 255), 2)
            _text(canvas, "No speed change, no interpolation", (18, panel_h + 72), 0.55, (190, 190, 190), 1)
            writer.write(canvas)
            written += 1
        left.release()
        right.release()
    writer.release()
    return written


def plot_motion_timeline(
    candidates: list[CandidateWindow],
    selected: list[CandidateWindow],
    output_path: Path,
) -> None:
    times = np.asarray([0.5 * (candidate.start_sec + candidate.end_sec) for candidate in candidates])
    score = np.asarray([candidate.motion_value_score if candidate.quality_gate_pass else np.nan for candidate in candidates])
    quality = np.asarray([candidate.quality_score for candidate in candidates])
    motion = np.asarray([candidate.normalized.get("motion_magnitude", np.nan) for candidate in candidates])
    joint = np.asarray([candidate.normalized.get("joint_change", np.nan) for candidate in candidates])
    torso = np.asarray([candidate.normalized.get("torso_change", np.nan) for candidate in candidates])
    figure, axes = plt.subplots(3, 1, figsize=(15, 9), sharex=True, constrained_layout=True)
    axes[0].plot(times, score, color="#0f766e", label="MotionValueScore")
    axes[0].plot(times, quality, color="#2563eb", alpha=0.75, label="quality score")
    axes[0].legend(loc="upper right")
    axes[0].set_ylabel("Score")
    axes[1].plot(times, motion, label="robust pose/root velocity", color="#dc2626")
    axes[1].plot(times, joint, label="knee/hip change", color="#7c3aed")
    axes[1].plot(times, torso, label="torso/axis change", color="#f59e0b")
    axes[1].legend(loc="upper right", ncol=3)
    axes[1].set_ylabel("Normalized feature")
    gate = np.asarray([candidate.quality_gate_pass for candidate in candidates], dtype=float)
    axes[2].step(times, gate, where="mid", color="#16a34a")
    axes[2].set_yticks((0, 1), ("REJECTED", "QUALITY PASS"))
    axes[2].set_ylim(-0.2, 1.2)
    axes[2].set_ylabel("Hard gate")
    axes[2].set_xlabel("Full valid video time (s)")
    for rank, window in enumerate(selected, start=1):
        for axis in axes:
            axis.axvspan(window.start_sec, window.end_sec, color="#14b8a6", alpha=0.20)
            axis.text(window.start_sec, axis.get_ylim()[1], f"S{rank}", va="top", fontsize=9)
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.suptitle("Deterministic high-value motion evidence selection")
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def selected_contact_sheet(
    video_path: Path,
    segment_specs: list[dict[str, Any]],
    output_path: Path,
) -> None:
    rows = []
    for rank, spec in enumerate(segment_specs, start=1):
        capture = cv2.VideoCapture(str(video_path))
        indices = np.linspace(spec["frame_start"], spec["frame_end_exclusive"] - 1, 4, dtype=int)
        thumbs = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if not ok:
                continue
            width = 320
            height = _even(round(frame.shape[0] * width / frame.shape[1]))
            thumb = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            _text(thumb, f"S{rank} {index}", (8, 24), 0.58, (255, 255, 255), 2)
            thumbs.append(thumb)
        capture.release()
        if len(thumbs) != 4:
            raise RuntimeError(f"contact sheet could not read all frames for segment {rank}")
        max_height = max(thumb.shape[0] for thumb in thumbs)
        padded = []
        for thumb in thumbs:
            canvas = np.zeros((max_height, 320, 3), dtype=np.uint8)
            canvas[:thumb.shape[0]] = thumb
            padded.append(canvas)
        rows.append(np.hstack(padded))
    sheet = np.vstack(rows)
    if not cv2.imwrite(str(output_path), sheet):
        raise RuntimeError(f"cannot write {output_path}")


def video_contact_sheet(video_path: Path, output_path: Path, samples: int = 12) -> None:
    capture = cv2.VideoCapture(str(video_path))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, max(frames - 1, 0), samples, dtype=int)
    thumbs = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            continue
        width = 320
        height = _even(round(frame.shape[0] * width / frame.shape[1]))
        thumb = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        _text(thumb, f"frame {index}", (8, 24), 0.55, (255, 255, 255), 2)
        thumbs.append(thumb)
    capture.release()
    if not thumbs:
        raise RuntimeError(f"no frames in {video_path}")
    max_height = max(thumb.shape[0] for thumb in thumbs)
    padded = []
    for thumb in thumbs:
        canvas = np.zeros((max_height, 320, 3), dtype=np.uint8)
        canvas[:thumb.shape[0]] = thumb
        padded.append(canvas)
    rows = []
    for start in range(0, len(padded), 3):
        row = padded[start:start + 3]
        while len(row) < 3:
            row.append(np.zeros_like(padded[0]))
        rows.append(np.hstack(row))
    if not cv2.imwrite(str(output_path), np.vstack(rows)):
        raise RuntimeError(f"cannot write {output_path}")


def inspect_video(path: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    opened = capture.isOpened()
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0
    fps = float(capture.get(cv2.CAP_PROP_FPS)) if opened else 0.0
    checks = []
    if frames > 0:
        for index in (0, frames // 2, frames - 1):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            checks.append(bool(ok and frame is not None and frame.size))
    capture.release()
    return {
        "path": str(path.resolve()),
        "exists_nonempty": bool(path.is_file() and path.stat().st_size > 0),
        "decodable": bool(opened and frames > 0 and all(checks)),
        "frame_count": frames,
        "fps": fps,
        "duration_s": frames / fps if fps > 0 else None,
    }
