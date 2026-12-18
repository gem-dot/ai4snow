"""Round2 synchronized RGB overlay, skeleton-only, and before/after videos."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from debug_viz import BONES, _draw_skeleton, normalized_to_pixels


def render_original_overlay(
    output: Path, *, video_path: Path, source_frames: np.ndarray, observed_analysis_pixels: np.ndarray,
    projected_normalized: np.ndarray, fps: float, source_width: int, source_height: int,
    analysis_width: int, analysis_height: int,
) -> None:
    width = min(source_width, 1280)
    height = int(round(source_height * width / source_width))
    analysis_to_display = np.array([width / analysis_width, height / analysis_height], dtype=np.float32)
    projected_pixels = normalized_to_pixels(projected_normalized, analysis_width, analysis_height)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened() or not writer.isOpened():
        raise RuntimeError("cannot open Round2 overlay reader/writer")
    for index, source_frame in enumerate(source_frames):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(source_frame))
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"cannot read source frame {source_frame}")
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        _draw_skeleton(frame, observed_analysis_pixels[index] * analysis_to_display, (60, 220, 60), 3)
        _draw_skeleton(frame, projected_pixels[index] * analysis_to_display, (235, 210, 40), 2)
        cv2.putText(frame, "Foundation 2D", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 220, 60), 2, cv2.LINE_AA)
        cv2.putText(frame, "Round2 projected", (220, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 210, 40), 2, cv2.LINE_AA)
        writer.write(frame)
    capture.release(); writer.release()


def _project(points: np.ndarray) -> np.ndarray:
    return np.stack((points[..., 0] + 0.30 * points[..., 2],
                     points[..., 1] - 0.12 * points[..., 2]), axis=-1)


def _board_corners(translation: np.ndarray, matrices: np.ndarray, stance: float) -> np.ndarray:
    length = max(stance * 1.8, 0.75)
    width = max(stance * 0.30, 0.12)
    local = np.asarray([[-length / 2, -width / 2, 0], [length / 2, -width / 2, 0],
                        [length / 2, width / 2, 0], [-length / 2, width / 2, 0]], dtype=np.float32)
    return np.einsum("tij,bj->tbi", matrices, local) + translation[:, None]


def _canvas_transform(sequences: list[np.ndarray], board_corners: list[np.ndarray], width: int, height: int) -> tuple[float, np.ndarray]:
    all_points = np.concatenate([_project(item).reshape(-1, 2) for item in sequences + board_corners], axis=0)
    minimum, maximum = np.min(all_points, axis=0), np.max(all_points, axis=0)
    extent = np.maximum(maximum - minimum, 1e-4)
    scale = min((width - 160) / extent[0], (height - 130) / extent[1])
    center = 0.5 * (minimum + maximum)
    return float(scale), center


def _screen(points: np.ndarray, scale: float, center: np.ndarray, image_center: np.ndarray) -> np.ndarray:
    projected = _project(points)
    return np.stack(((projected[..., 0] - center[0]) * scale + image_center[0],
                     -(projected[..., 1] - center[1]) * scale + image_center[1]), axis=-1)


def _draw_board(image: np.ndarray, corners: np.ndarray, color: tuple[int, int, int], thickness: int = 3) -> None:
    polygon = np.round(corners).astype(np.int32)
    cv2.polylines(image, [polygon], True, color, thickness, cv2.LINE_AA)


def render_natural_skeleton(
    output: Path, *, positions: np.ndarray, board_translation: np.ndarray, board_matrices: np.ndarray,
    com: np.ndarray, activity: np.ndarray, stance: float, fps: float,
) -> None:
    width, height = 960, 720
    boards = _board_corners(board_translation, board_matrices, stance)
    scale, center = _canvas_transform([positions], [boards], width, height)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    trajectory = _screen(positions[:, 0:1], scale, center, np.array([width / 2, height / 2]))[:, 0]
    for frame in range(len(positions)):
        image = np.full((height, width, 3), 18, dtype=np.uint8)
        human = _screen(positions[frame], scale, center, np.array([width / 2, height / 2]))
        board = _screen(boards[frame], scale, center, np.array([width / 2, height / 2]))
        com_point = _screen(com[frame:frame + 1], scale, center, np.array([width / 2, height / 2]))[0]
        if frame > 1:
            cv2.polylines(image, [np.round(trajectory[:frame + 1]).astype(np.int32)], False, (65, 65, 90), 2, cv2.LINE_AA)
        _draw_board(image, board, (50, 180, 245), 4)
        _draw_skeleton(image, human, (70, 225, 225), 4)
        cv2.circle(image, tuple(np.round(com_point).astype(int)), 7, (80, 80, 245), -1, cv2.LINE_AA)
        cv2.putText(image, "Round2 Natural Ski Motion", (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (230, 230, 230), 2)
        cv2.putText(image, f"activity {activity[frame]:.2f}", (25, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (150, 190, 255), 2)
        writer.write(image)
    writer.release()


def render_before_after(
    output: Path, *, round1_positions: np.ndarray, round2_positions: np.ndarray,
    round1_board_translation: np.ndarray, round1_board_matrices: np.ndarray,
    round2_board_translation: np.ndarray, round2_board_matrices: np.ndarray, stance: float, fps: float,
) -> None:
    width, height = 1280, 720
    before_boards = _board_corners(round1_board_translation, round1_board_matrices, stance)
    after_boards = _board_corners(round2_board_translation, round2_board_matrices, stance)
    half_width = width // 2
    scale, center = _canvas_transform([round1_positions, round2_positions], [before_boards, after_boards], half_width, height)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for frame in range(len(round1_positions)):
        image = np.full((height, width, 3), 18, dtype=np.uint8)
        for positions, boards, image_center, color in (
            (round1_positions, before_boards, np.array([half_width / 2, height / 2]), (70, 100, 240)),
            (round2_positions, after_boards, np.array([half_width + half_width / 2, height / 2]), (70, 225, 225)),
        ):
            human = _screen(positions[frame], scale, center, image_center)
            board = _screen(boards[frame], scale, center, image_center)
            _draw_board(image, board, (50, 180, 245), 3)
            _draw_skeleton(image, human, color, 4)
        cv2.line(image, (half_width, 0), (half_width, height), (80, 80, 80), 2)
        cv2.putText(image, "Stage5 Round1", (190, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (70, 100, 240), 2)
        cv2.putText(image, "Stage5 Round2", (830, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (70, 225, 225), 2)
        writer.write(image)
    writer.release()

