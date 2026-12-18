#!/usr/bin/env python3
"""Build visualization-only, frame-synchronous Avatar-vs-Original videos.

This utility intentionally consumes frozen Avatar Preview v1 MP4s and saved
Stage5 motion archives.  It does not run or modify Foundation, Stage2A,
Stage3A, the ski-motion solver, or the avatar rig.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "output" / "avatar_side_by_side"
PANEL_WIDTH = 640
FRAME_SIZE = (PANEL_WIDTH * 2, 720)
SAMPLE_INDICES = (0, 30, 60, 89, 119)

CASES: dict[str, dict[str, Any]] = {
    "test1": {
        "source": ROOT / "input" / "test1.MOV",
        "avatar": ROOT / "output" / "avatar_preview_validation" / "test1" / "avatar_preview.mp4",
        "motion": ROOT / "ski_motion" / "output" / "test1_segment_round2" / "optimized_avatar_motion.npz",
        "status": "PASS",
    },
    "test2": {
        "source": ROOT / "input" / "test2.MP4",
        "avatar": ROOT / "output" / "avatar_preview_validation" / "test2" / "avatar_preview.mp4",
        "motion": ROOT / "output" / "avatar_preview_validation" / "test2" / "stage5_round2" / "optimized_avatar_motion.npz",
        "status": "QUALITY_RISK",
    },
    "test3": {
        "source": ROOT / "input" / "test3.mov",
        "avatar": ROOT / "output" / "avatar_preview_validation" / "test3" / "avatar_preview.mp4",
        "motion": ROOT / "ski_motion" / "output" / "generalization" / "case_B" / "round2" / "optimized_avatar_motion.npz",
        "status": "QUALITY_RISK",
    },
    "test4": {
        "source": ROOT / "input" / "test4.MP4",
        "avatar": OUTPUT_ROOT / "test4" / "avatar_preview.mp4",
        "motion": OUTPUT_ROOT / "test4" / "stage5_round2" / "optimized_avatar_motion.npz",
        "status": "UPSTREAM_IDENTITY_RISK",
        "visualization_only": True,
    },
    "test5": {
        "source": ROOT / "input" / "test5.mov",
        "avatar": ROOT / "output" / "avatar_preview_validation" / "test5" / "avatar_preview.mp4",
        "motion": ROOT / "ski_motion" / "output" / "generalization" / "case_C" / "round2" / "optimized_avatar_motion.npz",
        "status": "PASS",
    },
}


def open_video(path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open video: {path}")
    return capture


def video_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"could not create video: {path}")
    return writer


def read_frame_at(capture: cv2.VideoCapture, frame_index: int, path: Path) -> np.ndarray:
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError(f"could not read frame {frame_index} from {path}")
    return frame


def fit_panel(frame: np.ndarray, width: int = PANEL_WIDTH, height: int = 720) -> np.ndarray:
    """Resize within a fixed panel while retaining every source pixel's aspect ratio."""
    source_height, source_width = frame.shape[:2]
    scale = min(width / source_width, height / source_height)
    resized_size = (max(1, round(source_width * scale)), max(1, round(source_height * scale)))
    resized = cv2.resize(frame, resized_size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    panel = np.full((height, width, 3), (20, 20, 20), dtype=np.uint8)
    x = (width - resized.shape[1]) // 2
    y = (height - resized.shape[0]) // 2
    panel[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return panel


def label(frame: np.ndarray, text: str, origin: tuple[int, int], scale: float, color: tuple[int, int, int]) -> None:
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def compose(avatar: np.ndarray, original: np.ndarray, case: str, config: dict[str, Any]) -> np.ndarray:
    frame = np.hstack((fit_panel(avatar), fit_panel(original)))
    cv2.rectangle(frame, (0, 0), (FRAME_SIZE[0], 58), (14, 14, 14), -1)
    cv2.line(frame, (PANEL_WIDTH, 0), (PANEL_WIDTH, FRAME_SIZE[1]), (115, 115, 115), 1)
    label(frame, "AI Avatar", (24, 38), 0.78, (245, 245, 245))
    label(frame, "Original", (PANEL_WIDTH + 24, 38), 0.78, (245, 245, 245))
    label(frame, f"{case} | {config['status']}", (18, 700), 0.52, (225, 225, 225))
    if config.get("visualization_only"):
        cv2.rectangle(frame, (0, 58), (FRAME_SIZE[0], 112), (22, 38, 150), -1)
        label(frame, "UPSTREAM IDENTITY RISK   |   VISUALIZATION ONLY", (18, 94), 0.68, (255, 255, 255))
    return frame


def contact_sheet(frames: list[np.ndarray], output_path: Path) -> None:
    columns = 2
    rows = math.ceil(len(frames) / columns)
    thumb_width = 640
    thumb_height = 360
    sheet = np.full((rows * thumb_height, columns * thumb_width, 3), (15, 15, 15), dtype=np.uint8)
    for index, frame in enumerate(frames):
        thumb = cv2.resize(frame, (thumb_width, thumb_height), interpolation=cv2.INTER_AREA)
        row, column = divmod(index, columns)
        sheet[row * thumb_height:(row + 1) * thumb_height, column * thumb_width:(column + 1) * thumb_width] = thumb
    if not cv2.imwrite(str(output_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise RuntimeError(f"could not create contact sheet: {output_path}")


def frame_count(path: Path) -> tuple[int, float]:
    capture = open_video(path)
    count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    return count, fps


def build_case(case: str, config: dict[str, Any]) -> dict[str, Any]:
    source_path = config["source"]
    avatar_path = config["avatar"]
    motion_path = config["motion"]
    missing = [str(path) for path in (source_path, avatar_path, motion_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{case}: missing required artifact(s): {', '.join(missing)}")
    with np.load(motion_path, allow_pickle=False) as archive:
        source_indices = np.asarray(archive["source_frame_index"], dtype=np.int64)
        source_timestamps = np.asarray(archive["source_timestamps"], dtype=np.float64)
    avatar_count, avatar_source_fps = frame_count(avatar_path)
    if avatar_count != len(source_indices) or len(source_indices) != len(source_timestamps):
        raise RuntimeError(f"{case}: avatar/motion frame count mismatch ({avatar_count}, {len(source_indices)}, {len(source_timestamps)})")
    if len(source_indices) < 2:
        raise RuntimeError(f"{case}: at least two synchronized frames are required")

    # This is the saved Stage5 source timeline. Retiming encoded Avatar frames
    # to it corrects container-FPS mismatches without interpolation or rendering.
    output_fps = (len(source_timestamps) - 1) / (source_timestamps[-1] - source_timestamps[0])
    source_capture = open_video(source_path)
    avatar_capture = open_video(avatar_path)
    source_fps = float(source_capture.get(cv2.CAP_PROP_FPS))
    source_frame_duration = 1.0 / source_fps
    case_dir = OUTPUT_ROOT / case
    original_writer = video_writer(case_dir / "original_segment.mp4", output_fps, (int(source_capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(source_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))))
    composite_writer = video_writer(case_dir / "avatar_vs_original.mp4", output_fps, FRAME_SIZE)
    samples = set(np.linspace(0, len(source_indices) - 1, 10, dtype=np.int64).tolist())
    composite_samples: list[np.ndarray] = []
    for index, source_index in enumerate(source_indices):
        avatar = read_frame_at(avatar_capture, index, avatar_path)
        original = read_frame_at(source_capture, int(source_index), source_path)
        original_writer.write(original)
        combined = compose(avatar, original, case, config)
        composite_writer.write(combined)
        if index in samples:
            composite_samples.append(combined)
    source_capture.release()
    avatar_capture.release()
    original_writer.release()
    composite_writer.release()
    contact_sheet(composite_samples, case_dir / "contact_sheet.jpg")

    checks = []
    max_difference = 0.0
    for index in SAMPLE_INDICES:
        avatar_timestamp = index / output_fps
        source_timestamp = float(source_timestamps[index])
        source_relative_timestamp = source_timestamp - float(source_timestamps[0])
        difference_ms = (avatar_timestamp - source_relative_timestamp) * 1000.0
        max_difference = max(max_difference, abs(difference_ms))
        checks.append({
            "avatar_frame": index,
            "avatar_timestamp": round(avatar_timestamp, 9),
            "source_timestamp": round(source_timestamp, 9),
            "source_frame_index": int(source_indices[index]),
            "difference_ms": round(difference_ms, 6),
        })
    sync_status = "SYNC_RISK" if max_difference > source_frame_duration * 1000.0 else "PASS"
    sync = {
        "case": case,
        "status": sync_status,
        "source_video_fps": source_fps,
        "source_frame_duration_ms": round(source_frame_duration * 1000.0, 6),
        "avatar_encoded_fps": avatar_source_fps,
        "synchronized_output_fps": round(output_fps, 9),
        "frame_count": int(len(source_indices)),
        "max_abs_difference_ms": round(max_difference, 6),
        "checks": checks,
        "method": "Exact saved source_frame_index pairing; existing Avatar frames retimed to saved source_timestamps without interpolation.",
    }
    (case_dir / "sync_check.json").write_text(json.dumps(sync, indent=2) + "\n", encoding="utf-8")
    return {
        "case": case,
        "segment": f"{source_timestamps[0]:.6f}-{source_timestamps[-1]:.6f} s",
        "avatar_status": config["status"],
        "sync": sync_status,
        "max_difference_ms": max_difference,
        "source_frame_duration_ms": source_frame_duration * 1000.0,
    }


def write_report(results: list[dict[str, Any]]) -> None:
    visual_matches = {
        "test1": ("GOOD", "Minor camera and depth ambiguity remain outside the frozen solver's scope."),
        "test2": ("PARTLY", "Low/airborne-looking poses reduce ground-contact readability."),
        "test3": ("PARTLY", "Portrait, distant input and low/lying transitions weaken reconstruction."),
        "test4": ("POOR", "Foundation switches from the white target to a nearer black rider; visualization only."),
        "test5": ("GOOD", "The locked movement remains the most directly readable with test1."),
    }
    lines = [
        "# Avatar vs Original Side-by-Side Report",
        "",
        "Visualization/QA only. Formal case statuses are preserved; this report does not alter Foundation, Stage2A, Stage3A, Solver v1, or the Avatar rig.",
        "",
        "| Case | Segment | Avatar Status | Sync | Visual Match | Main Issue |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for result in results:
        visual_match, issue = visual_matches[result["case"]]
        lines.append(f"| {result['case']} | {result['segment']} | {result['avatar_status']} | {result['sync']} (max {result['max_difference_ms']:.3f} ms) | {visual_match} | {issue} |")
    lines.extend([
        "",
        "`test4` remains formally `UPSTREAM_IDENTITY_RISK`; its video is labeled `VISUALIZATION ONLY`.",
        "",
    ])
    (OUTPUT_ROOT / "SIDE_BY_SIDE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES), default=tuple(CASES))
    args = parser.parse_args()
    results = [build_case(case, CASES[case]) for case in args.cases]
    write_report(results)
    for result in results:
        print(f"{result['case']}: {result['sync']} ({result['max_difference_ms']:.3f} ms max)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
