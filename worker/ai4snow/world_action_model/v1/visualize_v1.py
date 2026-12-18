"""Ski-WAM v1 的 v0/v1 timeline、transition detail 和双视频对照。"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

V1_DIR = Path(__file__).resolve().parent
ROOT_DIR = V1_DIR.parent
sys.path[:0] = [str(V1_DIR), str(ROOT_DIR)]

from dataset import load_sequences


EDGES = ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6))


def _peak_rss_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value / (1024.0 * 1024.0) if sys.platform == "darwin" else value / 1024.0


def plot_v0_vs_v1_timeline(v0_dir: Path, v1_dir: Path) -> Path:
    v0 = np.load(v0_dir / "timelines" / "test5" / "timeline_data.npz")
    v1 = np.load(v1_dir / "timelines" / "test5" / "timeline_data_v1.npz")
    state = v1["state"]; time_axis = np.arange(len(state)) / 30.0
    output = v1_dir / "timelines" / "test5" / "action_timeline_v0_vs_v1.png"
    figure, axes = plt.subplots(6, 1, figsize=(14, 11), sharex=True, constrained_layout=True)
    axes[0].step(v0["timestamp"], v0["oracle_token"], where="post", color="#dc2626", linewidth=1.0)
    axes[0].set_ylabel("V0 token"); axes[0].set_yticks(range(16)); axes[0].grid(alpha=0.2)
    axes[1].step(v1["frame_timestamp"], v1["frame_token"], where="post", color="#7c3aed", linewidth=1.4)
    axes[1].set_ylabel("V1 token"); axes[1].set_yticks(range(16)); axes[1].grid(alpha=0.2)
    axes[2].plot(time_axis, np.degrees(state[:, 119]), color="#2563eb"); axes[2].set_ylabel("Left knee (deg)"); axes[2].grid(alpha=0.2)
    axes[3].plot(time_axis, np.degrees(state[:, 120]), color="#ea580c"); axes[3].set_ylabel("Right knee (deg)"); axes[3].grid(alpha=0.2)
    axes[4].plot(time_axis, np.degrees(state[:, 123]), color="#059669"); axes[4].set_ylabel("Torso lean (deg)"); axes[4].grid(alpha=0.2)
    axes[5].plot(time_axis, np.linalg.norm(state[:, 128:130], axis=1), color="#9333ea"); axes[5].set_ylabel("Root motion\n(scale/s)"); axes[5].set_xlabel("Time (s)"); axes[5].grid(alpha=0.2)
    figure.suptitle("test5 — Ski-WAM v0 vs v1 action timeline (shared time axis)")
    figure.savefig(output, dpi=160); plt.close(figure)
    return output


def select_detail_window(state: np.ndarray, quality: np.ndarray, window_frames: int = 90) -> tuple[int, int, dict[str, float]]:
    pose_velocity = state[:, 51:85].reshape(len(state), 17, 2)
    signals = np.column_stack((state[:, 119], state[:, 120], state[:, 123], state[:, 128], state[:, 129], np.linalg.norm(pose_velocity, axis=-1).mean(axis=1)))
    signals = (signals - signals.mean(axis=0)) / np.maximum(signals.std(axis=0), 1e-6)
    change = np.linalg.norm(np.diff(signals, axis=0, prepend=signals[:1]), axis=1)
    candidates = []
    for start in range(30, len(state) - window_frames + 1):
        stop = start + window_frames
        bad_fraction = float(np.mean(quality[start:stop] == 0))
        if bad_fraction <= 0.20:
            candidates.append((float(np.sum(change[start:stop])), -start, start, bad_fraction))
    if not candidates:
        raise RuntimeError("test5 没有满足质量条件的 deterministic detail window")
    score, _, start, bad_fraction = max(candidates)
    return start, start + window_frames, {"descriptor_change_score": score, "bad_fraction": bad_fraction, "duration_s": window_frames / 30.0}


def plot_transition_detail(v0_dir: Path, v1_dir: Path) -> Path:
    v0 = np.load(v0_dir / "timelines" / "test5" / "timeline_data.npz")
    v1 = np.load(v1_dir / "timelines" / "test5" / "timeline_data_v1.npz")
    state, quality = v1["state"], v1["quality_mask"]
    start, stop, selection = select_detail_window(state, quality)
    begin_s, stop_s = start / 30.0, stop / 30.0
    full_time = np.arange(len(state)) / 30.0
    v0_mask = (v0["timestamp"] >= begin_s) & (v0["timestamp"] <= stop_s)
    v1_mask = (v1["frame_timestamp"] >= begin_s) & (v1["frame_timestamp"] <= stop_s)
    pose_velocity = state[:, 51:85].reshape(len(state), 17, 2)
    speed = np.linalg.norm(pose_velocity, axis=-1).mean(axis=1)
    output = v1_dir / "timelines" / "test5" / "action_transition_detail.png"
    figure, axes = plt.subplots(5, 1, figsize=(14, 9), sharex=True, constrained_layout=True)
    axes[0].step(v0["timestamp"][v0_mask], v0["oracle_token"][v0_mask], where="post", color="#dc2626", label="v0")
    axes[0].step(v1["frame_timestamp"][v1_mask], v1["frame_token"][v1_mask], where="post", color="#7c3aed", linewidth=2, label="v1")
    axes[0].set_ylabel("Token"); axes[0].set_yticks(range(16)); axes[0].legend(); axes[0].grid(alpha=0.2)
    view = slice(start, stop)
    axes[1].plot(full_time[view], np.degrees(state[view, 119]), label="left"); axes[1].plot(full_time[view], np.degrees(state[view, 120]), label="right")
    axes[1].set_ylabel("Knee (deg)"); axes[1].legend(); axes[1].grid(alpha=0.2)
    axes[2].plot(full_time[view], np.degrees(state[view, 123]), color="#059669"); axes[2].set_ylabel("Torso lean (deg)"); axes[2].grid(alpha=0.2)
    axes[3].plot(full_time[view], speed[view], color="#2563eb"); axes[3].set_ylabel("Pose velocity"); axes[3].grid(alpha=0.2)
    axes[4].plot(full_time[view], state[view, 128], label="root vx"); axes[4].plot(full_time[view], state[view, 129], label="root vy")
    axes[4].set_ylabel("Root velocity"); axes[4].set_xlabel("Time (s)"); axes[4].legend(); axes[4].grid(alpha=0.2)
    figure.suptitle(f"Deterministic max-descriptor-change detail: test5 {begin_s:.2f}–{stop_s:.2f}s")
    figure.savefig(output, dpi=160); plt.close(figure)
    metadata = {"video": "test5", "start_frame": start, "stop_frame_exclusive": stop, "start_s": begin_s, "stop_s": stop_s, "selection": selection, "selection_rule": "earliest 3.0s window maximizing standardized descriptor-change sum with BAD<=20%"}
    (output.parent / "action_transition_detail_selection.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return output


def _draw_pose(canvas: np.ndarray, pose_flat: np.ndarray, color: tuple[int, int, int], title: str) -> None:
    height, width = canvas.shape[:2]; pose = pose_flat.reshape(17, 2); points = pose * 75.0 + np.asarray([width / 2, height * 0.55])
    for left, right in EDGES:
        cv2.line(canvas, tuple(np.round(points[left]).astype(int)), tuple(np.round(points[right]).astype(int)), color, 3, cv2.LINE_AA)
    for index, point in enumerate(points):
        joint_color = (40, 210, 255) if index in (5, 7, 9, 11, 13, 15) else color
        cv2.circle(canvas, tuple(np.round(point).astype(int)), 5, joint_color, -1, cv2.LINE_AA)
    cv2.putText(canvas, title, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 2, cv2.LINE_AA)


def render_comparison_video(dataset_path: Path, evaluation_dir: Path, mode: str) -> Path:
    sequence = load_sequences(dataset_path)["test5"]
    data = np.load(evaluation_dir / "validation_predictions_v1.npz")
    starts = data["start"].astype(int); selected = np.unique(np.round(np.linspace(0, len(starts) - 1, 3)).astype(int))
    if mode == "v0_v1_gt":
        keys, titles, filename = ("wam_v0", "wam_v1", "gt"), ("WAM v0", "WAM v1", "GROUND TRUTH"), "prediction_v0_vs_v1_vs_gt.mp4"
    elif mode == "cv_v1_gt":
        keys, titles, filename = ("constant_velocity", "wam_v1", "gt"), ("CONSTANT VELOCITY", "WAM v1", "GROUND TRUTH"), "CV_vs_v1_vs_GT.mp4"
    else:
        raise ValueError(mode)
    output = evaluation_dir / "predictions" / "test5" / filename; output.parent.mkdir(parents=True, exist_ok=True)
    width, height, panel_width = 1350, 520, 450
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (width, height))
    if not writer.isOpened(): raise RuntimeError(f"无法写入 {output}")
    colors = ((70, 170, 255), (255, 150, 70), (80, 220, 120))
    for example_number, position in enumerate(selected, start=1):
        start = int(starts[position]); observed = sequence.state[start:start + 30, :34]
        for frame_index in range(45):
            canvas = np.full((height, width, 3), 20, dtype=np.uint8); is_observed = frame_index < 30
            poses = (observed[frame_index],) * 3 if is_observed else tuple(data[key][position, frame_index - 30, :34] for key in keys)
            for panel_index, (pose, color, title) in enumerate(zip(poses, colors, titles)):
                _draw_pose(canvas[:, panel_index * panel_width:(panel_index + 1) * panel_width], pose, color, title)
                if panel_index: cv2.line(canvas, (panel_index * panel_width, 0), (panel_index * panel_width, height), (90, 90, 90), 1)
            region = "OBSERVED" if is_observed else "PREDICTED FUTURE"; region_color = (80, 220, 120) if is_observed else (80, 170, 255)
            cv2.putText(canvas, region, (width // 2 - 145, 495), cv2.FONT_HERSHEY_SIMPLEX, 0.9, region_color, 2, cv2.LINE_AA)
            cv2.putText(canvas, f"test5 example {example_number}/3  t={(start + frame_index) / 30.0:.2f}s", (18, 495), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (190, 190, 190), 1, cv2.LINE_AA)
            writer.write(canvas)
        for _ in range(8): writer.write(canvas)
    writer.release(); return output


def create_video_contact_sheet(video: Path) -> Path:
    capture = cv2.VideoCapture(str(video)); frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    selected = [10, 40, 63, 93, 116, 146]; images = []
    for index in selected:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index); ok, frame = capture.read()
        if not ok: raise RuntimeError(f"视频抽帧失败: {video} frame={index}")
        images.append(cv2.resize(frame, (675, 260)))
    capture.release(); sheet = np.vstack([np.hstack(images[index:index + 2]) for index in range(0, 6, 2)])
    output = video.parent / "qa" / f"{video.stem}_contact_sheet.jpg"; output.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(output), sheet)
    return output


def main(args: argparse.Namespace) -> None:
    start = time.perf_counter()
    timeline = plot_v0_vs_v1_timeline(args.v0_evaluation_dir, args.evaluation_dir)
    detail = plot_transition_detail(args.v0_evaluation_dir, args.evaluation_dir)
    video1 = render_comparison_video(args.dataset, args.evaluation_dir, "v0_v1_gt")
    video2 = render_comparison_video(args.dataset, args.evaluation_dir, "cv_v1_gt")
    sheets = [create_video_contact_sheet(video1), create_video_contact_sheet(video2)]
    runtime = {"visualization_s": time.perf_counter() - start, "peak_process_memory_mb": _peak_rss_mb(), "device": "CPU/OpenCV/Matplotlib"}
    (args.evaluation_dir / "runtime_visualization.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"timeline": str(timeline), "detail": str(detail), "videos": [str(video1), str(video2)], "contact_sheets": list(map(str, sheets)), "runtime": runtime}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize Ski-WAM v1")
    parser.add_argument("--dataset", type=Path, default=ROOT_DIR / "output" / "dataset" / "ski_state_v0.npz")
    parser.add_argument("--v0-evaluation-dir", type=Path, default=ROOT_DIR / "output" / "evaluation")
    parser.add_argument("--evaluation-dir", type=Path, default=ROOT_DIR / "output" / "v1" / "evaluation")
    return parser.parse_args()


if __name__ == "__main__": main(parse_args())
