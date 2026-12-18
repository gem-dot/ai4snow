"""生成 action timeline 和 Ground Truth / CV / Ski-WAM 2D 对比视频。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from dataset import load_sequences


EDGES = ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6))


def plot_timelines(evaluation_dir: Path) -> None:
    for path in sorted((evaluation_dir / "timelines").glob("*/timeline_data.npz")):
        payload = np.load(path)
        time = payload["timestamp"]
        token = payload["oracle_token"]
        descriptors = payload["descriptors"]
        full_time = np.arange(len(descriptors)) / 30.0
        figure, axes = plt.subplots(4, 1, figsize=(13, 8), sharex=True, constrained_layout=True)
        axes[0].step(time, token, where="post", color="#7c3aed", linewidth=1.2)
        axes[0].set_ylabel("Action token"); axes[0].set_yticks(range(16)); axes[0].grid(alpha=0.2)
        axes[1].plot(full_time, np.degrees(descriptors[:, 0]), label="left", linewidth=1)
        axes[1].plot(full_time, np.degrees(descriptors[:, 1]), label="right", linewidth=1)
        axes[1].set_ylabel("Knee angle (deg)"); axes[1].legend(loc="upper right"); axes[1].grid(alpha=0.2)
        axes[2].plot(full_time, np.degrees(descriptors[:, 4]), color="#059669", linewidth=1)
        axes[2].set_ylabel("Torso lean (deg)"); axes[2].grid(alpha=0.2)
        speed = np.linalg.norm(descriptors[:, 9:11], axis=1)
        axes[3].plot(full_time, speed, color="#ea580c", linewidth=1)
        axes[3].set_ylabel("Root speed\n(scale/s)"); axes[3].set_xlabel("Time (s)"); axes[3].grid(alpha=0.2)
        figure.suptitle(f"{path.parent.name} — Ski-WAM v0 latent action timeline (oracle transition token)")
        figure.savefig(path.parent / "action_timeline.png", dpi=150)
        plt.close(figure)


def _draw_pose(canvas: np.ndarray, pose_flat: np.ndarray, color: tuple[int, int, int], title: str) -> None:
    height, width = canvas.shape[:2]
    pose = pose_flat.reshape(17, 2)
    finite = np.isfinite(pose).all(axis=1)
    scale = 75.0
    center = np.asarray([width / 2, height * 0.55])
    points = pose * scale + center
    for left, right in EDGES:
        if finite[left] and finite[right]:
            cv2.line(canvas, tuple(np.round(points[left]).astype(int)), tuple(np.round(points[right]).astype(int)), color, 3, cv2.LINE_AA)
    for index, point in enumerate(points):
        if finite[index]:
            joint_color = (40, 210, 255) if index in (5, 7, 9, 11, 13, 15) else color
            cv2.circle(canvas, tuple(np.round(point).astype(int)), 5, joint_color, -1, cv2.LINE_AA)
    cv2.putText(canvas, title, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (245, 245, 245), 2, cv2.LINE_AA)


def render_prediction_video(dataset_path: Path, evaluation_dir: Path) -> Path:
    sequences = load_sequences(dataset_path)
    sequence = sequences["test5"]
    predictions = np.load(evaluation_dir / "validation_predictions.npz")
    starts = predictions["start"].astype(int)
    selected_positions = np.unique(np.round(np.linspace(0, len(starts) - 1, 3)).astype(int))
    width, height, panel_width = 1350, 520, 450
    output = evaluation_dir / "predictions" / "test5" / "prediction_vs_gt.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"无法创建视频: {output}")
    colors = ((80, 220, 120), (70, 170, 255), (255, 150, 70))
    for example_number, position in enumerate(selected_positions, start=1):
        start = int(starts[position])
        observed = sequence.state[start:start + 30, :34]
        gt_future = predictions["gt"][position, :, :34]
        cv_future = predictions["constant_velocity"][position, :, :34]
        wam_future = predictions["wam"][position, :, :34]
        for frame_index in range(45):
            canvas = np.full((height, width, 3), 20, dtype=np.uint8)
            is_observed = frame_index < 30
            if is_observed:
                poses = (observed[frame_index], observed[frame_index], observed[frame_index])
                region = "OBSERVED"
            else:
                future_index = frame_index - 30
                poses = (gt_future[future_index], cv_future[future_index], wam_future[future_index])
                region = "PREDICTED FUTURE"
            titles = ("GROUND TRUTH", "CONSTANT VELOCITY", "SKI-WAM v0")
            for panel_index, (pose, color, title) in enumerate(zip(poses, colors, titles)):
                panel = canvas[:, panel_index * panel_width:(panel_index + 1) * panel_width]
                _draw_pose(panel, pose, color, title)
                if panel_index:
                    cv2.line(canvas, (panel_index * panel_width, 0), (panel_index * panel_width, height), (90, 90, 90), 1)
            region_color = (80, 220, 120) if is_observed else (80, 170, 255)
            cv2.putText(canvas, region, (width // 2 - 145, 495), cv2.FONT_HERSHEY_SIMPLEX, 0.9, region_color, 2, cv2.LINE_AA)
            cv2.putText(canvas, f"test5 example {example_number}/3  t={(start + frame_index) / 30.0:.2f}s", (18, 495), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (190, 190, 190), 1, cv2.LINE_AA)
            writer.write(canvas)
        for _ in range(8):
            writer.write(canvas)
    writer.release()
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize Ski-WAM v0")
    parser.add_argument("--dataset", type=Path, default=MODULE_DIR / "output" / "dataset" / "ski_state_v0.npz")
    parser.add_argument("--evaluation-dir", type=Path, default=MODULE_DIR / "output" / "evaluation")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    plot_timelines(args.evaluation_dir)
    print(render_prediction_video(args.dataset, args.evaluation_dir))
