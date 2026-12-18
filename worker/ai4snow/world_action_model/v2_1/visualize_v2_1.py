"""Generate Ski-WAM v2.1 identifiability plots and synchronized videos."""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

V21_DIR = Path(__file__).resolve().parent
ROOT_DIR = V21_DIR.parent
sys.path[:0] = [str(V21_DIR), str(ROOT_DIR)]

EDGES = ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6))
COLORS = {"cv": "#f59e0b", "past": "#64748b", "predicted": "#2563eb", "posterior": "#7c3aed", "shuffled": "#db2777", "wrong": "#dc2626", "gt": "#16a34a"}


def _peak_rss_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value / (1024.0 * 1024.0) if sys.platform == "darwin" else value / 1024.0


def plot_posterior_gain(evaluation_dir: Path) -> Path:
    payload = json.loads((evaluation_dir / "posterior_action_metrics.json").read_text()); metrics = payload["metrics"]
    models = ("constant_velocity", "past_only", "predicted_action", "posterior_action")
    labels = ("CV", "Past-only", "Predicted Action", "Posterior Action")
    fields = (("normalized_pose_error", "Normalized pose error (lower)"), ("joint_angle_mae_deg", "Joint-angle MAE, deg (lower)"), ("velocity_error_per_s", "Velocity error (lower)"), ("future_trajectory_correlation", "Trajectory correlation (higher)"))
    colors = (COLORS["cv"], COLORS["past"], COLORS["predicted"], COLORS["posterior"])
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for axis, (field, title) in zip(axes.flat, fields):
        values = [metrics[model][field] for model in models]; bars = axis.bar(labels, values, color=colors)
        axis.set_title(title); axis.grid(axis="y", alpha=0.25); axis.tick_params(axis="x", rotation=13)
        for bar, value in zip(bars, values): axis.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.4f}", ha="center", va="bottom", fontsize=8)
    figure.suptitle(f"Ski-WAM v2.1 posterior action gain | {payload['better_metric_count']}/4 metrics better, pose gain {payload['relative_gain_percent']['normalized_pose_error']:.2f}%")
    output = evaluation_dir / "posterior_action_gain.png"; figure.savefig(output, dpi=180); plt.close(figure); return output


def plot_information_controls(evaluation_dir: Path) -> Path:
    metrics = json.loads((evaluation_dir / "posterior_action_metrics.json").read_text())["metrics"]
    models = ("posterior_action", "shuffled_posterior", "wrong_action"); labels = ("Correct Posterior", "Shuffled Posterior", "Strongly Wrong")
    fields = (("normalized_pose_error", "Normalized pose error (lower)"), ("joint_angle_mae_deg", "Joint-angle MAE, deg (lower)"), ("velocity_error_per_s", "Velocity error (lower)"), ("future_trajectory_correlation", "Trajectory correlation (higher)"))
    colors = (COLORS["posterior"], COLORS["shuffled"], COLORS["wrong"])
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for axis, (field, title) in zip(axes.flat, fields):
        values = [metrics[model][field] for model in models]; bars = axis.bar(labels, values, color=colors)
        axis.set_title(title); axis.grid(axis="y", alpha=0.25); axis.tick_params(axis="x", rotation=10)
        for bar, value in zip(bars, values): axis.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.4f}", ha="center", va="bottom", fontsize=8)
    figure.suptitle("Action identity control: correct posterior vs deterministic shuffled/wrong actions")
    output = evaluation_dir / "correct_vs_shuffled_action.png"; figure.savefig(output, dpi=180); plt.close(figure); return output


def plot_prior_timeline(evaluation_dir: Path) -> Path:
    data = np.load(evaluation_dir / "prior_posterior_timeline.npz"); time_axis = data["timestamp"] - data["timestamp"][0]
    posterior, top1, hit = data["posterior_token"], data["prior_top1"], data["top3_hit"].astype(bool)
    descriptors = data["descriptors"]; knee = descriptors[:, :2].mean(axis=1); torso = descriptors[:, 4]; velocity = data["pose_velocity"]
    traces = np.column_stack((knee, torso, velocity)); traces = (traces - traces.mean(axis=0)) / np.maximum(traces.std(axis=0), 1e-8)
    figure, axes = plt.subplots(3, 1, figsize=(15, 8), sharex=True, gridspec_kw={"height_ratios": [2.2, 0.8, 1.5]}, constrained_layout=True)
    axes[0].step(time_axis, posterior, where="post", label="Posterior token", color=COLORS["posterior"], linewidth=1.8)
    axes[0].step(time_axis, top1, where="post", label="Prior Top-1", color=COLORS["predicted"], linewidth=1.3, alpha=0.85)
    axes[0].set_yticks(range(16)); axes[0].set_ylabel("Token"); axes[0].legend(ncol=2, loc="upper right"); axes[0].grid(alpha=0.2)
    axes[1].fill_between(time_axis, 0, hit.astype(float), step="post", color="#22c55e", alpha=0.65); axes[1].set_ylim(-0.05, 1.05); axes[1].set_yticks((0, 1), ("MISS", "HIT")); axes[1].set_ylabel("Prior Top-3")
    for index, (label, color) in enumerate((("Knee", "#f59e0b"), ("Torso", "#dc2626"), ("Pose velocity", "#16a34a"))): axes[2].plot(time_axis, traces[:, index], label=label, color=color, linewidth=1.2)
    axes[2].set_ylabel("Standardized descriptor"); axes[2].set_xlabel("test5 timeline (s)"); axes[2].legend(ncol=3, loc="upper right"); axes[2].grid(alpha=0.2)
    figure.suptitle("Frozen Posterior Action vs Past-only Action Prior | shared 6-frame timeline")
    output = evaluation_dir / "prior_vs_posterior_timeline.png"; figure.savefig(output, dpi=180); plt.close(figure)
    shutil.copyfile(output, evaluation_dir / "posterior_action_timeline.png"); return output


def _draw_pose(canvas: np.ndarray, pose_flat: np.ndarray, color: tuple[int, int, int], title: str) -> None:
    height, width = canvas.shape[:2]; pose = pose_flat.reshape(17, 2); points = pose * 75.0 + np.asarray([width / 2, height * 0.53])
    for left, right in EDGES: cv2.line(canvas, tuple(np.round(points[left]).astype(int)), tuple(np.round(points[right]).astype(int)), color, 3, cv2.LINE_AA)
    for point in points: cv2.circle(canvas, tuple(np.round(point).astype(int)), 5, (40, 210, 255), -1, cv2.LINE_AA)
    cv2.putText(canvas, title, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.63, (245, 245, 245), 2, cv2.LINE_AA)


def _render_three_case_video(evaluation_dir: Path, filename: str, fields: tuple[str, str, str], titles: tuple[str, str, str], colors: tuple[tuple[int, int, int], ...], show_tokens: bool) -> Path:
    data = np.load(evaluation_dir / "validation_predictions_v2_1.npz"); summary = json.loads((evaluation_dir / "evaluation_summary_v2_1.json").read_text()); output = evaluation_dir / filename
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1350, 520))
    if not writer.isOpened(): raise RuntimeError(output)
    for case in summary["selected_cases"]:
        index = int(case["index"]); past = data["past"][index, :, :34]; futures = [data[field][index, :, :34] for field in fields]
        correct_token = data["posterior_tokens"][index]; wrong_token = data["wrong_tokens"][index]
        for frame in range(45):
            observed = frame < 30; canvas = np.full((520, 1350, 3), 20, dtype=np.uint8)
            for panel_index, (future, title, color) in enumerate(zip(futures, titles, colors)):
                panel = canvas[:, panel_index * 450:(panel_index + 1) * 450]; pose = past[frame] if observed else future[frame - 30]
                suffix = ""
                if show_tokens and not observed:
                    suffix = f" {list(map(int, correct_token))}" if panel_index == 0 else (f" {list(map(int, wrong_token))}" if panel_index == 1 else "")
                _draw_pose(panel, pose, color, title + suffix)
                if panel_index: cv2.line(canvas, (panel_index * 450, 0), (panel_index * 450, 520), (90, 90, 90), 1)
            label = "OBSERVED SAME PAST" if observed else f"POSTERIOR DIAGNOSIS {(frame - 29) / 30:.2f}s"
            cv2.putText(canvas, f"{case['label'].upper()} {case['percentile']}th percentile | {label}", (385, 494), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (90, 220, 140) if observed else (100, 180, 255), 2, cv2.LINE_AA); writer.write(canvas)
        for _ in range(8): writer.write(canvas)
    writer.release(); return output


def render_posterior_vs_past(evaluation_dir: Path) -> Path:
    return _render_three_case_video(evaluation_dir, "posterior_action_vs_past_only_vs_gt.mp4", ("past_only", "posterior_action", "gt"), ("PAST-ONLY", "POSTERIOR ACTION", "GROUND TRUTH"), ((150, 150, 150), (210, 110, 240), (80, 220, 120)), False)


def render_correct_vs_wrong(evaluation_dir: Path) -> Path:
    return _render_three_case_video(evaluation_dir, "correct_vs_wrong_action_future.mp4", ("posterior_action", "wrong_action", "gt"), ("CORRECT POSTERIOR", "STRONGLY WRONG", "GROUND TRUTH"), ((210, 110, 240), (70, 80, 240), (80, 220, 120)), True)


def create_contact_sheet(video: Path, evaluation_dir: Path) -> Path:
    capture = cv2.VideoCapture(str(video)); frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)); ids = np.linspace(5, max(frame_count - 2, 5), 6).astype(int); images = []
    for frame_id in ids:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_id)); ok, frame = capture.read()
        if not ok: raise RuntimeError(f"decode {video} frame {frame_id}")
        images.append(cv2.resize(frame, (675, 260)))
    capture.release(); sheet = np.vstack([np.hstack(images[index:index + 2]) for index in range(0, 6, 2)])
    output = evaluation_dir / "qa" / f"{video.stem}_contact_sheet.jpg"; output.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(output), sheet); return output


def main(args: argparse.Namespace) -> None:
    start = time.perf_counter(); outputs = {
        "posterior_gain": plot_posterior_gain(args.evaluation_dir), "information_controls": plot_information_controls(args.evaluation_dir),
        "prior_timeline": plot_prior_timeline(args.evaluation_dir), "posterior_video": render_posterior_vs_past(args.evaluation_dir),
        "wrong_action_video": render_correct_vs_wrong(args.evaluation_dir),
    }
    sheets = [create_contact_sheet(outputs["posterior_video"], args.evaluation_dir), create_contact_sheet(outputs["wrong_action_video"], args.evaluation_dir)]
    runtime = {"visualization_s": time.perf_counter() - start, "peak_process_memory_mb": _peak_rss_mb(), "device": "CPU/OpenCV/Matplotlib"}
    (args.evaluation_dir / "runtime_visualization_v2_1.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"outputs": {key: str(value) for key, value in outputs.items()}, "contact_sheets": list(map(str, sheets)), "runtime": runtime}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize Ski-WAM v2.1")
    parser.add_argument("--evaluation-dir", type=Path, default=ROOT_DIR / "output" / "v2_1" / "evaluation"); return parser.parse_args()


if __name__ == "__main__": main(parse_args())

