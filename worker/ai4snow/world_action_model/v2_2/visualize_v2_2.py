"""Visualize Ski-WAM v2.2 horizon utility and long rollouts."""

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

V22_DIR = Path(__file__).resolve().parent
ROOT_DIR = V22_DIR.parent
sys.path[:0] = [str(V22_DIR), str(ROOT_DIR)]

EDGES = ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6))
HORIZONS = (15, 30, 45, 60); SECONDS = np.asarray(HORIZONS) / 30.0
ROUTE_STYLE = {
    "constant_velocity": ("CV", "#f59e0b"), "past_only": ("Past-only", "#64748b"), "prior_top1": ("Prior Top-1", "#2563eb"),
    "prior_top3_mixture": ("Prior Top-3 mixture", "#0891b2"), "uncertainty_gated": ("Uncertainty-gated", "#16a34a"), "posterior_action": ("Oracle Posterior", "#7c3aed"),
}


def _peak_rss_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value / (1024.0 * 1024.0) if sys.platform == "darwin" else value / 1024.0


def _load_metrics(evaluation_dir: Path) -> dict:
    return json.loads((evaluation_dir / "action_gain_vs_horizon.json").read_text())


def plot_gain(evaluation_dir: Path) -> Path:
    payload = _load_metrics(evaluation_dir); gains = payload["posterior_vs_past_only"]
    fields = (("normalized_pose_error", "Relative pose gain"), ("joint_angle_mae_deg", "Relative angle gain"), ("future_trajectory_correlation", "Relative trajectory-correlation gain"))
    figure, axis = plt.subplots(figsize=(11, 6), constrained_layout=True)
    for (field, label), color, marker in zip(fields, ("#7c3aed", "#db2777", "#0891b2"), ("o", "s", "^")):
        values = [gains[str(horizon)]["relative_gain_percent"][field] for horizon in HORIZONS]
        axis.plot(SECONDS, values, marker=marker, linewidth=2, color=color, label=label)
        for x, value in zip(SECONDS, values): axis.text(x, value, f"{value:.2f}%", color=color, fontsize=8, ha="center", va="bottom")
    axis.axhline(0, color="black", linewidth=1); axis.axhline(5, color="#ef4444", linestyle="--", alpha=0.6, label="5% geometry gate")
    axis.set_xticks(SECONDS); axis.set_xlabel("Prediction horizon (s)"); axis.set_ylabel("Posterior gain over Past-only (%)"); axis.grid(alpha=0.25); axis.legend(loc="upper left")
    axis.set_title("Correct Posterior Action becomes more useful at longer horizons")
    output = evaluation_dir / "action_gain_vs_horizon.png"; figure.savefig(output, dpi=180); plt.close(figure); return output


def plot_prediction_error(evaluation_dir: Path) -> Path:
    metrics = _load_metrics(evaluation_dir)["metrics_by_horizon"]; figure, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    for route, (label, color) in ROUTE_STYLE.items():
        pose = [metrics[str(horizon)]["metrics"][route]["normalized_pose_error"] for horizon in HORIZONS]
        correlation = [metrics[str(horizon)]["metrics"][route]["future_trajectory_correlation"] for horizon in HORIZONS]
        axes[0].plot(SECONDS, pose, marker="o", linewidth=1.8, label=label, color=color); axes[1].plot(SECONDS, correlation, marker="o", linewidth=1.8, label=label, color=color)
    axes[0].set_title("Normalized pose error (lower)"); axes[1].set_title("Trajectory correlation (higher)")
    for axis in axes: axis.set_xticks(SECONDS); axis.set_xlabel("Prediction horizon (s)"); axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8, ncol=2); figure.suptitle("Prediction quality across horizons | same 103 test5 windows")
    output = evaluation_dir / "prediction_error_vs_horizon.png"; figure.savefig(output, dpi=180); plt.close(figure); return output


def plot_oracle_gap(evaluation_dir: Path) -> Path:
    payload = _load_metrics(evaluation_dir); comparisons = (("oracle_posterior_vs_prior_top1", "Oracle vs Top-1", "#2563eb"), ("oracle_posterior_vs_top3_mixture", "Oracle vs Top-3 mixture", "#0891b2"), ("oracle_posterior_vs_uncertainty_gated", "Oracle vs gated", "#16a34a"))
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for key, label, color in comparisons:
        pose = [payload[key][str(horizon)]["relative_gain_percent"]["normalized_pose_error"] for horizon in HORIZONS]
        correlation = [payload[key][str(horizon)]["relative_gain_percent"]["future_trajectory_correlation"] for horizon in HORIZONS]
        axes[0].plot(SECONDS, pose, marker="o", linewidth=2, label=label, color=color); axes[1].plot(SECONDS, correlation, marker="o", linewidth=2, label=label, color=color)
    axes[0].set_title("Oracle pose advantage (%)"); axes[1].set_title("Oracle correlation advantage (%)")
    for axis in axes: axis.axhline(0, color="black", linewidth=1); axis.set_xticks(SECONDS); axis.set_xlabel("Prediction horizon (s)"); axis.grid(alpha=0.25); axis.legend(fontsize=8)
    figure.suptitle("Oracle-Action gap: remaining Action Prior bottleneck")
    output = evaluation_dir / "oracle_prior_gap.png"; figure.savefig(output, dpi=180); plt.close(figure); return output


def _draw_pose(canvas: np.ndarray, pose_flat: np.ndarray, color: tuple[int, int, int], title: str) -> None:
    height, width = canvas.shape[:2]; points = pose_flat.reshape(17, 2) * 68.0 + np.asarray([width / 2, height * 0.53])
    for left, right in EDGES: cv2.line(canvas, tuple(np.round(points[left]).astype(int)), tuple(np.round(points[right]).astype(int)), color, 3, cv2.LINE_AA)
    for point in points: cv2.circle(canvas, tuple(np.round(point).astype(int)), 4, (40, 210, 255), -1, cv2.LINE_AA)
    cv2.putText(canvas, title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (245, 245, 245), 2, cv2.LINE_AA)


def _time_label(frame: int) -> str:
    if frame < 30: return "OBSERVED"
    block = (frame - 30) // 15; ranges = ("0.0-0.5s", "0.5-1.0s", "1.0-1.5s", "1.5-2.0s")
    return f"PREDICTED {ranges[min(block, 3)]}"


def render_long_horizon(evaluation_dir: Path) -> Path:
    data = np.load(evaluation_dir / "long_horizon_rollouts.npz"); summary = json.loads((evaluation_dir / "evaluation_summary_v2_2.json").read_text()); output = evaluation_dir / "long_horizon_rollout.mp4"
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1600, 500)); titles = ("PAST-ONLY", "PRIOR TOP-3 MIXTURE", "POSTERIOR ORACLE", "GROUND TRUTH"); fields = ("past_only", "prior_top3_mixture", "posterior_action", "gt"); colors = ((150, 150, 150), (220, 150, 60), (210, 110, 240), (80, 220, 120))
    if not writer.isOpened(): raise RuntimeError(output)
    for case in summary["selected_cases"]:
        index = int(case["index"]); past = data["past"][index, :, :34]; futures = [data[field][index, :, :34] for field in fields]
        for frame in range(90):
            observed = frame < 30; canvas = np.full((500, 1600, 3), 20, dtype=np.uint8)
            for panel_index, (future, title, color) in enumerate(zip(futures, titles, colors)):
                panel = canvas[:, panel_index * 400:(panel_index + 1) * 400]; pose = past[frame] if observed else future[frame - 30]; _draw_pose(panel, pose, color, title)
                if panel_index: cv2.line(canvas, (panel_index * 400, 0), (panel_index * 400, 500), (90, 90, 90), 1)
            cv2.putText(canvas, f"{case['label'].upper()} {case['percentile']}th percentile | {_time_label(frame)}", (545, 476), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (90, 220, 140) if observed else (100, 180, 255), 2, cv2.LINE_AA); writer.write(canvas)
        for _ in range(8): writer.write(canvas)
    writer.release(); return output


def render_correct_wrong(evaluation_dir: Path) -> Path:
    data = np.load(evaluation_dir / "long_horizon_rollouts.npz"); summary = json.loads((evaluation_dir / "evaluation_summary_v2_2.json").read_text()); case = next(item for item in summary["selected_cases"] if item["label"] == "medium"); index = int(case["index"]); output = evaluation_dir / "correct_vs_wrong_long_horizon.mp4"
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1350, 500)); titles = ("CORRECT POSTERIOR", "STRONGLY WRONG ACTION", "GROUND TRUTH"); fields = ("posterior_action", "wrong_action", "gt"); colors = ((210, 110, 240), (70, 80, 240), (80, 220, 120)); past = data["past"][index, :, :34]; futures = [data[field][index, :, :34] for field in fields]
    if not writer.isOpened(): raise RuntimeError(output)
    for frame in range(90):
        observed = frame < 30; canvas = np.full((500, 1350, 3), 20, dtype=np.uint8)
        for panel_index, (future, title, color) in enumerate(zip(futures, titles, colors)):
            panel = canvas[:, panel_index * 450:(panel_index + 1) * 450]; pose = past[frame] if observed else future[frame - 30]; _draw_pose(panel, pose, color, title)
            if panel_index: cv2.line(canvas, (panel_index * 450, 0), (panel_index * 450, 500), (90, 90, 90), 1)
        cv2.putText(canvas, f"MEDIUM 50th percentile | {_time_label(frame)}", (440, 476), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (90, 220, 140) if observed else (100, 180, 255), 2, cv2.LINE_AA); writer.write(canvas)
    for _ in range(8): writer.write(canvas)
    writer.release(); return output


def create_contact_sheet(video: Path, evaluation_dir: Path, count: int = 8) -> Path:
    capture = cv2.VideoCapture(str(video)); total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)); ids = np.linspace(5, max(total - 2, 5), count).astype(int); images = []
    for frame_id in ids:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_id)); ok, frame = capture.read()
        if not ok: raise RuntimeError(f"decode {video} frame {frame_id}")
        images.append(cv2.resize(frame, (800, 250)))
    capture.release(); sheet = np.vstack([np.hstack(images[index:index + 2]) for index in range(0, count, 2)]); output = evaluation_dir / "qa" / f"{video.stem}_contact_sheet.jpg"; output.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(output), sheet); return output


def main(args: argparse.Namespace) -> None:
    start = time.perf_counter(); outputs = {"gain": plot_gain(args.evaluation_dir), "errors": plot_prediction_error(args.evaluation_dir), "gap": plot_oracle_gap(args.evaluation_dir), "long_video": render_long_horizon(args.evaluation_dir), "wrong_video": render_correct_wrong(args.evaluation_dir)}
    sheets = [create_contact_sheet(outputs["long_video"], args.evaluation_dir), create_contact_sheet(outputs["wrong_video"], args.evaluation_dir, 6)]
    runtime = {"visualization_s": time.perf_counter() - start, "peak_process_memory_mb": _peak_rss_mb(), "device": "CPU/OpenCV/Matplotlib"}; (args.evaluation_dir / "runtime_visualization_v2_2.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"outputs": {key: str(value) for key, value in outputs.items()}, "contact_sheets": list(map(str, sheets)), "runtime": runtime}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize Ski-WAM v2.2"); parser.add_argument("--evaluation-dir", type=Path, default=ROOT_DIR / "output" / "v2_2" / "evaluation"); return parser.parse_args()


if __name__ == "__main__": main(parse_args())

