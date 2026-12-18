"""生成 Ski-WAM v2 七项关键可视化与视频。"""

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
from matplotlib.patches import Circle, FancyArrowPatch, Arc
import numpy as np

V2_DIR = Path(__file__).resolve().parent
ROOT_DIR = V2_DIR.parent
sys.path[:0] = [str(V2_DIR), str(ROOT_DIR)]

from dataset import load_sequences


EDGES = ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6))


def _peak_rss_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value / (1024.0 * 1024.0) if sys.platform == "darwin" else value / 1024.0


def plot_ablation(evaluation_dir: Path) -> Path:
    summary = json.loads((evaluation_dir / "evaluation_summary_v2.json").read_text())["action_ablation"]
    models = ("constant_velocity", "past_only", "action_conditioned_v1"); labels = ("Constant Velocity", "Past-only", "Action-conditioned")
    metrics = (("normalized_pose_error", "Normalized pose error ↓"), ("joint_angle_mae_deg", "Joint-angle MAE (deg) ↓"), ("velocity_error_per_s", "Velocity error ↓"), ("future_trajectory_correlation", "Trajectory correlation ↑"))
    colors = ("#f59e0b", "#64748b", "#7c3aed")
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for axis, (key, title) in zip(axes.flat, metrics):
        values = [summary[model][key] for model in models]
        bars = axis.bar(labels, values, color=colors); axis.set_title(title); axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", rotation=12)
        for bar, value in zip(bars, values): axis.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.4f}", ha="center", va="bottom", fontsize=9)
    figure.suptitle("Ski-WAM v2 action-conditioning ablation — same test5 windows")
    output = evaluation_dir / "action_conditioning_ablation.png"; figure.savefig(output, dpi=170); plt.close(figure); return output


def plot_action_effect_matrix(evaluation_dir: Path) -> Path:
    payload = json.loads((evaluation_dir / "counterfactual_actions.json").read_text())
    effects = payload["mean_effect_by_token"]
    matrix = []
    for token in range(16):
        item = effects[str(token)]
        matrix.append([
            0.5 * (item["delta_left_knee_angle"] + item["delta_right_knee_angle"]),
            0.5 * (item["delta_left_hip_angle"] + item["delta_right_hip_angle"]),
            item["delta_torso_lean"], np.hypot(item["delta_root_x"], item["delta_root_y"]),
            item["mean_pose_velocity"], item["future_motion_magnitude"],
        ])
    matrix = np.asarray(matrix); standardized = (matrix - matrix.mean(axis=0)) / np.maximum(matrix.std(axis=0), 1e-8)
    columns = ("Δknee", "Δhip", "Δtorso", "|Δroot|", "Pose velocity", "Motion magnitude")
    figure, axis = plt.subplots(figsize=(10, 8), constrained_layout=True)
    image = axis.imshow(standardized, cmap="coolwarm", vmin=-2.5, vmax=2.5, aspect="auto")
    axis.set_xticks(range(len(columns)), columns, rotation=25, ha="right"); axis.set_yticks(range(16), [f"A{i}" for i in range(16)])
    axis.set_title("Counterfactual action effect matrix (standardized across tokens; mean of 3 past cases)")
    figure.colorbar(image, ax=axis, label="standardized effect"); output = evaluation_dir / "action_effect_matrix.png"
    figure.savefig(output, dpi=180); plt.close(figure); return output


def plot_transition_matrix(evaluation_dir: Path) -> Path:
    payload = json.loads((evaluation_dir / "action_transition_analysis.json").read_text()); matrix = np.asarray(payload["probabilities"])
    figure, axis = plt.subplots(figsize=(9, 8), constrained_layout=True); image = axis.imshow(matrix, cmap="magma", vmin=0, vmax=max(0.35, float(matrix.max())))
    axis.set_xticks(range(16), [f"A{i}" for i in range(16)], rotation=45); axis.set_yticks(range(16), [f"A{i}" for i in range(16)])
    axis.set_xlabel("Next token"); axis.set_ylabel("Current token"); axis.set_title("Ski-WAM v1 action transition probabilities")
    figure.colorbar(image, ax=axis, label="P(A_next | A_current)"); output = evaluation_dir / "action_transition_matrix.png"
    figure.savefig(output, dpi=180); plt.close(figure); return output


def plot_transition_graph(evaluation_dir: Path) -> Path:
    payload = json.loads((evaluation_dir / "action_transition_analysis.json").read_text()); edges = payload["major_edges"]
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, 16, endpoint=False); positions = np.column_stack((np.cos(angles), np.sin(angles)))
    figure, axis = plt.subplots(figsize=(11, 11), constrained_layout=True); axis.set_aspect("equal"); axis.axis("off")
    for edge in edges:
        left, right, probability = edge["from"], edge["to"], edge["probability"]
        if left == right:
            x, y = positions[left]; arc = Arc((x, y + 0.13), 0.30, 0.24, theta1=15, theta2=330, color="#7c3aed", linewidth=0.5 + 4 * probability, alpha=0.65); axis.add_patch(arc)
        else:
            arrow = FancyArrowPatch(positions[left], positions[right], arrowstyle="-|>", mutation_scale=8 + 20 * probability, connectionstyle="arc3,rad=0.12", linewidth=0.4 + 3.5 * probability, color="#475569", alpha=0.28 + 0.6 * min(probability / 0.4, 1.0), shrinkA=18, shrinkB=18)
            axis.add_patch(arrow)
    usage = np.asarray(list(json.loads((ROOT_DIR / "output" / "v1" / "evaluation" / "latent_action_analysis_v1.json").read_text())["usage_frequency"].values()), dtype=np.float64)
    for token, (x, y) in enumerate(positions):
        radius = 0.075 + 0.20 * float(usage[token]); axis.add_patch(Circle((x, y), radius, facecolor="#ede9fe", edgecolor="#6d28d9", linewidth=1.5)); axis.text(x, y, f"A{token}", ha="center", va="center", fontsize=9)
    axis.set_xlim(-1.35, 1.35); axis.set_ylim(-1.35, 1.35); axis.set_title(f"Action transition graph — fixed edge threshold P > {payload['edge_threshold']:.2f}\nSelf-transition={payload['global_self_transition_probability']:.3f}, normalized entropy={payload['weighted_normalized_transition_entropy']:.3f}")
    output = evaluation_dir / "action_transition_graph.png"; figure.savefig(output, dpi=180); plt.close(figure); return output


def _draw_pose(canvas: np.ndarray, pose_flat: np.ndarray, color: tuple[int, int, int], title: str) -> None:
    height, width = canvas.shape[:2]; pose = pose_flat.reshape(17, 2); points = pose * 75.0 + np.asarray([width / 2, height * 0.55])
    for left, right in EDGES: cv2.line(canvas, tuple(np.round(points[left]).astype(int)), tuple(np.round(points[right]).astype(int)), color, 3, cv2.LINE_AA)
    for index, point in enumerate(points):
        joint_color = (40, 210, 255) if index in (5, 7, 9, 11, 13, 15) else color; cv2.circle(canvas, tuple(np.round(point).astype(int)), 5, joint_color, -1, cv2.LINE_AA)
    cv2.putText(canvas, title, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (245, 245, 245), 2, cv2.LINE_AA)


def render_counterfactual_video(dataset_path: Path, evaluation_dir: Path) -> Path:
    sequence = load_sequences(dataset_path)["test5"]; payload = json.loads((evaluation_dir / "counterfactual_actions.json").read_text()); arrays = np.load(evaluation_dir / "counterfactual_arrays.npz")
    futures = arrays["futures"]; selected = payload["selected_distinct_tokens"]; output = evaluation_dir / "counterfactual_future.mp4"
    width, height = 1200, 900; writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height))
    if not writer.isOpened(): raise RuntimeError(output)
    colors = ((255, 150, 70), (80, 220, 120), (70, 170, 255), (210, 120, 240))
    for case_index, case in enumerate(payload["cases"]):
        start = int(case["start"]); past = sequence.state[start:start + 30, :34]
        for frame_index in range(45):
            canvas = np.full((height, width, 3), 20, dtype=np.uint8); observed = frame_index < 30
            for panel_index, (token, color) in enumerate(zip(selected, colors)):
                row, col = divmod(panel_index, 2); panel = canvas[row * 450:(row + 1) * 450, col * 600:(col + 1) * 600]
                pose = past[frame_index] if observed else futures[case_index, token, frame_index - 30, :34]
                _draw_pose(panel, pose, color, f"A{token} repeated [A{token}, A{token}, A{token}]")
            # OpenCV's built-in Hershey font is ASCII-only; keep the video label
            # portable instead of rendering an em dash as question marks.
            label = "OBSERVED SAME PAST" if observed else "COUNTERFACTUAL PREDICTIONS | NOT GROUND TRUTH"
            cv2.putText(canvas, f"{case['case']} ({case['percentile']}th percentile velocity)  {label}", (25, 880), cv2.FONT_HERSHEY_SIMPLEX, 0.63, (230, 230, 230), 2, cv2.LINE_AA); writer.write(canvas)
        for _ in range(8): writer.write(canvas)
    writer.release(); return output


def render_rollout_video(evaluation_dir: Path) -> Path:
    data = np.load(evaluation_dir / "rollout_predictions.npz"); index = int(data["selected_index"]); past, cv, wam, gt = data["past"][index, :, :34], data["cv"][index, :, :34], data["wam"][index, :, :34], data["gt"][index, :, :34]
    output = evaluation_dir / "rollout_cv_vs_wam_vs_gt.mp4"; width, height, panel_width = 1350, 520, 450
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height)); colors = ((70, 170, 255), (255, 150, 70), (80, 220, 120)); titles = ("CONSTANT VELOCITY", "SKI-WAM", "GROUND TRUTH")
    for frame_index in range(90):
        canvas = np.full((height, width, 3), 20, dtype=np.uint8); observed = frame_index < 30
        poses = (past[frame_index],) * 3 if observed else (cv[frame_index - 30], wam[frame_index - 30], gt[frame_index - 30])
        for panel_index, (pose, color, title) in enumerate(zip(poses, colors, titles)):
            _draw_pose(canvas[:, panel_index * panel_width:(panel_index + 1) * panel_width], pose, color, title)
            if panel_index: cv2.line(canvas, (panel_index * panel_width, 0), (panel_index * panel_width, height), (90, 90, 90), 1)
        label = "OBSERVED" if observed else f"AUTOREGRESSIVE ROLLOUT {(frame_index - 29) / 30:.2f}s"
        cv2.putText(canvas, label, (width // 2 - 190, 495), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (80, 220, 120) if observed else (80, 170, 255), 2, cv2.LINE_AA); writer.write(canvas)
    for _ in range(8): writer.write(canvas)
    writer.release(); return output


def plot_rollout_action_timeline(v1_dir: Path, evaluation_dir: Path) -> Path:
    data = np.load(evaluation_dir / "rollout_predictions.npz"); index = int(data["selected_index"]); start = int(data["starts"][index]); predicted = data["predicted_tokens"][index]
    timeline = np.load(v1_dir / "timelines" / "test5" / "timeline_data_v1.npz"); frame_index, frame_token = timeline["frame_index"], timeline["frame_token"]
    observed_frames = np.arange(start, start + 30); observed_tokens = np.empty(30, dtype=np.int64)
    for i, frame in enumerate(observed_frames): observed_tokens[i] = frame_token[np.argmin(np.abs(frame_index - frame))]
    expanded = np.concatenate([np.repeat(step_tokens[0], 6).tolist() + np.repeat(step_tokens[1], 6).tolist() + np.repeat(step_tokens[2], 3).tolist() for step_tokens in predicted])
    time_axis = np.arange(-30, 60) / 30.0; tokens = np.concatenate((observed_tokens, expanded))
    future = data["wam"][index]; pose_velocity = future[:, 51:85].reshape(60, 17, 2); speed = np.linalg.norm(pose_velocity, axis=-1).mean(axis=1)
    figure, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True, constrained_layout=True)
    axes[0].step(time_axis, tokens, where="post", color="#7c3aed", linewidth=1.6); axes[0].axvline(0, color="black", linestyle="--"); axes[0].set_ylabel("Action token"); axes[0].set_yticks(range(16)); axes[0].grid(alpha=0.2)
    axes[0].text(-0.5, 15.4, "OBSERVED TOKENS", ha="center"); axes[0].text(1.0, 15.4, "PREDICTED TOKENS", ha="center")
    axes[1].plot(np.arange(60) / 30.0, speed, color="#2563eb"); axes[1].axvline(0, color="black", linestyle="--"); axes[1].set_ylabel("Predicted pose velocity"); axes[1].set_xlabel("Time relative to rollout start (s)"); axes[1].grid(alpha=0.2)
    figure.suptitle("Autoregressive rollout action timeline — deterministic median-velocity test5 case")
    output = evaluation_dir / "rollout_action_timeline.png"; figure.savefig(output, dpi=180); plt.close(figure); return output


def create_contact_sheet(video: Path, frame_ids: list[int]) -> Path:
    capture = cv2.VideoCapture(str(video)); images = []
    for frame_id in frame_ids:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id); ok, frame = capture.read()
        if not ok: raise RuntimeError(f"decode {video} frame {frame_id}")
        images.append(cv2.resize(frame, (600, 300)))
    capture.release(); columns = 2; rows = int(np.ceil(len(images) / columns)); blank = np.zeros_like(images[0]); images += [blank] * (rows * columns - len(images)); sheet = np.vstack([np.hstack(images[i:i + columns]) for i in range(0, len(images), columns)])
    output = evaluation_dir_global / "qa" / f"{video.stem}_contact_sheet.jpg"; output.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(output), sheet); return output


def main(args: argparse.Namespace) -> None:
    global evaluation_dir_global
    evaluation_dir_global = args.evaluation_dir
    start = time.perf_counter(); outputs = {
        "ablation": plot_ablation(args.evaluation_dir), "effect_matrix": plot_action_effect_matrix(args.evaluation_dir),
        "transition_matrix": plot_transition_matrix(args.evaluation_dir), "transition_graph": plot_transition_graph(args.evaluation_dir),
        "counterfactual_video": render_counterfactual_video(args.dataset, args.evaluation_dir),
        "rollout_video": render_rollout_video(args.evaluation_dir), "rollout_timeline": plot_rollout_action_timeline(args.v1_evaluation_dir, args.evaluation_dir),
    }
    sheets = [create_contact_sheet(outputs["counterfactual_video"], [10, 40, 63, 93, 116, 146]), create_contact_sheet(outputs["rollout_video"], [10, 40, 60, 80])]
    runtime = {"visualization_s": time.perf_counter() - start, "peak_process_memory_mb": _peak_rss_mb(), "device": "CPU/OpenCV/Matplotlib"}
    (args.evaluation_dir / "runtime_visualization_v2.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"outputs": {key: str(value) for key, value in outputs.items()}, "contact_sheets": list(map(str, sheets)), "runtime": runtime}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize Ski-WAM v2")
    parser.add_argument("--dataset", type=Path, default=ROOT_DIR / "output" / "dataset" / "ski_state_v0.npz")
    parser.add_argument("--v1-evaluation-dir", type=Path, default=ROOT_DIR / "output" / "v1" / "evaluation")
    parser.add_argument("--evaluation-dir", type=Path, default=ROOT_DIR / "output" / "v2" / "evaluation")
    return parser.parse_args()


if __name__ == "__main__": main(parse_args())
