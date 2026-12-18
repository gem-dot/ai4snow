"""评估 Ski-WAM v0、constant velocity baseline 与 latent token 结构。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from dataset import QUALITY_WEIGHTS, SkiWindowDataset, constant_velocity, load_sequences
from dynamics import ActionConditionedDynamics, ActionPredictor
from latent_action import TransitionDecoder, TransitionEncoder, VectorQuantizer


DESCRIPTOR_INDICES = {
    "left_knee_angle": 119, "right_knee_angle": 120,
    "left_hip_angle": 121, "right_hip_angle": 122,
    "torso_lean_2d": 123,
    "root_velocity_2d_x": 128, "root_velocity_2d_y": 129,
    "body_scale_change": 130,
}


def load_models(checkpoint_path: Path, device: torch.device) -> tuple[dict[str, Any], dict[str, torch.nn.Module]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dim = int(checkpoint["state_dim"])
    future = int(checkpoint["future_frames"])
    codebook = int(checkpoint["codebook_size"])
    latent = int(checkpoint["latent_dim"])
    models: dict[str, torch.nn.Module] = {
        "encoder": TransitionEncoder(state_dim, 64, latent),
        "quantizer": VectorQuantizer(codebook, latent),
        "transition_decoder": TransitionDecoder(64, latent, future, state_dim),
        "predictor": ActionPredictor(state_dim, 64, codebook),
        "dynamics": ActionConditionedDynamics(state_dim, future, 96, codebook, latent),
    }
    for name, model in models.items():
        model.load_state_dict(checkpoint[name])
        model.to(device).eval()
    return checkpoint, models


def _joint_angles(pose_flat: np.ndarray) -> np.ndarray:
    pose = pose_flat.reshape(*pose_flat.shape[:-1], 17, 2)
    triples = ((11, 13, 15), (12, 14, 16), (5, 11, 13), (6, 12, 14))
    result = []
    for a, b, c in triples:
        ba, bc = pose[..., a, :] - pose[..., b, :], pose[..., c, :] - pose[..., b, :]
        denominator = np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1)
        cosine = np.sum(ba * bc, axis=-1) / np.maximum(denominator, 1e-6)
        result.append(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return np.stack(result, axis=-1)


def _weighted_mean(values: np.ndarray, weight: np.ndarray) -> float:
    expanded = weight
    while expanded.ndim < values.ndim:
        expanded = expanded[..., None]
    return float(np.sum(values * expanded) / np.maximum(np.sum(np.broadcast_to(expanded, values.shape)), 1e-8))


def compute_metrics(prediction: np.ndarray, target: np.ndarray, quality_mask: np.ndarray) -> dict[str, Any]:
    quality_weight = QUALITY_WEIGHTS[quality_mask]
    confidence = np.clip(target[..., 34:51], 0.0, 1.0)
    joint_weight = quality_weight[..., None] * confidence
    pred_pose = prediction[..., :34].reshape(*prediction.shape[:-1], 17, 2)
    gt_pose = target[..., :34].reshape(*target.shape[:-1], 17, 2)
    pose_distance = np.linalg.norm(pred_pose - gt_pose, axis=-1)
    pose_error = _weighted_mean(pose_distance, joint_weight)

    pred_angles = _joint_angles(prediction[..., :34])
    gt_angles = _joint_angles(target[..., :34])
    angle_error = _weighted_mean(np.abs(pred_angles - gt_angles) * (180.0 / np.pi), quality_weight)
    pred_velocity = np.diff(pred_pose, axis=1) * 30.0
    gt_velocity = np.diff(gt_pose, axis=1) * 30.0
    velocity_weight = np.minimum(joint_weight[:, 1:], joint_weight[:, :-1])
    velocity_error = _weighted_mean(np.linalg.norm(pred_velocity - gt_velocity, axis=-1), velocity_weight)

    valid = np.broadcast_to(joint_weight[..., None] > 0.05, pred_pose.shape)
    pred_flat, gt_flat = pred_pose[valid], gt_pose[valid]
    correlation = float(np.corrcoef(pred_flat, gt_flat)[0, 1]) if pred_flat.size > 2 else float("nan")
    descriptor_mae = {
        name: _weighted_mean(np.abs(prediction[..., index] - target[..., index]), quality_weight)
        for name, index in DESCRIPTOR_INDICES.items()
    }
    return {
        "normalized_pose_error": pose_error,
        "joint_angle_mae_deg": angle_error,
        "velocity_error_per_s": velocity_error,
        "future_trajectory_correlation": correlation,
        "descriptor_mae": descriptor_mae,
    }


@torch.no_grad()
def infer_dataset(
    data: SkiWindowDataset,
    models: dict[str, torch.nn.Module],
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
) -> dict[str, np.ndarray]:
    loader = DataLoader(data, batch_size=64, shuffle=False)
    wam, gt, cv, tokens, oracle_tokens, starts = [], [], [], [], [], []
    for batch in loader:
        past = batch["past"].to(device)
        future = batch["future"].to(device)
        logits = models["predictor"](past)
        predicted_token = logits.argmax(dim=1)
        prediction = models["dynamics"](past, predicted_token)
        latent, _ = models["encoder"](past, future)
        oracle = models["quantizer"](latent)["indices"]
        past_raw = past.cpu().numpy() * std + mean
        prediction_raw = prediction.cpu().numpy() * std + mean
        future_raw = future.cpu().numpy() * std + mean
        wam.append(prediction_raw)
        gt.append(future_raw)
        cv.append(np.stack([constant_velocity(item, data.future) for item in past_raw]))
        tokens.append(predicted_token.cpu().numpy())
        oracle_tokens.append(oracle.cpu().numpy())
        starts.append(batch["start"].numpy())
    return {
        "wam": np.concatenate(wam), "gt": np.concatenate(gt), "constant_velocity": np.concatenate(cv),
        "predicted_token": np.concatenate(tokens), "oracle_token": np.concatenate(oracle_tokens),
        "start": np.concatenate(starts),
    }


def _token_runs(tokens: np.ndarray) -> list[int]:
    if len(tokens) == 0:
        return []
    lengths, current = [], 1
    for previous, value in zip(tokens[:-1], tokens[1:]):
        if value == previous:
            current += 1
        else:
            lengths.append(current)
            current = 1
    lengths.append(current)
    return lengths


@torch.no_grad()
def analyze_tokens(
    sequences: dict[str, Any], models: dict[str, torch.nn.Module], mean: np.ndarray, std: np.ndarray,
    device: torch.device, output_dir: Path, codebook_size: int,
) -> dict[str, Any]:
    all_tokens, all_signatures = [], []
    transition_counts = np.zeros((codebook_size, codebook_size), dtype=np.int64)
    durations_by_token: dict[int, list[int]] = {index: [] for index in range(codebook_size)}
    per_video = {}
    for video_id, sequence in sequences.items():
        data = SkiWindowDataset(sequences, (video_id,), mean, std, stride=1)
        loader = DataLoader(data, batch_size=128, shuffle=False)
        tokens, predicted, starts, signatures = [], [], [], []
        for batch in loader:
            past = batch["past"].to(device)
            future = batch["future"].to(device)
            latent, _ = models["encoder"](past, future)
            token = models["quantizer"](latent)["indices"]
            pred = models["predictor"](past).argmax(dim=1)
            tokens.append(token.cpu().numpy()); predicted.append(pred.cpu().numpy()); starts.append(batch["start"].numpy())
            past_raw = past.cpu().numpy() * std + mean
            future_raw = future.cpu().numpy() * std + mean
            indices = [119, 120, 123, 128, 129, 130]
            signature = future_raw[..., indices].mean(axis=1) - past_raw[:, -1, indices]
            signatures.append(signature)
        token_array = np.concatenate(tokens)
        predicted_array = np.concatenate(predicted)
        start_array = np.concatenate(starts)
        signature_array = np.concatenate(signatures)
        all_tokens.append(token_array); all_signatures.append(signature_array)
        for left, right in zip(token_array[:-1], token_array[1:]):
            transition_counts[int(left), int(right)] += 1
        run_start = 0
        while run_start < len(token_array):
            run_stop = run_start + 1
            while run_stop < len(token_array) and token_array[run_stop] == token_array[run_start]:
                run_stop += 1
            durations_by_token[int(token_array[run_start])].append(run_stop - run_start)
            run_start = run_stop
        timeline_path = output_dir / "timelines" / video_id / "timeline_data.npz"
        timeline_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            timeline_path, start=start_array, timestamp=sequence.timestamps[start_array + 30],
            oracle_token=token_array, predicted_token=predicted_array,
            descriptors=sequence.state[:, 119:131], state=sequence.state,
        )
        per_video[video_id] = {
            "windows": int(len(token_array)),
            "usage": {str(k): int(v) for k, v in sorted(Counter(map(int, token_array)).items())},
            "predictor_accuracy": float(np.mean(token_array == predicted_array)),
        }

    token_array = np.concatenate(all_tokens)
    signatures = np.concatenate(all_signatures)
    counts = np.bincount(token_array, minlength=codebook_size)
    usage = counts / max(int(counts.sum()), 1)
    global_mean = signatures.mean(axis=0)
    total_ss = float(np.sum((signatures - global_mean) ** 2))
    between_ss = 0.0
    token_signatures = {}
    for token in range(codebook_size):
        selected = signatures[token_array == token]
        if len(selected):
            mean_signature = selected.mean(axis=0)
            between_ss += len(selected) * float(np.sum((mean_signature - global_mean) ** 2))
            token_signatures[str(token)] = mean_signature.tolist()
    structure_score = between_ss / max(total_ss, 1e-8)
    duration_mean = {
        str(token): (float(np.mean(lengths) / 30.0) if lengths else None)
        for token, lengths in durations_by_token.items()
    }
    analysis = {
        "usage_count": {str(index): int(value) for index, value in enumerate(counts)},
        "usage_frequency": {str(index): float(value) for index, value in enumerate(usage)},
        "active_tokens": int(np.sum(counts > 0)),
        "max_token_share": float(usage.max()),
        "severe_collapse": bool(usage.max() >= 0.90 or np.sum(counts > 0) < 4),
        "mean_duration_seconds": duration_mean,
        "overall_mean_duration_seconds": float(np.mean(_token_runs(token_array)) / 30.0),
        "transition_matrix": transition_counts.tolist(),
        "transition_signature_fields": ["left_knee_delta", "right_knee_delta", "torso_lean_delta", "root_vx_delta", "root_vy_delta", "scale_change_delta"],
        "mean_transition_signature_by_token": token_signatures,
        "between_token_transition_variance_ratio": float(structure_score),
        "per_video": per_video,
    }
    return analysis


def evaluate(args: argparse.Namespace) -> None:
    device = torch.device("mps" if args.device == "auto" and torch.backends.mps.is_available() else ("cpu" if args.device == "auto" else args.device))
    checkpoint, models = load_models(args.checkpoint, device)
    mean = checkpoint["mean"].numpy(); std = checkpoint["std"].numpy()
    sequences = load_sequences(args.dataset)
    val_ids = tuple(checkpoint["validation_videos"])
    val_data = SkiWindowDataset(sequences, val_ids, mean, std, stride=args.stride)
    predictions = infer_dataset(val_data, models, mean, std, device)
    quality = np.stack([
        sequences[val_data.index[index][0]].quality_mask[start + 30:start + 45]
        for index, (_, start) in enumerate(val_data.index)
    ])
    wam_metrics = compute_metrics(predictions["wam"], predictions["gt"], quality)
    cv_metrics = compute_metrics(predictions["constant_velocity"], predictions["gt"], quality)
    metric_directions = {
        "normalized_pose_error": wam_metrics["normalized_pose_error"] < cv_metrics["normalized_pose_error"],
        "joint_angle_mae_deg": wam_metrics["joint_angle_mae_deg"] < cv_metrics["joint_angle_mae_deg"],
        "velocity_error_per_s": wam_metrics["velocity_error_per_s"] < cv_metrics["velocity_error_per_s"],
        "future_trajectory_correlation": wam_metrics["future_trajectory_correlation"] > cv_metrics["future_trajectory_correlation"],
    }
    pose_wam = np.mean(np.linalg.norm(predictions["wam"][..., :34].reshape(-1, 15, 17, 2) - predictions["gt"][..., :34].reshape(-1, 15, 17, 2), axis=-1), axis=(1, 2))
    pose_cv = np.mean(np.linalg.norm(predictions["constant_velocity"][..., :34].reshape(-1, 15, 17, 2) - predictions["gt"][..., :34].reshape(-1, 15, 17, 2), axis=-1), axis=(1, 2))
    improvements = int(sum(metric_directions.values()))
    comparison = "YES" if improvements >= 3 else ("PARTLY" if improvements == 2 or np.mean(pose_wam < pose_cv) >= 0.25 else "NO")
    result = {
        "schema": "Ski-WAM-v0-evaluation",
        "device": str(device), "validation_videos": list(val_ids), "validation_windows": len(val_data),
        "metrics_note": "2D pelvis-centered/body-scale units; quality and joint-confidence weighted; no metric 3D MPJPE",
        "ski_wam_v0": wam_metrics, "constant_velocity": cv_metrics,
        "wam_better_by_metric": metric_directions,
        "wam_better_window_fraction_pose": float(np.mean(pose_wam < pose_cv)),
        "action_predictor_accuracy": float(np.mean(predictions["predicted_token"] == predictions["oracle_token"])),
        "outperform_constant_velocity": comparison,
        "result_gate": "LEARNING_DYNAMICS" if comparison in {"YES", "PARTLY"} else "NOT_YET_LEARNING_DYNAMICS",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "validation_predictions.npz", **predictions, quality_mask=quality)
    token_analysis = analyze_tokens(sequences, models, mean, std, device, args.output_dir, int(checkpoint["codebook_size"]))
    (args.output_dir / "evaluation_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "latent_action_analysis.json").write_text(json.dumps(token_analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"evaluation": result, "latent_summary": {key: token_analysis[key] for key in ("active_tokens", "max_token_share", "severe_collapse", "between_token_transition_variance_ratio")}}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Ski-WAM v0")
    parser.add_argument("--dataset", type=Path, default=MODULE_DIR / "output" / "dataset" / "ski_state_v0.npz")
    parser.add_argument("--checkpoint", type=Path, default=MODULE_DIR / "output" / "model" / "ski_wam_v0.pt")
    parser.add_argument("--output-dir", type=Path, default=MODULE_DIR / "output" / "evaluation")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps"))
    parser.add_argument("--stride", type=int, default=3)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
