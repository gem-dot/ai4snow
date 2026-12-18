"""Ski-WAM v2：Action 消融、counterfactual、transition graph 与 rollout。"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

V2_DIR = Path(__file__).resolve().parent
V1_DIR = V2_DIR.parent / "v1"
ROOT_DIR = V2_DIR.parent
sys.path[:0] = [str(V2_DIR), str(V1_DIR), str(ROOT_DIR)]

from dataset import SkiWindowDataset, constant_velocity, load_sequences
from evaluate_v0 import compute_metrics
from evaluate_v1 import load_models as load_v1_models
from models_v2 import PastOnlyDynamics
from probing import action_sensitivity, autoregressive_rollout, counterfactual_token_replacement, normalized_transition_matrix


EFFECT_FIELDS = (
    "delta_left_knee_angle", "delta_right_knee_angle", "delta_left_hip_angle", "delta_right_hip_angle",
    "delta_torso_lean", "delta_root_x", "delta_root_y", "mean_pose_velocity",
    "future_motion_magnitude", "mean_body_scale_trend",
)
ROBUST_CHANNELS = np.r_[0:34, 51:85, 119:131]


def _peak_rss_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value / (1024.0 * 1024.0) if sys.platform == "darwin" else value / 1024.0


def _load_past_only(path: Path, device: torch.device) -> tuple[dict[str, Any], PastOnlyDynamics]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = PastOnlyDynamics(int(checkpoint["state_dim"]), 96, 16)
    model.load_state_dict(checkpoint["model"]); model.to(device).eval()
    return checkpoint, model


@torch.no_grad()
def infer_past_only(data: SkiWindowDataset, model: PastOnlyDynamics, mean: np.ndarray, std: np.ndarray, device: torch.device) -> np.ndarray:
    predictions = []
    for batch in DataLoader(data, batch_size=64, shuffle=False):
        predictions.append(model(batch["past"].to(device)).cpu().numpy() * std + mean)
    return np.concatenate(predictions)


def _per_window_pose_error(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    pred = prediction[..., :34].reshape(-1, prediction.shape[1], 17, 2)
    gt = target[..., :34].reshape(-1, target.shape[1], 17, 2)
    return np.mean(np.linalg.norm(pred - gt, axis=-1), axis=(1, 2))


def action_ablation(
    past_prediction: np.ndarray,
    v1_prediction: np.ndarray,
    cv_prediction: np.ndarray,
    target: np.ndarray,
    quality: np.ndarray,
) -> dict[str, Any]:
    past_metrics = compute_metrics(past_prediction, target, quality)
    action_metrics = compute_metrics(v1_prediction, target, quality)
    cv_metrics = compute_metrics(cv_prediction, target, quality)
    gains = {
        "pose_action_gain": past_metrics["normalized_pose_error"] - action_metrics["normalized_pose_error"],
        "angle_action_gain_deg": past_metrics["joint_angle_mae_deg"] - action_metrics["joint_angle_mae_deg"],
        "velocity_action_gain": past_metrics["velocity_error_per_s"] - action_metrics["velocity_error_per_s"],
        "trajectory_action_gain": action_metrics["future_trajectory_correlation"] - past_metrics["future_trajectory_correlation"],
    }
    strict = {
        "normalized_pose_error": gains["pose_action_gain"] > 0,
        "joint_angle_mae_deg": gains["angle_action_gain_deg"] > 0,
        "velocity_error_per_s": gains["velocity_action_gain"] > 0,
        "future_trajectory_correlation": gains["trajectory_action_gain"] > 0,
    }
    # “明显/稳定”使用预先固定的小效应门槛，避免浮点噪声被判 useful。
    material = {
        "normalized_pose_error": gains["pose_action_gain"] / past_metrics["normalized_pose_error"] >= 0.005,
        "joint_angle_mae_deg": gains["angle_action_gain_deg"] / past_metrics["joint_angle_mae_deg"] >= 0.005,
        "velocity_error_per_s": gains["velocity_action_gain"] / past_metrics["velocity_error_per_s"] >= 0.005,
        "future_trajectory_correlation": gains["trajectory_action_gain"] >= 0.001,
    }
    past_window = _per_window_pose_error(past_prediction, target); action_window = _per_window_pose_error(v1_prediction, target)
    rng = np.random.default_rng(20260824); paired_gain = past_window - action_window
    bootstrap = np.asarray([np.mean(paired_gain[rng.integers(0, len(paired_gain), len(paired_gain))]) for _ in range(2000)])
    material_count = int(sum(material.values())); strict_count = int(sum(strict.values()))
    if material_count >= 3:
        classification = "USEFUL"
    elif strict_count >= 2 and max(abs(value) for value in gains.values()) < 0.02:
        classification = "WEAK"
    else:
        classification = "NOT_USEFUL"
    return {
        "constant_velocity": cv_metrics, "past_only": past_metrics, "action_conditioned_v1": action_metrics,
        "action_gain": gains, "strict_better_by_metric": strict, "materially_better_by_metric": material,
        "strict_better_count": strict_count, "material_better_count": material_count,
        "action_vs_past_pose_window_win_fraction": float(np.mean(action_window < past_window)),
        "paired_pose_gain_unweighted": {
            "mean": float(np.mean(paired_gain)), "bootstrap_95_ci": [float(np.percentile(bootstrap, 2.5)), float(np.percentile(bootstrap, 97.5))],
        },
        "action_conditioning": classification,
        "material_thresholds": {"relative_error_improvement": 0.005, "absolute_correlation_improvement": 0.001},
    }


def _past_velocity_score(state: np.ndarray) -> float:
    velocity = state[:, 51:85].reshape(len(state), 17, 2)
    return float(np.linalg.norm(velocity, axis=-1).mean())


def select_counterfactual_cases(sequence: Any, starts: np.ndarray) -> list[dict[str, Any]]:
    scores = np.asarray([_past_velocity_score(sequence.state[start:start + 30]) for start in starts])
    selected = []; used: set[int] = set()
    for label, percentile in (("A_low", 20), ("B_medium", 50), ("C_high", 80)):
        target = float(np.percentile(scores, percentile)); order = np.lexsort((starts, np.abs(scores - target)))
        index = next(int(value) for value in order if int(value) not in used); used.add(index)
        selected.append({"case": label, "percentile": percentile, "target_score": target, "window_index": index, "start": int(starts[index]), "past_pose_velocity": float(scores[index])})
    return selected


def _effect_vector(past_raw: np.ndarray, future_raw: np.ndarray) -> np.ndarray:
    delta_indices = [119, 120, 121, 122, 123]
    delta = future_raw[-1, delta_indices] - past_raw[-1, delta_indices]
    root_delta = future_raw[:, 128:130].sum(axis=0) / 30.0
    pose_velocity = future_raw[:, 51:85].reshape(len(future_raw), 17, 2)
    mean_pose_velocity = float(np.linalg.norm(pose_velocity, axis=-1).mean())
    pose = np.concatenate((past_raw[-1:, :34], future_raw[:, :34]), axis=0).reshape(16, 17, 2)
    motion_magnitude = float(np.linalg.norm(np.diff(pose, axis=0), axis=-1).sum(axis=0).mean())
    return np.asarray([*delta, *root_delta, mean_pose_velocity, motion_magnitude, float(np.mean(future_raw[:, 130]))], dtype=np.float64)


def _robust_reference(sequences: dict[str, Any], train_videos: tuple[str, ...]) -> dict[str, np.ndarray | float]:
    train = np.concatenate([sequences[video_id].state for video_id in train_videos])
    median = np.median(train[:, ROBUST_CHANNELS], axis=0); mad = np.median(np.abs(train[:, ROBUST_CHANNELS] - median), axis=0)
    scale = np.maximum(1.4826 * mad, 1e-3)
    pose = train[:, :34].reshape(-1, 17, 2); step = np.linalg.norm(np.diff(pose, axis=0), axis=-1).mean(axis=1)
    return {"median": median, "scale": scale, "teleport_threshold": float(np.percentile(step, 99) * 4.0)}


def _plausibility(past_raw: np.ndarray, future_raw: np.ndarray, reference: dict[str, Any]) -> dict[str, Any]:
    finite = bool(np.isfinite(future_raw).all())
    robust_z = np.abs((future_raw[:, ROBUST_CHANNELS] - reference["median"]) / reference["scale"])
    pose_z = robust_z[:, :34]; velocity_z = robust_z[:, 34:68]; descriptor_z = robust_z[:, 68:]
    first_pose = future_raw[0, :34].reshape(17, 2); last_pose = past_raw[-1, :34].reshape(17, 2)
    first_step = float(np.linalg.norm(first_pose - last_pose, axis=-1).mean())
    joint_angles = future_raw[:, 119:123]
    reasonable_angles = bool(np.all((joint_angles >= -0.1) & (joint_angles <= np.pi + 0.1)))
    result = {
        "finite": finite, "first_step_pose_distance": first_step,
        "teleport": bool(first_step > reference["teleport_threshold"]),
        "max_pose_robust_z": float(np.max(pose_z)), "max_velocity_robust_z": float(np.max(velocity_z)),
        "max_descriptor_robust_z": float(np.max(descriptor_z)), "reasonable_joint_angle_range": reasonable_angles,
    }
    result["counterfactual_out_of_distribution"] = bool(
        not finite or result["teleport"] or not reasonable_angles
        or result["max_pose_robust_z"] > 4 or result["max_velocity_robust_z"] > 4 or result["max_descriptor_robust_z"] > 4
    )
    return result


@torch.no_grad()
def counterfactual_analysis(
    sequence: Any, starts: np.ndarray, models: dict[str, torch.nn.Module], mean: np.ndarray, std: np.ndarray,
    train_reference: dict[str, Any], device: torch.device,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    cases = select_counterfactual_cases(sequence, starts); all_effects, all_futures = [], []
    payload_cases = []
    for case in cases:
        start = case["start"]; past_raw = sequence.state[start:start + 30]
        past = torch.from_numpy(((past_raw - mean) / std).astype(np.float32))[None].to(device)
        futures = counterfactual_token_replacement(past, models["dynamics"], 16).cpu().numpy() * std + mean
        effects = np.stack([_effect_vector(past_raw, future) for future in futures])
        sensitivity = action_sensitivity(futures)
        token_results = []
        for token in range(16):
            token_results.append({
                "token": token, "repeated_action_sequence": [token, token, token],
                "effect": {field: float(value) for field, value in zip(EFFECT_FIELDS, effects[token])},
                "plausibility": _plausibility(past_raw, futures[token], train_reference),
            })
        payload_cases.append({**case, "sensitivity": sensitivity, "descriptor_variance_across_actions": {field: float(value) for field, value in zip(EFFECT_FIELDS, np.var(effects, axis=0))}, "tokens": token_results})
        all_effects.append(effects); all_futures.append(futures)
    effects_array = np.stack(all_effects); futures_array = np.stack(all_futures)
    mean_effect = effects_array.mean(axis=0); effect_std = np.maximum(mean_effect.std(axis=0), 1e-8)
    standardized = (mean_effect - mean_effect.mean(axis=0)) / effect_std
    # Deterministic max-min selection：先取离中心最远，再逐个最大化与已选 token 的最小距离。
    center_distance = np.linalg.norm(standardized, axis=1); selected = [int(np.argmax(center_distance))]
    while len(selected) < 4:
        candidates = [token for token in range(16) if token not in selected]
        scores = [(min(float(np.linalg.norm(standardized[token] - standardized[other])) for other in selected), -token, token) for token in candidates]
        selected.append(max(scores)[2])
    ood_count = sum(item["plausibility"]["counterfactual_out_of_distribution"] for case in payload_cases for item in case["tokens"])
    result = {
        "probe_definition": "same past; token Ai repeated across all three 6+6+3 action slots; alternatives are not ground truth",
        "effect_fields": list(EFFECT_FIELDS), "cases": payload_cases,
        "mean_effect_by_token": {str(token): {field: float(value) for field, value in zip(EFFECT_FIELDS, mean_effect[token])} for token in range(16)},
        "standardized_action_effect_matrix": standardized.tolist(), "selected_distinct_tokens": selected,
        "counterfactual_out_of_distribution_count": int(ood_count), "counterfactual_total": 48,
        "counterfactual_diversity": {
            "mean_pairwise_future_rms": float(np.mean([case["sensitivity"]["mean_pairwise_future_rms"] for case in payload_cases])),
            "mean_pairwise_pose_rms": float(np.mean([case["sensitivity"]["mean_pairwise_pose_rms"] for case in payload_cases])),
            "mean_descriptor_variance": float(np.mean(np.var(effects_array, axis=1))),
        },
    }
    return result, effects_array, futures_array


def semantic_consistency(counterfactual: dict[str, Any], observational_path: Path) -> dict[str, Any]:
    observational = json.loads(observational_path.read_text())
    predicted = counterfactual["mean_effect_by_token"]
    pairs = {
        "left_knee": ("delta_left_knee_angle", "delta_left_knee_angle"),
        "right_knee": ("delta_right_knee_angle", "delta_right_knee_angle"),
        "torso_lean": ("delta_torso_lean", "delta_torso_lean"),
        "root_x": ("mean_root_velocity_x", "delta_root_x"),
        "root_y": ("mean_root_velocity_y", "delta_root_y"),
        "pose_velocity": ("mean_pose_velocity", "mean_pose_velocity"),
        "body_scale": ("mean_body_scale_trend", "mean_body_scale_trend"),
    }
    correlations = {}
    for name, (observed_key, predicted_key) in pairs.items():
        observed_values = np.asarray([observational[str(token)][observed_key] for token in range(16)])
        predicted_values = np.asarray([predicted[str(token)][predicted_key] for token in range(16)])
        correlations[name] = float(np.corrcoef(observed_values, predicted_values)[0, 1])
    positive = int(sum(value > 0 for value in correlations.values())); mean_corr = float(np.mean(list(correlations.values())))
    classification = "YES" if positive >= 5 and mean_corr >= 0.30 else ("PARTLY" if positive >= 4 or mean_corr > 0 else "NO")
    return {"correlations_across_16_tokens": correlations, "positive_correlations": positive, "mean_correlation": mean_corr, "classification": classification, "note": "consistent action-effect structure only; not causal proof"}


def transition_analysis(timeline_root: Path, threshold: float = 0.10) -> dict[str, Any]:
    tokens_by_video, video_ids = [], []
    for path in sorted(timeline_root.glob("*/timeline_data_v1.npz")):
        tokens_by_video.append(np.load(path)["oracle_token"].astype(np.int64)); video_ids.append(path.parent.name)
    counts, probabilities = normalized_transition_matrix(tokens_by_video, 16)
    row_counts = counts.sum(axis=1); entropies = []
    tokens = np.concatenate(tokens_by_video)
    details = {}
    for token in range(16):
        row = probabilities[token]; positive = row[row > 0]
        entropy = float(-np.sum(positive * np.log(positive))) if len(positive) else 0.0
        entropies.append(entropy)
        successor = int(np.argmax(row)); predecessor = int(np.argmax(probabilities[:, token]))
        details[str(token)] = {
            "self_transition_probability": float(row[token]), "transition_entropy_nats": entropy,
            "normalized_transition_entropy": entropy / math.log(16),
            "top_successor": successor, "top_successor_probability": float(row[successor]),
            "top_predecessor": predecessor, "top_predecessor_probability": float(probabilities[predecessor, token]),
        }
    weighted_entropy = float(np.average(entropies, weights=np.maximum(row_counts, 1)))
    self_probability = float(np.trace(counts) / max(counts.sum(), 1))
    major_edges = [{"from": i, "to": j, "probability": float(probabilities[i, j]), "count": int(counts[i, j])} for i in range(16) for j in range(16) if probabilities[i, j] > threshold]
    normalized_entropy = weighted_entropy / math.log(16)
    classification = "YES" if normalized_entropy < 0.75 and len(major_edges) >= 8 else ("PARTLY" if normalized_entropy < 0.90 or self_probability > 0.15 else "NO")
    return {
        "videos": video_ids, "counts": counts.tolist(), "probabilities": probabilities.tolist(),
        "edge_threshold": threshold, "major_edges": major_edges, "global_self_transition_probability": self_probability,
        "weighted_transition_entropy_nats": weighted_entropy, "weighted_normalized_transition_entropy": normalized_entropy,
        "per_token": details, "structured_transition_dynamics": classification,
    }


def _motion_magnitude(past_last: np.ndarray, future: np.ndarray) -> np.ndarray:
    pose = np.concatenate((past_last[:, None, :34], future[:, :, :34]), axis=1).reshape(len(future), future.shape[1] + 1, 17, 2)
    return np.linalg.norm(np.diff(pose, axis=1), axis=-1).sum(axis=1).mean(axis=1)


@torch.no_grad()
def rollout_analysis(
    sequence: Any, models: dict[str, torch.nn.Module], mean: np.ndarray, std: np.ndarray,
    train_reference: dict[str, Any], device: torch.device,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    starts = np.arange(0, len(sequence.state) - 30 - 60 + 1, 3, dtype=np.int64)
    past_raw = np.stack([sequence.state[start:start + 30] for start in starts])
    gt = np.stack([sequence.state[start + 30:start + 90] for start in starts])
    past = torch.from_numpy(((past_raw - mean) / std).astype(np.float32)).to(device)
    rollout_batches, token_batches = [], []
    for begin in range(0, len(past), 64):
        rollout, tokens = autoregressive_rollout(past[begin:begin + 64], models["predictor"], models["dynamics"], 4)
        rollout_batches.append(rollout.cpu().numpy()); token_batches.append(tokens.cpu().numpy())
    wam = np.concatenate(rollout_batches) * std + mean; predicted_tokens = np.concatenate(token_batches)
    cv = np.stack([constant_velocity(item, 60) for item in past_raw])
    horizons = {}
    for frames in (15, 30, 45, 60):
        quality = np.stack([sequence.quality_mask[start + 30:start + 30 + frames] for start in starts])
        wam_metrics = compute_metrics(wam[:, :frames], gt[:, :frames], quality)
        cv_metrics = compute_metrics(cv[:, :frames], gt[:, :frames], quality)
        gt_motion = _motion_magnitude(past_raw[:, -1], gt[:, :frames]); wam_motion = _motion_magnitude(past_raw[:, -1], wam[:, :frames]); cv_motion = _motion_magnitude(past_raw[:, -1], cv[:, :frames])
        horizons[str(frames)] = {
            "seconds": frames / 30.0,
            "ski_wam": {**{key: wam_metrics[key] for key in ("normalized_pose_error", "joint_angle_mae_deg", "future_trajectory_correlation")}, "motion_magnitude_error": float(np.mean(np.abs(wam_motion - gt_motion)))},
            "constant_velocity": {**{key: cv_metrics[key] for key in ("normalized_pose_error", "joint_angle_mae_deg", "future_trajectory_correlation")}, "motion_magnitude_error": float(np.mean(np.abs(cv_motion - gt_motion)))},
            "wam_better_than_cv": {
                "normalized_pose_error": wam_metrics["normalized_pose_error"] < cv_metrics["normalized_pose_error"],
                "joint_angle_mae_deg": wam_metrics["joint_angle_mae_deg"] < cv_metrics["joint_angle_mae_deg"],
                "future_trajectory_correlation": wam_metrics["future_trajectory_correlation"] > cv_metrics["future_trajectory_correlation"],
                "motion_magnitude_error": float(np.mean(np.abs(wam_motion - gt_motion))) < float(np.mean(np.abs(cv_motion - gt_motion))),
            },
        }
    robust_z = np.abs((wam[:, :, ROBUST_CHANNELS] - train_reference["median"]) / train_reference["scale"])
    gt_motion = _motion_magnitude(past_raw[:, -1], gt); wam_motion = _motion_magnitude(past_raw[:, -1], wam)
    token_counts = np.bincount(predicted_tokens.reshape(-1), minlength=16); token_usage = token_counts / token_counts.sum()
    stability = {
        "finite": bool(np.isfinite(wam).all()), "max_robust_z": float(np.max(robust_z)),
        "windows_with_any_value_over_4_robust_sd_fraction": float(np.mean(np.any(robust_z > 4, axis=(1, 2)))),
        "motion_magnitude_ratio_mean": float(np.mean(wam_motion / np.maximum(gt_motion, 1e-8))),
        "static_freeze_fraction": float(np.mean(wam_motion < 0.1 * gt_motion)),
        "predicted_action_usage": {str(i): int(v) for i, v in enumerate(token_counts)},
        "predicted_action_max_share": float(token_usage.max()), "predicted_action_active_tokens": int(np.sum(token_counts > 0)),
    }
    one_second = horizons["30"]; stable_1s = sum(one_second["wam_better_than_cv"].values()) >= 3 and stability["finite"]
    classification = "YES" if stable_1s and stability["static_freeze_fraction"] < 0.25 else ("PARTLY" if stability["finite"] and sum(horizons["15"]["wam_better_than_cv"].values()) >= 3 else "NO")
    result = {"validation_windows": int(len(starts)), "horizons": horizons, "stability": stability, "stable_multi_step_rollout": classification, "no_future_leakage": "rollout generated before reading GT; only predicted state + predicted action after initial past"}
    # 视频/时间线固定选择 past velocity 最接近 50th percentile 的 case。
    scores = np.asarray([_past_velocity_score(item) for item in past_raw]); target = np.percentile(scores, 50); selected_index = int(np.lexsort((starts, np.abs(scores - target)))[0])
    artifacts = {"starts": starts, "past": past_raw, "gt": gt, "wam": wam, "cv": cv, "predicted_tokens": predicted_tokens, "selected_index": np.asarray(selected_index)}
    return result, artifacts


def evaluate(args: argparse.Namespace) -> None:
    total_start = time.perf_counter(); device = torch.device("mps" if args.device == "auto" and torch.backends.mps.is_available() else ("cpu" if args.device == "auto" else args.device))
    v1_checkpoint, v1_models = load_v1_models(args.v1_checkpoint, device); past_checkpoint, past_model = _load_past_only(args.past_checkpoint, device)
    mean, std = v1_checkpoint["mean"].numpy(), v1_checkpoint["std"].numpy(); sequences = load_sequences(args.dataset)
    test5 = sequences["test5"]; val_data = SkiWindowDataset(sequences, ("test5",), mean, std, stride=3)
    v1_saved = np.load(args.v1_evaluation_dir / "validation_predictions_v1.npz")
    target, cv_prediction, v1_prediction, starts = v1_saved["gt"], v1_saved["constant_velocity"], v1_saved["wam_v1"], v1_saved["start"].astype(np.int64)
    quality = v1_saved["quality_mask"]
    ablation_start = time.perf_counter(); past_prediction = infer_past_only(val_data, past_model, mean, std, device)
    ablation = action_ablation(past_prediction, v1_prediction, cv_prediction, target, quality); ablation_s = time.perf_counter() - ablation_start
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "validation_predictions_v2.npz", start=starts, gt=target, constant_velocity=cv_prediction, past_only=past_prediction, action_conditioned=v1_prediction, quality_mask=quality)

    reference = _robust_reference(sequences, tuple(v1_checkpoint["train_videos"]))
    counter_start = time.perf_counter(); counterfactual, effects, counter_futures = counterfactual_analysis(test5, starts, v1_models, mean, std, reference, device)
    consistency = semantic_consistency(counterfactual, args.v1_evaluation_dir / "token_semantic_probe.json"); counterfactual_s = time.perf_counter() - counter_start
    np.savez_compressed(args.output_dir / "counterfactual_arrays.npz", effects=effects, futures=counter_futures)
    (args.output_dir / "counterfactual_actions.json").write_text(json.dumps(counterfactual, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "observational_vs_counterfactual.json").write_text(json.dumps(consistency, indent=2) + "\n", encoding="utf-8")

    transition_start = time.perf_counter(); transition = transition_analysis(args.v1_evaluation_dir / "timelines", 0.10); transition_s = time.perf_counter() - transition_start
    (args.output_dir / "action_transition_analysis.json").write_text(json.dumps(transition, indent=2) + "\n", encoding="utf-8")

    rollout_start = time.perf_counter(); rollout, rollout_arrays = rollout_analysis(test5, v1_models, mean, std, reference, device); rollout_s = time.perf_counter() - rollout_start
    np.savez_compressed(args.output_dir / "rollout_predictions.npz", **rollout_arrays)
    (args.output_dir / "rollout_metrics.json").write_text(json.dumps(rollout, indent=2) + "\n", encoding="utf-8")

    result = {
        "schema": "Ski-WAM-v2-evaluation", "device": str(device),
        "action_ablation": ablation, "counterfactual_summary": {
            "diversity": counterfactual["counterfactual_diversity"], "out_of_distribution_count": counterfactual["counterfactual_out_of_distribution_count"],
            "total": counterfactual["counterfactual_total"], "selected_distinct_tokens": counterfactual["selected_distinct_tokens"],
        },
        "semantic_consistency": consistency, "transition_summary": {
            "self_transition_probability": transition["global_self_transition_probability"], "normalized_entropy": transition["weighted_normalized_transition_entropy"],
            "major_edge_count": len(transition["major_edges"]), "classification": transition["structured_transition_dynamics"],
        },
        "rollout_summary": {"classification": rollout["stable_multi_step_rollout"], "stability": rollout["stability"]},
    }
    (args.output_dir / "evaluation_summary_v2.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    runtime = {
        "training_s": json.loads((args.past_checkpoint.parent / "runtime_training.json").read_text())["training_s"],
        "ablation_s": ablation_s, "counterfactual_probing_s": counterfactual_s, "transition_analysis_s": transition_s,
        "rollout_s": rollout_s, "evaluation_process_total_s": time.perf_counter() - total_start,
        "peak_process_memory_mb": _peak_rss_mb(), "device": str(device),
    }
    (args.output_dir / "runtime_evaluation_v2.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ablation": ablation, "counterfactual": result["counterfactual_summary"], "semantic_consistency": consistency, "transition": result["transition_summary"], "rollout": rollout, "runtime": runtime}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Ski-WAM v2 action-conditioned dynamics")
    parser.add_argument("--dataset", type=Path, default=ROOT_DIR / "output" / "dataset" / "ski_state_v0.npz")
    parser.add_argument("--v1-checkpoint", type=Path, default=ROOT_DIR / "output" / "v1" / "model" / "ski_wam_v1.pt")
    parser.add_argument("--past-checkpoint", type=Path, default=ROOT_DIR / "output" / "v2" / "model" / "past_only_dynamics.pt")
    parser.add_argument("--v1-evaluation-dir", type=Path, default=ROOT_DIR / "output" / "v1" / "evaluation")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "output" / "v2" / "evaluation")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps"))
    return parser.parse_args()


if __name__ == "__main__": evaluate(parse_args())
